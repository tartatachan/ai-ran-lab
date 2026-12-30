#include "window.hpp"
#include "admit.hpp"
#include "gain.hpp"
#include <vector>
#include "airan/s8c.hpp"
// AI-RAN Lab S6. One C++ consumer owns the entire fixed-grant receiver.
#include "airan/s6_wait.hpp"
#include "airan/reset_gate.h"
#include "airan/memory.h"
#include "airan/short_stage.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <limits>
#ifdef AIRAN_REPLICATION
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif
#endif

namespace {
constexpr int64_t period=1000000;
static_assert(sizeof(float)==4 && SF_IQ==4392 && SF_LLR==864);
static_assert(int(S6_TRACE)==int(RG_TRACE) && int(RG_TRACE)==int(ME_TRACE));

int64_t ns(clockid_t id) {
    timespec t{};
    return clock_gettime(id,&t)==0 ? int64_t(t.tv_sec)*1000000000+t.tv_nsec : -1;
}
template<class T> bool aligned(const T *p) {
    return p && uintptr_t(p)%alignof(T)==0;
}
#ifdef AIRAN_REPLICATION
bool hash(const void *p,size_t bytes,uint8_t *out) {
#ifdef __APPLE__
    return CC_SHA256(p,CC_LONG(bytes),out)!=nullptr;
#else
    return SHA256(static_cast<const unsigned char *>(p),bytes,out)!=nullptr;
#endif
}
#endif
struct Region {
    uintptr_t base,end;
    bool set(const void *p,size_t n,size_t align) {
        base=uintptr_t(p);
        end=base+n;
        return n ? (base && base%align==0 && end>base) : !base;
    }
    bool hits(const Region &b) const { return base<b.end && b.base<end; }
};

// One 256-bit payload and its 16 CRC bits, MSB first, polynomial 0x1021.
bool pack(const float *word,uint8_t *payload) {
    unsigned rem=0;
    for (int i=0;i<272;++i) {
        const unsigned bit=word[i]!=0;
        rem=((rem<<1)&65535)^(((rem>>15)^bit)?0x1021u:0u);
        if (i<256) payload[i/8]|=uint8_t(bit<<(7-i%8));
    }
    return rem==0;
}

struct Receiver {
    s8c::Front front;
    loop3::State state;
    loop5::Policy ctrl; admit::Budget alloc; bool inject=false;
    loop5::Event *details=nullptr;
    bool paced=false, probe=false;
    float *primary_llr=nullptr; // Optional per-payload observations for MAC replay.
    std::unique_ptr<sb_context,decltype(&sb_destroy)> second{nullptr,sb_destroy};
    std::unique_ptr<rg_context,decltype(&rg_destroy)> gate{nullptr,rg_destroy};
    std::unique_ptr<me_context,decltype(&me_destroy)> direct{nullptr,me_destroy};
    std::unique_ptr<sb_context,decltype(&sb_destroy)> stage{nullptr,sb_destroy};
    const int32_t *map=nullptr;
    alignas(64) float scratch[SF_IQ],llr[SF_LLR],decoder[SF_LLR],word[272];

    bool init(const s6_options &o,const s6_view *v) {
        const auto f=[v](int i) { return static_cast<const float *>(v[i].data); };
        const auto g=[v](int i) { return static_cast<const int32_t *>(v[i].data); };
        if (o.gate) gate.reset(front.create(f(3),o.noise,f(4),v[4].size));
        else direct.reset(me_create(f(3),TR_WEIGHTS,o.noise,ME_RESET,nullptr,0));
        stage.reset(sb_open(g(5),665,g(6),3844,nullptr,0,nullptr,0,o.factor,100,550,sizeof(sb_trace)));
        if (state.mode) {
            second.reset(sb_open(g(5),665,g(6),3844,nullptr,0,nullptr,0,o.factor,100,550,sizeof(sb_trace)));
            if (!second) return false;
        }
        map=g(7);
        return (gate || direct) && stage;
    }
    void reset_radio() { state.reset();
        if (gate) rg_reset(gate.get());
        else me_reset(direct.get());
    }
    bool decode(const float *x,int64_t target,s6_row &r,float *trace) {
        const auto t=airan_now();
        const int rc=gate ? front.run(gate.get(),x,llr,trace) :
                            me_run(direct.get(),x,SF_IQ,llr,SF_LLR,trace,S6_TRACE);
        r.front_ns=airan_now()-t;
        if (rc) return false;
        for (int j=0;j<SF_LLR;++j) {
            const auto p=map[j];
            const float value=llr[std::abs(p)-1];
            r.weak+=std::abs(value)<1;
            decoder[j]=p<0?-value:value;
        }
        if (primary_llr) std::copy_n(decoder,SF_LLR,primary_llr+state.index*SF_LLR);
        sb_trace b{};
        if (sb_decode(stage.get(),decoder,SF_LLR,word,272,target,r.arrival,r.start,0,SB_PLAIN,&b))
            return false;
        r.entry=b.entry;
        r.nms=b.nms; r.bp=b.bp; r.checks=b.tests; r.rejected=b.rejected;
        r.stopped=b.stopped; r.retry=b.failed && b.bp;
        r.crc=pack(word,r.payload);
        if (b.armed || b.switched || b.safe || (b.stopped && !r.crc)) return false;
        if (details) {
            auto& event=details[state.index]; auto& extra=event.base;
            auto& out=extra.e;
            extra.candidate=trace[TR_TRACE+8];
            out.primary=r.crc;
            out.angle=trace[SF_CHANNEL+25];
            if (!state.mode) return true;
            if (r.crc) {
                const auto tick=airan_now();
                state.save(gate.get(),trace,out.angle);
                out.write_ns=airan_now()-tick;
            } else if (state.mode) {
                const auto tick=airan_now();
                int64_t decision;
                if (state.mode>=loop3::HP && state.mode<=loop3::C) {
                    // Offline intervention for fitting the shared proposal network.
                    if (!state.prepare(gate.get(),stage.get(),llr,trace,out)) return false;
                    decision=airan_now();
                } else {
                    if (!ctrl.prepare(state,gate.get(),stage.get(),llr,trace,event)) return false;

                    const auto before=airan_now();
                    float input[26];
                    std::copy_n(out.x,16,input);
                    std::copy_n(event.feature,10,input+16);
                    for (float v:input) if (!std::isfinite(v)) return false;
                    if (out.action<1 || out.action>4 || input[15+out.action]!=1) return false;
                    const auto pos=state.index%324;
                    event.probability=admit::score(input,ctrl.model,int(out.action));
                    if (!std::isfinite(event.probability)) return false;
                    extra.need=160000;
                    event.rejected=!probe && !alloc.offer(pos,event.probability,ctrl.model[1]);
                    if (event.rejected) out.action=0;
                    decision=airan_now();
                    event.us=float(decision-before)*.001f;
                    out.select_ns=decision-tick;
                    out.slack=paced && target ? loop2::budget-(decision-target) : 513000;
                    if (!paced && inject) out.slack-=admit::fixed_wait(pos,
                        pos%81==68 && details[state.index-1].base.e.chosen!=0);
                    if (out.action && out.slack<extra.need) {
                        out.action=0;
                        out.skip_time=1;
                    }
                }
                if (out.action) {
                    if (!probe) alloc.commit();
                    for (int j=0;j<SF_LLR;++j) {
                        const auto p=map[j];
                        const float value=llr[std::abs(p)-1];
                        decoder[j]=p<0?-value:value;
                    }
                    sb_reset(second.get());
                    sb_trace more{};
                    alignas(64) float alt[272];
                    if (sb_decode(second.get(),decoder,SF_LLR,alt,272,target,r.arrival,r.start,0,SB_PLAIN,&more))
                        return false;
                    uint8_t candidate[32]{};
                    const bool ok=pack(alt,candidate);
                    if (more.armed || more.switched || more.safe || (more.stopped && !ok)
                        || sb_finish(second.get(),airan_now())) return false;
                    if (ok) {
                        r.crc=1;
                        std::memcpy(r.payload,candidate,32);
                    }
                    out.retry_bp=more.bp;
                    out.retry_ns=airan_now()-decision;
                    if (!ctrl.observe_all) ctrl.history.observe(out.retry_ns,event.us);
                }
                state.reset();
            }
        }
#ifdef AIRAN_REPLICATION
        return hash(llr,sizeof(llr),r.llr);
#else
        return true;
#endif
    }
};
} // namespace

#include "airan/s8b3_sync.hpp"
#include "input.hpp"
void s8a4_prior(rg_context *,bool);
void s8a3_clock(rg_context *,double,double);
#ifndef S8A3_PROBE
#define S8A3_PROBE(stage) ((void)0)
#endif

bool s8a_noise(rg_context *,float);

namespace s8a {
struct TrialRow : PolicyRow { I fir_ns,head_ns,due,returned,call,block_end; };
struct TrialSummary : Summary { I calls,samples,recv_ns; };
static_assert(sizeof(TrialRow)==536 && sizeof(TrialSummary)==152);
struct Options { I count, shard, mode, blocks, pace; float noise, factor; I arm, kind; };
struct Buffers {
    const float *iq;
    const Block *blocks;
    const int32_t *ref;
    TrialRow *out;
    TrialSummary *summary;
};

// Internal byte spans. Options, CF32, read records, optional truth, filter,
// gate, CSR ptr/col, permutation, rows, summary. Reject aliased output.
bool valid(const s6_view *v,size_t n,Options &o,Buffers &b) {
    if (!aligned(v) || n!=11 || v[0].size!=sizeof(o) || !v[0].data) return false;
    std::memcpy(&o,v[0].data,sizeof(o));
    if (o.count<101 || o.count>S6_MAX || o.shard<1 || o.count%o.shard ||
        o.mode!=Rule || o.arm!=2 || o.kind<s8c::Fixed || o.kind>s8c::Hybrid || o.blocks<1 || o.blocks>o.count*period ||
        (o.pace!=0 && o.pace!=1) || !std::isfinite(o.noise) ||
        o.noise<=0 || o.noise!=1.f) return false;
    const size_t count=o.count;
    const size_t bytes[]={sizeof(o),(o.arm ? count*10000+count/o.shard*96 : count*period)*8,size_t(o.blocks)*sizeof(Block),
        o.mode<Known ? count*8 : 0,4*TR_WEIGHTS,4*s8c::parameters(o.kind),665*4,3844*4,4*SF_LLR,
        count*sizeof(TrialRow),sizeof(TrialSummary)};
    Region areas[12]{};
    if (!areas[11].set(v,n*sizeof(*v),alignof(s6_view))) return false;
    for (int i=0;i<11;++i) {
        if (v[i].size!=bytes[i] ||
            !areas[i].set(v[i].data,bytes[i],i==2 || i>=9 ? 8 : 4)) return false;
    }
    for (int i=9;i<11;++i)
        for (int j=0;j<12;++j) if (i!=j && areas[i].hits(areas[j])) return false;
    bool seen[SF_LLR]{};
    for (int i=0;i<SF_LLR;++i) {
        const int p=static_cast<const int32_t *>(v[8].data)[i];
        if (!p || p<-SF_LLR || p>SF_LLR || seen[std::abs(p)-1]) return false;
        seen[std::abs(p)-1]=true;
    }
    b={static_cast<const float *>(v[1].data),static_cast<const Block *>(v[2].data),
       static_cast<const int32_t *>(v[3].data),static_cast<TrialRow *>(const_cast<void *>(v[9].data)),
       static_cast<TrialSummary *>(const_cast<void *>(v[10].data))};
    I first=0,high=0;
    for (I i=0;i<o.blocks;++i) {
        const auto r=b.blocks[i];
        if (r.first!=first || r.seq!=high || r.event<=0 || r.event>s8b3::cap ||
            high+r.event>o.shard*10000 || r.count<=0 ||
            r.count!=(high+r.event)*96/125-high*96/125) return false;
        first+=r.count;
        high=(high+r.event)%(o.shard*10000);
    }
    return !high && first==o.count*period;
}

struct Engine {
    Options o;
    Buffers b;
    Receiver rx;
    NoiseSync sync;
    float trace[S6_TRACE]{};
    I prev=-1;
    bool reset=true;
    Engine(Options opts,Buffers buf,const float *pilots):o(opts),b(buf),sync(pilots,opts.arm==2) {}

    void clear() {
        rx.reset_radio();
        sb_reset(rx.stage.get());
        sync.reset();
        reset=false;
    }

    // S8-A3 clock tracking. All observations and state are per receiver.
    Policy loop;
    Stats baseline{};
    bool seq_jump=false, blocked=false;

    void consume(const Frame &f,TrialRow &r,I target,const Stats &stats) {
        if (blocked && target) {
            const I j=f.index%81;
            I delay=0;
            if (j>=8 && j<24) delay=200000;
            if (j>=40 && j<56) delay=350000;
            if (j>=67 && j<68) delay=1350000;
            if (delay) {
                const I until=f.last_ns+delay;
                s6_row sink{};
                S6Clock service;
                if (!service.setup(&sink,400000)) throw -20;
                while (airan_now()<until) if (!service.wait(until,0)) throw -20;
            }
        }
        const auto cpu=::ns(CLOCK_THREAD_CPUTIME_ID);
        r.index=f.index;
        r.target=target;
        r.first=f.first_ns;
        r.last=f.last_ns;
        r.sample_end=f.end_sample;
        r.segment=f.segment;
        r.start=airan_now();
        rx.state.begin(f.index); rx.details[f.index]={};
        S8A3_PROBE(0);
        const auto mode=PolicyMode(o.mode);
        const bool first=!(f.index%o.shard);
        if (first) {rx.ctrl.history.clear();rx.alloc={};}
        r.reset=rx.primary_llr || reset || prev!=f.segment || first;
        const bool offer=!rx.primary_llr && loop.pending && prev==f.segment && !first &&
                         !seq_jump && same_stream(baseline,stats);
        if (f.broken) {
            loop.gap(mode,!first && !reset && !seq_jump &&
                     f.segment==prev+1 && one_hole(baseline,stats),r.timing);
            r.status=Gap;
        } else {
            if (r.reset) {
                clear();
                if (!offer) loop={};
            }
            if (!sync.run(f.iq,rx.scratch,r.fit,r.track,loop,r.timing,mode)) {
                loop={};
                r.status=Miss;
            }
            if (r.track.relock) { rx.reset_radio(); sb_reset(rx.stage.get()); }
        }
        prev=f.segment;
        baseline=stats;
        seq_jump=false;
        r.synced=airan_now();
        S8A3_PROBE(1);
        if (r.status==Decoded) {
            s6_row x{};
            x.arrival=r.last;
            x.start=r.start;
            s8a4_prior(rx.gate.get(),loop.mask!=0);
            s8a3_clock(rx.gate.get(),r.timing.correction,r.timing.speed);
            if (!s8a_noise(rx.gate.get(),float(r.fit.noise)) ||
                !rx.decode(rx.scratch,target,x,trace)) throw -4;
            loop.feedback(trace+TR_TRACE,r.timing);
            if (loop.mask)
                for (int b=0;b<12;++b) r.timing.restored_rb+=trace[TR_TRACE+12+b]>0;
            r.nms=x.nms;
            r.bp=x.bp;
            r.front_ns=x.front_ns;
            r.crc=x.crc;
#ifdef AIRAN_REPLICATION
            std::memcpy(r.llr,x.llr,32);
#endif
            std::memcpy(r.payload,x.payload,32);
        } else {
            clear();
            reset=true;
        }
        r.ready=airan_now();
        r.cpu=::ns(CLOCK_THREAD_CPUTIME_ID)-cpu;
        S8A3_PROBE(2);
        if (cpu<0 || r.cpu<0 || (r.status==Decoded && sb_finish(rx.stage.get(),r.ready))) throw -5;
    }

    // Memory replay with one consumer and contiguous input blocks.
    s8b3::Window window;
    s8b::Block block{};
    alignas(64) float filtered[2*max_read];

    void replay(bool warmup) {
        TrialSummary local{};
        auto &m=warmup ? local : *b.summary;
        const bool high=o.arm!=0;
        const I rate=high ? 10000000 : 7680000;
        const I stride=high ? o.shard*10000+96 : o.shard*period;
        const I pace=warmup ? 0 : o.pace;
        auto source=std::make_shared<s8b3::Memory>();
        s8b::Rx reader{source,rate};
        Framer stream;
        s6_row waitlog{};
        S6Clock clock;
        if (!clock.setup(&waitlog,400000)) throw -6;
        I due=0,returned=0,end=0,seq=0;
        auto deliver=[&](const Frame &f) {
            if (f.index!=m.completed || f.index>=o.count) throw -7;
            TrialRow fresh{};
            auto &r=warmup ? fresh : b.out[m.completed];
            r.due=due;
            r.returned=returned;
            r.call=m.calls;
            r.block_end=end;
            consume(f,r,warmup ? 0 : m.t0+f.index*ns*pace,stream.stat);
            if (warmup && !m.completed) b.summary->cold_ns=r.ready-r.start;
            ++m.completed;
        };
        auto read=[&](I n,I tick,I release) {
            due=m.t0+release*pace;
            while (airan_now()<due) if (!clock.wait(due,0)) throw -8;
            const I begin=airan_now();
            block.m={};
            reader.read(block,size_t(n));
            returned=airan_now();
            const auto &md=block.m;
            if (md.count!=n || !md.timed || md.tick!=tick || md.code || md.oos || md.eob) throw -17;
            if (!grant_window::bounded(reinterpret_cast<const float*>(block.iq),n)) throw -21;
            ++m.calls;
            m.samples+=n;
            m.recv_ns+=returned-begin;
        };
        reader.start();
        const auto cpu=::ns(CLOCK_PROCESS_CPUTIME_ID);
        m.t0=airan_now();
        for (I i=0;i<o.blocks;++i) {
            if (warmup && m.completed>=101) break;
            const Block k=b.blocks[i];
            const I epoch=k.first/(o.shard*period);
            const I base=epoch*o.shard*period;
            const I start=epoch*o.shard*ns;
            const I input=k.seq;
            const I length=k.event;
            end=k.first+k.count;
            const float *ptr=reinterpret_cast<const float *>(block.iq);
            if (!input) {
                source->bind(b.iq+2*epoch*stride,stride,rate);
                if (high) {
                    read(96,0,start+s8b2::fill_ns);
                    window.prime(ptr);
                }
            }
            if (high) {
                read(length,input+96,start+(input+length)*100+s8b2::fill_ns);
                if (!window.append(ptr,input,length)) throw -18;
            } else {
                read(k.count,k.first-base,(end*ns+period-1)/period);
            }
            // Split only after the entire input read, including its wait and copy.
            for (I p=k.first;p<end;) {
                const I offset=p%period;
                const I n=std::min<I>({max_read,end-p,(offset<size ? size:period)-offset});
                if (offset>=size) {
                    if (!grant_window::tail(stream,p,seq++,n)) throw -22;
                    p+=n;
                    continue;
                }
                const float *buf=ptr+2*(p-k.first);
                if (high) {
                    const I begin=airan_now();
                    if (!window.convert(p-base,n,filtered)) throw -19;
                    buf=filtered;
                    if (!warmup) {
                        const I cost=airan_now()-begin;
                        auto &r=b.out[p/period];
                        r.fir_ns+=cost;
                        if (p%period<size) r.head_ns+=cost;
                    }
                }
                if (!stream.push({p,seq++,n,Data},buf,airan_now(),deliver)) throw -9;
                p+=n;
            }
        }
        reader.stop();
        if (warmup) {
            if (m.completed<101) throw -13;
            reset=true;
            prev=-1;
            baseline={};
            loop={};
            seq_jump=false;
            return;
        }
        if (!stream.finish(o.count*period,airan_now(),deliver)) throw -10;
        m.stream_ns=airan_now()-m.t0;
        m.cpu_ns=::ns(CLOCK_PROCESS_CPUTIME_ID)-cpu;
        m.stat=stream.stat;
        if (m.completed!=o.count || cpu<0 || m.cpu_ns<0 || m.samples!=stride*(o.count/o.shard))
            throw -11;
    }
    void warm() { replay(true); }
    void play() { replay(false); }

};
} // namespace s8a

[[maybe_unused]] static int loop5_play(int options,int blocked,const s6_view *views,size_t n,int mode,
    const float *code,size_t codesize,loop5::Event *rows,size_t rowbytes,float *soft) {
    try {
        s8a::Options o{};
        s8a::Buffers b{};
        if (!s8a::valid(views,n,o,b)) return -1;
        std::fill_n(b.out,o.count,s8a::TrialRow{});
        *b.summary={};
        s6_view args[S6_INPUTS]{};
        std::copy_n(views+4,5,args+3);
        s6_options opt{};
        opt.gate=1;
        opt.noise=o.noise;
        opt.factor=o.factor;
        if ((options!=1 && options!=2) || o.shard!=324 ||
            (options==1 && (o.pace || blocked)) ||
            (mode!=loop3::Rule && mode!=loop3::H && mode!=loop3::Full &&
             !(mode>=loop3::HP && mode<=loop3::C && options==1)) ||
            (mode==loop3::Rule && o.kind!=s8c::Adaptive) ||
            (blocked!=0 && blocked!=1) || (o.pace && mode>=loop3::P && mode<=loop3::C) ||
            codesize!=(loop3::W+admit::W)*sizeof(float) || rowbytes!=size_t(o.count)*sizeof(*rows)) return -1;
        Region dst{},table{},src{};
        if (!dst.set(rows,rowbytes,alignof(loop5::Event)) || !table.set(code,codesize,alignof(float)) ||
            dst.hits(table) || !src.set(views,n*sizeof(*views),alignof(s6_view)) ||
            dst.hits(src) || table.hits(src)) return -1;
        for (size_t j=0;j<n;++j)
            if (!src.set(views[j].data,views[j].size,1) || dst.hits(src) || table.hits(src)) return -1;
        s8a::Engine e(o,b,static_cast<const float *>(args[3].data));
        if (!loop3::valid(code) || !admit::valid(code+loop3::W)) return -1;
        e.rx.probe=options==1;
        e.rx.primary_llr=soft;
        e.rx.ctrl.initialize(code,true);e.rx.inject=blocked; e.rx.state.mode=mode; e.rx.state.model=code;
        e.rx.details=rows; e.rx.paced=o.pace; e.blocked=blocked && o.pace;
        e.rx.front.kind=s8c::Kind(o.kind);
        if (!e.rx.init(opt,args)) return -2;
        if (o.kind==s8c::Hybrid) e.warm();
        e.play();
        return 0;
    } catch (int code) { return code; }
      catch (...) { return -14; }
}
