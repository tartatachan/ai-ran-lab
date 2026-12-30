// Fixed-grant, single-user MAC replay. All decoder outcomes are prepared offline.
// Only the outcome of an action that was taken enters the scheduling history.
#pragma once
#include "joint.hpp"

namespace cross {
using b3::T;
constexpr int n = 324;
struct Opportunity {
    int32_t valid, primary, local, chase;
    float x[16];
};
struct Decision {
    int32_t arrival, birth, delayed, repeat, action, ack, request, local;
    float link, predicted_local, predicted_chase, predicted_loss;
};
static_assert(sizeof(Opportunity)==80 && sizeof(Decision)==48);
inline bool valid(const Opportunity &o) {
    for (auto b : {o.valid,o.primary,o.local,o.chase}) if (b<0 || b>1) return false;
    for (float f : o.x) if (!std::isfinite(f) || std::abs(f)>1.e6f) return false;
    return o.primary<=o.valid && o.x[2]>=0 && o.x[2]<=1 && o.x[1]>=0;
}
} // namespace cross

// A and B are observations of the same TB after descrambling and rate matching.
// Reuse the single-user RV0 soft buffer and the same LDPC/CRC path as the receiver.
extern "C" int combine_pairs(const s6_view *args,size_t count,
                             uint8_t *out,size_t bytes) try {
    if (!aligned(args) || count!=4 || !out || bytes!=cross::n*33 ||
        args[0].size!=665*4 || args[1].size!=3844*4 ||
        args[2].size!=cross::n*SF_LLR*4 || args[3].size!=args[2].size) return -40;
    auto ptr=static_cast<const int32_t*>(args[0].data);
    auto col=static_cast<const int32_t*>(args[1].data);
    auto a=static_cast<const float*>(args[2].data);
    auto b=static_cast<const float*>(args[3].data);
    if (!aligned(ptr) || !aligned(col) || !aligned(a) || !aligned(b)) return -41;
    std::unique_ptr<sb_context,decltype(&sb_destroy)> stage(
        sb_open(ptr,665,col,3844,nullptr,0,nullptr,0,.675f,100,550,sizeof(sb_trace)),sb_destroy);
    if (!stage) return -42;
    b3::Soft memory;
    std::fill_n(out,bytes,0);
    for (int i=0;i<cross::n;++i) {
        alignas(64) float llr[SF_LLR], word[272];
        std::copy_n(b+i*SF_LLR,SF_LLR,llr);
        if (!memory.store(i,a+i*SF_LLR) || !memory.merge(i,llr)) return -43;
        memory.finish(i);
        sb_reset(stage.get());
        sb_trace trace{};
        auto t=airan_now();
        if (sb_decode(stage.get(),llr,SF_LLR,word,272,0,t,t,0,SB_PLAIN,&trace) ||
            sb_finish(stage.get(),airan_now())) return -44;
        out[33*i]=pack(word,out+33*i+1);
    }
    return 0;
} catch (...) { return -45; }

// bank[0] represents a new TB sent immediately, bank[1] any delayed first grant.
// Fixed costs model congestion. No wall-clock time or payload truth is an input.
extern "C" int schedule_trace(int full,int table,const cross::Opportunity *bank,size_t bytes,
                               const float *w,size_t nw,cross::Decision *out,size_t out_bytes) try {
    using cross::n;
    if ((full!=0 && full!=1) || (table!=0 && table!=1) ||
        !aligned(bank) || bytes!=2*n*sizeof(*bank) || !aligned(out) || out_bytes!=n*sizeof(*out)
        || !aligned(w) || nw!=c3::size || !c3::valid(w)) return -50;
    for (int i=0;i<2*n;++i) if (!cross::valid(bank[i])) return -51;
    std::array<b3::Slot,n> slots{};
    a3::State state;
    int used=0;
    for (int t=0;t<n;++t) {
        auto &s=slots[t];
        s=b3::select(slots.data(),t,n,1,full,b3::Chase);
        auto &r=out[t];
        r={};
        r.arrival=int(s.arrival);
        r.birth=int(s.birth);
        r.ack=-1;
        s.request=0;
        const auto wait=admit::fixed_wait(t,t>0 && slots[t-1].ack==0);
        a3::Data d{};
        state.begin(d,t,table?c3::Table:c3::Joint,wait,t==0,false);
        if (s.birth<0) continue;
        b3::context(d,s,t,b3::Chase);
        r.link=d.link;
        r.repeat=s.round();
        r.delayed=(s.round() ? s.previous : t)>s.birth;
        const auto &o=bank[r.delayed*n+s.birth];
        constexpr int64_t service=400000, local_cost=110000;
        if (s.round()) {
            r.ack=o.chase;
        } else {
            r.ack=o.primary;
            if (o.valid && !o.primary) {
                float x[16];
                std::copy_n(o.x,16,x);
                x[15]=d.link;
                d.threshold=.06f;
                state.balance-=2000;
                // choose() already reserves 55 us. Account for the other 55 us here.
                d.balance=used<12 ? state.balance-(local_cost-55000) : 0;
                if (!c3::apply(d,s,t,full,d.arm,x,w,a3::deadline-service-wait,160000))
                    return -52;
                r.action=int(s.decision);
                r.predicted_local=s.local;
                r.predicted_chase=s.chase;
                r.predicted_loss=s.loss;
                if (d.accept) {
                    ++used;
                    state.balance-=local_cost;
                    r.local=1;
                    r.ack=o.local;
                }
                s.request=s.request && !r.ack;
                r.request=int(s.request);
            }
            state.observe(o.primary);
        }
        s.ack=r.ack;
        s.feedback=1+t*b3::period+service+wait+local_cost*r.local;
    }
    return 0;
} catch (...) { return -53; }
