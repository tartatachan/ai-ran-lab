// Fixed-size memory replay adapter for one fresh 324-packet trajectory.
// Input spans carry only samples, receiver coefficients, graph and decisions.
#include "receiver.cpp"
#include "s7_network.hpp"

namespace {
constexpr int packets=324;
struct Result {
    int32_t status, primary, candidate, retry, crc, nms, bp;
    float score, features[26];
    uint8_t payload[32];
};
static_assert(sizeof(Result)==168);
}

extern "C" int run_receiver(int family,int mode,int blocked,const s6_view *input,size_t count,
                            Result *out,size_t out_bytes,float *soft,size_t soft_bytes) try {
    // mode 0: first pass only. 1: label candidates offline. 2: budgeted retry.
    if (!aligned(input) || count!=7 || !aligned(out) || out_bytes!=packets*sizeof(Result) ||
        mode<0 || mode>2 || (blocked!=0 && blocked!=1) ||
        (family!=s8c::Adaptive && family!=s8c::CNN && family!=s8c::Transformer) ||
        (mode && family!=s8c::Adaptive) || (blocked && mode!=2)) return -30;
    if (soft || soft_bytes) {
        if (!aligned(soft) || mode!=1 || soft_bytes!=packets*SF_LLR*sizeof(float)) return -35;
        std::fill_n(soft,packets*SF_LLR,0.f);
    }
    if (!input[6].data || input[6].size!=sizeof(float)*admit::W ||
        !aligned(static_cast<const float *>(input[6].data))) return -31;
    std::array<float,loop3::W+admit::W> code{};
    // The rule proposes a correction. Only the final admission scorer is trained.
    code[loop3::W-1]=-1.e6f;
    std::memcpy(code.data()+loop3::W,input[6].data,input[6].size);
    std::vector<s8a::Block> blocks;
    for (int t=0;t<packets;++t) {
        int p=10000*t;
        for (int j=0;j<21;++j) {
            const int n=j==6 ? 27 : (j==20 ? 473 : 500);
            blocks.push_back({p*96/125,p,(p+n)*96/125-p*96/125,n});
            p+=n;
        }
    }
    const s8a::Options opts{packets,packets,s8a::Rule,int64_t(blocks.size()),0,1.f,.675f,2,family};
    std::vector<s8a::TrialRow> rows(packets);
    std::vector<loop5::Event> events(packets);
    s8a::TrialSummary summary{};
    const s6_view args[]={{&opts,sizeof(opts)},input[0],{blocks.data(),blocks.size()*sizeof(blocks[0])},{},
                         input[1],input[2],input[3],input[4],input[5],
                         {rows.data(),rows.size()*sizeof(rows[0])},{&summary,sizeof(summary)}};
    const int rc=loop5_play(mode==1?1:2,blocked,args,11,mode?loop3::Rule:loop3::H,
                            code.data(),sizeof(code),events.data(),events.size()*sizeof(events[0]),soft);
    if (rc) return rc;
    if (summary.completed!=packets || summary.samples!=packets*10000+96 ||
        summary.stat.gaps || summary.calls!=21*packets+1) return -32;
    for (int t=0;t<packets;++t) {
        const auto &r=rows[t];
        const auto &ev=events[t];
        const auto &e=ev.base.e;
        if (r.index!=t) return -33;
        auto &v=out[t];
        v={};
        v.status=r.status; v.primary=e.primary; v.candidate=e.chosen;
        v.retry=e.action; v.crc=r.crc; v.nms=r.nms; v.bp=r.bp; v.score=ev.probability;
        std::copy_n(e.x,16,v.features);
        std::copy_n(ev.feature,10,v.features+16);
        std::copy_n(r.payload,32,v.payload);
    }
    return 0;
} catch (...) { return -34; }

// Isolate neural inference for comparisons with the original PyTorch model.
extern "C" int neural_estimate(int family,const float *model,size_t nm,
                               const float *ls,size_t ni,float *out,size_t no) {
    if ((family!=s8c::CNN && family!=s8c::Transformer) ||
        nm!=s8c::parameters(family) || ni!=144 || no!=288 ||
        !aligned(model) || !aligned(ls) || !aligned(out)) return -1;
    const auto ok=[](float x){return std::isfinite(x) && std::abs(x)<=100.f;};
    if (!std::all_of(model,model+nm,ok) || !std::all_of(ls,ls+ni,ok)) return -2;
    s7::Complex pilots[72], h[144];
    for (int k=0;k<72;++k) pilots[k]={ls[2*k],ls[2*k+1]};
    s7::neural(family==s8c::CNN ? 1 : 2,model,pilots,h);
    for(int k=0;k<144;++k) {out[2*k]=h[k].real();out[2*k+1]=h[k].imag();}
    return 0;
}

#include "cross.hpp"
