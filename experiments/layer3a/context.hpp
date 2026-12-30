// AI-RAN Lab. Synthetic per-slot grant and causal receiver state, one instance per stream.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace a3 {
constexpr int64_t initial=350000, tick=4000, reserve=155000, deadline=1000000;
constexpr int head=249, size=2*head+3;
enum Arm { RuleA=1, RuleB, NetA, NetB };

struct Data {
    int64_t lock=0, wait=0, balance=0, policy=0;
    int32_t pid=0, generation=0, ndi=0, remaining=0, valid=0, risk=0, accept=0, arm=0;
    float link=0, pressure=0, probability=0, price=0, score=0, threshold=0;
};
static_assert(sizeof(Data)==88);

// Counter-based fixture. No read of the RF scenario, future samples, charge or decoded bits.
inline void issue(Data& d, int64_t i) {
    uint32_t h=(uint32_t(i)+39217u)*2654435761u;
    h^=h>>16; h*=2246822519u; h^=h>>13;
    constexpr int64_t locks[3]={500000,600000,800000};
    d.pid=int(i%8); d.generation=int(i/8); d.ndi=d.generation&1;
    d.lock=locks[h%3]; d.remaining=int((h>>12)&1);
    d.valid=((h>>19)&31)!=0;
}

struct State {
    int64_t balance=0;
    float q=.5f, load=0;
    void begin(Data& d, int64_t i, int arm, int64_t wait, bool first, bool invalid) {
        if (first) {balance=initial; load=0;}
        if (first || invalid) q=.5f;
        balance+=tick;
        issue(d,i);
        d.arm=arm; d.wait=wait; d.balance=balance;
        d.link=q;
        const float now=std::clamp(float(wait)/350000.f,0.f,1.f);
        d.pressure=.5f*(now+load);
        load=.75f*load+.25f*now;
    }
    void observe(bool primary) { q=.875f*q+.125f*float(primary); }
};

inline bool valid(const float* w) {
    for (int j=0;j<size;j++) if (!std::isfinite(w[j]) || std::abs(w[j])>1.e5f) return false;
    return w[31]==0 && w[2*head]>0 && w[2*head+1]>0 && w[2*head+2]>0;
}

inline float infer(const float* x,const float* w) {
    const double p=std::clamp(double(x[2]),1.e-5,1.-1.e-5);
    double u=std::log(p/(1-p))+w[248];
    double h[12]{};
    for (int i=0;i<16;i++) {
        const double z=std::clamp((double(x[i])-w[i])*w[16+i],-5.,5.);
        for (int j=0;j<12;j++) h[j]+=z*w[32+i*12+j];
    }
    for (int j=0;j<12;j++) u+=std::tanh(h[j]+w[224+j])*w[236+j];
    return float(1./(1.+std::exp(-std::clamp(u,-35.,35.))));
}

inline bool choose(Data& d, const float* x, const float* weights, int64_t slack, int64_t need) {
    if (d.arm<RuleA || d.arm>NetB || need<0 || slack>deadline ||
        !(x[1]>0 && x[2]>=0 && x[2]<=1 && d.link>=0 && d.link<=1 && d.pressure>=0 && d.pressure<=1))
        return false;
    const bool share=d.valid && (d.arm==RuleB || d.arm==NetB);
    const int kind=d.arm<=RuleB ? 0 : (share?2:1);
    d.probability=kind ? infer(x,weights+(kind-1)*head) : x[2];
    d.threshold=weights[2*head+kind];
    const auto time=deadline-slack;
    d.risk=share && d.remaining && time<d.lock && time+need>=d.lock;
    // Extra price only when the predicted local service may close a still-usable window.
    d.price=share ? 1.f+.5f*d.pressure+.75f*d.risk*(.875f*d.link)-.12f*(1-d.remaining) : 1.f;
    d.score=d.probability*100.f/x[1];
    d.accept=d.score>=d.threshold*d.price;
    return std::isfinite(d.score) && std::isfinite(d.price);
}
}
