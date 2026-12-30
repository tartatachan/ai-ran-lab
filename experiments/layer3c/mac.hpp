// AI-RAN Lab. Single-UE, fixed-resource event model. Times are monotonic nanoseconds.
#pragma once
#include "../layer3a/context.hpp"
#include <array>
#include <limits>

namespace b3 {
using T=int64_t;
constexpr T period=1000000, life=4, prefix=3200, width=864;
enum Mode { Off, Repeat, Chase };
enum Policy { L2=1, Rule, Net };
struct Slot {
    T birth=-1, previous=-1, waiting=-1, arrival=0, cutoff=0;
    T feedback=0, ack=-1, combined=0, mac_ns=0, soft_ns=0, link_bin=-1;
    T first_hash=0, merged_hash=0, request=1, decision=0;
    float local=0, chase=0, loss=0, cost=0, net=0, compute=0;
    float new_q=0, local_delta=0, radio_delta=0;
    int32_t forced=0;
    bool round() const {return previous>=0;}
};
static_assert(sizeof(Slot)==20*8);
inline T window(T i) {
    a3::Data d{};
    a3::issue(d,i);
    return d.lock;
}
inline bool arrives(T i,T n,bool full) {
    return i>=0 && i<n && (full || i%10!=7);
}
// At most four in-flight births. Transmission history, including PID reuse, is trace-local.
inline Slot select(const Slot* trace,T t,T n,T start,bool full,int mode) {
    Slot out{};
    out.arrival=arrives(t,n,full);
    out.cutoff=t ? start+(t-1)*period+window(t-1) : start;
    for(T id=std::max<T>(0,t-life+1);id<=t;++id) {
        if(!arrives(id,n,full)) continue;
        T first=-1;
        bool repeated=false;
        for(T j=id;j<t;++j) if(trace[j].birth==id) {
            if(first<0) first=j;
            else repeated=true;
        }
        if(first<0) {
            if(out.waiting<0) out.waiting=id;
        } else if(mode!=Off && out.previous<0 && !repeated) {
            const auto& old=trace[first];
            if(old.request && old.ack==0 && old.feedback>0 && old.feedback<out.cutoff) {
                out.birth=id;
                out.previous=first;
            }
        }
    }
    if(out.previous<0) out.birth=out.waiting;
    return out;
}
inline void context(a3::Data& d,const Slot& g,T i,int mode) {
    d.pid=int(g.birth%8);
    d.generation=int(g.birth/8);
    d.ndi=d.generation&1;
    d.valid=g.birth>=0;
    d.remaining=d.valid && mode!=Off && !g.round() && i-g.birth+1<life;
    d.lock=window(i);
}
inline bool price(a3::Data& d,Slot& g,int arm,const float* cal,bool l2) {
    g.link_bin=std::min(11,int(.875f*d.link*12.f));
    if(arm==L2) {
        d.accept=l2;
        d.price=1;
    } else if(d.risk) {
        d.price=1.f+.5f*d.pressure+.75f*cal[g.link_bin];
        d.accept=d.score>=d.threshold*d.price;
    }
    return std::isfinite(d.price);
}
// Input is already deinterleaved and descrambled. Fixed RV0 maps the 864 entries
// one-to-one to the non-filler transmitted positions of the mother code.
inline float sat(float x) {return std::clamp(x,-20.f,20.f);}
struct Soft {
    std::array<T,8> id{};
    std::array<std::array<float,width>,8> data{};
    Soft(){ reset(); }
    void reset(){id.fill(-1);}
    bool store(T birth,const float *x) {
        if (birth<0 || !x) return false;
        auto k=birth%8;
        if (birth<=id[k]) return false;
        for(T j=0;j<width;j++) if(!std::isfinite(x[j])) return false;
        for(T j=0;j<width;j++) data[k][j]=sat(x[j]);
        id[k]=birth;
        return true;
    }
    bool merge(T birth,float *x) const {
        if (birth<0 || !x || id[birth%8]!=birth) return false;
        const auto& prior=data[birth%8];
        for(T j=0;j<width;j++) if(!std::isfinite(x[j])) return false;
        for(T j=0;j<width;j++) x[j]=sat(prior[j]+sat(x[j]));
        return true;
    }
    void finish(T birth) { if(birth>=0 && id[birth%8]==birth) id[birth%8]=-1; }
};
inline T fingerprint(const float *x) {
    // Diagnostic only. A fixed checksum of clipped soft inputs, with 1/256 LLR quantization.
    uint64_t v=1;
    for(T j=0;j<width;j++) v=v*31+uint64_t(int(sat(x[j])*256)+5120);
    return T(v&0x7fffffffffffffffULL);
}
}
