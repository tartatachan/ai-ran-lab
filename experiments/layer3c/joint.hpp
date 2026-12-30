// AI-RAN Lab, 3C. The model never sees future radio samples or timing.
#pragma once
#include "mac.hpp"

namespace c3 {
using b3::T;
constexpr int bins=20, head=bins+a3::head, size=3*head;
enum { Table=4, Blind, Joint, NoHARQ, Probe };
enum { Local=1, Request, New };
inline bool valid(const float* w) {
    for(int i=0;i<size;i++)
        if(!std::isfinite(w[i]) || std::abs(w[i])>1.e5f || (i%head<bins && (w[i]<0 || w[i]>1)))
            return false;
    return true;
}

inline float predict(const float* x,const float* w,bool table) {
    if(table) {
        int bin=(x[2]>=.02f)+(x[2]>=.06f)+(x[2]>=.15f)+(x[2]>=.4f);
        return w[5*std::min(3,int(x[15]*4))+bin];
    }
    w+=bins;
    double z[12]{};
    for(int j=0;j<16;j++) {
        const double v=std::clamp((double(x[j])-w[j])*w[16+j],-5.,5.);
        for(int i=0;i<12;i++) z[i]+=v*w[32+12*j+i];
    }
    double y=w[248];
    for(int i=0;i<12;i++) y+=std::tanh(z[i]+w[224+i])*w[236+i];
    return float(1/(1+std::exp(-std::clamp(y,-35.,35.))));
}

// One displaced grant defers up to three following new packets in the training horizon.
// Count until the first gap in the known arrival calendar, never read the next realization.
inline int shifted(T t,T age,bool full) {
    if(full) return 3;
    int backlog=0;
    for(T j=t-age+1;j<=t;j++) backlog+=b3::arrives(j,t+1,false);
    for(int i=1;i<=3;i++) {
        backlog+=(t+i)%10!=7;
        if(backlog==0) return i-1;
        --backlog;
    }
    return 3;
}
inline void choose(a3::Data& d,b3::Slot& s,T t,bool full,int arm,T slack,T need,float us) {
    const T age=t-s.birth;
    const T spent=a3::deadline-slack;
    const bool now=spent<d.lock;
    const bool can=d.remaining && (now || age<2);
    // Under persistent unit load each insertion eventually displaces one first grant.
    // Price the lost opportunity by the causal post-failure link estimate.
    const int n=shifted(t,age,full);
    s.cost=(full?.875f*d.link:0.f)+(arm==Blind?0.f:n*s.loss);
    s.net=can ? s.chase-s.cost : 0.f;
    s.request=s.net>0.f;
    const float radio=std::max(0.f,s.net);
    const bool viable=slack>=need && d.balance>=a3::reserve+55000;
    const bool second=age<2 || (now && spent+need<d.lock);
    const float price=d.threshold*us*.01f*(1.f+.5f*d.pressure);
    s.compute=s.local-price+(second ? (1.f-s.local)*radio : 0.f);
    d.accept=viable && s.compute>radio;
    s.decision=d.accept ? Local : (s.request ? Request : New);
}

inline bool apply(a3::Data& d,b3::Slot& s,T t,bool full,int arm,const float* x,
                  const float* w,T slack,T need) {
    if(arm>=Probe) {
        // Offline-only paired intervention. First 0..7, then one retry if NACK.
        s.request=(arm>Probe && t==arm-Probe-1 && !s.round());
        d.accept=0;
    } else if(arm>=Table && arm<=Joint) {
        s.local=predict(x,w,arm==Table);
        s.chase=predict(x,w+head,arm==Table);
        s.loss=predict(x,w+2*head,arm==Table);
        choose(d,s,t,full,arm,slack,need,x[1]);
    }
    return std::isfinite(s.compute) && std::isfinite(s.net);
}
} // namespace c3
