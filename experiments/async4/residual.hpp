// AI-RAN Lab. Single-consumer gate on a previously eligible grant. No RF or OS calls.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace a4 {
struct Score {float raw,cal,advantage,confidence; bool drop;};
inline bool valid(const float* w) {
    for(int i=0;i<852;++i) if(!(std::abs(w[i])<100.f)) return false;
    for(int j=0;j<10;j++) {
        if(w[832+j]<0 || w[832+j]>1) return false;
        if(j<9 && (w[823+j]<=0 || w[823+j]>=1 || (j && w[823+j]<=w[822+j]))) return false;
    }
    for(int j=754;j<788;j++) if(w[j]<=0) return false;
    for(int j=716;j<720;j++) if(w[j]<0 || w[j]>1) return false;
    return w[711]>0 && w[711]<1 && w[842]>=0 && w[842]<=1 && w[843]>=0 && w[843]<=1;
}
inline bool fresh(int64_t start,int64_t done,int64_t lock,int64_t cpu) {
    return start>0 && done>=start && done<lock && cpu>=0 && cpu<=10000;
}
inline Score episode(const float* w,float blocked,float net,bool rule) {
    const int leaf=2+(blocked>=w[711]);
    const float bias=w[712+leaf],confidence=w[716+leaf];
    const float gain=bias-net;
    const bool use=rule ? blocked>=.10f : (confidence>=.60f && gain>.25f);
    return {bias,-net,gain,confidence,use};
}
inline Score chase(const float* w,const float* x,float pressure,bool rule) {
    float d=w[822];
    for(int i=0;i<34;i++) {
        if(!std::isfinite(x[i])) return {0,1,0,0,false};
        d+=std::clamp((x[i]-w[720+i])*w[754+i],-4.f,4.f)*w[788+i];
    }
    const float p=std::clamp(x[26],1.e-5f,1.f-1.e-5f);
    const float raw=1.f/(1.f+std::exp(-std::clamp(std::log(p/(1.f-p))+d,-25.f,25.f)));
    const int bin=int(std::upper_bound(w+823,w+832,raw)-(w+823));
    const float q=rule ? x[26]:w[832+bin];
    const float win=w[842]-q;
    return {raw,q,win,1-q,pressure>=w[843] && win>0};
}
}
