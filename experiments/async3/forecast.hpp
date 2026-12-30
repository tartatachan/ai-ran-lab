// AI-RAN Lab. Forecast a *difference* in on-time, unique packet counts.
// The 24 inputs to history are immutable while the worker owns this job.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace a3value {
constexpr int joint=1, adaptive=2, asynchronous=5, bare=6, shadow=7, value=8, rule=9;
constexpr int width=852, force=5, placebo=3;
inline bool prediction(int arm) {return arm>=shadow;}
inline bool valid(const float *w) {
    for(int i=0;i<width;i++) if(!(std::abs(w[i])<100.f)) return false;
    return w[850]>=0 && w[851]>=0 && w[851]<=1;
}
inline void layer(const float *x,int d,const float *w,int n,float *y,bool activate) {
    std::copy_n(w+n*d,n,y);
    for(int j=0;j<d;j++) for(int k=0;k<n;k++) y[k]+=x[j]*w[j*n+k];
    if(activate) for(int k=0;k<n;k++) y[k]=std::tanh(y[k]);
}
inline void history(const float *x,const float *w,float *h) {
    layer(x,24,w,12,h,true);
}
inline void readout(const float *h,const float *x,const float *w,float *y) {
    float a[28],b[16];
    std::copy_n(h,12,a);
    std::copy_n(x,16,a+12);
    layer(a,28,w+300,16,b,true);
    layer(b,16,w+764,5,y,false);
    y[0]=std::clamp(y[0],0.f,1.f);
    y[1]=std::clamp(y[1],0.f,29.f);
    y[2]=std::clamp(y[2],0.f,29.f);
    y[3]=std::clamp(y[3],-3.f,3.f);
    y[4]=std::clamp(y[4],1.f/32,1.f);
    y[5]=y[0]-y[1]+y[2]+y[3];
}
inline bool reject(const float *y,const float *w) {
    return y[5] < w[849]-w[850]*y[4];
}
inline bool coin(int64_t i,float rate) {
    uint32_t v=(uint32_t(i)+7217u)*2654435761u;
    v^=v>>16; v*=2246822519u; v^=v>>13;
    return (v>>8)<16777216.f*rate;
}
}
