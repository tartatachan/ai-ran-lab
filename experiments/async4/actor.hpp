// AI-RAN Lab. Value of handing this competing slot to the waiting new packet.
#pragma once
#include "residual.hpp"
namespace a4 {
inline bool valid_actor(const float* w) {
    if(!valid(w)) return false;
    for(int j=49;j<98;j++) if(w[j]<=0) return false;
    for(int j=151;j<155;j++) if(w[j]<0 || w[j]>1) return false;
    return w[148]==0 && w[149]>0 && w[150]>w[149] && w[151]<=1;
}
// The intervention sample is limited to a complete 96-slot window.
inline Score value(const float* w,const float *x,float prob,bool supported) {
    float residual=w[147];
    for(int i=0;i<49;i++) {
        if(!std::isfinite(x[i])) return {0,1,0,0,false};
        residual+=std::clamp((x[i]-w[i])*w[49+i],-4.f,4.f)*w[98+i];
    }
    const float delta=(x[26]-x[34])+residual-prob;
    const int group=int(std::upper_bound(w+148,w+151,delta)-(w+148));
    const float conf=w[151+group];
    // Unsupported bins and ties always preserve 3C.
    return {x[36],prob,delta,conf,supported && x[26]<.93f && delta>0 && conf>=.55f};
}
}
