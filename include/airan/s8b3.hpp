// AI-RAN Lab S8-B3. Device-independent frequency selection and streaming FIR context.
#pragma once
#include "airan/s8b2.hpp"
#include <cstring>
#include <algorithm>

namespace s8b3 {
using I=s8b2::Index;
constexpr I cap=16384;
constexpr int lo=88,hi=208,flat_bins=2*(hi-lo+1);
constexpr int bins(bool flat) { return flat ? flat_bins : 336; }

// The original ordering and reduction are preserved for the two reference arms.
template<class Power> double guard(bool flat,Power power) {
    double total=0.;
    if (flat) {
        for (int b=lo;b<=hi;++b) total+=power(b);
        for (int b=512-hi;b<=512-lo;++b) total+=power(b);
    } else {
        for (int b=88;b<424;++b) total+=power(b);
    }
    return total;
}

// Rebase only at exact 125:96 boundaries. Never bridge epochs or read future IQ.
class Window {
    alignas(64) float raw[2*(cap+125+s8b2::taps)];
    s8b2::Converter bank;
    I cursor=-1,available=0,base=0;
public:
    void prime(const float *guard_iq) {
        cursor=base=0;
        available=s8b2::taps;
        std::memcpy(raw,guard_iq,2*available*sizeof(float));
    }
    bool append(const float *iq,I offset,I n) {
        if (!iq || offset<0 || offset!=cursor || n<=0 || n>cap || cursor>120000000-n) return false;
        const I next=cursor/125*125;
        const I step=next-base;
        if (step) {
            available-=step;
            std::memmove(raw,raw+step*2,2*available*sizeof(float));
            base=next;
        }
        std::memcpy(raw+2*available,iq,2*n*sizeof(float));
        available+=n;
        cursor+=n;
        return true;
    }
    bool convert(I first,I n,float *out) const {
        return first>=0 && n>0 && n<=cap && first<=cursor*96/125-n &&
               bank.run(raw,available,first-base/125*96,n,out);
    }
};
} // namespace s8b3
