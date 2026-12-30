// AI-RAN Lab, in-memory replay only. No UHD include, radio handles or device clock.
#pragma once
#include "airan/s8b.hpp"

namespace s8b3 {
struct Memory {
    const float *signal=nullptr;
    s8b::I size=0,rate=0,offset=0;
    bool active=false;
    void bind(const float *source,s8b::I count,s8b::I hz) {
        s8b::require(active && source && count>0 && hz==10000000,"bad memory source");
        signal=source; size=count; rate=hz; offset=0;
    }
};
}

namespace s8b {
struct Rx {
    std::shared_ptr<s8b3::Memory> mem;
    I rate;
    void start() {
        require(mem && !mem->active && rate==10000000,"bad memory start");
        mem->active=true;
    }
    void read(Block &b,size_t n) {
        require(bool(mem),"missing memory source");
        auto &m=*mem;
        require(m.active && m.signal && m.rate==rate && n>0 && n<=capacity &&
                m.offset>=0 && I(n)<=m.size-m.offset,
                "invalid memory read");
        const float *src=m.signal+2*m.offset;
        for (size_t i=0;i<n;++i) b.iq[i]=IQ{src[2*i],src[2*i+1]};
        b.m={};
        b.m.tick=m.offset;
        b.m.timed=true;
        b.m.count=I(n);
        m.offset+=I(n);
    }
    void stop() {
        require(mem && mem->active,"double stop");
        mem->active=false;
        mem->signal=nullptr;
    }
};
} // namespace s8b
