// AI-RAN Lab S6-B. Private short-grant implementation. The public CSR ABI stays unchanged.
#pragma once
#include "s6b_phi.hpp"
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace s6b {
constexpr int vars=1024, edges=3844, checks=664, lift=36, lanes=4;
constexpr int mode=S6B_MODE; // 1 blocked scalar, 2 NEON + scalar lookup, 3 NEON + paired lookup
static_assert(mode>=1 && mode<=3);
#if defined(__aarch64__)
constexpr bool vectorized=mode>=2;
#else
constexpr bool vectorized=false;
#endif

// Each tile holds four disjoint checks. Store c2v as [tile][edge in check][row in tile].
// Most four-element runs are contiguous. A negative start encodes a rotation at the lift boundary.
struct Tile {
    int16_t at[10]{};
    uint16_t degree=0, offset=0;
    int index(int j,int lane) const {
        const int x=at[j];
        if (x>=0) return x+lane;
        const int first_col=~x;
        return first_col+lane-(first_col%lift+lane>=lift?lift:0);
    }
};

#if defined(__aarch64__)
using Vec=float32x4_t;
using Mask=uint32x4_t;
inline Vec gather(const float *a,const Tile &t,int j) {
    if (t.at[j]>=0) return vld1q_f32(a+t.at[j]);
    return Vec{a[t.index(j,0)],a[t.index(j,1)],a[t.index(j,2)],a[t.index(j,3)]};
}
inline void scatter(float *a,const Tile &t,int j,Vec v) {
    if (t.at[j]>=0) { vst1q_f32(a+t.at[j],v); return; }
    for (int i=0;i<lanes;++i) a[t.index(j,i)]=v[i];
}

inline Vec lookup(const Phi &phi,Vec x) {
    if constexpr (mode==2) return Vec{phi(x[0]),phi(x[1]),phi(x[2]),phi(x[3])};
    const auto bits=vreinterpretq_u32_f32(vminq_f32(vmaxq_f32(x,vdupq_n_f32(8.5e-8f)),
                                                     vdupq_n_f32(16.635532f)));
    auto k=vsubq_u32(vshrq_n_u32(bits,shift),vdupq_n_u32(first));
    auto f=vmulq_n_f32(vcvtq_f32_u32(vandq_u32(bits,vdupq_n_u32(unit-1))),1.f/unit);
    const float *y=phi.value.data();
    // Each lane needs adjacent endpoints. Four contiguous 8-byte reads, then unzip.
    const auto p=vcombine_f32(vld1_f32(y+k[0]),vld1_f32(y+k[1]));
    const auto q=vcombine_f32(vld1_f32(y+k[2]),vld1_f32(y+k[3]));
    Vec left=vuzp1q_f32(p,q),right=vuzp2q_f32(p,q);
    return vaddq_f32(left,vmulq_f32(vsubq_f32(right,left),f));
}

template<bool BP,int D>
inline void simd(const Tile &t,float *state,float *next,float factor,const Phi &phi) {
    float *r=state+vars+t.offset;
    Vec mag[D],q[D],total=vdupq_n_f32(0),lo=vdupq_n_f32(20),second=lo;
    Mask signs[D],sign=vdupq_n_u32(0);
    for (int j=0;j<D;++j) {
        q[j]=vsubq_f32(gather(state,t,j),vld1q_f32(r+lanes*j));
        signs[j]=vcltq_f32(q[j],vdupq_n_f32(0)); // Both signs of zero map to +1.
        sign=veorq_u32(sign,signs[j]);
        Vec a=vabsq_f32(q[j]);
        if constexpr (BP) {
            mag[j]=lookup(phi,a);
            total=vaddq_f32(total,mag[j]);
        } else {
            mag[j]=a;
            second=vminq_f32(second,vmaxq_f32(lo,a));
            lo=vminq_f32(lo,a);
        }
    }
    for (int j=0;j<D;++j) {
        Vec value;
        if constexpr (BP) value=lookup(phi,vsubq_f32(total,mag[j]));
        else value=vmulq_n_f32(vbslq_f32(vceqq_f32(mag[j],lo),second,lo),factor);
        const auto flip=vandq_u32(veorq_u32(sign,signs[j]),vdupq_n_u32(0x80000000u));
        Vec out=vreinterpretq_f32_u32(veorq_u32(flip,vreinterpretq_u32_f32(value)));
        vst1q_f32(r+lanes*j,out);
        if constexpr (BP) scatter(next,t,j,vaddq_f32(gather(next,t,j),out));
        else scatter(state,t,j,vaddq_f32(q[j],out));
    }
}
#endif

template<bool BP,int D>
inline void process(const Tile &t,float *state,float *next,float factor,const Phi &phi) {
#if defined(__aarch64__)
    if constexpr (vectorized) return simd<BP,D>(t,state,next,factor,phi);
#endif
    for (int l=0;l<lanes;++l) {
        float *r=state+vars+t.offset+l;
        float mag[D],q[D],signs[D],total=0,sign=1,lo=20,second=20;
        for (int j=0;j<D;++j) {
            q[j]=state[t.index(j,l)]-r[j*lanes];
            signs[j]=q[j]<0?-1.f:1.f;
            sign*=signs[j];
            float a=std::abs(q[j]);
            if constexpr (BP) {
                mag[j]=phi(a);
                total+=mag[j];
            } else {
                mag[j]=a;
                second=std::min(second,std::max(lo,a));
                lo=std::min(lo,a);
            }
        }
        for (int j=0;j<D;++j) {
            const int col=t.index(j,l);
            if constexpr (BP) {
                r[j*lanes]=sign*signs[j]*phi(total-mag[j]);
                next[col]+=r[j*lanes];
            } else {
                r[j*lanes]=sign*signs[j]*factor*(mag[j]==lo?second:lo);
                state[col]=q[j]+r[j*lanes];
            }
        }
    }
}

inline const Phi &table() {
    static const Phi shared;
    return shared;
}

struct Plan {
    Tile tiles[checks/lanes]{};
    bool packed=false;

    // Called only after sb_open has validated the entire immutable CSR.
    // Validate all lifts, including the truncated last one, before using any packed edge.
    void prepare(const int32_t *ptr,const int32_t *col) {
        packed=false;
        for (int i=0;i<checks;i+=lift) {
            const int n=std::min(lift,checks-i),d=ptr[i+1]-ptr[i];
            if (d!=4 && d!=5 && d!=6 && d!=8 && d!=10) return;
            for (int j=1;j<d;++j)
                if (col[ptr[i]+j]/lift==col[ptr[i]+j-1]/lift) return;
            for (int l=0;l<n;++l) {
                const int offset=ptr[i+l];
                if (ptr[i+l+1]-offset!=d) return;
                auto &t=tiles[(i+l)/lanes];
                for (int j=0;j<d;++j) {
                    int a=col[ptr[i]+j],c=col[offset+j];
                    if ((a/lift)*lift+(a%lift+l)%lift!=c) return;
                    if (l%lanes==0) {
                        t.offset=uint16_t(offset);
                        t.degree=uint16_t(d);
                        t.at[j]=int16_t(c%lift+lanes<=lift?c:~c);
                    }
                }
            }
        }
        packed=true;
    }

    // The context owns channel (clipped once on input), state and topology. No public
    // API for resuming an arbitrary, caller-provided packed state.
    template<bool BP>
    int run(const int32_t *ptr,const int32_t *col,const float *channel,float *state,
            int rounds,float factor) const {
        if (!packed) {
            if constexpr (BP) return airan_flood_v1(ptr,checks+1,col,edges,channel,vars,state,vars+edges,rounds);
            return airan_short_nms_v1(ptr,checks+1,col,edges,state,vars+edges,rounds,factor);
        }
        const Phi &phi=table();
        alignas(64) float next[vars];
        for (int it=0;it<rounds;++it) {
            if constexpr (BP) std::fill_n(next,vars,0.f);
            for (const Tile &t:tiles) {
                switch (t.degree) {
                case 4: process<BP,4>(t,state,next,factor,phi); break;
                case 5: process<BP,5>(t,state,next,factor,phi); break;
                case 6: process<BP,6>(t,state,next,factor,phi); break;
                case 8: process<BP,8>(t,state,next,factor,phi); break;
                case 10: process<BP,10>(t,state,next,factor,phi); break;
                default: return -2;
                }
            }
            if constexpr (BP)
                for (int j=0;j<vars;++j) state[j]=next[j]+channel[j];
        }
        return rounds;
    }
};
} // namespace s6b
