// AI-RAN Lab. Fixed 10 MHz -> 7.68 MHz converter. No hardware or heap.
#pragma once
#include <cmath>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace s8b2 {
using Index = std::int64_t;
constexpr int up=96, down=125, radius=48, taps=2*radius;
constexpr Index fill_ns=radius*100;
constexpr Index max_output=12000LL*7680;

// x[0] is the first guard sample. Output n is centered at x[radius+n*125/96].
// Context is borrowed from one continuous epoch. Indexing is absolute in output
// samples, so arbitrary chunk boundaries do not reset fractional phase.
class Converter {
    alignas(64) float h[up][taps];
public:
    Converter() {
        constexpr double pi=3.14159265358979323846, twice_fc=2*3520000./10000000.;
        for (int phase=0;phase<up;++phase) {
            double w[taps],sum=0.;
            for (int k=0;k<taps;++k) {
                const double z=k+1-radius-double(phase)/up;
                const double window=.42+.50*std::cos(pi*z/radius)+.08*std::cos(2*pi*z/radius);
                w[k]=window*(z==0 ? twice_fc : std::sin(pi*twice_fc*z)/(pi*z));
                sum+=w[k];
            }
            for (int k=0;k<taps;++k) h[phase][k]=float(w[k]/sum);
        }
    }

    // CF32, interleaved I/Q, disjoint storage. Caller owns both buffers.
    bool run(const float *x,Index available,Index first,Index count,float *y) const {
        if (!x || !y || first<0 || count<=0 || count>max_output ||
            first>max_output-count || (first+count-1)*down/up+taps>=available) return false;
        for (Index n=0;n<count;++n) {
            const Index pos=(first+n)*down;
            const float *a=x+2*(1+pos/up);
            const float *b=h[pos%up];
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t re=vdupq_n_f32(0.f),im=re;
            for (int k=0;k<taps;k+=4) {
                const auto iq=vld2q_f32(a+2*k);
                const auto weights=vld1q_f32(b+k);
                re=vaddq_f32(re,vmulq_f32(iq.val[0],weights));
                im=vaddq_f32(im,vmulq_f32(iq.val[1],weights));
            }
            y[2*n]=vaddvq_f32(re);
            y[2*n+1]=vaddvq_f32(im);
#else
            float re[4]{},im[4]{};
            for (int k=0;k<taps;++k) {
                re[k%4]+=a[2*k]*b[k];
                im[k%4]+=a[2*k+1]*b[k];
            }
            y[2*n]=(re[0]+re[1])+(re[2]+re[3]);
            y[2*n+1]=(im[0]+im[1])+(im[2]+im[3]);
#endif
        }
        return true;
    }
};
} // namespace s8b2
