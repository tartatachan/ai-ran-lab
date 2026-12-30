// AI-RAN Lab. Private offline S8-A3 CPU adapter, no hardware or new public ABI.
#pragma once
#include "airan/s8a2.hpp"
#include <complex>
#include <memory>

namespace s8a {
enum ClockMode : I { Track=4, Hold=5, Both=6 };
struct ClockInfo {
    I armed, offered, retained, run;
    double point, error, speed, correction;
};
struct ClockRow : Extended { ClockInfo timing; };
static_assert(sizeof(ClockRow)==408);

inline double fraction(double left,double peak,double right) {
    const double shape=2*peak-left-right;
    if (left<0 || right<0 || shape<=1.e-8) return 0;
    return std::clamp(.5*(right-left)/shape,-.5,.5);
}

// Position is in ADC samples. Speed is excess ADC samples per 7680-sample period.
struct ClockLoop {
    double pos=0, speed=0, hz=0, quality=0;
    int run=0;
    bool pending=false;

    void gap(ClockMode mode,bool single,ClockInfo &r) {
        if (mode==Track || !single || pending || run<3 || quality<.52) {
            *this={};
            return;
        }
        pending=true;
        r.armed=1;
    }

    void update(ClockMode mode,double sub,Estimate &e,Tracking &t,ClockInfo &r) {
        const bool track=mode!=Hold;
        const double z=e.peak+(track ? sub : 0.);
        const double next=pos+(pending?2.:1.)*speed;
        const double change=std::remainder(e.raw_hz-hz,15000.);
        r.point=z;
        r.offered=pending;
        r.retained=pending && !t.relock && t.confidence>=.25 &&
            std::abs(z-next)<=3.5 && std::abs(change)<=1600. &&
            next>=0. && next<=2*guard;
        if (t.relock || (pending && !r.retained)) *this={};
        if (!run) {
            pos=z;
            speed=0;
        } else {
            r.error=z-next;
            if (track) {
                const double trust=std::clamp(t.confidence,.35,1.);
                const double residual=std::clamp(r.error,-1.5,1.5)*trust;
                const double alpha=run<5 ? .46 : .215;
                const double beta=run<5 ? .061 : .019;
                pos=next+alpha*residual;
                speed=std::clamp(speed+beta*residual/(pending ? 2. : 1.),-.46,.46);
            } else if (pending) {
                pos=next+.18*std::clamp(r.error,-3.,3.);
            } else {
                pos=t.delay;
            }
        }
        // A validated reference smooths carrier rate. NCO phase is always cold after a gap.
        if (r.retained)
            e.hz=hz+std::max(.09,1./(run+1.))*std::clamp(change,-1400.,1400.);
        pos=std::clamp(pos,0.,double(2*guard));
        t.delay=pos;
        e.shift=std::round(pos);
        r.correction=track ? pos-e.shift : 0.;
        r.speed=speed;
        quality=t.confidence;
        hz=e.hz;
        pending=false;
        r.run=++run;
    }
};

inline bool one_hole(const Stats &prev,const Stats &next) {
    const auto missing=next.missing-prev.missing;
    return missing>0 && missing<=max_read && next.gaps==prev.gaps+1 &&
        next.skipped_seq==prev.skipped_seq+1 && next.stale==prev.stale &&
        next.timeout==prev.timeout && next.bad==prev.bad && next.restart==prev.restart &&
        next.overflow==prev.overflow && next.rejected==prev.rejected;
}
inline bool same_stream(const Stats &prev,const Stats &next) {
    return next.missing==prev.missing && next.gaps==prev.gaps &&
        next.skipped_seq==prev.skipped_seq && next.stale==prev.stale &&
        next.timeout==prev.timeout && next.bad==prev.bad && next.restart==prev.restart &&
        next.overflow==prev.overflow && next.rejected==prev.rejected;
}

// Compensation for the group delay at each FFT centre, prior to DM-RS processing.
// The signed subcarrier index runs from -72 to +71, FFT sign is negative.
template<class Bin>
inline void compensate(Bin *grid,double fraction0,double speed0) {
    if (fraction0==0 && speed0==0) return;
    constexpr double radians=6.2831853071795864769/512.;
    for (int s=0;s<4;++s) {
        const double phase=radians*(fraction0+(40.+548.*s+255.5)*speed0/period);
        std::complex<double> w=std::polar(1.,-72*phase), step=std::polar(1.,phase);
        for (int k=0;k<144;++k,w*=step) {
            auto &b=grid[s*144+k];
            const auto y=w*std::complex<double>(b.r,b.i);
            b.r=float(y.real());
            b.i=float(y.imag());
        }
    }
}

class ClockSync {
    struct Core;
    std::unique_ptr<Core> impl;
public:
    explicit ClockSync(const float *);
    ~ClockSync();
    void reset();
    bool run(const float *,float *,Estimate &,Tracking &,ClockLoop &,ClockInfo &,ClockMode);
};
} // namespace s8a
