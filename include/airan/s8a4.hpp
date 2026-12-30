// AI-RAN Lab, private offline S8-A4 receiver. One policy per stream.
#pragma once
#include "airan/s8a3.hpp"

namespace s8a {
enum PolicyMode : I { Gate=7, Levels=8, Rule=9, Smart=10 };
enum Level : I { Cold, Carrier, Position, Velocity };
struct Decision : ClockInfo {
    I enabled, level, prior_vote, restored_rb, transitions, alarms;
    double slope, benefit, shadow_speed, phase_score;
};
struct PolicyRow : Extended { Decision timing; };
static_assert(sizeof(PolicyRow)==488);

// Compare one-step prediction errors on the same observation before updating either predictor.
// A 24-observation slope uses actual grant ticks, including a skipped grant.
struct Evidence {
    double samples[24]{}, ticks[24]{};
    double tick=0, slow=0, gain=0, slope=0;
    int n=0, write=0, yes=0, no=0;
    bool on=false;

    void observe(double z,double predicted,bool skipped,double confidence,bool vote,bool unstable) {
        tick+=skipped ? 2 : 1;
        if (n) {
            auto loss=[](double e) { return std::min(4.,e*e); };
            gain+=.10*(loss(z-slow)-loss(z-predicted)-gain);
            slow+=.18*std::clamp(z-slow,-3.,3.);
        } else slow=z;
        samples[write]=z;
        ticks[write]=tick;
        write=(write+1)%24;
        n=std::min(24,n+1);
        if (n<12) return;
        double dz=0,dt=0;
        for (int k=0;k<n/2;++k) {
            int a=(write+24-n+k)%24,b=(write+23-k)%24;
            dz+=samples[b]-samples[a];
            dt+=ticks[b]-ticks[a];
        }
        slope=dz/dt;
        // Fast drift can stand on its own. The previous phase vote can lower
        // the entry threshold for marginal drift, never override a weak lock.
        const double v=std::abs(slope);
        const bool strong=v>=.135 && gain>.02;
        const bool weak=v>=(vote ? .046 : .058) && gain>=(vote ? .025 : .055) && !unstable;
        yes=(confidence>=.38 && (strong || weak)) ? yes+1 : 0;
        no=(confidence<.22 || v<.030 || gain<-.08) ? no+1 : 0;
        if (yes>=3) on=true;
        if (no>=4) on=false;
    }
};

struct Policy : ClockLoop {
    Evidence evidence;
    double last_delay=0;
    bool vote=false, unstable=false;
    unsigned mask=0;

    // trace starts at TR_TRACE. No decoder output or scene metadata is used.
    void feedback(const float *trace,Decision &r) {
        r.phase_score=trace[10];
        vote=trace[11]>0;
        for (int b=0;b<12;++b) r.alarms+=trace[24+b]!=0;
        unstable=r.alarms>=2;
    }

    void gap(PolicyMode mode,bool single,Decision &r) {
        const double floor=mode==Gate ? .52 : .36;
        if (!single || pending || run<3 || quality<floor) {
            *this={};
            return;
        }
        pending=true;
        r.armed=1;
    }

    Level qualify(PolicyMode mode,double z,const Estimate &e,const Tracking &t) const {
        const double next=pos+2*speed;
        const double dx=std::abs(z-next);
        const double df=std::abs(std::remainder(e.raw_hz-hz,15000.));
        if (!pending || t.relock || next<0 || next>2*guard || df>1600.) return Cold;
        if (mode==Gate) return t.confidence>=.25 && dx<=3.5 ? Velocity : Cold;
        if (t.confidence<.20 || dx>5. || (dx>3.5 && df>900.)) return Cold;
        if (quality<.52 || t.confidence<.25 || dx>3.5) return Carrier;
        if (run<12 || dx>1.75 || t.confidence<.42 || unstable) return Position;
        return Velocity;
    }

    void update(PolicyMode mode,double sub,Estimate &e,Tracking &t,Decision &r) {
        const double z=e.peak+sub;
        const bool gap=pending;
        const Level tier=qualify(mode,z,e,t);
        const bool resume=tier>=Position;
        const double bypass=resume ?
            last_delay+.18*std::clamp(e.peak-last_delay,-3.,3.) : t.delay;
        const double predict=pos+(gap ? 2. : 1.)*speed;
        const bool was=evidence.on;
        if (t.relock || (gap && tier==Cold)) *this={};
        if (gap && (tier==Carrier || tier==Position)) {
            // Retain the validated carrier age. Relearn velocity without
            // extrapolating an untrusted rate or using the gap as a sample.
            e.hz=hz+std::max(.09,1./(run+1.))*
                std::clamp(std::remainder(e.raw_hz-hz,15000.),-1400.,1400.);
            hz=e.hz;
            pos=resume ? pos+.18*std::clamp(z-pos,-3.,3.) : z;
            pending=false;
            quality=t.confidence;
            speed=0;
            r.run=++run;
            r.point=z;
            r.retained=1;
            evidence={};
            vote=false;
        } else {
            ClockLoop::update(Both,sub,e,t,r);
        }
        r.level=tier;
        r.offered=gap;
        mask=mode!=Gate && resume && !unstable && t.confidence>=.42 ? 1U : 0U;
        r.prior_vote=(mode!=Rule && vote && !unstable);
        evidence.observe(z,predict,gap,t.confidence,r.prior_vote,unstable);
        r.benefit=evidence.gain;
        r.slope=evidence.slope;
        r.shadow_speed=speed;
        r.enabled=mode==Levels || evidence.on;
        r.transitions=mode!=Levels && was!=evidence.on;
        last_delay=t.delay=r.enabled ? pos : bypass;
        e.shift=std::round(last_delay);
        r.correction=r.enabled ? pos-e.shift : 0.;
        r.speed=r.enabled ? speed : 0.;
    }
};

// First new observation only. Do not restore complex channels, phase or NN state.
inline bool consistent_power(float before,float now,float noise) {
    const float hi=std::max(before,now),lo=std::min(before,now);
    return lo>=0 && noise>0 && hi<=1.8f*std::max(noise,lo);
}

class PolicySync {
    struct Core;
    std::unique_ptr<Core> impl;
public:
    explicit PolicySync(const float *);
    ~PolicySync();
    void reset();
    bool run(const float *,float *,Estimate &,Tracking &,Policy &,Decision &,PolicyMode);
};
} // namespace s8a
