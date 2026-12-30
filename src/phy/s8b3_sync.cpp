// S8-A2 reuses the exact S8-A CP, oscillator, FFT and private noise adapter.
#include "airan/s8b3_sync.hpp"
// Reuse the S4 unit's FFT plan and expose only a private per-grant noise setter.
// AI-RAN Lab S4. Inference from one CP-aligned grant to pre-descrambling logits.
#include "airan/short_front.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#if defined(__APPLE__) && !defined(AIRAN_PORTABLE)
#include <Accelerate/Accelerate.h>
#define SF_VDSP 1
#endif

namespace {
constexpr int N=512, K=144, D=3*K;
constexpr int offset[]={40,588,1136,1684}; // CP = 40, 36, 36, 36
constexpr float scale=-2.8284271247461901f;
struct Complex { float r,i; };

bool aligned(const float *p) {
    return p && reinterpret_cast<uintptr_t>(p)%alignof(float)==0;
}

bool finite(const float *p, size_t n) {
    for (size_t k=0;k<n;++k) if (!std::isfinite(p[k])) return false;
    return true;
}

bool intersects(const float *p,size_t n,const float *q,size_t m) {
    const auto a=reinterpret_cast<uintptr_t>(p), b=reinterpret_cast<uintptr_t>(q);
    return a<=b ? b-a<n*sizeof(float) : a-b<m*sizeof(float);
}

struct FFT {
    alignas(64) float r[N],i[N];
#ifdef SF_VDSP
    FFTSetup setup=vDSP_create_fftsetup(9,kFFTRadix2);
    ~FFT() { if (setup) vDSP_destroy_fftsetup(setup); }
    bool valid() const { return setup!=nullptr; }
    void forward(const float *x) {
        for (int j=0;j<N;++j) { r[j]=x[2*j]; i[j]=x[2*j+1]; }
        DSPSplitComplex z{r,i};
        vDSP_fft_zip(setup,&z,1,9,FFT_FORWARD);
    }
#else
    // Fixed-size radix-2 CPU reference for hosts without vDSP.
    int reverse[N]{};
    Complex twiddle[N/2];
    FFT() {
        for (int j=0;j<N;++j)
            for (int k=0;k<9;++k) reverse[j]=2*reverse[j]+((j>>k)&1);
        for (int j=0;j<N/2;++j) {
            const double angle=-2*std::acos(-1.)*j/N;
            twiddle[j]={float(std::cos(angle)),float(std::sin(angle))};
        }
    }
    bool valid() const { return true; }
    void forward(const float *x) {
        for (int j=0;j<N;++j) { r[j]=x[2*reverse[j]]; i[j]=x[2*reverse[j]+1]; }
        for (int width=2;width<=N;width*=2)
            for (int a=0;a<N;a+=width)
                for (int k=0;k<width/2;++k) {
                    const auto w=twiddle[k*N/width];
                    const int u=a+k,v=u+width/2;
                    const float re=w.r*r[v]-w.i*i[v], im=w.r*i[v]+w.i*r[v];
                    r[v]=r[u]-re; i[v]=i[u]-im; r[u]+=re; i[u]+=im;
                }
    }
#endif
};
} // namespace

struct sf_context {
    FFT fft;
    double shift=0, rate=0;
    float noise;
    Complex pilot[72],right[12][72],left[12][D];
    float variance[2][D];
    Complex grid[4*K];
    alignas(64) float hr[D],hi[D];

    void demodulate(const float *iq) {
        const float norm=1/std::sqrt(float(N));
        for (int s=0;s<4;++s) {
            fft.forward(iq+2*offset[s]);
            for (int k=0;k<K;++k) {
                const int bin=(N-72+k)%N;
                grid[K*s+k]={fft.r[bin]*norm,fft.i[bin]*norm};
            }
        }
    }

    void estimate(bool reduced) {
        Complex p[72];
        for (int j=0;j<72;++j) {
            const auto a=grid[j*2],b=pilot[j];
            p[j]={a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};
        }
        const int count=reduced?K:D, start=reduced?K:0;
        std::fill_n(hr,count,0.f);
        std::fill_n(hi,count,0.f);
        for (int m=reduced?8:0;m<12;++m) {
            float u=0,v=0;
            for (int j=0;j<72;++j) {
                const auto a=right[m][j],b=p[j];
                u+=a.r*b.r-a.i*b.i;
                v+=a.r*b.i+a.i*b.r;
            }
            for (int j=0;j<count;++j) {
                const auto w=left[m][start+j];
                hr[j]+=w.r*u-w.i*v;
                hi[j]+=w.r*v+w.i*u;
            }
        }
        if (reduced) {
            for (int j=K;j<D;++j) { hr[j]=hr[j%K]; hi[j]=hi[j%K]; }
        }
    }

    void equalize(int front,float *z) const {
        const bool block=front&1;
        const auto &var=variance[front/2];
        double residual=0;
        for (int j=0;j<D;++j) {
            const auto y=grid[K+j];
            const float a=hr[j],b=hi[j],d=var[j]+noise;
            if (block) {
                const float den=a*a+b*b+d;
                z[2*j]=(a*y.r+b*y.i)/den;
                z[2*j+1]=(a*y.i-b*y.r)/den;
                residual+=d/den;
            } else {
                z[2*j]=((scale*a)*y.r+(scale*b)*y.i)/d;
                z[2*j+1]=((scale*a)*y.i-(scale*b)*y.r)/d;
            }
        }
        if (block) {
            const float gain=scale/float(residual/D);
            for (int j=0;j<SF_LLR;++j) z[j]*=gain;
        }
    }
};

sf_context *sf_create(const float *w,size_t count,float noise) {
    if (count!=SF_WEIGHTS || !aligned(w) || !finite(w,count) ||
        !std::isfinite(noise) || noise<=0) return nullptr;
    try {
        auto c=std::make_unique<sf_context>();
        if (!c->fft.valid()) return nullptr;
        c->noise=noise;
        auto read=[&w](){ const Complex z{w[0],w[1]}; w+=2; return z; };
        for (auto &p:c->pilot) p=read();
        for (auto &row:c->right) for (auto &p:row) p=read();
        for (int j=0;j<D;++j) for (int m=0;m<12;++m) c->left[m][j]=read();
        for (auto &row:c->variance) for (auto &v:row) {
            v=*w++;
            if (v<=0 || !std::isfinite(v+noise)) return nullptr;
        }
        return c.release();
    } catch (...) { return nullptr; }
}

void sf_destroy(sf_context *c) { delete c; }

int sf_run(sf_context *c,const float *iq,size_t n,int front,
           float *llr,size_t out,float *trace,size_t trace_n) {
    if (!c || !aligned(iq) || !aligned(llr) || n!=SF_IQ || out!=SF_LLR ||
        front<0 || front>3 || intersects(iq,n,llr,out) ||
        (trace ? (!aligned(trace) || trace_n!=SF_GRID+SF_CHANNEL ||
                  intersects(trace,trace_n,iq,n) || intersects(trace,trace_n,llr,out))
               : trace_n!=0)) return SF_INVALID;
    if (!finite(iq,n)) return SF_NUMERIC;
    c->demodulate(iq);
    s8a::compensate(c->grid,c->shift,c->rate);
    c->estimate(front>=2);
    c->equalize(front,llr);
    if (!finite(llr,out)) return SF_NUMERIC;
    if (trace) {
        for (const auto &x:c->grid) { *trace++=x.r; *trace++=x.i; }
        for (int j=0;j<D;++j) { *trace++=c->hr[j]; *trace++=c->hi[j]; }
    }
    return 0;
}

void s8a3_set(sf_context *c,double d,double r) { c->shift=d; c->rate=r; }

#include "airan/s8a.hpp"
#include <complex>
#include <stdexcept>

void s8a_sf_noise(sf_context *c,float v) { c->noise=v; }

namespace s8a {
using C = std::complex<double>;
constexpr double tau=6.2831853071795864769;
static C load(const float *x,int j) { return {x[2*j],x[2*j+1]}; }

struct Pair {
    double a=0,b=0;
    C p{};
    void add(C x,C y,int weight=1) {
        p+=double(weight)*std::conj(x)*y;
        a+=weight*std::norm(x);
        b+=weight*std::norm(y);
    }
    double strength() const { return std::abs(p)/std::sqrt(std::max(1.e-24,a*b)); }
    double hz(int lag) const { return std::arg(p)*fs/(tau*lag); }
};

static void rotate(const float *x,int len,double hz,double phase,float *out) {
    const C step=std::polar(1.,-tau*hz/fs);
    C w=std::polar(1.,-phase);
    for (int i=0;i<len;++i,w*=step) {
        const C a=load(x,i)*w;
        out[2*i]=float(a.real());
        out[2*i+1]=float(a.imag());
    }
}

// Sum four repeated prefixes at the same offset. Update only the edges.
static int coarse(const float *x,Pair &best) {
    constexpr int base[]={0,552,1100,1648}, length[]={40,36,36,36};
    Pair z;
    auto change=[&](int j,int sign){z.add(load(x,j),load(x,j+512),sign);};
    for (int s=0;s<4;++s)
        for (int k=0;k<length[s];++k) change(base[s]+k,1);
    best=z;
    int peak=0;
    for (int d=1;d<=2*guard;++d) {
        for (int s=0;s<4;++s) {
            const int u=base[s]+d-1;
            change(u,-1);
            change(u+length[s],1);
        }
        if (z.strength()>best.strength()) { best=z; peak=d; }
    }
    return peak;
}

struct Sync::Impl {
    FFT fft;
    C pilot[72];
    alignas(64) float buf[1024];
    int age=0;
    double freq=0, delay=0, phase=0;

    // Derotate, downweight RBs with high empty-RE energy, then evaluate the
    // matched filter at all integer delays by a conjugated forward FFT.
    int confirm(const float *x,int d,double hz,Estimate &e) {
        rotate(x+2*(d+40),512,hz,0,buf);
        fft.forward(buf);
        double total=0, norm=0;
        std::fill_n(buf,1024,0.f);
        for (int rb=0;rb<12;++rb) {
            double power=0;
            for (int k=1;k<12;k+=2) {
                const int b=(512-72+12*rb+k)%512;
                power+=std::norm(C(fft.r[b],fft.i[b]));
            }
            const double w=1./std::max(1.e-12,power/6.);
            for (int j=6*rb;j<6*rb+6;++j) {
                const int b=(512-72+2*j)%512;
                const C a(fft.r[b],fft.i[b]), u=a*pilot[j]*w;
                total+=std::norm(a)*w*w;
                norm+=std::norm(pilot[j]);
                buf[2*b]=float(u.real());
                buf[2*b+1]=float(-u.imag());
            }
        }
        fft.forward(buf);
        double p[2*guard+18];
        for (int j=0;j<2*guard+18;++j) {
            const int b=(j-d+512)%512;
            p[j]=std::norm(C(fft.r[b],fft.i[b]))/std::max(1.e-18,total*norm);
        }
        int peak=0;
        double best=-1;
        for (int j=0;j<=2*guard;++j) {
            double energy=0;
            for (int k=0;k<=16;++k) energy+=p[j+k];
            const double rank=energy+1.6*(p[j]+p[j+1]+p[j+2])+.6*(p[j+3]+p[j+4]+p[j+5]);
            if (rank>best) {
                best=rank;
                peak=j;
                e.pilot=energy*(144./512.);
            }
        }
        return peak;
    }

    // 512-lag CP plus a 256-lag repeat from the even-bin DM-RS. The short
    // low pass reduces out-of-band thermal noise before phase estimation.
    bool acquire(const float *x,float *out,Estimate &e) {
        Pair best;
        const int center=coarse(x,best);
        e.cp=best.strength();
        const int peak=confirm(x,center,age ? freq : best.hz(512),e);
        e.peak=peak;
        const double next=age ? delay+.12*std::clamp(peak-delay,-4.,4.) : peak;
        const int pos=int(std::round(next));
        e.shift=pos;
        auto smooth=[&](int k) {
            return .25*(load(x,k-1)+2.*load(x,k)+load(x,k+1));
        };
        Pair cp,half;
        for (int j=0;j<4;++j)
            for (int k=pos+offset[j]-(j?36:40)+6;k<pos+offset[j]-1;++k)
                cp.add(smooth(k),smooth(k+512));
        for (int k=pos+41;k<pos+40+255;++k) half.add(smooth(k),smooth(k+256));
        e.half=half.strength();
        if (e.pilot<.235 || (e.cp<.14 && e.half<.15) || !std::isfinite(e.pilot)) return false;
        // Combine phase residuals around the 512-lag estimate. Half-symbol
        // repetition alone can be dominated by an interferer on the pilot.
        const double f=cp.hz(512);
        const double diff=std::remainder(half.hz(256)-f,30000.);
        const double w=std::clamp(.45*e.half/std::max(.15,cp.strength()),0.,.55);
        e.raw_hz=f+w*std::clamp(diff,-1500.,1500.);
        const double alpha=std::max(.09,1./(age+1.));
        e.hz=age ? freq+alpha*std::clamp(std::remainder(e.raw_hz-freq,15000.),-1400.,1400.) : e.raw_hz;
        rotate(x+2*pos,span,e.hz,phase+tau*e.hz*pos/fs,out);
        double sum=0, hi=0, lo=1.e300;
        for (int j=0;j<4;++j) {
            fft.forward(out+2*offset[j]);
            double power=0;
            for (int b=88;b<424;++b) power+=std::norm(C(fft.r[b],fft.i[b]));
            sum+=power;
            hi=std::max(hi,power);
            lo=std::min(lo,power);
        }
        e.noise=sum/(512.*336*4);
        e.ratio=hi/std::max(lo,1.e-18);
        if (!std::isfinite(e.noise) || e.noise<=1.e-12 || e.noise>1.e12) return false;
        freq=e.hz;
        delay=next;
        phase=std::remainder(phase+tau*freq*period/fs,tau);
        ++age;
        return true;
    }
};

Sync::Sync(const float *pilots):s(nullptr) {
    if (!pilots || !finite(pilots,144)) throw std::invalid_argument("DM-RS");
    auto p=std::make_unique<Impl>();
    if (!p->fft.valid()) throw std::runtime_error("FFT plan");
    for (int j=0;j<72;++j) p->pilot[j]=load(pilots,j);
    s=p.release();
}
Sync::~Sync() { delete s; }
void Sync::reset() { s->age=0; s->freq=s->delay=s->phase=0; }

bool Sync::run(const float *x,Mode mode,int offset,int hz,int slot,float noise,
               float *out,Estimate &e) {
    e={};
    if (!x || !out || mode<Aligned || mode>Auto) return false;
    if (mode>=Known) {
        const bool valid=s->acquire(x,out,e);
        if (!valid) reset();
        if (mode==Known) e.noise=noise;
        return valid;
    }
    if (offset<0 || offset>2*guard || slot<0 || !std::isfinite(noise) || noise<=0) return false;
    e.shift=offset;
    e.noise=noise;
    if (mode==Aligned || !hz) std::memcpy(out,x+2*offset,span*2*sizeof(float));
    else {
        e.hz=hz;
        rotate(x+2*offset,span,hz,tau*hz*(double(slot)*period+offset)/fs,out);
    }
    return true;
}
} // namespace s8a

#include "airan/s8a2.hpp"

namespace s8a {
namespace {
constexpr int taps=11, last=2*guard, step=2;
constexpr int lagMax=last+step*(taps-1);
constexpr int peaks=3;

double unit(double x) { return std::clamp(x,0.,1.); }

// Exponentially decaying, evenly spaced delay dictionary. No path times,
// jammer class, SNR labels or transmitter truth enter this projection.
struct Projection {
    C gram[12][taps]{};
    C lower[taps][taps]{};
    double penalty[taps]{}, inv[taps]{};

    Projection() {
        double sum=0;
        for (int k=0;k<taps;++k) sum+=std::exp(-step*k/3.7);
        for (int k=0;k<taps;++k) {
            penalty[k]=sum*std::exp(step*k/3.7);
            for (int rb=0;rb<12;++rb)
                for (int m=0;m<6;++m) {
                    const int bin=12*rb+2*m-72;
                    gram[rb][k]+=std::polar(1.,tau*bin*k*step/512.);
                }
        }
    }

    // Lower triangular factor of A^H W A + prior precision.
    bool factor(const double *weight) {
        C row[taps]{};
        for (int k=0;k<taps;++k)
            for (int rb=0;rb<12;++rb) row[k]+=gram[rb][k]*weight[rb];
        for (int i=0;i<taps;++i) {
            for (int j=0;j<=i;++j) {
                C v=row[i-j];
                for (int k=0;k<j;++k) v-=lower[i][k]*std::conj(lower[j][k]);
                if (i!=j) lower[i][j]=v*inv[j];
                else {
                    const double power=v.real()+penalty[i];
                    if (!(power>0) || !std::isfinite(power)) return false;
                    inv[i]=1./std::sqrt(power);
                }
            }
        }
        return true;
    }

    double evidence(const C *profile) const {
        C a[taps];
        double value=0;
        for (int i=0;i<taps;++i) {
            C residual=profile[i*step];
            for (int j=0;j<i;++j) residual-=lower[i][j]*a[j];
            a[i]=residual*inv[i];
            value+=std::norm(a[i]);
        }
        return value;
    }
};
} // namespace

struct NoiseSync::Core {
    bool flat=false;
    FFT fft;
    Projection model;
    C pilot[72], profile[lagMax+1];
    alignas(64) float buf[1024];
    double sub=0;
    int age=0;
    double delay=0, certainty=0, phase=0, freq=0;

    // The conjugated forward FFT gives the weighted correlations at all
    // delays. Each hypothesis indexes a different slice of the same buffer.
    double observe(const float *x,int center,double hz) {
        rotate(x+2*(center+40),512,hz,0,buf);
        fft.forward(buf);
        double guard_power=0;
        guard_power=s8b3::guard(flat,[&](int b){return std::norm(C(fft.r[b],fft.i[b]));});
        const double n0=guard_power/(512.*s8b3::bins(flat));
        if (!(n0>1.e-12) || n0>1.e12) return 0;
        std::fill_n(buf,1024,0.f);
        double total=0, weight[12];
        for (int rb=0;rb<12;++rb) {
            double local=0;
            for (int j=1;j<12;j+=2) {
                const int b=(512-72+12*rb+j)%512;
                local+=std::norm(C(fft.r[b],fft.i[b]));
            }
            const double w=2./std::max(n0,local/(6.*512.)-.35*n0);
            weight[rb]=w;
            for (int j=6*rb;j<6*rb+6;++j) {
                const int b=(512-72+2*j)%512;
                const C h=C(fft.r[b],fft.i[b])*pilot[j]/std::sqrt(512.);
                total+=w*std::norm(h);
                buf[2*b]=float(w*h.real());
                buf[2*b+1]=float(-w*h.imag());
            }
        }
        if (!std::isfinite(total) || !model.factor(weight)) return 0;
        fft.forward(buf);
        for (int d=0;d<=lagMax;++d) {
            const int b=(d-center+512)%512;
            profile[d]=C(fft.r[b],-fft.i[b]);
        }
        return total;
    }

    bool select(double total,Estimate &e,Tracking &t) {
        double score[last+1];
        std::fill_n(score,last+1,-1.);
        auto probe=[&](int a,int b) {
            for (int d=std::max(0,a);d<=std::min(last,b);++d)
                if (score[d]<0) {
                    score[d]=model.evidence(profile+d);
                    ++t.candidates;
                }
        };
        // Three separated delay peaks, earlier hypotheses for late echoes,
        // and the old timing treated as another fallible candidate.
        double energy[lagMax+1];
        for (int i=0;i<=lagMax;++i) energy[i]=std::norm(profile[i]);
        for (int i=0;i<peaks;++i) {
            const int d=int(std::max_element(energy,energy+lagMax+1)-energy);
            if (!i) t.origin=d;
            probe(d-12,d+2);
            std::fill(energy+std::max(0,d-4),energy+std::min(lagMax+1,d+5),-1.);
        }
        const int old=int(std::round(delay));
        if (age) probe(old-2,old+2);
        const int best=int(std::max_element(score,score+last+1)-score);
        double runner=0;
        for (int d=0;d<=last;++d)
            if (std::abs(d-best)>3) runner=std::max(runner,score[d]);
        sub=best>0 && best<last ? fraction(score[best-1],score[best],score[best+1]) : 0.;
        e.peak=best;
        t.score=score[best];
        t.margin=std::max(0.,t.score-runner);
        e.pilot=t.score/total;
        // Margin and normalized projection reliability are bounded scores,
        // never a calibrated probability. Distinguish weak and displaced locks.
        const double quality=unit((e.pilot-.19)/.38)*unit(t.score/42.);
        const double local=quality*(.45+.55*unit(t.margin/9.));
        t.prior_drop=age ? t.score-score[old] : 0;
        const double delta=best-delay;
        const bool displaced=age && std::abs(delta)>6 &&
            t.prior_drop>5.+10.*certainty && t.prior_drop>.16*t.score;
        const bool credible=e.pilot>=.20 && t.score>=23 && std::isfinite(t.score);
        if (!credible) {
            t.lost=age>0;
            return false;
        }
        t.lost=t.relock=displaced;
        // A displaced lock is replaced immediately. In the absence of a
        // decisive conflict, slew more quickly while acquiring than tracking.
        const bool fresh=!age || displaced;
        const double alpha=std::clamp((.14+.40/(age+1.))*(.60+.8*local),.08,.62);
        const double motion=std::clamp(delta,-3.,3.);
        t.delay=fresh ? best : delay+alpha*motion;
        t.confidence=fresh ? local :
            .72*certainty+.28*local*(std::abs(delta)>3 ? .25 : 1.);
        e.shift=std::round(t.delay);
        return true;
    }

    // S8-A carrier and guard-band estimator. A verified timing discontinuity
    // clears the NCO and opens a fresh channel and decoder history.
    bool acquire(const float *x,float *out,Estimate &e,Tracking &t,Policy &loop,Decision &info,PolicyMode mode) {
        Pair best;
        const int center=coarse(x,best);
        e.cp=best.strength();
        const double power=observe(x,center,age ? freq : best.hz(512));
        if (!(power>0) || !select(power,e,t)) return false;
        const int pos=int(e.shift);
        auto smooth=[&](int k) {
            return .25*(load(x,k-1)+2.*load(x,k)+load(x,k+1));
        };
        Pair cp,half;
        for (int j=0;j<4;++j)
            for (int k=pos+offset[j]-(j?36:40)+6;k<pos+offset[j]-1;++k)
                cp.add(smooth(k),smooth(k+512));
        for (int k=pos+41;k<pos+40+255;++k) half.add(smooth(k),smooth(k+256));
        e.half=half.strength();
        if (e.cp<.14 && e.half<.15) return false;
        const double f=cp.hz(512);
        const double diff=std::remainder(half.hz(256)-f,30000.);
        const double w=std::clamp(.45*e.half/std::max(.15,cp.strength()),0.,.55);
        e.raw_hz=f+w*std::clamp(diff,-1500.,1500.);
        const int history=t.relock ? 0 : age;
        const double alpha=std::max(.09,1./(loop.run+1.));
        e.hz=history ? freq+alpha*std::clamp(std::remainder(e.raw_hz-freq,15000.),-1400.,1400.) : e.raw_hz;
        const double base=history ? phase : 0.;
        loop.update(mode,sub,e,t,info);
        const int final_pos=int(e.shift);
        rotate(x+2*final_pos,span,e.hz,base+tau*e.hz*final_pos/fs,out);
        double sum=0, hi=0, lo=1.e300;
        for (int j=0;j<4;++j) {
            fft.forward(out+2*offset[j]);
            double v=0;
            v=s8b3::guard(flat,[&](int b){return std::norm(C(fft.r[b],fft.i[b]));});
            sum+=v;
            hi=std::max(hi,v);
            lo=std::min(lo,v);
        }
        e.noise=sum/(512.*s8b3::bins(flat)*4);
        e.ratio=hi/std::max(lo,1.e-18);
        if (!std::isfinite(e.noise) || e.noise<=1.e-12 || e.noise>1.e12) return false;
        phase=std::remainder(base+tau*e.hz*period/fs,tau);
        freq=e.hz;
        delay=t.delay;
        certainty=t.confidence;
        age=history+1;
        t.age=age;
        return true;
    }
};

NoiseSync::NoiseSync(const float *p,bool flat):impl(std::make_unique<Core>()) {
    impl->flat=flat;
    if (!p || !finite(p,144) || !impl->fft.valid()) throw std::invalid_argument("bad DM-RS or FFT plan");
    for (int j=0;j<72;++j) impl->pilot[j]=load(p,j);
}
NoiseSync::~NoiseSync()=default;
void NoiseSync::reset() {
    impl->age=0;
    impl->delay=impl->freq=impl->certainty=impl->phase=0.;
}
bool NoiseSync::run(const float *x,float *out,Estimate &e,Tracking &t,Policy &loop,Decision &info,PolicyMode mode) {
    e={};
    t={};
    if (x && out && x!=out && impl->acquire(x,out,e,t,loop,info,mode)) return true;
    t.lost=impl->age>0;
    t.relock=0;
    t.confidence=0;
    reset();
    return false;
}
} // namespace s8a
