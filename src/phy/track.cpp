// AI-RAN Lab S5. Single-layer 12-RB grant, 1 ms cadence. No oracle inputs.
#include "airan/track.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>

namespace {
using C = std::complex<float>;
using D = std::complex<double>;
C get(const float *x,int j) { return {x[2*j],x[2*j+1]}; }
bool aligned(const float *x) { return x && uintptr_t(x)%alignof(float)==0; }
bool clash(const float *x,size_t n,const float *y,size_t m) {
    return uintptr_t(x)<uintptr_t(y)+m*sizeof(float) && uintptr_t(y)<uintptr_t(x)+n*sizeof(float);
}
bool valid(const float *x,size_t n) {
    return std::all_of(x,x+n,[](float a){return std::isfinite(a);});
}
} // namespace

struct tr_context {
    std::unique_ptr<sf_context,decltype(&sf_destroy)> sf{nullptr,sf_destroy};
    int method;
    float noise;
    float coeff[TR_WEIGHTS], raw[SF_GRID+SF_CHANNEL];
    bool first=true;
    float power[12]{}, last_weight[12]{};
    C last[144]{};

    // One residual correction in the original rank-12 subspace.
    void repair(C *h,const float *weight) const {
        const float *r=coeff+144, *l=r+2*12*72, *lp=coeff+SF_WEIGHTS;
        C pilot[72], z[12]{}, residual[72], delta[12]{};
        for (int j=0;j<72;++j) pilot[j]=get(raw,2*j)*get(coeff,j);
        for (int m=0;m<12;++m)
            for (int j=0;j<72;++j) z[m]+=get(r,72*m+j)*pilot[j];
        for (int j=0;j<72;++j) {
            C smooth{};
            for (int m=0;m<12;++m) smooth+=get(lp,12*j+m)*z[m];
            residual[j]=(1.f-weight[j/6])*(smooth-pilot[j]);
        }
        for (int m=0;m<12;++m)
            for (int j=0;j<72;++j) delta[m]+=get(r,72*m+j)*residual[j];
        for (int k=0;k<432;++k)
            for (int m=0;m<12;++m) h[k]+=get(l,12*k+m)*delta[m];
    }

    int process(float *llr,float *out) {
        float *obs=out+SF_CHANNEL,*w=obs+12;
        float next[12],nu[12];
        bool dirty=false;
        for (int b=0;b<12;++b) {
            double e=0;
            for (int k=1;k<12;k+=2) e+=std::norm(D(get(raw,12*b+k)));
            obs[b]=float(e/6.);
            next[b]=(method>=TR_ADAPT && !first) ? .75f*power[b]+.25f*obs[b] : obs[b];
            nu[b]=noise;
            w[b]=1;
            if (method==TR_SELECT && next[b]>3*noise) w[b]=0;
            if (method>=TR_INSTANT) {
                nu[b]+=std::max(0.f,next[b]-1.5f*noise);
                w[b]=noise/nu[b];
            }
            dirty|=w[b]<1;
        }
        if (!valid(obs,24) || !valid(next,12) || !valid(nu,12)) return SF_NUMERIC;
        C h[432];
        for (int j=0;j<432;++j) h[j]=get(raw+SF_GRID,j);
        if (dirty) repair(h,w);
        float angle=0,coherence=0;
        if (method==TR_PREDICT && !first) {
            D cross{};
            double u=0,v=0;
            for (int k=0;k<144;++k) {
                const double weight=w[k/12]*last_weight[k/12];
                cross+=weight*D(h[k])*std::conj(D(last[k]));
                u+=weight*std::norm(D(h[k]));
                v+=weight*std::norm(D(last[k]));
            }
            if (u*v>1e-16) {
                coherence=float(std::min(1.,std::abs(cross)/std::sqrt(u*v)));
                if (coherence>=.6f) angle=float(std::arg(cross));
            }
        }
        w[12]=coherence;
        w[13]=angle;
        const float *variance=coeff+SF_WEIGHTS-864;
        for (int s=0;s<3;++s) {
            const C rot=std::polar(1.f,angle*(548.f*(s+1)/7680.f));
            for (int k=0;k<144;++k) {
                const int j=s*144+k,b=k/12;
                const C a=h[j]*rot;
                out[2*j]=a.real();
                out[2*j+1]=a.imag();
                // Preserve the original S4 logits bit for bit on bypass.
                if (!dirty && angle==0) continue;
                const C y=get(raw,144+j);
                const C z=w[b]==0 ? C{} :
                    (-2.f*std::sqrt(2.f)*std::conj(a))*y/(nu[b]+variance[j]);
                llr[2*j]=z.real();
                llr[2*j+1]=z.imag();
            }
        }
        if (!valid(out,TR_TRACE) || !valid(llr,SF_LLR)) return SF_NUMERIC;
        if (method>=TR_ADAPT) {
            std::copy_n(next,12,power);
            std::copy_n(w,12,last_weight);
            std::copy_n(h,144,last);  // Do not feed back the prediction.
            first=false;
        }
        return 0;
    }
};

tr_context *tr_create(const float *w,size_t n,float noise,int method) {
    if (n!=TR_WEIGHTS || !aligned(w) || !valid(w,n) ||
        method<TR_FIXED || method>TR_PREDICT) return nullptr;
    try {
        auto c=std::make_unique<tr_context>();
        c->sf.reset(sf_create(w,SF_WEIGHTS,noise));
        if (!c->sf) return nullptr;
        c->method=method;
        c->noise=noise;
        std::copy_n(w,n,c->coeff);
        return c.release();
    } catch (...) { return nullptr; }
}
void tr_destroy(tr_context *c) { delete c; }
void tr_reset(tr_context *c) { if (c) c->first=true; }

int tr_run(tr_context *c,const float *iq,size_t n,float *llr,size_t out,float *trace,size_t tn) {
    if (!c || n!=SF_IQ || out!=SF_LLR || tn!=TR_TRACE ||
        !aligned(iq) || !aligned(llr) || !aligned(trace) ||
        clash(iq,n,llr,out) || clash(iq,n,trace,tn) || clash(llr,out,trace,tn)) return SF_INVALID;
    const int err=sf_run(c->sf.get(),iq,n,0,llr,out,c->raw,SF_GRID+SF_CHANNEL);
    return err ? err : c->process(llr,trace);
}
