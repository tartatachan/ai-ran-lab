#include "airan/s8a4.hpp"
// Isolated setter, compiled with the unchanged private S8-A gate implementation.
// Private S8-A translation unit. Do not change the frozen S5-F header or implementation.
// AI-RAN Lab S5-F, specialized from sealed local S5-E memory.cpp. Frozen parent kept intact.
// The receiver sees no scene metadata. Only per-band interference power can reset.
#include "airan/reset_gate.h"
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
bool neural(int m) { return m==RG_GATED; }
} // namespace

struct rg_context {
    std::unique_ptr<sf_context,decltype(&sf_destroy)> sf{nullptr,sf_destroy};
    int method;
    float model[RG_MODEL]{}, history[64]{};

    // Valid temporal convolution (8 x 8 -> 12 x 6) then three utility logits. Skip confidence.
    void infer(const float *seq,float &score) const {
        float mid[72],logit[4];
        for (int c=0;c<12;++c)
            for (int t=0;t<6;++t) {
                float z=model[288+c];
                for (int f=0;f<8;++f)
                    for (int j=0;j<3;++j)
                        z+=model[24*c+3*f+j]*seq[8*(t+j)+f];
                mid[6*c+t]=std::max(0.f,z);
            }
        for (int i=1;i<4;++i) {
            float z=model[588+i];
            for (int j=0;j<72;++j) z+=model[300+72*i+j]*mid[j];
            logit[i]=z;
        }
        const double base=std::max({logit[1],logit[2],logit[3]});
        const double loss=std::exp(logit[1]-base)/8, same=std::exp(logit[2]-base);
        const double gain=std::exp(logit[3]-base)/8;
        score=float((gain-2*loss)/(loss+same+gain));
    }

    float decide(const C *h,const float *w,float corr,float angle,float *seq,float *z) const {
        if (first) std::fill_n(seq,56,0.f);
        else std::copy_n(history+8,56,seq);
        auto *x=seq+56;
        double delta=0,reliability=0,energy=0;
        for (int j=0;j<12;++j) {
            reliability+=w[j];
            if (!first) delta+=std::abs(double(w[j])-last_weight[j]);
        }
        for (int k=0;k<144;++k) energy+=std::norm(D(h[k]));
        x[0]=corr;
        x[1]=std::sin(angle);
        x[2]=std::cos(angle);
        x[3]=float(std::abs(double(angle))/std::acos(-1.));
        x[4]=float(1.-reliability/12);
        x[5]=float(delta/12);
        x[6]=float(energy/(144.+energy));
        x[7]=first ? 0.f : std::cos(angle-last_angle);
        float score=0;
        if (neural(method)) infer(seq,score);
        const bool active=angle!=0 && (!neural(method) || score>=model[593]);
        std::copy_n(x,8,z);
        z[8]=angle;
        z[9]=0; // no predictability head in these modes
        z[10]=score;
        z[11]=active?1.f:0.f;
        return active ? angle : 0.f;
    }

    float last_angle=0;
    float noise;
    float coeff[TR_WEIGHTS], raw[SF_GRID+SF_CHANNEL];
    bool first=true, prior=false;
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

    // First pass: observe every RB against the same previous state.
    // Second pass: vote with direct neighbours, then commit ONLY on process success.
    void update(const float *obs,float *extra,float *next) const {
        float *lambda=extra,*alarm=extra+12;
        int direction[12]{};
        for (int b=0;b<12;++b) {
            const float hi=std::max(power[b],obs[b]);
            const float lo=std::min(power[b],obs[b]);
            const float r=std::max(noise,hi)/std::max(noise,lo);
            lambda[b]=.75f;  // same retained power as S5-E reset
            if (!first && r>=2.5f && hi>3.f*noise)
                direction[b]=obs[b]>power[b] ? 1 : -1;
        }
        for (int b=0;b<12;++b) {
            const int d=direction[b];
            const bool adjacent=(b>0 && direction[b-1]==d) || (b<11 && direction[b+1]==d);
            alarm[b]=adjacent ? float(d) : 0.f;
            if (first || alarm[b]!=0) lambda[b]=0;
            if (first && prior && s8a::consistent_power(power[b],obs[b],noise))
                lambda[b]=.50f;
            next[b]=lambda[b]*power[b]+(1.f-lambda[b])*obs[b];
            extra[24+b]=next[b];
        }
    }

    int process(float *llr,float *out) {
        float *obs=out+SF_CHANNEL,*w=obs+12;
        float next[12],nu[12];
        bool dirty=false;
        for (int b=0;b<12;++b) {
            double e=0;
            for (int k=1;k<12;k+=2) e+=std::norm(D(get(raw,12*b+k)));
            obs[b]=float(e/6.);
        }
        if (!valid(obs,12)) return SF_NUMERIC;
        update(obs,out+TR_TRACE+12,next);
        for (int b=0;b<12;++b) {
            nu[b]=noise+std::max(0.f,next[b]-1.5f*noise);
            w[b]=noise/nu[b];
            dirty|=w[b]<1;
        }
        if (!valid(obs,24) || !valid(next,12) || !valid(nu,12)) return SF_NUMERIC;
        C h[432];
        for (int j=0;j<432;++j) h[j]=get(raw+SF_GRID,j);
        if (dirty) repair(h,w);
        float angle=0,coherence=0;
        if (!first) {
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
        float seq[64];
        const float candidate=angle;
        angle=decide(h,w,coherence,candidate,seq,out+TR_TRACE);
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
        if (!valid(out,RG_TRACE) || !valid(llr,SF_LLR)) return SF_NUMERIC;
        std::copy_n(next,12,power);
        std::copy_n(w,12,last_weight);
        std::copy_n(h,144,last);
        std::copy_n(seq,64,history);
        last_angle=candidate;
        first=false;
        prior=false;
        return 0;
    }
};

rg_context *rg_create(const float *w,size_t n,float noise,int method,const float *model,size_t count) {
    if (n!=TR_WEIGHTS || !aligned(w) || !valid(w,n) ||
        method<RG_BYPASS || method>RG_GATED) return nullptr;
    if (neural(method)) {
        if (!aligned(model) || count!=RG_MODEL || !valid(model,count) ||
            model[592]<0 || model[592]>1 || model[593]<0 || model[593]>1) return nullptr;
        for (int i=0;i<592;++i) if (std::abs(model[i])>100.f) return nullptr;
    } else if (model || count) return nullptr;
    try {
        auto c=std::make_unique<rg_context>();
        c->sf.reset(sf_create(w,SF_WEIGHTS,noise));
        if (!c->sf) return nullptr;
        c->method=method;
        if (model) std::copy_n(model,RG_MODEL,c->model);
        c->noise=noise;
        std::copy_n(w,n,c->coeff);
        return c.release();
    } catch (...) { return nullptr; }
}
void rg_destroy(rg_context *c) { delete c; }
void rg_reset(rg_context *c) { if (c) c->first=true; }

int rg_run(rg_context *c,const float *iq,size_t n,float *llr,size_t out,float *trace,size_t tn) {
    if (!c || n!=SF_IQ || out!=SF_LLR || tn!=RG_TRACE ||
        !aligned(iq) || !aligned(llr) || !aligned(trace) ||
        clash(iq,n,llr,out) || clash(iq,n,trace,tn) || clash(llr,out,trace,tn)) return SF_INVALID;
    const int err=sf_run(c->sf.get(),iq,n,0,llr,out,c->raw,SF_GRID+SF_CHANNEL);
    return err ? err : c->process(llr,trace);
}


void s8a_sf_noise(sf_context *,float);
bool s8a_noise(rg_context *c,float v) {
    if (!c || !std::isfinite(v) || v<=0.f) return false;
    c->noise=v;
    s8a_sf_noise(c->sf.get(),v);
    return true;
}

void s8a3_set(sf_context *,double,double);
void s8a3_clock(rg_context *g,double shift,double rate) {
    s8a3_set(g->sf.get(),shift,rate);
}

void s8a4_prior(rg_context *g,bool allow) { g->prior=allow && g->first; }
