// AI-RAN Lab, private offline experiment. Per-stream cost history and frozen 26-12-2 model.
#pragma once
#include "../loop4/control.hpp"
#include <array>
#include <cmath>

namespace loop5 {
constexpr int F=26,K=12,M=2*F+F*K+K+2*K+2+2, W=loop3::W+M;
struct Event {
    loop4::Extended base{};
    float feature[10]{}, probability=0, us=0;
    int32_t request=0, rejected=0;
};
static_assert(sizeof(Event)==224 && M==404);

inline bool valid(const float* w) {
    for (int j=0;j<W;++j) if (!std::isfinite(w[j]) || std::abs(w[j])>1.e6f) return false;
    return w[W-2]>=0 && w[W-1]>=0;
}
inline bool predict(const float* w,Event& v) {
    const float *a=w+2*F,*b=a+F*K,*c=b+K,*d=c+2*K;
    float h[K]{};
    for (int i=0;i<F;++i) {
        const float x=i<16 ? v.base.e.x[i] : v.feature[i-16];
        if (!std::isfinite(x)) return false;
        const float u=std::clamp((x-w[i])*w[F+i],-5.f,5.f);
        for (int j=0;j<K;++j) h[j]+=u*a[i*K+j];
    }
    float p=d[0],cost=d[1];
    for (int j=0;j<K;++j) {
        const float t=std::tanh(h[j]+b[j]);
        p+=t*c[2*j]; cost+=t*c[2*j+1];
    }
    v.probability=1.f/(1.f+std::exp(-std::clamp(p,-30.f,30.f)));
    v.us=std::clamp(100.f*cost,10.f,150.f);
    // Utility = expected correct packets per 100 us of retry work.
    v.rejected=v.probability*100.f < v.us*w[M-2+(v.request==0)];
    return std::isfinite(v.us) && std::isfinite(v.probability);
}

struct Errors {
    std::array<int64_t,32> error{};
    int size=0, next=0;
    void clear() { size=next=0; }
    void observe(int64_t ns,float us) {
        if (ns<=0) return;
        const int64_t forecast=std::llround(double(us)*1000);
        error[next]=std::max<int64_t>(0,std::min(ns,loop2::budget)-forecast);
        next=(next+1)%32;
        if (size<32) ++size;
    }
    int64_t need(float us) const {
        int64_t guard=20000;
        if (size>=4) {
            auto s=error;
            std::sort(s.begin(),s.begin()+size);
            guard=std::max<int64_t>(10000,s[(95*size+99)/100-1]);
        }
        return std::clamp<int64_t>(std::llround(double(us)*1000)+51200+guard,125000,350000);
    }
};
struct Policy {
    loop4::Control parent;
    Errors history;
    const float *model=nullptr;
    std::array<float,loop3::W> ungated{};
    bool observe_all=false;
    void initialize(const float* code,bool shadow) {
        parent.options=loop4::phase|loop4::adaptive;
        observe_all=shadow;
        model=code+loop3::W;
        std::copy_n(code,loop3::W,ungated.begin());
        ungated.back()=-1.e6f;
    }
    bool prepare(const loop3::State&,const rg_context*,const sb_context*,float*,const float*,Event&) const;
};
}
