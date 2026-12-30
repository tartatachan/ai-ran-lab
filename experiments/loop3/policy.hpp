// AI-RAN Lab. All decisions are per stream. No truth, profile labels or future state.
#pragma once
#include "../loop2/retry.hpp"
#include <algorithm>
#include <cmath>
struct sb_context;
namespace loop3 {
constexpr int F=16, K=12, W=2*F+F*K+K+3*K+3+1;
enum Mode { H, HP, P, U, C, Rule, Front, Full };
enum Action { Skip, Prior, Undo, Scale };
struct Evidence {
    int64_t primary=0, source=-1, chosen=0, action=0, slack=0, skip_time=0,
            select_ns=0, retry_ns=0, retry_bp=0, write_ns=0;
    float x[F]{}, score=0, angle=0;
};
static_assert(sizeof(Evidence)==152 && W==276);
inline float gain(float rho) {
    if (rho>.8f) return loop1::trust(rho);
    return rho>.6f ? .15f : 0;
}
inline bool allowed(int a,const Evidence& e) {
    if (a==Prior) return e.source>=0 && gain(e.x[1])>0;
    return a==Scale || (a==Undo && e.angle!=0);
}
inline bool valid(const float* w) {
    if (!w) return false;
    for (int i=0;i<W;++i) if (!std::isfinite(w[i]) || std::abs(w[i])>1.e6f) return false;
    return true;
}
// Weight order: center, inverse std, row-major layer 1, bias, layer 2, bias, threshold.
inline void choose(Evidence& e,int mode,const float *w) {
    if (mode==H) return;
    if (mode==HP) {
        if (e.source>=0 && loop1::trust(e.x[1])>0) e.chosen=Prior;
    } else if (mode>=P && mode<=C) {
        if (allowed(mode-1,e)) e.chosen=mode-1;
    } else if (mode==Rule) {
        e.chosen=(allowed(Prior,e) && e.x[1]>.8f) ? Prior :
                 (std::abs(e.angle)>=1.f ? Undo : Scale);
        e.score=-e.x[12]-.01f*e.x[9];
    } else {
        float h[K]{};
        const float *a=w+2*F, *b=a+F*K, *v=b+K, *c=v+K*3;
        for (int i=0;i<F;++i) {
            const float z=std::clamp((e.x[i]-w[i])*w[F+i],-5.f,5.f);
            for (int j=0;j<K;++j) h[j]+=z*a[i*K+j];
        }
        for (int j=0;j<K;++j) h[j]=std::tanh(h[j]+b[j]);
        e.score=-1.e30f;
        for (int r=0;r<3;++r) if (allowed(r+1,e)) {
            float z=c[r];
            for (int j=0;j<K;++j) z+=h[j]*v[j*3+r];
            if (z>e.score) { e.score=z; e.chosen=r+1; }
        }
    }
    if (mode<Rule || e.score>=w[W-1]) e.action=e.chosen;
}
void decoder_observation(const sb_context*,float*);
struct State {
    int mode=0;
    int64_t source=-1,index=0;
    const float *model=nullptr;
    loop1::Z anchor[144]{};
    float weight[12]{};
    void reset() { source=-1; }
    void begin(int64_t i) { index=i; }
    void save(const rg_context*,const float*,float);
    bool prepare(const rg_context*,const sb_context*,float*,const float*,Evidence&) const;
};
}
