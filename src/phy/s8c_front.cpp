// AI-RAN Lab. Five controlled paths, each owning its own channel and alarm state.
#include "s8c_gate.cpp"
#include "airan/s8c.hpp"
#include "s7_network.hpp"

namespace s8c {
rg_context *Front::create(const float *coeff, float noise, const float *model, size_t bytes) {
    if (kind<Fixed || kind>Hybrid || bytes!=parameters(kind)*sizeof(float) ||
        (bytes==0 ? model!=nullptr : !aligned(model))) return nullptr;
    if (kind==Hybrid)
        return rg_create(coeff,TR_WEIGHTS,noise,RG_GATED,model,RG_MODEL);
    for (size_t i=0;i<parameters(kind);++i)
        if (!std::isfinite(model[i]) || std::abs(model[i])>100.f) return nullptr;
    weights=model;
    return rg_create(coeff,TR_WEIGHTS,noise,RG_BYPASS,nullptr,0);
}

// Both pure neural replacements use the same 72 LS pilots and the conventional
// variance table. No learned clock feedback, per-RB LLR reweighting or phase prior.
static bool replace(rg_context *p, const float *iq, float *llr, const float *model, int family) {
    if (!grid(p->sf.get(),iq,p->raw)) return false;
    C pilot[72], estimate[144];
    for (int k=0;k<72;++k) pilot[k]=get(p->raw,2*k)*get(p->coeff,k);
    s7::neural(family,model,pilot,estimate);
    const float *var=p->coeff+SF_WEIGHTS-864;
    for (int j=0;j<432;++j) {
        const C h=estimate[j%144], y=get(p->raw,144+j);
        const float den=var[j]+p->noise;
        constexpr float scale=-2.8284271247461901f;
        llr[2*j]=((scale*h.real())*y.real()+(scale*h.imag())*y.imag())/den;
        llr[2*j+1]=((scale*h.real())*y.imag()-(scale*h.imag())*y.real())/den;
    }
    return valid(llr,SF_LLR);
}

int Front::run(rg_context *p, const float *iq, float *llr, float *trace) const {
    if (kind==Adaptive || kind==Hybrid)
        return rg_run(p,iq,SF_IQ,llr,SF_LLR,trace,RG_TRACE);

    if (kind==Fixed) {
        const int rc=sf_run(p->sf.get(),iq,SF_IQ,0,llr,SF_LLR,p->raw,SF_GRID+SF_CHANNEL);
        if (rc) return rc;
    } else if (!replace(p,iq,llr,weights,kind==CNN ? 1 : 2)) {
        return SF_NUMERIC;
    }
    // The S8-A4 Rule clock only consumes alarms. Keep identical causal observations
    // even on arms that never apply the power estimates to channel or soft bits.
    float obs[12],next[12];
    for (int b=0;b<12;++b) {
        double power=0;
        for (int k=1;k<12;k+=2) power+=std::norm(D(get(p->raw,12*b+k)));
        obs[b]=float(power/6.);
    }
    if (!valid(obs,12)) return SF_NUMERIC;
    std::fill_n(trace+TR_TRACE,48,0.f);
    p->update(obs,trace+TR_TRACE+12,next);
    if (!valid(next,12)) return SF_NUMERIC;
    std::copy_n(next,12,p->power);
    p->first=p->prior=false;
    return 0;
}
} // namespace s8c
