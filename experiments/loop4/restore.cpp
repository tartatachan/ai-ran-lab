// Use the original per-RB noise, pre-rotation channel and equalizer constants.
// The primary decoder, its history and the frozen policy remain in Loop 3.
#include "control.hpp"
#include "../loop3/flow.cpp"

namespace loop4 {
bool Control::prepare(const loop3::State& state,const rg_context *ctx,const sb_context *decoder,
                      float *llr,const float *tr,Extended& v) const {
    if (!state.prepare(ctx,decoder,llr,tr,v.e)) return false;
    v.original=int32_t(v.e.action);
    if (!(options & phase) || !offer(v)) return true;
    // No rotation was applied on this branch. tr retains all 432 repaired coefficients.
    // Ignore any temporary LLRs produced by the first policy. At most one retry is decoded.
    using Z=loop1::Z;
    const float *var=ctx->coeff+SF_WEIGHTS-864;
    for (int s=0;s<3;++s) {
        const Z rot=std::polar(1.f,v.candidate*(548.f*(s+1)/7680.f));
        for (int k=0;k<144;++k) {
            const int j=s*144+k, rb=k/12;
            const Z a=get(tr,j)*rot;
            const float nu=ctx->noise+std::max(0.f,ctx->power[rb]-1.5f*ctx->noise);
            const Z z=ctx->last_weight[rb]==0 ? Z{} :
                (-2.f*std::sqrt(2.f)*std::conj(a))*get(ctx->raw,144+j)/(nu+var[j]);
            llr[2*j]=z.real(); llr[2*j+1]=z.imag();
        }
    }
    v.e.chosen=v.e.action=restore;
    return ::valid(llr,SF_LLR);
}
}
