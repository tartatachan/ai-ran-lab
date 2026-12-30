#include "gain.hpp"
#include "airan/short_front.h"

namespace loop5 {
bool Policy::prepare(const loop3::State& state,const rg_context *ctx,const sb_context *decoder,
                     float *llr,const float *tr,Event& v) const {
    std::array<float,SF_LLR> first;
    std::copy_n(llr,SF_LLR,first.begin());
    auto& e=v.base.e;
    if (!parent.prepare(state,ctx,decoder,llr,tr,v.base)) return false;
    v.request=int32_t(e.action);
    // For a previous abstention, expose the highest admissible alternative from Full.
    // Neither preparing it nor predicting its utility runs the second decoder.
    if (!e.action) {
        auto proposal=state;
        proposal.model=ungated.data();
        if (!proposal.prepare(ctx,decoder,llr,tr,e)) return false;
    }
    if (e.action<1 || e.action>4) return false;
    auto* x=v.feature;
    x[e.action-1]=1.f;
    x[4]=std::abs(v.base.candidate);
    x[5]=e.score;
    double difference=0,changed=0,weak=0,magnitude=0;
    for (int k=0;k<SF_LLR;++k) {
        const float y=llr[k];
        difference+=std::min(20.f,std::abs(y-first[k]));
        changed+=(y<0)!=(first[k]<0);
        weak+=std::abs(y)<1.f;
        magnitude+=std::min(20.f,std::abs(y));
    }
    x[6]=float(difference/SF_LLR); x[7]=float(changed/SF_LLR);
    x[8]=float(weak/SF_LLR); x[9]=float(magnitude/SF_LLR);
    if (observe_all) return true;
    if (!predict(model,v)) return false;
    if (v.rejected) e.action=0;
    v.base.need=history.need(v.us);
    return true;
}
}
