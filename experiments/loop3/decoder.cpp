// Inspect the final, already computed primary posterior. No extra iteration.
#include "s6b_stage.cpp"
#include "policy.hpp"
namespace loop3 {
void decoder_observation(const sb_context* c,float* x) {
    x[0]=float(c->syndrome())/664.f;
    double weak=0,mean=0,very=0;
    for (int i=0;i<272;++i) {
        const float a=std::abs(c->state[i]);
        weak+=a<1.f; very+=a<.2f; mean+=std::min(20.f,a);
    }
    x[1]=float(weak/272); x[2]=float(mean/272); x[3]=float(very/272);
}
}
