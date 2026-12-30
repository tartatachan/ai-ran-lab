// Separate experiment build. The parent synchronizer, phase gate and primary LDPC are unchanged.
#include "policy.hpp"
#include "../../src/phy/s8c_front.cpp"

namespace loop3 {
using Z=loop1::Z;
void State::save(const rg_context* ctx,const float *tr,float angle) {
    const Z unrotate=std::polar(1.f,-angle*(548.f/7680.f));
    for (int k=0;k<144;++k) anchor[k]=unrotate*get(tr,k);
    std::copy_n(ctx->last_weight,12,weight);
    source=index;
}
bool State::prepare(const rg_context *ctx,const sb_context *decoder,float *llr,const float *tr,Evidence& e) const {
    float *x=e.x;
    D cross{};
    if (source>=0) {
        if (source+1!=index) return false;
        e.source=source; x[0]=1;
        double a=0,b=0;
        for (int k=0;k<144;++k) {
            const double w=double(weight[k/12])*ctx->last_weight[k/12];
            const D h=ctx->last[k],old=anchor[k];
            cross+=w*h*std::conj(old);
            a+=w*std::norm(h); b+=w*std::norm(old);
        }
        if (a*b>1e-16) x[1]=float(std::min(1.,std::abs(cross)/std::sqrt(a*b)));
    }
    if (mode!=HP) {
        const float *features=tr+TR_TRACE;
        x[2]=features[0]; x[3]=std::abs(e.angle); x[4]=features[10];
        x[5]=features[4]; x[6]=features[5]; x[7]=features[6]; x[8]=ctx->noise;
        double weak=0,mean=0,small=0;
        for (int i=0;i<SF_LLR;++i) {
            const float a=std::abs(llr[i]);
            weak+=a<1.f; mean+=std::min(20.f,a); small+=a<.2f;
        }
        x[9]=float(weak/SF_LLR); x[10]=float(mean/SF_LLR); x[11]=float(small/SF_LLR);
        if (mode!=Front) decoder_observation(decoder,x+12);
    }
    if (!::valid(x,F)) return false;
    choose(e,mode,model);
    if (!e.action) return true;
    if (!allowed(e.action,e)) return false;
    if (e.action==Scale) {
        for (int i=0;i<SF_LLR;++i) llr[i]*=.6f;
        return true;
    }
    Z delta[144]{};
    if (e.action==Prior) {
        const Z rot=Z(cross/std::abs(cross));
        for (int k=0;k<144;++k) delta[k]=gain(x[1])*(rot*anchor[k]-ctx->last[k]);
    }
    const float *var=ctx->coeff+SF_WEIGHTS-864;
    for (int s=0;s<3;++s) {
        const Z phase=std::polar(1.f,e.angle*(548.f*(s+1)/7680.f));
        for (int k=0;k<144;++k) {
            const int j=s*144+k;
            const Z h=e.action==Undo ? get(tr,j)*std::conj(phase) : get(tr,j)+phase*delta[k];
            const float nu=ctx->noise+std::max(0.f,ctx->power[k/12]-1.5f*ctx->noise);
            const Z z=(-2.f*std::sqrt(2.f)*std::conj(h))*get(ctx->raw,144+j)/(nu+var[j]);
            llr[2*j]=z.real(); llr[2*j+1]=z.imag();
        }
    }
    return ::valid(llr,SF_LLR);
}
}
