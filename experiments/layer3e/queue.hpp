// AI-RAN Lab, internal 3E. Predictions in timely, unique transport blocks.
#pragma once
#include "value.hpp"

namespace e3 {
using b3::T;
constexpr int net=9, size=2*d3::dense+2;
// Only unpaced diagnostic calls can use an artificial clock. These IDs are not 3D probes.
inline bool sim(int code) {return code>=10;}
inline int arm(int code) {return code%10;}
inline int profile(int code) {return code/10-1;}
inline bool allowed(int code,bool paced) {
    if(sim(code)) return !paced && profile(code)<=5 &&
        (arm(code)==c3::Joint || arm(code)==d3::net || arm(code)==net);
    return code==1 || code==c3::Table || code==c3::Joint || code==d3::net || code==net;
}
inline T time_policy(int code) {
    constexpr T ticks[]={2000,0,20000,100000,2000,2000};
    return ticks[profile(code)];
}
inline T primary(int code,bool failed) {
    // Modeled completion includes 338 us for obtaining the IQ prefix.
    const T cost=failed ? 485000 : 390000;
    return profile(code)==5 ? 338000+(cost-338000)/2 : cost;
}
inline T remedy(int code,int route) {
    return (route>=8 ? 34000 : 110000)/(profile(code)==4 ? 2 : 1);
}
inline bool valid(const float* w) {
    for(int i=0;i<size;i++)
        if(!std::isfinite(w[i]) || std::abs(w[i])>1.e5f) return false;
    return w[size-2]>=0 && w[size-2]<=1 && w[size-1]>=.5 && w[size-1]<=2;
}

struct Pairs { float local,radio,diff; };
struct Estimate { Pairs mean,bound; };
inline Estimate estimate(const float *x,const float *code) {
    // The two MLPs immediately follow the full 3D policy in the same checked array.
    // Its 144 lookup entries are unused by dense inference.
    const auto *w=code+d3::size;
    float p[2][3]{},avg[3],width[3];
    for(int j=0;j<2;++j)
        d3::predict(x,w+j*d3::dense-3*d3::cells,false,p[j]);
    for(int k=0;k<3;++k) {
        avg[k]=.5f*(p[0][k]+p[1][k]);
        width[k]=w[size-2]+w[size-1]*(.5f*std::abs(p[0][k]-p[1][k]));
    }
    return {{avg[0],avg[1],avg[2]},{width[0],width[1],width[2]}};
}
// Require an outright win over every other feasible action. Zero means keep 3C.
inline int vote(const Estimate& e,bool cpu,bool rf,bool compound) {
    const auto& a=e.mean;
    const auto& b=e.bound;
    if(compound || !(cpu||rf)) return 0;
    if(cpu && a.local>b.local && (!rf || a.diff>b.diff)) return c3::Local;
    if(rf && a.radio>b.radio && (!cpu || a.diff< -b.diff)) return c3::Request;
    if((!cpu || a.local< -b.local) && (!rf || a.radio< -b.radio)) return c3::New;
    return 0;
}
inline bool apply(a3::Data& d,b3::Slot& s,T t,bool full,int id,const float* x,
                  const float* w,T slack,T need) {
    if(arm(id)!=net) return d3::apply(d,s,t,full,arm(id),x,w,slack,need);
    if(!c3::apply(d,s,t,full,c3::Joint,x,w,slack,need)) return false;
    const T age=t-s.birth;
    const bool cpu=d3::can_compute(d,slack,need),rf=d3::can_request(d,age,slack);
    // No feasible alternative or a protected compound action: avoid both networks.
    if(!(cpu||rf) || (d.accept && s.request)) return true;
    const float more[]={s.local,s.chase,s.loss,float(full),float(age),
        float(c3::shifted(t,age,full)),float(full ? 11 : (7-t%10+9)%10+1),
        d.pressure,float(slack)/1.e6f,float(d.balance-a3::reserve)/1.e6f,
        float(d.lock+slack-a3::deadline)/1.e6f,float(need)/1.e6f,float(s.round()),float(d.remaining)};
    static_assert(sizeof(more)/sizeof(float)==d3::dims-16);
    float z[d3::dims];
    std::copy_n(x,16,z);
    std::copy_n(more,d3::dims-16,z+16);
    const auto v=estimate(z,w+c3::size);
    if(!std::isfinite(v.mean.local) || !std::isfinite(v.mean.radio) ||
       !std::isfinite(v.mean.diff)) return false;
    s.local_delta=v.mean.local; s.radio_delta=v.mean.radio; s.new_q=v.mean.diff;
    const int decision=vote(v,cpu,rf,false);
    if(decision) {
        s.decision=decision;
        d.accept=decision==c3::Local;
        s.request=decision==c3::Request;
    }
    return true;
}
} // namespace e3
