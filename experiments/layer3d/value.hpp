// AI-RAN Lab. Values are numbers of on-time TBs from this decision through grant t+8.
#pragma once
#include "joint.hpp"

namespace d3 {
using b3::T;
constexpr int tab=7, net=8, branch=9, probes=30;
constexpr int dims=30, hidden=20, cells=48, dense=2*dims+dims*hidden+hidden+3*hidden+3;
constexpr int size=cells*3+dense+4;
static_assert(size==891);
inline bool valid(const float* w) {
    for(int i=0;i<size;i++)
        if(!std::isfinite(w[i]) || std::abs(w[i])>1.e5f ||
           (i>=size-4 && (w[i]<0.f || w[i]>1.f))) return false;
    return true;
}
inline bool probe(int id) { return id>=branch; }
inline T load(T i,bool blocked,T prior) {
    T t=i%81;
    T wait=0;
    if(blocked) {
        if(t>=8 && t<24) wait=200000;
        if(t>=40 && t<56) wait=350000;
        if(t==67) wait=1350000;
    }
    return std::max(wait,prior-1000000-338000);
}
inline bool can_request(const a3::Data& d,T age,T slack) {
    return d.remaining && (age<2 || a3::deadline-slack<d.lock);
}
inline bool can_compute(const a3::Data& d,T slack,T need) {
    return slack>=need && d.balance>=a3::reserve+55000;
}

// New sets the common reference. The other two outputs learn paired differences.
inline void predict(const float* x,const float* w,bool table,float* y) {
    if(table) {
        const int service=x[19]>.5f ? 0 : (x[22]<=8.f && x[20]<.5f ? 1 : 2);
        const int q=std::min(3,int(x[15]*4));
        const int h=(x[17]>=.50f)+(x[17]>=.80f)+(x[17]>=.95f);
        const int l=(x[16]>=.02f)+(x[16]>=.06f)+(x[16]>=.15f);
        const int pressure=x[23]>.25f;
        y[0]=w[4*service+q];
        y[1]=w[cells+4*l+2*pressure+(x[25]>=.17f)];
        y[2]=w[2*cells+16*service+4*h+2*pressure+(x[18]>=.10f)];
        return;
    }
    w+=3*cells;
    double h[hidden]{};
    for(int i=0;i<dims;i++) {
        const double z=std::clamp((double(x[i])-w[i])*w[dims+i],-5.,5.);
        for(int j=0;j<hidden;j++) h[j]+=z*w[2*dims+hidden*i+j];
    }
    for(int j=0;j<hidden;j++) h[j]=std::tanh(h[j]+w[2*dims+dims*hidden+j]);
    for(int k=0;k<3;k++) {
        double v=w[dense-3+k];
        for(int j=0;j<hidden;j++) v+=h[j]*w[dense-3-3*hidden+3*j+k];
        y[k]=float(v);
    }
}

inline int choose(float local,float radio,float cm,float rm,bool cpu,bool rf) {
    const float l=cpu ? local-cm : 0.f;
    const float h=rf ? radio-rm : 0.f;
    if(l>0 && l>=h) return c3::Local;
    return h>0 ? c3::Request : c3::New;
}

inline bool apply(a3::Data& d,b3::Slot& s,T t,bool full,int id,const float* x,
                  const float* w,T slack,T need) {
    // 3B and 3C retain their original controller. The probe always follows 3C Joint
    // except at one named decision. All three probe branches share the same prefix.
    const int base=id>=tab ? int(c3::Joint) : id;
    if(!c3::apply(d,s,t,full,base,x,w,slack,need)) return false;
    if(id<tab) return true;
    const T age=t-s.birth;
    const bool cpu=can_compute(d,slack,need),rf=can_request(d,age,slack);
    if(probe(id)) {
        if(t!=(id-branch)/3) return true;
        s.forced=(id-branch)%3+1;
        s.decision=(s.forced==c3::Local && !cpu) || (s.forced==c3::Request && !rf)
                   ? c3::New : s.forced;
    } else {
        const float more[]={s.local,s.chase,s.loss,float(full),float(age),
            float(c3::shifted(t,age,full)),float(full ? 11 : (7-t%10+9)%10+1),
            d.pressure,float(slack)/1.e6f,float(d.balance-a3::reserve)/1.e6f,
            float(d.lock+slack-a3::deadline)/1.e6f,float(need)/1.e6f,float(s.round()),float(d.remaining)};
        static_assert(sizeof(more)/sizeof(float)==dims-16);
        float z[dims];
        std::copy_n(x,16,z);
        std::copy_n(more,dims-16,z+16);
        float y[3]{};
        const auto* value=w+c3::size;
        predict(z,value,id==tab,y);
        for(float v:y) if(!std::isfinite(v)) return false;
        s.new_q=y[0]; s.local_delta=y[1]; s.radio_delta=y[2];
        const auto* margin=value+size-4+2*(id-net+1);
        s.decision=choose(y[1],y[2],margin[0],margin[1],cpu,rf);
    }
    d.accept=s.decision==c3::Local;
    s.request=s.decision==c3::Request;
    return true;
}
} // namespace d3
