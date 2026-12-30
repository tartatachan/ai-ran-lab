// AI-RAN Lab, deterministic fixed-point-in-time example. No data, model or RF backend.
#include "value.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace d3;
    a3::Data d{};
    d.remaining=1;
    d.lock=500000;
    d.balance=250000;
    assert(can_compute(d,250000,175000) && !can_compute(d,174999,175000));
    assert(!can_request(d,2,500000) && can_request(d,2,500001));
    const int cpu=choose(.23f,.15f,.05f,.05f,true,true);
    const int rf=choose(.23f,.30f,.05f,.05f,true,true);
    const int next=choose(-.02f,-.05f,0,0,true,true);
    assert(cpu==c3::Local && rf==c3::Request && next==c3::New);
    assert(choose(.4f,.2f,0,0,false,true)==c3::Request);
    assert(choose(.4f,.2f,0,0,false,false)==c3::New);
    assert(choose(.1f,.05f,.1f,.05f,true,true)==c3::New);
    assert(load(67,true,0)==1350000 && load(68,true,1800000)==462000);
    float x[dims]{},w[size]{},y[3]{};
    w[3*cells+dense-3]=4;
    w[3*cells+dense-2]=.25f;
    w[3*cells+dense-1]=.50f;
    assert(valid(w));
    predict(x,w,false,y);
    assert(y[0]==4 && y[1]==.25f && y[2]==.50f);
    w[size-1]=-1;
    assert(!valid(w));
    std::cout<<"actions="<<cpu<<","<<rf<<","<<next<<" local="<<y[0]+y[1]
             <<" retry="<<y[0]+y[2]<<" new="<<y[0]<<"\n";
}
