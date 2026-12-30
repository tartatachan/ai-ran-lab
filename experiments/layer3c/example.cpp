// AI-RAN Lab. Standalone event and soft-combining tests. No UHD or RF backend.
#include "joint.hpp"
#include <iostream>
#include <cassert>

int main() {
    using namespace b3;
    Slot trace[16]{};
    const T start=12345;
    trace[0]=select(trace,0,16,start,true,Chase);
    assert(trace[0].arrival && trace[0].birth==0 && trace[0].previous<0);
    auto next=[&](){return select(trace,1,16,start,true,Chase);};
    assert(next().birth==1); // unknown feedback
    trace[0].feedback=start+window(0);
    trace[0].ack=0;
    assert(next().birth==1); // equality misses the lock
    ++trace[0].feedback;
    trace[1]=next();
    auto later=select(trace,2,16,start,true,Chase);
    assert(later.birth==0 && later.previous==0 && later.waiting==2);
    trace[0].feedback=start+window(0)-1;
    trace[0].ack=1;
    assert(next().birth==1);
    trace[0].ack=0;
    assert(select(trace,1,16,start,true,Off).birth==1);
    trace[1]=next();
    assert(trace[1].birth==0 && trace[1].previous==0 && trace[1].waiting==1);
    trace[1].feedback=start+period+1;
    trace[1].ack=0;
    auto two=select(trace,2,16,start,true,Chase);
    assert(two.previous==-1 && two.birth==1);
    assert(select(trace,5,16,start,true,Chase).birth!=0);
    assert(!arrives(7,16,false) && arrives(15,16,true) && !arrives(16,16,true));
    a3::Data d{};
    context(d,trace[1],1,Chase);
    assert(!d.remaining && d.pid==0 && d.ndi==0);
    Slot end{}; end.birth=2;
    context(d,end,5,Chase);
    assert(!d.remaining);
    end.birth=10;
    context(d,end,10,Chase);
    assert(d.pid==2 && d.ndi==1 && d.generation==1);
    Soft s;
    float a[width]{},b[width]{};
    a[0]=2.f; a[1]=21.f; a[2]=-16.f; a[3]=-100.f;
    b[0]=1.f; b[1]=-3.f; b[2]=-6.f; b[3]=30.f;
    assert(!s.merge(0,b) && !s.store(-1,a));
    assert(s.store(0,a) && !s.store(0,a));
    assert(!s.merge(8,b) && !s.merge(1,b));
    assert(s.merge(0,b) && b[0]==3.f && b[1]==17.f && b[2]==-20.f && b[3]==0.f);
    assert(s.store(8,a) && !s.store(0,a) && !s.merge(0,b));
    s.finish(0);
    assert(s.merge(8,b));
    s.finish(8);
    assert(!s.merge(8,b));
    a[3]=std::numeric_limits<float>::infinity();
    assert(!s.store(16,a));
    s.reset();
    assert(!s.merge(8,b));
    // Full load displaces a grant. At the first natural gap the price vanishes.
    assert(c3::shifted(6,0,false)==0 && c3::shifted(6,1,false)==3);
    assert(c3::shifted(5,0,false)==1 && c3::shifted(6,0,true)==3);
    d.remaining=1; d.balance=350000; d.threshold=.06f; d.link=.8f; d.lock=500000;
    Slot f{};
    f.birth=6; f.local=.01f; f.chase=.90f; f.loss=.15f;
    c3::choose(d,f,6,true,c3::Joint,600000,140000,100);
    assert(f.decision==c3::New && !f.request);
    c3::choose(d,f,6,false,c3::Joint,600000,140000,100);
    assert(f.decision==c3::Request && f.request);
    f.local=.85f;
    c3::choose(d,f,6,true,c3::Joint,600000,140000,100);
    assert(f.decision==c3::Local);
    d.balance=209999;
    c3::choose(d,f,6,true,c3::Joint,600000,140000,100);
    assert(f.decision==c3::New);
    f.birth=4;
    c3::choose(d,f,6,false,c3::Joint,500000,140000,100);
    assert(!f.request);
    trace[0].request=0;
    assert(next().birth==1);
    std::cout<<"retry="<<trace[1].birth<<" deferred="<<two.birth<<" combined=3,17,-20,0\n";
}
