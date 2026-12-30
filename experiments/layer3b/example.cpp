// AI-RAN Lab. Standalone event and soft-combining tests. No UHD or RF backend.
#include "mac.hpp"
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
    assert(!arrives(3,16,false) && !arrives(13,16,true));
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
    std::cout<<"retry="<<trace[1].birth<<" deferred="<<two.birth<<" combined=3,17,-20,0\n";
}
