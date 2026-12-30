// AI-RAN Lab. Standalone deterministic admission example. No radio libraries or model files.
#include "context.hpp"
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    using namespace a3;
    float x[16]{}, w[size]{};
    x[1]=100; x[2]=.12f;
    w[2*head]=w[2*head+1]=w[2*head+2]=.1f;
    assert(valid(w));
    State stream{};
    Data d{};
    stream.begin(d,8,RuleB,0,true,false);
    assert(d.pid==0 && d.generation==1 && d.ndi==1 && d.balance==354000);
    d.valid=1; d.remaining=1; d.lock=600000; d.link=.8f;
    auto offer=[&](Data v,int64_t when=500000) {
        assert(choose(v,x,w,deadline-when,150000));
        return v;
    };
    const auto at_risk=offer(d);
    assert(at_risk.risk && !at_risk.accept);
    assert(!offer(d,449999).risk && offer(d,450000).risk);
    assert(offer(d,599999).risk && !offer(d,600000).risk);
    d.arm=RuleA;
    const auto local=offer(d);
    assert(local.accept && !local.risk);
    d.arm=RuleB;
    d.remaining=0;
    const auto last=offer(d);
    assert(last.accept && !last.risk);
    d.pressure=1;
    const auto loaded=offer(d);
    assert(!loaded.accept);
    d.valid=0;
    assert(offer(d).accept && offer(d).price==1.f);
    d.arm=NetB;
    w[head+248]=-5;
    assert(offer(d).accept);
    d.valid=1;
    assert(!offer(d).accept);
    stream.observe(false);
    stream.begin(d,9,NetB,350000,false,false);
    assert(d.link==.4375f && d.pressure==.5f);
    stream.begin(d,10,NetB,0,false,true);
    assert(d.link==.5f && d.pressure==.125f && d.balance==362000);
    stream.begin(d,16,RuleA,0,true,false);
    assert(!d.ndi && !d.pressure && d.balance==354000);
    x[1]=0;
    assert(!choose(d,x,w,1,1));
    w[0]=std::numeric_limits<float>::quiet_NaN();
    assert(!valid(w));
    std::cout << "local=" << local.accept << " risk=" << at_risk.accept
              << " last=" << last.accept << " loaded=" << loaded.accept << '\n';
}
