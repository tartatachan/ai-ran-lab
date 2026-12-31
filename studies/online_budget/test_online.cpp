// AI-RAN Lab. CPU-only executable example, no IQ, model files or device.
#include "online.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <thread>

namespace {
template<class F> void expect_error(F f,int code) {
    try { f(); } catch (int n) { assert(n==code); return; }
    assert(false);
}
void exercise() {
    const online::Scale table{};  // a score of 1 always clears a nonzero target
    online::Controller a;
    expect_error([&] { a.commit(); },-92);
    assert(a.offer(0,1,table));  // late result, do not commit
    assert(a.count()==0 && a.used()==2);
    assert(a.offer(1,1,table));
    a.commit();
    assert(a.count()==1 && a.used()==114);
    expect_error([&] { a.commit(); },-92);
    expect_error([&] { a.offer(1,1,table); },-91);
    expect_error([&] { a.offer(324,1,table); },-91);
    expect_error([&] { a.offer(2,NAN,table); },-91);
    // Another attractive candidate cannot borrow future credit.
    assert(!a.offer(2,1,table));
    expect_error([&] { a.commit(); },-92);
    a={};
    for (int j=0;j<324;j++) {
        if (a.offer(j,1,table)) a.commit();
        assert(a.used()==(j+1)*2+a.count()*110);
        assert(350+4*(j+1)-a.used()>=155 && a.count()<=12);
    }
    assert(a.count()==7);
    a={};
    for (int j=0;j<13;j++) if (a.offer(j*26,1,table)) a.commit();
    assert(a.count()==12);
    a={};
    assert(a.offer(323,-1,table));
    assert(online::demand(0,0,0).band<0 && online::demand(324,1,0).fraction==512);
    assert(online::demand(320,20,12).fraction==0);
    assert(online::demand(24,1,0).band==1 && online::demand(24,7,0).band==2);
    assert(online::demand(25,1,0).band==0);
}
}
int main() {
    std::thread other(exercise);
    exercise();
    other.join();
    const auto x=online::demand(162,30,5);
    std::printf("slot 162, failures 30, retries 5, expected future %d, quota %d, share %d/512\n",
                x.remaining,x.quota,x.fraction);
    std::puts("PASS credit, deadline cancellation, reset, limits and independent streams");
}
