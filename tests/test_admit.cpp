// Standalone C++17 smoke test. Hand-made inputs, no weights, UHD or IQ files.
#include "airan/admit.hpp"
#include <cassert>
#include <cstdio>
#include <limits>

// Exercise the packed upper triangle and the standardized input limit.
static void quadratic() {
    float x[26]{}, w[admit::W]{};
    std::fill(w+28,w+54,1.f);
    w[0]=3;
    w[54]=1;            // bias
    w[55]=2;            // z0
    w[55+26]=3;         // z0 squared
    w[55+26+1]=4;       // z0 * z1
    w[55+26+350]=5;     // z25 squared
    assert(admit::valid(w));
    x[0]=2; x[1]=-1; x[25]=1;
    assert(admit::score(x,w,1)==14);
    x[0]=9;             // clipped to 5
    assert(admit::score(x,w,1)==71);
    w[28]=0;
    assert(!admit::valid(w));
}

int main() {
    quadratic();
    float x[26]{},w[admit::W]{};
    std::fill(w+28,w+54,1.f);
    w[0]=1;
    for (int action=0;action<4;++action) {
        float *cell=w+54+80*action;
        cell[0]=13; cell[1]=25;
        for (int i=0;i<7;++i) cell[2+i]=cell[9+i]=float(i+1);
        cell[16+8*1+2]=.125f;
    }
    assert(admit::valid(w));
    x[13]=1; x[25]=2;
    assert(admit::score(x,w,3)==.125f);
    admit::Budget ledger{};
    assert(ledger.offer(0,admit::score(x,w,3),.125f));
    ledger.commit();
    assert(!ledger.offer(1,.25f,.125f)); // no advance credit
    assert(!ledger.offer(8,.124f,.125f));
    assert(ledger.offer(9,.125f,.125f));
    ledger.commit();
    assert(ledger.n==2 && ledger.used==228);
    ledger={};
    for (int i=0;i<324;++i)
        if (ledger.offer(i,1.f,.5f)) ledger.commit();
    assert(ledger.n==7 && ledger.used==1418);
    ledger={};
    for (int i=0;i<324;i+=26) if (ledger.offer(i,1.f,.5f)) ledger.commit();
    assert(ledger.n==12 && ledger.used==1346);
    assert(admit::fixed_wait(68,true)==499000 && admit::fixed_wait(68,false)==402000);
    assert(admit::fixed_wait(69,true)==0 && admit::fixed_wait(40,false)==350000);
    assert(admit::fixed_wait(67,false)==1350000);
    w[54]=26; assert(!admit::valid(w));
    w[54]=13;w[57]=.5f;assert(!admit::valid(w));
    w[0]=4;w[54]=24;w[55+27*24]=1;assert(admit::valid(w));
    w[55+27*24]=5;assert(!admit::valid(w));
    w[54]=-5;assert(!admit::valid(w));
    w[0]=2;w[54]=0;
    assert(admit::valid(w));
    w[1023]=std::numeric_limits<float>::quiet_NaN();assert(!admit::valid(w));
    std::puts("PASS equal threshold, no advance, reset, 7/12 retries, clock recovery, guards");
}
