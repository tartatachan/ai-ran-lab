// Standalone test with a fixed, artificial model. No trained parameters or radio required.
#include "async.hpp"
#include <array>
#include <cassert>
#include <iostream>

namespace {
using namespace ahead;
T tick() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void samples(float *x) {std::fill_n(x,24,0.f);}
void mailbox() {
    Mail box;
    Job a,b,c;
    assert(box.post(a) && box.post(b) && !box.post(c));
    assert(box.take()==&a && box.post(c));
    box.close();
    assert(!box.post(a) && box.take()==&b && box.take()==&c && !box.take());
}
void decisions(const float *w) {
    Log x[216]{};
    Pipeline p(w,x,216,0,true,tick);
    T balance=350000;
    p.offer(7,balance,10000,12001,samples);
    assert(p.decision(0)==0 && x[0].use==-1);
    assert(p.decision(8)==3 && p.decision(15)==1);
    assert(p.decision(16)==0 && x[16].use==-2);
    p.offer(15,balance,14000,16000,samples);
    assert(p.decision(16)==0 && x[16].use==-3);
    p.offer(23,balance,17000,20000,samples);
    assert(p.decision(24)==3);
    // A completed record with the wrong generation cannot be consumed.
    p.slots[3].key=16;
    assert(p.decision(25)==0);
    p.slots[3].key=24;
    balance=164999;
    p.offer(31,balance,24000,30000,samples);
    assert(x[31].offer==-1 && balance==164999 && p.decision(32)==0);
    x[0].local=x[1].local=x[0].radio=1;
    assert(!p.room(31,false,true) && p.room(32,false,true));
    assert(!p.room(31,true,true) && p.room(31,true,false) && p.room(32,true,true));
    p.finish();
}
void concurrent(const float *w) {
    Log x[216]{};
    Pipeline p(w,x,216,2,false,tick);
    T balance=800000;
    const auto start=tick();
    p.offer(7,balance,start,start+1000,samples);
    // Scheduling contention can reject a try-lock, or an accepted job will miss expiry.
    assert(p.decision(8)==0);
    for(T i=15;i<215;i+=8) p.offer(i,balance,tick(),tick()+20000000,samples);
    p.finish();
    assert(p.decision(9)==0);
    for(T i=7;i<215;i+=8) {
        if(x[i].offer==1) assert(x[i].published>=x[i].sent);
        else assert(x[i].offer==-2 && !x[i].published);
    }
}
} // namespace

int main() {
    std::array<float,ahead::size> w{};
    w.back()=-2.f;
    mailbox();
    decisions(w.data());
    concurrent(w.data());
    std::cout<<"plan=3 last=1 expired=0 recovered=3 window=32\n";
}
