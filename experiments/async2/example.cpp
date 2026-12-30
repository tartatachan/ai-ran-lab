// AI-RAN Lab. C++17 standalone policy test with an artificial history.
#include "budget.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace a2;
    // Same arrival pattern, different backlog. A full calendar has no vacancies.
    assert(radio_cap(15,15,true)==2 && radio_cap(15,13,true)==1);
    assert(radio_cap(15,15,false)==6 && radio_cap(15,13,false)==5);
    assert(radio_cap(215,213,false)==1); // No look-ahead beyond the recording.
    assert(cpu_cap(154999,0,0)==2 && cpu_cap(155000,200000,3)==2);
    assert(cpu_cap(395000,0,1)==6 && cpu_cap(395000,150000,1)==5);
    float x[24]={1,1,1,0,0,0,-1,-1, 1,1,1,1};
    assert(backup(x)==3);
    std::fill_n(x,8,-1.f);
    assert(backup(x)==2);
    std::fill_n(x+8,8,0.f);
    assert(!backup(x));
    int p[8]={1,1,1,1,1,1,1,1};
    for(int k=0;k<8;k++) {
        assert(mask(p,k,false,true)==2);
        assert(mask(p,k,true,true)==1);
        assert(limit(200000,k,false)==200000);
    }
    // A 2.5 ms delay misses the first three targets, then recovers.
    int lost=0;
    for(int k=0;k<8;k++) lost+=2500000>=limit(200000,k,true);
    assert(lost==3);
    std::cout<<"rf=2/6 cpu=6/5 expired="<<lost<<" recovered="<<8-lost<<"\n";
}
