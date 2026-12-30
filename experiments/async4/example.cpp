// Hardware-free boundary checks. These are fixtures, never the trained model.
#include "actor.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    std::array<float,852> code{};
    auto *w=code.data();
    std::fill_n(w+49,49,1.f);
    std::fill_n(w+754,34,1.f);
    w[711]=.1f;
    w[715]=1.25f;
    w[719]=.65f;
    for(int i=0;i<9;++i) w[823+i]=.1f*(i+1);
    std::fill_n(w+832,10,.5f);
    w[149]=.15f;w[150]=.3f;
    std::fill_n(w+152,3,.6f);
    assert(a4::valid_actor(w));
    auto high=a4::episode(w,.25f,.25f,false);
    assert(high.drop && high.advantage==1.f);
    assert(!a4::episode(w,0.f,.1f,false).drop);
    assert(!a4::episode(w,.25f,1.f,false).drop);
    w[719]=.59f;
    assert(!a4::episode(w,.25f,.1f,false).drop);
    assert(a4::fresh(10,19,20,10000));
    assert(!a4::fresh(10,20,20,1));
    assert(!a4::fresh(10,9,20,1));
    assert(!a4::fresh(10,19,20,10001));
    assert(!a4::fresh(10,19,20,-1));
    float x[49]{};
    x[26]=.75f;x[34]=.25f;
    auto p=a4::chase(w,x,.25f,false);
    assert(std::abs(p.raw-.75f)<1.e-5f && p.cal==.5f);
    assert(!a4::value(w,x,.5f,true).drop);
    w[147]=.25f;
    auto net=a4::value(w,x,.5f,true);
    assert(net.drop && net.advantage==.25f);
    assert(!a4::value(w,x,.5f,false).drop);
    w[153]=.54f;
    assert(!a4::value(w,x,.5f,true).drop);
    w[153]=.6f;
    x[26]=.93f;
    assert(!a4::value(w,x,.5f,true).drop);
    x[26]=std::numeric_limits<float>::quiet_NaN();
    assert(!a4::value(w,x,.5f,true).drop && !a4::chase(w,x,.25f,false).drop);
    w[834]=1.1f;
    assert(!a4::valid_actor(w));
    w[834]=.5f; w[824]=w[823];
    assert(!a4::valid_actor(w));
    w[824]=.2f; w[50]=0;
    assert(!a4::valid_actor(w));
    w[50]=1; w[851]=x[26];
    assert(!a4::valid_actor(w));
    std::cout<<"episode="<<high.advantage<<" flow="<<net.advantage
             <<" tie=keep late=keep invalid=rejected\n";
}
