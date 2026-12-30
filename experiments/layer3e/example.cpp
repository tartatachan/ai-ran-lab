// Standalone internal 3E example. Numeric values exercise control logic only.
#include "queue.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace e3;
    float model[d3::size+size]{},x[d3::dims]{};
    auto w=model+d3::size;
    for(int j=1;j<=2;++j) {
        w[j*d3::dense-3]=.25f;
        w[j*d3::dense-2]=.05f;
        w[j*d3::dense-1]=.2f;
    }
    w[size-2]=.05f; w[size-1]=1;
    assert(valid(w));
    const auto pred=estimate(x,model);
    int local=vote(pred,true,true,false);
    int harq=vote({{.1f,.4f,-.3f},pred.bound},true,true,false);
    int fresh=vote({{-.1f,-.4f,.3f},pred.bound},true,true,false);
    assert(local==1 && harq==2 && fresh==3);
    assert(!vote(pred,false,true,false));  // equal to threshold
    assert(!vote(pred,true,true,true));   // compound plan
    assert(!vote(pred,false,false,false));
    assert(!vote({{.2f,-.3f,-.1f},pred.bound},true,true,false)); // cycle
    w[d3::dense-3]=-.15f;
    int defer=vote(estimate(x,model),true,true,false);
    assert(!defer);
    w[7]=std::numeric_limits<float>::infinity();
    assert(!valid(w));
    assert(!allowed(19,true) && allowed(19,false) && !allowed(7,false));
    assert(time_policy(29)==0 && time_policy(49)==100000);
    assert(remedy(59,9)==17000 && primary(69,true)==411500);
    std::cout<<"actions="<<local<<","<<harq<<","<<fresh<<" defer="<<defer<<"\n";
}
