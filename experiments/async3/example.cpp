// AI-RAN Lab. Deterministic, hardware-independent check of the actual deployment head.
#include "forecast.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    std::array<float,a3value::width> w{};
    std::array<float,24> x{};
    float h[12]{},features[16]{},y[6]{};
    // Constant heads for this test only. Trained coefficients live in the private archive.
    w[844]=.8f; w[845]=1.2f; w[846]=.1f; w[848]=.5f; w[850]=.10f;
    assert(a3value::valid(w.data()));
    a3value::history(x.data(),w.data(),h);
    a3value::readout(h,features,w.data(),y);
    assert(std::abs(y[5]+.30f)<1.e-6f && a3value::reject(y,w.data()));
    std::cout<<"net="<<y[5]<<" duration="<<y[4]*32<<" cancel=1";
    w[845]=.9f;
    a3value::readout(h,features,w.data(),y);
    assert(!a3value::reject(y,w.data()));
    w[845]=std::numeric_limits<float>::quiet_NaN();
    assert(!a3value::valid(w.data()));
    assert(!a3value::coin(7,0.f) && a3value::coin(7,1.f));
    std::cout<<" tie=keep invalid=rejected\n";
}
