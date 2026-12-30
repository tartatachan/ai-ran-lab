// Use the frozen, clock-compensated front end with the same FFT normalization.
#include "s8b3_sync.cpp"
#include "airan/s8c.hpp"

bool s8c::grid(sf_context *sf, const float *iq, float *out) {
    if (!finite(iq,SF_IQ)) return false;
    sf->demodulate(iq);
    s8a::compensate(sf->grid,sf->shift,sf->rate);
    for (const auto &v : sf->grid) {
        *out++ = v.r;
        *out++ = v.i;
    }
    return true;
}
