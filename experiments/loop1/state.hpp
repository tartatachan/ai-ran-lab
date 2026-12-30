// AI-RAN Lab. One owner per offline stream. No channel or payload truth.
#pragma once
#include <complex>
#include <cstddef>
#include <cstdint>

struct rg_context;
namespace loop1 {
using Z = std::complex<float>;
struct Evidence {
    int64_t source=-1, update_ns=0;
    float rho=0, blend=0, residual=0, applied_angle=0;
};
static_assert(sizeof(Evidence)==32);
inline float trust(float rho) {
    return rho>.8f ? (rho<1.f ? 2.5f*(rho-.8f) : .5f) : 0.f;
}
}
