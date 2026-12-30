// AI-RAN Lab. Internal, single-stream S8-C experiment. No public ABI change.
#pragma once
#include "airan/s7.hpp"
#include <cstdint>

namespace s8c {
enum Kind : int64_t { Fixed, Adaptive, CNN, Transformer, Hybrid };

constexpr size_t parameters(int64_t k) {
    return k==CNN ? size_t(s7::cnn) : k==Transformer ? size_t(s7::transformer)
           : k==Hybrid ? size_t(RG_MODEL) : 0;
}

struct Front {
    Kind kind = Fixed;
    const float *weights = nullptr;
    rg_context *create(const float *coeff, float noise, const float *model, size_t bytes);
    int run(rg_context *ctx, const float *iq, float *llr, float *trace) const;
};

// Extract the compensated FFT grid without executing the conventional estimator.
bool grid(sf_context *, const float *iq, float *out);
} // namespace s8c
