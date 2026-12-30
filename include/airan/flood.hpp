#pragma once
#include <stddef.h>
#include <stdint.h>

// FP32 flooding sum-product, BG2 RV0 profiles of Bench 09. Disjoint buffers.
// CSR of size 5480 x 7720 or 664 x 1024. state = raw posteriors then c2v in CSR edge order.
// On first call copy the clipped channel into posteriors and zero all c2v.
// Keep channel immutable across segments. Positive for 0. Negative on error.
extern "C" int airan_flood_v1(const int32_t *ptr, size_t np, const int32_t *col,
                              size_t nc, const float *channel, size_t nv,
                              float *state, size_t ns, int rounds);

// CSR row order for the 4-symbol grant. Same ownership rules as above.
extern "C" int airan_short_nms_v1(const int32_t *ptr, size_t np, const int32_t *col,
                                  size_t nc, float *state, size_t ns, int rounds, float factor);
