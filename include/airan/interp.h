/* AI-RAN Lab, version 1. Origin and distribution status in THIRD_PARTY.md. */
#ifndef AIRAN_INTERP_H
#define AIRAN_INTERP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { float re, im; } airan_cf32;

enum airan_status {
    AIRAN_OK = 0,
    AIRAN_BAD_POINTER = 1,
    AIRAN_BAD_LENGTH = 2,
    AIRAN_OVERLAP = 3,
    AIRAN_NONFINITE = 4
};

/* One antenna, one Type 1 DM-RS symbol, port 0, contiguous allocation.
 * z contains 6 LS values per PRB in increasing frequency, starting at RE 0.
 * h receives exactly 2 * n complex values. Arrays must not overlap.
 * On error h is unchanged. No allocation or shared mutable state. */
int airan_interp_f32_v1(const airan_cf32 *z, size_t n,
                        airan_cf32 *h, size_t h_count);

#ifdef __cplusplus
}
#endif
#endif
