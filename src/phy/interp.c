#include "airan/interp.h"
#include <math.h>
#include <stdint.h>
#include <float.h>

_Static_assert(sizeof(airan_cf32) == 8 && sizeof(float) == 4 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "requires packed binary32 IQ");

static float midpoint(float a, float b) {
    /* Widen before adding so that even FLT_MAX + FLT_MAX has a finite mean. */
    return (float)(0.5 * ((double)a + (double)b));
}

int airan_interp_f32_v1(const airan_cf32 *z, size_t n,
                        airan_cf32 *h, size_t h_count) {
    if (!z || !h) return AIRAN_BAD_POINTER;
    if (n == 0 || n > 6 * 275 || n % 6 != 0 || h_count != 2 * n)
        return AIRAN_BAD_LENGTH;

    const uintptr_t src = (uintptr_t)z, dst = (uintptr_t)h;
    if (src <= dst ? dst - src < n * sizeof(*z) : src - dst < h_count * sizeof(*h))
        return AIRAN_OVERLAP;

    for (size_t m = 0; m < n; ++m) {
        if (!isfinite(z[m].re) || !isfinite(z[m].im))
            return AIRAN_NONFINITE;
    }

    /* Continue across PRB boundaries. Only the very last RE has no right pilot. */
    for (size_t m = 0; m + 1 < n; ++m) {
        h[2*m] = z[m];
        h[2*m+1].re = midpoint(z[m].re, z[m+1].re);
        h[2*m+1].im = midpoint(z[m].im, z[m+1].im);
    }
    h[2*n-2] = h[2*n-1] = z[n-1];
    return AIRAN_OK;
}
