/* AI-RAN Lab S4. Short SISO grant only. All sizes count native float32 scalars.
 * Complex buffers are interleaved real/imaginary. One context per worker.
 * Coefficients are copied at create. Input, output and optional trace must
 * be disjoint and aligned. Discard outputs on any nonzero return code. */
#ifndef AIRAN_SHORT_FRONT_H
#define AIRAN_SHORT_FRONT_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum {
    SF_IQ=2*2196, SF_LLR=864, SF_GRID=2*576, SF_CHANNEL=2*432,
    /* conj(pilot)/2 [72], right [12,72], left(data) [432,12],
       then two real variances [432] for rank 12 and rank 4. */
    SF_WEIGHTS=2*(72+12*72+432*12)+2*432,
    SF_INVALID=-1, SF_NUMERIC=-2
};
typedef struct sf_context sf_context;
sf_context *sf_create(const float *weights, size_t count, float noise);
void sf_destroy(sf_context *ctx);
/* front = 2*(rank == 4) + (equalizer == block MMSE).
 * trace is either NULL/0 or [grid (4x144), channel (3x144)]. */
int sf_run(sf_context *ctx, const float *iq, size_t n, int front,
           float *llr, size_t out, float *trace, size_t trace_n);
#ifdef __cplusplus
}
#endif
#endif
