/* AI-RAN Lab S5. One owner and one contiguous grant stream per context.
 * Counts in float32 scalars. Complex buffers alternate real/imaginary.
 * On error discard output. No history commit on failure. Reset on a gap. */
#ifndef AIRAN_TRACK_H
#define AIRAN_TRACK_H
#include "airan/short_front.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { TR_FIXED, TR_SELECT, TR_INSTANT, TR_ADAPT, TR_PREDICT };
/* S4 weight pack followed by left(pilot) [72,12]. Output trace is
 * channel [3,144], observed powers [12], applied weights [12],
 * normalized coherence, applied rotation in radians per 1 ms. */
enum { TR_WEIGHTS=SF_WEIGHTS+2*72*12, TR_TRACE=SF_CHANNEL+26 };
typedef struct tr_context tr_context;
tr_context *tr_create(const float *weights,size_t n,float noise,int method);
void tr_destroy(tr_context *ctx);
void tr_reset(tr_context *ctx);
int tr_run(tr_context *ctx,const float *iq,size_t n,float *llr,size_t out,
           float *trace,size_t trace_n);
#ifdef __cplusplus
}
#endif
#endif
