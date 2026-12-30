/* S5-E. One owner per context; disjoint float32 buffers. No history on error.
 * Feed one contiguous 1 ms stream; reset after discontinuity. */
#ifndef AIRAN_MEMORY_H
#define AIRAN_MEMORY_H
#include "airan/track.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { ME_BENEFIT=0, ME_DYNAMIC, ME_RESET, ME_PLAIN, ME_MEMORY, ME_COMBINED,
       ME_MODEL=594, ME_TRACE=TR_TRACE+48 };
/* Same S5 pack. Temporal model = conv kernel[12,8,3], bias[12],
 * dense[4,72], bias[4], min confidence and min utility. Only benefit
 * and combined take a model (confidence unused), other methods expect NULL/0.
 * Trace appends 8 features, candidate radians, reserved zero, score, decision,
 * 12 old-power factors, 12 signed resets, 12 filtered powers. */
typedef struct me_context me_context;
me_context *me_create(const float *weights,size_t n,float noise,int method,
                      const float *model,size_t count);
void me_destroy(me_context *ctx);
void me_reset(me_context *ctx);
int me_run(me_context *ctx,const float *iq,size_t n,float *llr,size_t out,
           float *trace,size_t trace_n);
#ifdef __cplusplus
}
#endif
#endif
