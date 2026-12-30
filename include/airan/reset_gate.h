/* S5-F. One owner per context; disjoint float32 buffers. No history on error.
 * Feed one contiguous 1 ms stream; reset after discontinuity. */
#ifndef AIRAN_RESET_GATE_H
#define AIRAN_RESET_GATE_H
#include "airan/track.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { RG_BYPASS=0, RG_GATED=1,
       RG_MODEL=594, RG_TRACE=TR_TRACE+48 };
/* Same S5 pack. Temporal model = conv kernel[12,8,3], bias[12],
 * dense[4,72], bias[4], min confidence and min utility. Only RG_GATED
 * takes the frozen model (confidence unused). RG_BYPASS expects NULL/0.
 * Trace appends 8 features, candidate radians, reserved zero, score, decision,
 * 12 old-power factors, 12 signed resets, 12 filtered powers. */
typedef struct rg_context rg_context;
rg_context *rg_create(const float *weights,size_t n,float noise,int method,
                      const float *model,size_t count);
void rg_destroy(rg_context *ctx);
void rg_reset(rg_context *ctx);
int rg_run(rg_context *ctx,const float *iq,size_t n,float *llr,size_t out,
           float *trace,size_t trace_n);
#ifdef __cplusplus
}
#endif
#endif
