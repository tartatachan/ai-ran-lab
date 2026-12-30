/* AI-RAN Lab S4-B, host-only, one owner per short-grant context.
 * All lengths count scalars. Arrays must be aligned and disjoint. Times in ns
 * use the same monotonic clock as the replay. Discard outputs on error. */
#ifndef AIRAN_SHORT_STAGE_H
#define AIRAN_SHORT_STAGE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { SB_GRID=40*24*2*43, SB_WEIGHTS=339, SB_PLAIN=0, SB_LATE=1, SB_EARLY=2 };
typedef struct sb_context sb_context;
typedef struct sb_trace {
    int64_t entry, checkpoint, decision_ns, stats_ns;
    int64_t armed, u, v, inferred, switched, nms, bp, tests, rejected, stopped, failed, safe;
    double lo, hi, p[3], score;
} sb_trace;
/* Graph and model parameters are copied once. Missing model or grid forces
 * ordinary protection. Invalid supplied buffers are rejected at open. */
sb_context *sb_open(const int32_t *ptr,size_t nr,const int32_t *cols,size_t ne,
                    const float *grid,size_t ng,const float *model,size_t nw,
                    float factor,int gate_lo_us,int gate_hi_us,size_t trace_size);
void sb_destroy(sb_context *);
void sb_reset(sb_context *);
int sb_decode(sb_context *,const float *llr,size_t n,float *word,size_t nword,
              int64_t target,int64_t arrival,int64_t start,int direct,int mode,sb_trace *);
int sb_finish(sb_context *,int64_t ready);
int sb_window(int64_t left,int64_t low,int64_t high);
int sb_predict(const float *model,size_t nw,const float *x,size_t nx,float *p,size_t np);
#ifdef __cplusplus
}
#endif
#endif
