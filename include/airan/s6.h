/* AI-RAN Lab S6, offline short grant only. Array lengths in elements.
 * The caller owns disjoint buffers through return. One owner per call.
 * Failure invalidates the whole batch. Monotonic host timestamps in ns. */
#ifndef AIRAN_S6_H
#define AIRAN_S6_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { S6_MAX=12000, S6_TRACE=938 };
typedef struct {
    int64_t index,begin,arrival,queued,start,ready,front_ns,entry,cell,weak;
    int64_t nms,bp,checks,rejected,stopped,retry,crc;
    int64_t sleep_ns,spin_ns;
    uint8_t llr[32],payload[32]; /* MSB first */
} s6_row;
typedef struct {
    int32_t count,shard,seed,gate,guard_ns;
    float noise,factor;
    uint8_t grant[32];
} s6_options;
typedef struct {
    const void *data;
    size_t size;
} s6_view;
enum { S6_INPUTS=9 };
#ifdef __cplusplus
}
#endif
#endif
