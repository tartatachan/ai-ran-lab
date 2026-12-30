/* Host monotonic clock in nanoseconds. */
#ifndef AIRAN_RUNTIME_H
#define AIRAN_RUNTIME_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

int64_t airan_now(void);
#ifdef __cplusplus
}
#endif
#endif
