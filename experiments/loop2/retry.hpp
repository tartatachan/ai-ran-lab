// AI-RAN Lab. Each receiver owns its own decoder and prior.
#pragma once
#include "../loop1/state.hpp"
namespace loop2 {
struct Evidence {
    loop1::Evidence feedback;
    int64_t primary=0, retried=0, skipped=0, retry_ns=0, available_ns=0, retry_bp=0;
};
static_assert(sizeof(Evidence)==80);
constexpr int64_t budget=1000000, margin=350000;
inline bool enough(int64_t remaining) { return remaining>=margin; }
}
