// Private C++ adapter for the S8-A2 experiment. All samples are CF32.
#pragma once
#include "airan/s8a.hpp"
#include <memory>

namespace s8a {
struct Tracking {
    I candidates, origin, lost, relock, age;
    double confidence, score, margin, prior_drop, delay;
};
struct Extended : Row { Tracking track; };
static_assert(sizeof(Extended)==sizeof(Row)+sizeof(Tracking));

class MultiSync {
    struct Core;
    std::unique_ptr<Core> impl;
public:
    explicit MultiSync(const float *pilots);
    ~MultiSync();
    void reset();
    // Borrow one complete search window. Disjoint output of span samples.
    bool run(const float *x,float *out,Estimate &estimate,Tracking &diagnostic);
};
} // namespace s8a
