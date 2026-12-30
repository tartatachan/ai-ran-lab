// A receiver owns its guard-band setting, including during re-acquisition.
#pragma once
#include "airan/s8a4.hpp"
#include "airan/s8b3.hpp"
namespace s8a {
class NoiseSync {
    struct Core;
    std::unique_ptr<Core> impl;
public:
    NoiseSync(const float *,bool);
    ~NoiseSync();
    void reset();
    bool run(const float *,float *,Estimate &,Tracking &,Policy &,Decision &,PolicyMode);
};
} // namespace s8a
