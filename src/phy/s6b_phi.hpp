#pragma once
#include "airan/flood.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace s6b {
static_assert(sizeof(unsigned) == sizeof(float));
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr unsigned shift = 12, unit = 1u << shift;
constexpr unsigned first = (127 - 24) << (23 - shift);
constexpr unsigned last = (127 + 5) << (23 - shift);

// Piecewise linear phi with 2048 intervals per octave. Constructed once.
// No transcendental calls per edge after the first block.
struct Phi {
    std::array<float, last - first + 1> value;
    Phi() {
        for (unsigned k = first; k <= last; ++k) {
            const unsigned bits = k << shift;
            float x;
            std::memcpy(&x, &bits, sizeof(x));
            value[k - first] = static_cast<float>(std::log1p(2.0 / std::expm1(double(x))));
        }
    }
    float operator()(float x) const {
        x = std::clamp(x, 8.5e-8f, 16.635532f);
        unsigned bits;
        std::memcpy(&bits, &x, sizeof(x));
        const unsigned k = (bits >> shift) - first;
        const float f = float(bits & (unit - 1)) / unit;
        return value[k] + (value[k + 1] - value[k]) * f;
    }
};
}
