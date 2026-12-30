#include "airan/flood.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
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
}  // namespace

template<int V, int E, int M, bool BP>
static int decode(const int32_t *ptr, size_t np, const int32_t *col, size_t nc,
                   const float *channel, size_t nv, float *state, size_t ns, int rounds, float factor) {
    if (!ptr || !col || (!channel && BP) || !state || np != M + 1 || nc != E ||
        nv != V || ns != V + E || rounds < 1 || rounds > 20) return -1;
    if (ptr[0] != 0 || ptr[M] != E) return -2;
    for (int i = 0; i < M; ++i) {
        const int b = ptr[i], end = ptr[i + 1];
        if (end < b + 2 || end > E || end > b + 10) return -2;
        for (int e = b; e < end; ++e)
            if (col[e] < 0 || col[e] >= V || (e != b && col[e - 1] >= col[e])) return -2;
    }
    for (int v = 0; BP && v < V; ++v)
        if (!(std::abs(channel[v]) <= 20.0f)) return -3;
    for (int i = 0; i < V + E; ++i)
        if (!(std::abs(state[i]) <= (i < V ? 600000.f : 20.f))) return -3;

    static const Phi phi;
    float *r = state + V;
    std::array<float, V> next;
    for (int it = 0; it < rounds; ++it) {
        if (BP) next.fill(0);
        for (int i = 0; i < M; ++i) {
            const int b = ptr[i], degree = ptr[i + 1] - b;
            float mag[10], signs[10], total = 0.f, sign = 1.f, low = 20.f, second = 20.f;
            for (int k = 0; k < degree; ++k) {
                const int e = b + k;
                // Read frozen posteriors for flooding, current posteriors for layered NMS.
                const float q = state[col[e]] - r[e];
                signs[k] = q < 0.f ? -1.f : 1.f;
                if constexpr (BP) {
                    mag[k] = phi(std::abs(q));  // phi saturates before |q| reaches 20
                    total += mag[k];
                } else {
                    mag[k] = std::abs(q);
                    second = std::min(second, std::max(low, mag[k]));
                    low = std::min(low, mag[k]);
                }
                sign *= signs[k];
            }
            for (int k = 0; k < degree; ++k) {
                const int e = b + k;
                if constexpr (BP) {
                    r[e] = sign * signs[k] * phi(total - mag[k]);
                    next[col[e]] += r[e];
                } else {
                    const float out = sign * signs[k] * factor * (mag[k] == low ? second : low);
                    state[col[e]] = (state[col[e]] - r[e]) + out;
                    r[e] = out;
                }
            }
        }
        for (int v = 0; BP && v < V; ++v) state[v] = next[v] + channel[v];
    }
    return rounds;
}

int airan_flood_v1(const int32_t *ptr, size_t np, const int32_t *col, size_t nc,
                   const float *channel, size_t nv, float *state, size_t ns, int rounds) {
    if (nv == 1024)
        return decode<1024, 3844, 664, true>(ptr, np, col, nc, channel, nv, state, ns, rounds, 1);
    return decode<7720, 29088, 5480, true>(ptr, np, col, nc, channel, nv, state, ns, rounds, 1);
}

int airan_short_nms_v1(const int32_t *ptr, size_t np, const int32_t *col, size_t nc,
                       float *state, size_t ns, int rounds, float factor) {
    if (!(factor > 0.f && factor <= 1.f)) return -1;
    return decode<1024, 3844, 664, false>(ptr, np, col, nc, nullptr, 1024, state, ns, rounds, factor);
}
