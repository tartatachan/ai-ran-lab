// CPU admission for the paired reserve study. All buffers are read-only during a replay.
#pragma once
#include "admit.hpp"
#include <array>
#include <cstddef>
#include <limits>

namespace reserve {
constexpr int slots = 324, limit = 12, params = 961, members = 3;
constexpr int entries = slots * (slots + 1) / 2 * limit;
constexpr float net = 6;

struct Input {
    const float *models;
    const float *prices;
    bool dynamic;
};
inline thread_local const Input *active = nullptr;

struct Binding {
    explicit Binding(const Input& data) {
        if (active) throw -94;
        active = &data;
    }
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
    ~Binding() { active = nullptr; }
};

inline bool valid(const float *w) {
    if (!active || !w || w[1] < 0 || w[1] > 1 || !(w[1022] > 0)) return false;
    if (w[0] != net) return (w[0] == 1 || w[0] == 3) && admit::valid(w);
    for (int i = 0; i < admit::W; ++i)
        if (!std::isfinite(w[i]) || std::abs(w[i]) > 1.e6f) return false;
    for (int i = 28; i < 54; ++i) if (w[i] <= 0) return false;
    return true;
}

template<int N, int M>
inline void relu(const double (&x)[N], double (&out)[M], const float *w) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < M; ++j) out[j] += x[i] * w[i*M+j];
    for (int j = 0; j < M; ++j) out[j] = std::max(0., out[j] + w[N*M+j]);
}

inline double member(const double (&x)[26], const float *w) {
    double h[24]{}, z[12]{};
    relu(x, h, w);
    relu(h, z, w + 648);
    double sum = w[960];
    for (int i = 0; i < 12; ++i) sum += z[i] * w[948+i];
    return sum;
}

inline float score(const float *x, const float *w, int action) {
    double value = 0.;
    if (w[0] == net) {
        double z[26];
        for (int i = 0; i < 26; ++i)
            z[i] = std::clamp((double(x[i]) - w[2+i]) * w[28+i], -5., 5.);
        for (int i = 0; i < members; ++i) value += member(z, active->models + params*i);
        value /= members;
    } else {
        value = admit::score(x, w, action);
        if (w[0] == 1) {
            const double p = std::clamp(value, 1.e-6, 1. - 1.e-6);
            value = std::log(p / (1. - p));
        }
    }
    return float(1. / (1. + std::exp(-(w[1022]*value + w[1023]))));
}

struct Controller {
    admit::Budget ledger{};
    int failures = 0, last = -1;
    bool offer(int pos, float probability, float fixed) {
        if (!active || pos <= last || pos >= slots || !(probability >= 0 && probability <= 1))
            throw -95;
        last = pos;
        const int row = pos * (pos+1) / 2 + failures++;
        const float cut = active->dynamic && ledger.n < limit
                        ? active->prices[row*limit + ledger.n] : fixed;
        return ledger.offer(pos, probability, cut);
    }
    void commit() { ledger.commit(); }
};
} // namespace reserve
