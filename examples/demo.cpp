// Three independent fixtures. No radio, file input, trained weights or timers.
#include "airan/admit.hpp"
#include "airan/interp.h"
#include "airan/window.hpp"
#include <array>
#include <cmath>
#include <iostream>

namespace {
bool sample_window() {
    // Prefix a known grant with 96 complex FIR history samples.
    constexpr int history = s8b2::taps;
    std::array<float, 2 * (history + grant_window::head)> iq{};
    for (std::size_t i = 0; i < iq.size(); i += 2) iq[i] = 1.0f;
    s8b3::Window window;
    window.prime(iq.data());
    std::array<float, 2 * s8a::size> out{};
    if (!window.append(iq.data() + 2 * history, 0, grant_window::head) ||
        !window.convert(0, s8a::size, out.data())) return false;
    for (std::size_t i = 0; i < out.size(); i += 2)
        if (!(std::abs(out[i] - 1.f) < 1.e-5f && out[i + 1] == 0.f)) return false;
    std::cout << "Grant prefix: " << grant_window::head << " input samples -> "
              << s8a::size << " output samples\n";
    return true;
}

bool channel() {
    const airan_cf32 ls[6] = {{2,0}, {0,4}, {-2,0}, {2,-4}, {2,2}, {-4,2}};
    airan_cf32 h[12];
    if (airan_interp_f32_v1(ls, 6, h, 12) != AIRAN_OK) return false;
    std::cout << "Channel: 6 pilots -> 12 estimates, H[1] = ("
              << h[1].re << ", " << h[1].im << ")\n";
    return h[1].re == 1 && h[1].im == 2;
}

bool decisions() {
    // Hand-set one path in a 26 -> 24 -> 1 MLP. Its score is tanh(x[13]).
    float w[admit::W]{};
    w[0] = 4; w[1] = 0.5f;
    std::fill(w + 28, w + 54, 1.f);
    constexpr int width = 24, outputs = 55 + 27 * width;
    w[54] = width;
    w[55 + 13 * width] = 1;
    w[outputs] = 1;
    w[outputs + 1] = 1;
    if (!admit::valid(w)) return false;

    admit::Budget budget;
    struct Failure { int slot, remaining_us; float feature; };
    const Failure failures[] = {{0,200,1}, {1,200,1}, {10,159,1}, {11,200,-1}, {12,160,1}};
    for (const auto& packet : failures) {
        float x[26]{};
        x[13] = packet.feature;
        x[16] = 1;  // First of four candidate actions.
        const float score = admit::score(x, w, 1);
        if (!(std::abs(score - std::tanh(x[13])) < 1.e-6f)) return false;
        // Each failed packet pays for its decision, even when the retry is skipped.
        const bool offered = budget.offer(packet.slot, score, w[1]);
        const bool retry = offered && packet.remaining_us >= 160;
        if (retry) budget.commit();
        std::cout << "Slot " << packet.slot << (retry ? ": retry" : ": skip") << '\n';
    }
    return budget.n == 2 && budget.used == 230;
}
} // namespace

int main() {
    return sample_window() && channel() && decisions() ? 0 : 1;
}
