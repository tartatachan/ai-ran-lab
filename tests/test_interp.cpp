// Exercise the same C object that is linked into the standalone library.
#include "airan/interp.h"
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

static void exercise(int seed) {
    for (int n = 6; n <= 6*275; n += 6) {
        std::vector<airan_cf32> z(n), y(2*n + 2, {-3456, 321});
        for (int m = 0; m < n; ++m)
            z[m] = {float(2*m + seed), float(seed - 4*m)};
        assert(airan_interp_f32_v1(z.data(), n, y.data()+1, 2*n) == AIRAN_OK);
        for (int k = 0; k < 2*n; ++k) {
            const int x = k == 2*n-1 ? k-1 : k;
            assert(y[k+1].re == x + seed && y[k+1].im == seed - 2*x);
        }
        assert(y.front().re == -3456 && y.back().im == 321);
    }
}

int main() {
    airan_cf32 z[6] = {}, h[12] = {};
    const auto f = airan_interp_f32_v1;
    assert(f(nullptr,6,h,12) == AIRAN_BAD_POINTER);
    assert(f(z,6,nullptr,12) == AIRAN_BAD_POINTER);
    assert(f(z,0,h,0) == AIRAN_BAD_LENGTH);
    assert(f(z,5,h,10) == AIRAN_BAD_LENGTH);
    assert(f(z,6,h,11) == AIRAN_BAD_LENGTH);
    assert(f(z,6,h,13) == AIRAN_BAD_LENGTH);
    assert(f(z,SIZE_MAX,h,12) == AIRAN_BAD_LENGTH);
    assert(f(z,1656,h,3312) == AIRAN_BAD_LENGTH);
    airan_cf32 storage[18] = {};
    assert(f(storage,6,storage,12) == AIRAN_OVERLAP);
    assert(f(storage,6,storage+5,12) == AIRAN_OVERLAP);
    assert(f(storage+11,6,storage,12) == AIRAN_OVERLAP);
    assert(f(storage+12,6,storage,12) == AIRAN_OK);
    assert(f(storage,6,storage+6,12) == AIRAN_OK);
    for (auto &v : h) v = {777, -777};
    z[5].re = NAN;
    assert(f(z,6,h,12) == AIRAN_NONFINITE);
    z[5] = {0, INFINITY};
    assert(f(z,6,h,12) == AIRAN_NONFINITE);
    for (auto v : h) assert(v.re == 777 && v.im == -777);
    const float peak = std::numeric_limits<float>::max();
    for (auto &v : z) v = {peak, -peak};
    assert(f(z,6,h,12) == AIRAN_OK);
    for (auto v : h) assert(v.re == peak && v.im == -peak);

    std::array<std::thread,4> threads;
    for (int k = 0; k < 4; ++k) threads[k] = std::thread(exercise, k);
    for (auto &t : threads) t.join();
}
