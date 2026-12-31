// AI-RAN Lab. Per-stream online admission. No test labels or future packets.
#pragma once
#include "airan/admit.hpp"
#include <cstdint>
#include <limits>

namespace online {
constexpr int steps = 512, slots = 324;
struct Demand {
    int band;       // current primary-failure rate class
    int remaining;  // estimated failures after this packet
    int quota;      // projected number of affordable retries including this one
    int fraction;   // accept the upper fraction / steps of calibration scores
};

// t and failures include the current primary failure. All accounting is in us.
// Forecasts only control selectivity. The original ledger remains authoritative.
inline Demand demand(int t, int failures, int taken) {
    if (t < 1 || t > slots || failures < 1 || failures > t ||
        taken < 0 || taken > 12 || taken >= failures) return {-1,0,0,0};
    const int num = failures + 5, den = t + 24;
    const int band = (8*num >= den) + (4*num >= den);
    const int future = ((slots-t)*num + den/2)/den;
    const int affordable = (350 + 4*slots - 155 - 2*(failures+future))/110;
    const int left = std::max(0, std::min(12, affordable) - taken);
    const int share = std::min(steps, (steps*left + (future+1)/2)/(future+1));
    return {band, future, left, share};
}

using Scale = float[3][steps+1];
inline float threshold(const Scale& scale, Demand d) {
    if (d.band < 0 || d.band >= 3 || d.fraction < 1 || d.fraction > steps)
        return std::numeric_limits<float>::infinity();
    if (d.fraction == steps) return -std::numeric_limits<float>::infinity();
    return scale[d.band][d.fraction];
}

// Construct one per stream. After offer, the receiver checks the existing
// time guard before commit. The forecast cannot borrow unearned credit.
class Controller {
    admit::Budget ledger{};
    int failures=0, last=-1;
    bool pending=false;
public:
    bool offer(int pos, float value, const Scale& scale) {
        if (pos<=last || pos>=slots || !std::isfinite(value)) throw -91;
        last=pos;
        const auto d=demand(pos+1,++failures,ledger.n);
        pending=ledger.offer(pos,value,threshold(scale,d));
        return pending;
    }
    void commit() {
        if (!pending) throw -92;
        ledger.commit();
        pending=false;
    }
    int used() const { return ledger.used; }
    int count() const { return ledger.n; }
};
} // namespace online
