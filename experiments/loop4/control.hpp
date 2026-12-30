// AI-RAN Lab, Loop 4. Private CPU experiment, one state per receiver.
#pragma once
#include "../loop3/policy.hpp"
#include <array>
#include <cstdint>

namespace loop4 {
constexpr int phase=1, adaptive=2, restore=4;
struct Extended {
    loop3::Evidence e{};
    int64_t need=0;
    float candidate=0;
    int32_t original=0;
};
static_assert(sizeof(Extended)==168);
inline bool offer(const Extended& v) {
    // x[2] is measured pilot coherence, x[13] is the weak-posterior fraction.
    return v.e.angle==0 && std::isfinite(v.candidate) && v.candidate!=0 &&
           v.e.x[2]>=.60f && v.e.x[13]<=.35f &&
           !(v.original==loop3::Prior && v.e.x[2]>=.92f);
}

struct Cost {
    std::array<int64_t,32> recent{};
    int size=0, next=0;
    void clear() { size=next=0; }
    void add(int64_t elapsed) {
        if (elapsed<=0) return;
        recent[next]=std::min(elapsed,loop2::budget);
        next=(next+1)%32;
        if (size<32) ++size;
    }
    int64_t estimate() const {
        if (size<4) return loop2::margin;
        auto sorted=recent;
        std::sort(sorted.begin(),sorted.begin()+size);
        const int rank=(95*size+99)/100;
        return std::clamp<int64_t>(sorted[rank-1]+51200,125000,loop2::margin);
    }
};
struct Control {
    Cost cost;
    int options=0;
    int64_t estimate() const {
        return (options & adaptive) ? cost.estimate() : loop2::margin;
    }
    bool prepare(const loop3::State&,const rg_context*,const sb_context*,float*,const float*,Extended&) const;
};
}
