// AI-RAN Lab. Timing only; no access to channel, scores, actions or labels.
#pragma once
#include <algorithm>
#include <cstdint>
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include "airan/runtime.h"

namespace macpace {
using I = std::int64_t;
constexpr I period_ns = 1000000, min_lead = 115000, max_lead = 320000;
struct Slot {
    I slack = 0, guard = 0, recovering = 0, slept = 0, overshoot = 0, interrupted = 0;
};
static_assert(sizeof(Slot) == 48);
struct Plan {
    I guard = min_lead;
    int settle = 0;
    // Debt is never subtracted from the next arrival. Once late, let two
    // consecutive grants finish with headroom before sleeping again.
    bool permit(I slack) {
        if (slack <= 0) settle = 2;
        if (settle) {
            if (slack >= max_lead) --settle;
            return false;
        }
        return slack >= guard + 90000;
    }
    void observed(I delay) {
        const I goal = std::clamp<I>(std::min(delay, max_lead) + 70000, min_lead, max_lead);
        guard = goal >= guard ? goal : (31*guard + goal)/32;
    }
};

struct State {
    Plan plan{};
    Slot *slots = nullptr;
    I count = 0, used = 0;
    mach_timebase_info_data_t scale{};
    void idle(I index, I target, I ready) {
        if (!slots || index != used || used >= count || ready < target) throw -81;
        auto &s = slots[used++];
        const I next = target + period_ns;
        s.slack = next - ready;
        s.guard = plan.guard;
        s.recovering = plan.settle != 0 || s.slack <= 0;
        if (!plan.permit(s.slack)) return;
        const auto until = next - s.guard;
        const auto start = airan_now();
        if (until - start < 90000) return;
        // Same monotonic uptime domain used by the frozen receiver.
        const auto n = static_cast<std::uint64_t>(until);
        const auto ticks = n/scale.numer*scale.denom + (n%scale.numer)*scale.denom/scale.numer;
        I wake;
        do {
            const auto rc = mach_wait_until(ticks);
            if (rc != KERN_SUCCESS && rc != KERN_ABORTED) throw -82;
            s.interrupted += rc == KERN_ABORTED;
            wake = airan_now();
        } while (wake < until);
        s.slept = wake - start;
        s.overshoot = wake - until;
        plan.observed(s.overshoot);
    }
};
inline thread_local State local{};
}

// These functions are called only on the current replay thread. A temporary
// thread exits after one complete run, so the caller never changes its QoS.
extern "C" int mac_qos(int request) {
    if (request && pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)) return -1;
    return static_cast<int>(qos_class_self());
}
extern "C" int mac_bind(macpace::Slot* rows, std::int64_t count) {
    auto &s = macpace::local;
    if (s.slots || !rows || count <= 0 || count > 12000 || count % 324) return -1;
    if (mach_timebase_info(&s.scale) != KERN_SUCCESS || !s.scale.numer || !s.scale.denom) return -2;
    s.slots = rows;
    s.count = count;
    return 0;
}
extern "C" int mac_release() {
    auto &s = macpace::local;
    const int ok = s.slots && s.count == s.used;
    s = {};
    return ok ? 0 : -1;
}
