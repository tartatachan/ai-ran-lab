// Internal scheduling extension of the pinned S3-G producer. CPU replay only.
#pragma once
#include "airan/s6.h"
#include "airan/runtime.h"
#include <atomic>
#include <mutex>
#include <cerrno>
#include <ctime>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

struct S6Clock {
    s6_row *rows=nullptr;
    int guard=0,ceiling=0;
#ifdef __APPLE__
    mach_timebase_info_data_t scale{};
#endif
    bool setup(s6_row *output,int ns) {
        if (!output || ns<0 || ns>400000) return false;
        rows=output;
        guard=ceiling=ns;
#ifdef __APPLE__
        if (guard && (mach_timebase_info(&scale)!=KERN_SUCCESS || !scale.numer || !scale.denom))
            return false;
#endif
        return true;
    }
    // Absolute time in the same uptime domain as airan_now(). The lock must
    // not be held over either the system wait or the short polling tail.
    bool wait(int64_t target,int64_t index) {
        auto &out=rows[index];
        const auto early=target-guard;
        const auto start=airan_now();
        if (start<early) {
#ifdef __APPLE__
            const auto ns=uint64_t(early);
            const auto ticks=ns/scale.numer*scale.denom+(ns%scale.numer)*scale.denom/scale.numer;
            const auto rc=mach_wait_until(ticks);
            if (rc!=KERN_SUCCESS && rc!=KERN_ABORTED) return false;
            if (rc==KERN_ABORTED && airan_now()<early) return true;
#else
            const timespec ts{time_t(early/1000000000),long(early%1000000000)};
            int rc;
            do { rc=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&ts,nullptr); } while (rc==EINTR);
            if (rc) return false;
#endif
        }
        const auto wake=airan_now();
        out.sleep_ns+=wake-start;
        if (wake<early) return true;
        // Adapt only to observed timer overshoot, never decoder or radio data.
        // A fresh sample can raise the guard immediately. Decay more slowly.
        if (start<early) {
            const int64_t observed=wake-early+40000;
            const int next=observed<ceiling ? int(observed) : ceiling;
            guard=next>guard ? next : (7*guard+next)/8;
        }
        if (wake<target) {
            while (airan_now()<target) std::atomic_signal_fence(std::memory_order_acq_rel);
            out.spin_ns+=airan_now()-wake;
        }
        return true;
    }
};
