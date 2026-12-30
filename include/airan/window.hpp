// AI-RAN Lab. Only for this fixed, known short grant. No inferred RF activity.
#pragma once
#include "airan/s8a.hpp"
#include "airan/s8b3.hpp"

namespace grant_window {
using s8a::I;
static_assert(s8a::size==2324 && s8a::period==7680 && s8b2::taps==96);
constexpr I head=(s8a::size*125+95)/96;
static_assert(head==3027 && head*96/125==2324 && (head-1)*96/125<2324);

// Keep all 10 MS/s samples and filter state. Bound raw input even when the
// receiver has no consumer for one or more of the 7.68 MS/s outputs.
inline bool bounded(const float* x,I count) {
    if (!x || count<1 || count>s8b3::cap) return false;
    for (I i=0;i<2*count;++i) if (!(std::abs(x[i])<=1.e30f)) return false;
    return true;
}

// Only advance a checked, contiguous non-payload interval. No zeros or
// simulated hole events are inserted. The next frame uses the same FIR history.
inline bool tail(s8a::Framer& stream,I first,I seq,I n) {
    if (first<0 || first!=stream.next || seq<0 || seq!=stream.expected ||
        n<=0 || n>s8a::max_read || first>12000LL*s8a::period-n ||
        first%s8a::period<s8a::size || first%s8a::period+n>s8a::period ||
        stream.frame.filled!=0) return false;
    stream.next+=n;
    ++stream.expected;
    ++stream.stat.reads;
    return true;
}
}
