// AI-RAN Lab S8-A, private CPU adapter. All ticks are complex sample indices.
// A single owner drains reads sequentially. emit() is synchronous and borrows frame.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace s8a {
using I = int64_t;
constexpr int fs=7680000, period=7680, span=2196, guard=64, size=span+2*guard, max_read=512;
constexpr I ns=1000000;
enum Event : I { Data, Timeout, Overflow, Rejected, Restart, Invalid };
enum Mode : I { Aligned, Oracle, Known, Auto };
enum Status : I { Decoded, Gap, Miss };
struct Block { I first, seq, count, event; };
struct Stats {
    I missing=0, gaps=0, timeout=0, overflow=0, rejected=0, restart=0, bad=0;
    I stale=0, skipped_seq=0, reads=0, high=0;
};
struct Frame {
    alignas(64) float iq[2*size];
    I index=0, first_ns=0, last_ns=0, end_sample=0, segment=0;
    int filled=0;
    bool broken=false;
};
struct Framer {
    Frame frame;
    Stats stat;
    I next=0, expected=0;

    void cut() {
        ++frame.segment;
        if (frame.filled) frame.broken=true;
    }

    // Each interval is either observed data or a hole. Advance even over entire
    // absent grants. The end of a search window can emit at most once.
    template<class Emit>
    void advance(I stop,const float *data,I time,Emit &emit) {
        while (next<stop) {
            const I offset=next%period;
            const I count=std::min(stop-next, (offset<size ? size : period)-offset);
            if (offset<size) {
                if (!offset) {
                    frame.index=next/period;
                    frame.first_ns=time;
                    frame.filled=0;
                    frame.broken=false;
                }
                if (!data) frame.broken=true;
                else {
                    std::memcpy(frame.iq+2*offset,data,2*count*sizeof(float));
                    frame.filled+=int(count);
                    stat.high=std::max(stat.high,I(frame.filled));
                }
                if (offset+count==size) {
                    frame.last_ns=time;
                    frame.end_sample=stop;
                    frame.broken|=frame.filled!=size;
                    emit(frame);
                    frame.filled=0;
                }
            }
            if (data) data+=2*count;
            next+=count;
        }
    }

    template<class Emit>
    bool push(Block b,const float *data,I time,Emit &emit) {
        if (b.count<0 || b.count>max_read || b.first<0 || b.seq<0 ||
            b.seq>=std::numeric_limits<I>::max() || b.first>12000LL*period-b.count ||
            b.event<Data || b.event>Invalid || time<0) return false;
        if (b.event==Timeout) {
            if (b.count) return false;
            ++stat.timeout;
            return true; // No sequence number consumed. Next timestamp decides continuity.
        }
        if (b.event==Data && (!b.count || !data)) return false;
        if (b.first<next || (b.event!=Restart && b.seq<expected)) {
            ++stat.stale;
            return true;
        }
        const bool jump=b.first>next;
        const bool skip=b.seq!=expected && b.event!=Restart;
        if (skip) ++stat.skipped_seq;
        expected=b.seq+1;
        if (b.event==Data && !std::all_of(data,data+2*b.count,
            [](float v){return std::isfinite(v);})) b.event=Invalid;
        if (jump || skip || b.event!=Data) cut();
        if (jump) {
            ++stat.gaps;
            stat.missing+=b.first-next;
            advance(b.first,nullptr,time,emit);
        }
        switch (b.event) {
        case Overflow: ++stat.overflow; break;
        case Rejected: ++stat.rejected; break;
        case Restart: ++stat.restart; break;
        case Invalid: ++stat.bad; break;
        default: ++stat.reads;
        }
        if (b.event!=Data && b.count) { ++stat.gaps; stat.missing+=b.count; }
        advance(b.first+b.count,b.event==Data ? data : nullptr,time,emit);
        return true;
    }

    template<class Emit>
    bool finish(I end,I time,Emit &emit) {
        if (end<next || end>12000LL*period || end%period) return false;
        if (end>next) {
            cut();
            ++stat.gaps;
            stat.missing+=end-next;
            advance(end,nullptr,time,emit);
        }
        return true;
    }
};

struct Estimate {
    double cp, half, pilot, raw_hz, hz, noise, shift, peak, ratio;
};
struct Row {
    I index, status, segment, reset, target, first, last, sample_end, start, synced, ready, cpu;
    I nms, bp, crc, front_ns;
    Estimate fit;
    uint8_t llr[32], payload[32];
};
struct Summary {
    I t0, stream_ns, cpu_ns, cold_ns, completed;
    Stats stat;
};

class Sync {
    struct Impl;
    Impl *s;
public:
    explicit Sync(const float *pilots);
    ~Sync();
    Sync(const Sync &)=delete;
    Sync &operator=(const Sync &)=delete;
    void reset();
    // Input = size CF32, output = span CF32. Reference fields are only for
    // aligned/oracle. autonomous acquisition receives neither timing nor CFO.
    bool run(const float *x, Mode mode, int offset, int hz, int slot, float noise,
             float *out, Estimate &fit);
};
} // namespace s8a
