#include "airan/s8a.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <thread>
using namespace s8a;
enum Fault { Normal, Hole, Late, Repeat, Wait, Over, Drop, Reset, Nan, BadSeq, Tail, Outside, Count };

void exercise(int seed,Fault fault) {
    Framer f;
    std::array<int,3> results{};
    I count=0;
    auto emit=[&](const Frame &a) {
        assert(a.index==count && count<3);
        if (!a.broken) {
            assert(a.filled==size);
            for (int k=0;k<size;++k) assert(a.iq[2*k]==float(count*period+k));
        }
        results[count++]=a.broken;
    };
    int seq=0;
    Block stale{};
    int j=0;
    unsigned rng=seed;
    while (j<3*period) {
        rng=rng*1664525u+1013904223u;
        const int n=std::min(1+int(rng%512),3*period-j);
        float x[2*max_read]{};
        for (int k=0;k<n;++k) x[2*k]=float(j+k);
        const int where=period+(fault==Outside ? 5000 : 950);
        const bool hit=j<=where && j+n>where;
        Block b{j,seq++,n,Data};
        if (hit && fault==Wait) assert(f.push({j,b.seq,0,Timeout},nullptr,j,emit));
        if (hit && fault==BadSeq) { ++b.seq; ++seq; }
        if (hit && fault==Nan) x[0]=std::numeric_limits<float>::quiet_NaN();
        if (hit && fault==Over) b.event=Overflow;
        if (hit && fault==Drop) b.event=Rejected;
        if (hit && fault==Reset) {
            assert(f.push({j,0,0,Restart},nullptr,j,emit));
            b.seq=1; seq=2;
        }
        if (fault==Tail && j+n>2*period+1000) break;
        if (hit && fault==Late) stale=b;
        if (!hit || (fault!=Hole && fault!=Late && fault!=Outside))
            assert(f.push(b,x,j+n,emit));
        if (hit && fault==Repeat) assert(f.push(b,x,j+n,emit));
        if (!hit && stale.count) {
            assert(f.push(stale,x,j+n,emit));
            stale.count=0;
        }
        j+=n;
    }
    assert(f.finish(3*period,3*period,emit));
    assert(count==3 && !results[0] && f.stat.high==size);
    assert(results[1]==(fault==Hole || fault==Late || fault==Over || fault==Drop ||
                         fault==Nan || fault==Reset || fault==BadSeq));
    assert(results[2]==(fault==Tail));
    assert(f.stat.timeout==(fault==Wait) && f.stat.overflow==(fault==Over));
    assert(f.stat.rejected==(fault==Drop) && f.stat.restart==(fault==Reset));
    assert(f.stat.bad==(fault==Nan) && f.stat.stale==(fault==Late || fault==Repeat));
    assert(f.stat.gaps==(fault==Hole || fault==Late || fault==Drop || fault==Over ||
                        fault==Tail || fault==Nan || fault==Outside));
    assert(f.stat.skipped_seq==(fault==Late || fault==Hole || fault==BadSeq || fault==Outside));
    assert(!f.push({0,0,513,Data},nullptr,0,emit));
    assert(!f.push({0,0,0,Data},nullptr,0,emit));
    assert(!f.push({0,0,1,Timeout},nullptr,0,emit));
    assert(!f.finish(1,1,emit));
}

int main() {
    // Independent owners run concurrently. No shared mutable capture state.
    auto run=[](int from) {
        for (int k=from;k<100;k+=2)
            for (int j=0;j<Count;++j) exercise(k,Fault(j));
    };
    std::thread worker(run,1);
    run(0);
    worker.join();
    std::puts("12 cases x 100 streams, exact status and sample continuity, no duplicate emission");
}
