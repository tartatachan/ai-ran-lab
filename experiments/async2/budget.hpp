// AI-RAN Lab A2. Pure policy functions, also used by the standalone test.
#pragma once
#include <algorithm>
#include <cstdint>
namespace a2 {
using T=int64_t;
constexpr T span=8, window=32, shard=216, period=1000000;
constexpr int Adaptive=2, Protected=3, Dynamic=4, Original=5;
constexpr int Nominal=0, Late=1, Wrong=2, NoAdvice=3, Unprotected=4, Drop=5;
inline bool dynamic(int arm) {return arm==Adaptive || arm==Dynamic;}
inline bool protect(int arm) {return arm==Adaptive || arm==Protected;}
inline bool gap(T t,bool full) {return !full && t<shard && t%10==7;}

// The full planned arrival calendar is public. Future IQ and service times are not.
inline int radio_cap(T t,T waiting,bool full) {
    int spaces=0;
    bool soon=false;
    for(int k=1;k<window && t+k<shard;k++) if(gap(t+k,full)) {
        ++spaces;
        soon|=k<=3;
    }
    const T backlog=waiting<0 ? 0:t-waiting;
    return std::clamp(2+spaces+int(soon)-int(backlog>=2),1,7);
}
inline int cpu_cap(T balance,T wait,T age) {
    const int extra=int(std::clamp<T>((balance-155000)/80000,0,3));
    return std::clamp(2+extra+int(age>0)-int(wait>=150000),2,6);
}
// Commit a small history-only guard before handing the worker the immutable snapshot.
inline int backup(const float *x) {
    int valid=0,failed=0,blocked=0;
    for(int k=0;k<span;k++) {
        valid+=x[k]>=0;
        failed+=x[k]>0;
        blocked+=x[8+k]>0;
    }
    return (valid && 10*failed>=3*valid ? 1:0) | (blocked>=4 ? 2:0);
}
inline int vote(int a,int b,int c) {return (a&b)|(a&c)|(b&c);}
inline int mask(const int *p,int k,bool guarded,bool wrong) {
    const int current=p[k]^(wrong ? 3:0);
    if(!guarded) return current;
    const int i=k ? k-1:1;
    const int j=k==7 ? 5:k==0 ? 2:k+1;
    return vote(current,p[i],p[j]);
}
inline T limit(T due,T slot,bool guarded) {
    return due+(guarded ? slot%span*period:0);
}
} // namespace a2
