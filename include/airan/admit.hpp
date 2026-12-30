// AI-RAN Lab. Scalar admission scores. No offline labels or future cache.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace admit {
constexpr int W=1024;
// Pass exactly W initialized floats. w[0] selects the model, w[1] is the
// threshold, then come 26 centers, 26 inverse scales and the model parameters.
inline bool valid(const float *w) {
    for (int j=0;j<W;++j)
        if (!std::isfinite(w[j]) || std::abs(w[j])>1.e6f) return false;
    for (int j=28;j<54;++j) if (w[j]<=0) return false;
    const int k=int(w[0]);
    if (w[0]!=k || k<0 || k>5) return false;
    auto a=w+54;
    if (k==1) for (int j=0;j<4;++j,a+=80) {
        for (int i=0;i<2;++i)
            if (a[i]!=int(a[i]) || a[i]<0 || a[i]>=26) return false;
        if (!std::is_sorted(a+2,a+9) || !std::is_sorted(a+9,a+16)) return false;
    }
    if (k>=4) {
        if (a[0]!=12 && a[0]!=24) return false;
        const auto heads=a[1+27*int(a[0])];
        if (heads!=1 && heads!=4) return false;
    }
    return true;
}
// Caller checks valid(w), 26 finite features, and an action in [1, 4].
// The returned score is compared with w[1]. Its scale depends on the model.
inline float score(const float *x,const float *w,int action) {
    auto a=w+54;
    const int k=int(w[0]);
    double s=0;
    if (k==0) {
        for (int i=0;i<26;++i) s+=double(x[i])*a[i];
        return float(s);
    }
    if (k==1) {
        a+=80*(action-1);
        const auto i=std::upper_bound(a+2,a+9,x[int(a[0])])-(a+2);
        const auto j=std::upper_bound(a+9,a+16,x[int(a[1])])-(a+9);
        return a[16+i*8+j];
    }
    double z[26];
    for (int i=0;i<26;++i)
        z[i]=std::clamp((double(x[i])-w[2+i])*w[28+i],-5.,5.);
    if (k<4) {
        s=*a++;
        for (int i=0;i<26;++i) s+=z[i]* *a++;
        if (k==3) for (int i=0;i<26;++i)
            for (int j=i;j<26;++j) s+=z[i]*z[j]* *a++;
        return float(s);
    }
    const int width=int(*a++);
    const float *bias=a+26*width;
    const int heads=int(bias[width]);
    const float *b=bias+width+1+(heads==1?0:action-1);
    double h[24]{};
    for (int i=0;i<26;++i) for (int j=0;j<width;++j) h[j]+=z[i]* *a++;
    s=b[width*heads];
    for (int j=0;j<width;++j) s+=std::tanh(h[j]+bias[j])*b[j*heads];
    return float(s);
}
// One ledger per 324 slots. Call offer once per failed packet in slot order.
// Only call commit after both offer and the remaining-time check pass.
struct Budget {
    int used=0, n=0; // microseconds since the beginning of this 324-packet stream
    bool offer(int pos,float value,float cutoff) {
        used+=2;
        return value>=cutoff && n<12 && used+110+155<=350+4*(pos+1);
    }
    void commit() { used+=110; ++n; }
};
// Under fixed service times only the 1.35 ms block can spill to its successor.
// Even at maximum service time the second successor is free.
inline int fixed_wait(int pos,bool previous_failure) {
    const int j=pos%81;
    if (j>=8 && j<24) return 200000;
    if (j>=40 && j<56) return 350000;
    if (j==67) return 1350000;
    if (j==68) return 12000+(previous_failure ? 487000 : 390000);
    return 0;
}
}
