// With and without sanitizers. Cross the rational FIR phase boundary repeatedly.
#include "airan/s8b3.hpp"
#include <cmath>
#include <vector>
int main() {
    constexpr int n=30000,out=n*96/125;
    std::vector<float> x(2*(n+96)),ref(2*out),y(2*out);
    for (int i=0;i<2*(n+96);++i) x[i]=std::sin(.192*i);
    if (!s8b2::Converter().run(x.data(),n+96,0,out,ref.data())) return 1;
    s8b3::Window w;
    if (w.append(x.data(),0,20) || w.convert(0,1,y.data())) return 2;
    for (int q:{1,63,124,125,126,256,513,1024,8192,16384}) {
        w.prime(x.data());
        if (w.append(nullptr,0,100) || w.append(x.data(),0,16385)) return 3;
        int first=0;
        for (int i=0;i<n;i+=q) {
            const int take=std::min(n-i,q);
            const int end=(i+take)*96/125;
            if (!w.append(x.data()+2*(96+i),i,take)) return 4;
            if (w.append(x.data(),i,take) || w.convert(end,1,y.data())) return 5;
            if (end>first && !w.convert(first,end-first,y.data()+first*2)) return 6;
            first=end;
        }
        if (y!=ref) return 7;
    }
    for (bool flat:{true,false}) {
        int calls=0;
        auto sum=s8b3::guard(flat,[&](int j) {
            ++calls;
            int b=std::min(j,512-j);
            if (flat && (b<88 || b>208)) return -10.;
            return 1.;
        });
        if (sum!=s8b3::bins(flat) || calls!=sum) return 8;
    }
    return 0;
}
