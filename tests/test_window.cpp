// AI-RAN Lab. Hardware-free equivalence and boundary checks for the grant window.
#include "airan/window.hpp"
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

using grant_window::I;
namespace {
void expect(bool ok) {
    if (!ok) {
        std::cerr<<"unexpected interval, sample or state\n";
        std::exit(1);
    }
}

// Scalar timeline independent of host timing. Verify every active CF32 against
// a single uncut conversion, including history across the inactive interval.
void verify(int layout) {
    constexpr int frames=4, input=10000*frames;
    const int widths[]={500,500,500,500,500,500,27,500,500,500,500,500,500,500,500,500,500,500,500,500,473};
    const I total=frames*s8a::period;
    std::vector<float> iq(2*(input+96)), dense(2*total);
    for (size_t j=0;j<iq.size();++j) iq[j]=float(int(j*73%251)-125)/128.f;
    s8b2::Converter reference;
    expect(reference.run(iq.data(),input+96,0,total,dense.data()));
    s8b3::Window window;
    window.prime(iq.data());
    s8a::Framer stream;
    int decoded=0,step=0;
    I passed=0,seq=0;
    auto emit=[&](const s8a::Frame& f) {
        expect(!f.broken && f.index==decoded && f.filled==s8a::size);
        expect(std::memcmp(f.iq,dense.data()+2*f.index*s8a::period,sizeof(f.iq))==0);
        ++decoded;
    };
    for(I first=0;first<input;) {
        const I count=std::min<I>(layout ? layout : widths[step++%21],input-first);
        const float *x=iq.data()+2*(first+96);
        expect(grant_window::bounded(x,count) && window.append(x,first,count));
        const I end=(first+count)*96/125;
        for (I p=first*96/125;p<end;) {
            const I offset=p%s8a::period;
            const I n=std::min<I>({s8a::max_read,end-p,(offset<s8a::size?s8a::size:s8a::period)-offset});
            if (offset>=s8a::size) {
                expect(grant_window::tail(stream,p,seq++,n));
            } else {
                std::array<float,2*s8a::max_read> buf{};
                expect(window.convert(p,n,buf.data()));
                expect(stream.push({p,seq++,n,s8a::Data},buf.data(),first+count,emit));
                passed+=n;
            }
            p+=n;
        }
        first+=count;
    }
    expect(stream.finish(total,total,emit) && decoded==frames && stream.next==total);
    expect(passed==frames*s8a::size && stream.stat.missing==0 && stream.stat.gaps==0);
}

void bad_spans() {
    float x[2]={0,0};
    expect(!grant_window::bounded(nullptr,1) && !grant_window::bounded(x,0));
    expect(!grant_window::bounded(x,s8b3::cap+1));
    for(float v:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN(),2.e30f}) {
        x[1]=v;
        expect(!grant_window::bounded(x,1));
    }
    s8a::Framer f;
    expect(!grant_window::tail(f,0,0,1));
    f.next=s8a::size;
    expect(!grant_window::tail(f,f.next+1,0,10) && !grant_window::tail(f,f.next,1,10));
    expect(!grant_window::tail(f,f.next,0,0) && !grant_window::tail(f,f.next,0,513));
    f.frame.filled=1;
    expect(!grant_window::tail(f,f.next,0,10));
    f.frame.filled=0;
    f.next=s8a::period-2;
    expect(!grant_window::tail(f,f.next,0,3));
    expect(grant_window::tail(f,f.next,0,2));
    expect(f.next==s8a::period && f.expected==1 && f.stat.reads==1);
    expect(!grant_window::tail(f,f.next,1,1));
}
} // namespace

int main() {
    bad_spans();
    for(int width:{0,64,511,512,3027,16384}) verify(width);
    std::cout<<"PASS 6 layouts, 24 full windows, 55776 bit-identical complex values, boundary guards\n";
}
