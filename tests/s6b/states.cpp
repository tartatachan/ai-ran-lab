// AI-RAN Lab. Standalone short-grant equivalence example and full trace verifier.
// The reference is compiled separately from the unchanged CSR implementation.
#include "airan/s6b.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace s6b;
using State=std::array<float,vars+edges>;
using Channel=std::array<float,vars>;
void require(bool condition,const char *msg) {
    if (!condition) throw std::runtime_error(msg);
}
template<class T>
void read_exact(T *a,size_t n) {
    require(std::fread(a,sizeof(T),n,stdin)==n,"truncated input");
}

struct Test {
    int32_t ptr[checks+1]{},col[edges]{};
    Plan plan;
    int map[edges]{};
    unsigned rounds=0,wrap=0;
    void prepare(bool fast) {
        require(!ptr[0] && ptr[checks]==edges,"bad dimensions");
        for (int i=0;i<checks;++i) {
            require(ptr[i+1]>=ptr[i]+2 && ptr[i+1]<=ptr[i]+10 && ptr[i+1]<=edges,"bad degree");
            for (int j=ptr[i];j<ptr[i+1];++j)
                require(col[j]>=0 && col[j]<vars && (j==ptr[i] || col[j]>col[j-1]),"bad column");
        }
        plan.prepare(ptr,col);
        require(plan.packed==fast,"unexpected path");
        bool used[edges]{};
        for (int i=0;i<checks;++i) {
            for (int j=0;j<ptr[i+1]-ptr[i];++j) {
                const auto &t=plan.tiles[i/lanes];
                const int e=ptr[i]+j,packed=fast?ptr[i-i%lanes]+lanes*j+i%lanes:e;
                require(packed<edges && !used[packed],"invalid permutation");
                used[packed]=true;
                map[e]=packed;
                if (fast) {
                    require(t.index(j,i%lanes)==col[e],"wrong lift");
                    if (i%lanes==0 && t.at[j]<0) ++wrap;
                }
            }
        }
    }
    template<bool BP>
    void verify(const Channel &ch,int n,float factor) {
        State a{},b{};
        std::copy(ch.begin(),ch.end(),a.begin());
        b=a;
        for (int it=1;it<=n;++it) {
            int status=BP?airan_flood_v1(ptr,checks+1,col,edges,ch.data(),vars,a.data(),a.size(),1):
                          airan_short_nms_v1(ptr,checks+1,col,edges,a.data(),a.size(),1,factor);
            require(status==1 && plan.run<BP>(ptr,col,ch.data(),b.data(),1,factor)==1,"kernel status");
            require(!std::memcmp(a.data(),b.data(),vars*sizeof(float)),"posterior mismatch");
            for (int e=0;e<edges;++e)
                require(!std::memcmp(&a[vars+e],&b[vars+map[e]],sizeof(float)),"c2v mismatch");
            ++rounds;
        }
    }
    void graph() {
        // Synthetic lift with all degrees, all boundary rotations and a 16-row final lift.
        constexpr int d[]={8,10,8,10,4,6,6,6,4,5,5,5,4,5,5,4,5,5,4};
        for (int i=0;i<checks;++i) {
            int degree=d[i/lift];
            ptr[i+1]=ptr[i]+degree;
            for (int j=0;j<degree;++j)
                col[ptr[i]+j]=lift*j+((i+7*j+33+i/lift)%lift);
        }
        prepare(true);
        require(wrap>0,"wrap test absent");
    }
    void sample() {
        graph();
        unsigned seed=6801;
        Channel y{};
        for (int i=0;i<16;++i) {
            for (float &v:y) {
                seed=1664525*seed+1013904223;
                if (i==0) v=seed&1?0.f:-0.f;
                else if (i==1) v=seed&1?20.f:-20.f;
                else if (i==2) v=seed&1?-8.5e-8f:8.5e-8f;
                else v=(int(seed>>16)-32768)/2048.f;
            }
            verify<false>(y,20,i%2?.675f:1.f);
            verify<true>(y,20,1.f);
        }
        // Same size and legal CSR, inconsistent lift. Both paths must fall back.
        col[0]=0;
        prepare(false);
        verify<false>(y,20,.675f);
        verify<true>(y,20,1.f);
        col[0]=33;
        prepare(true);
        verify<false>(y,2,.675f);
    }
    // Separate saturated-kernel diagnostic. Preserve the 8 segment calls and start
    // each kernel with a new copy of the same channel. No CRC, waiting or queue.
    template<bool BP>
    int64_t measure(const Channel &ch,bool original) const {
        State s{};
        std::copy(ch.begin(),ch.end(),s.begin());
        auto t0=std::chrono::steady_clock::now();
        for (int delta:{1,1,2,2,2,4,4,4}) {
            int rc=original?
                (BP?airan_flood_v1(ptr,checks+1,col,edges,ch.data(),vars,s.data(),s.size(),delta):
                    airan_short_nms_v1(ptr,checks+1,col,edges,s.data(),s.size(),delta,.675f)):
                plan.run<BP>(ptr,col,ch.data(),s.data(),delta,.675f);
            require(rc==delta,"segment failure");
        }
        auto t1=std::chrono::steady_clock::now();
        // Consume the state after timing.
        volatile float value=s[0]+s[vars+edges-1];
        require(std::isfinite(value),"bad final state");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();
    }
    void feed(bool timed=false,bool original=false) {
        read_exact(ptr,checks+1);
        read_exact(col,edges);
        prepare(true);
        int32_t n;
        read_exact(&n,1);
        require(n>0 && n<=12000,"bad count");
        std::vector<Channel> full;
        for (int i=0;i<n;++i) {
            int32_t a,b;
            read_exact(&a,1);
            read_exact(&b,1);
            require(a>0 && a<=20 && b>=0 && b<=20 && (!b || a==20),"bad iteration count");
            std::array<float,864> x;
            read_exact(x.data(),x.size());
            Channel y{};
            std::fill(y.begin()+272,y.begin()+360,20.f);
            for (int k=0;k<864;++k) {
                require(std::isfinite(x[k]),"nonfinite LLR");
                y[k+(k<200?72:160)]=std::clamp(-x[k],-20.f,20.f);
            }
            if (timed) {
                if (a==20 && b==20) full.push_back(y);
                continue;
            }
            verify<false>(y,a,.675f);
            if (b) verify<true>(y,b,1.f);
        }
        require(std::fgetc(stdin)==EOF && !std::ferror(stdin),"trailing data");
        if (!timed) return;
        require(!full.empty(),"empty diagnostic stratum");
        std::vector<int64_t> ns(2*full.size());
        for (size_t i=0;i<32;++i) {
            measure<false>(full[i%full.size()],original);
            measure<true>(full[i%full.size()],original);
        }
        for (size_t i=0;i<full.size();++i) {
            ns[2*i]=measure<false>(full[i],original);
            ns[2*i+1]=measure<true>(full[i],original);
        }
        require(std::fwrite(ns.data(),sizeof(int64_t),ns.size(),stdout)==ns.size(),"short write");
    }
};
unsigned lookup_test() {
#if defined(__aarch64__)
    const auto &phi=table();
    unsigned checked=0;
    for (unsigned j=first;j<last;++j) {
        unsigned u=j<<shift,bits[4]={u-1,u,u+1234,u+unit-1};
        Vec x=vreinterpretq_f32_u32(vld1q_u32(bits));
        Vec result=lookup(phi,x);
        for (int i=0;i<4;++i) {
            float scalar=phi(x[i]),actual=result[i];
            require(!std::memcmp(&scalar,&actual,sizeof(float)),"lookup mismatch");
            ++checked;
        }
    }
    return checked;
#else
    return 0;
#endif
}
}
int main(int argc,char **argv) {
    try {
        Test test;
        if (argc==1) test.sample();
        else if (argc==2 && std::string(argv[1])=="trace") test.feed();
        else if (argc==2 && (std::string(argv[1])=="profile" || std::string(argv[1])=="reference")) {
            test.feed(true,std::string(argv[1])=="reference");
            return 0;
        }
        else return 2;
        std::printf("mode=%d neon=%d plan_bytes=%zu phi_bytes=%zu iterations=%u state_words=%llu "
                    "lookup_checks=%u mismatches=0\n",mode,int(vectorized),sizeof(Plan),sizeof(Phi),
                    test.rounds,static_cast<unsigned long long>(test.rounds)*(vars+edges),lookup_test());
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
