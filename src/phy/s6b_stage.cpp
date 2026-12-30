#include "airan/s6b.hpp"
// AI-RAN Lab S4-B. Native implementation of the existing short Dispatch,
// S3-E pressure utility and S4 endpoint test. No training code or IQ labels.
#include "airan/short_stage.h"
#include "airan/flood.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <memory>

namespace {
constexpr int V=1024, E=3844, M=664, B=272;
constexpr int steps[]={1,2,4,6,8,12,16,20};
constexpr int64_t period=1000000;
int64_t tick() {
#ifdef __APPLE__
    return static_cast<int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec)*1000000000 + t.tv_nsec;
#endif
}

template<class T> bool aligned(const T *p) {
    return p && reinterpret_cast<uintptr_t>(p)%alignof(T)==0;
}
bool finite_array(const float *a,size_t n) {
    if (!aligned(a)) return false;
    for (size_t i=0;i<n;++i) if (!std::isfinite(a[i])) return false;
    return true;
}
bool valid_table(const float *g) {
    if (!finite_array(g,SB_GRID)) return false;
    for (int i=0;i<SB_GRID;i+=43) {
        if (g[i]<=0 || g[i+1]<0 || g[i+1]>1 || g[i+2]!=0) return false;
        for (int j=3;j<43;++j)
            if (g[i+j]<g[i+j-1] || g[i+j]>g[i+1]) return false;
    }
    return true;
}
// Row-major W(17,16), b(16), V(16,3), a(3), as exported by the frozen fit.
bool predict(const float *model,const float *x,float *p) {
    float h[16];
    for (int j=0;j<16;++j) {
        float z=0;
        for (int i=0;i<17;++i) z+=x[i]*model[16*i+j];
        z+=model[272+j];
        if (!std::isfinite(z)) return false;
        h[j]=std::tanh(z);
    }
    for (int j=0;j<3;++j) {
        float z=0;
        for (int i=0;i<16;++i) z+=h[i]*model[288+3*i+j];
        z+=model[336+j];
        if (!std::isfinite(z)) return false;
        p[j]=1.f/(1.f+std::exp(-std::clamp(z,-30.f,30.f)));
    }
    return true;
}
bool crc16(const float *post) {
    unsigned rem=0;
    for (int j=0;j<B;++j) {
        const unsigned bit=(rem>>15)^unsigned(post[j]<=0);
        rem=((rem<<1)&65535)^(bit?0x1021u:0u);
    }
    return rem==0;
}
} // namespace

int sb_predict(const float *w,size_t nw,const float *x,size_t nx,float *p,size_t np) {
    if (nw!=SB_WEIGHTS || nx!=17 || np!=3 || !finite_array(w,nw) ||
        !finite_array(x,nx) || !aligned(p)) return -1;
    return predict(w,x,p)?0:-2;
}

int sb_window(int64_t left,int64_t low,int64_t high) {
    if (low<0 || high>period || low>=high) return -1;
    return left>low && left<=high;
}

struct sb_context {
    s6b::Plan plan;
    int32_t ptr[M+1], cols[E];
    float grid[SB_GRID], model[SB_WEIGHTS], factor;
    float channel[V], state[V+E];
    int64_t lower, upper, start, arrival, earliest;
    bool pending=false, enabled=false;
    double load=0;
    float history[12]{};
    int filled=0;

    int syndrome() const {
        int count=0;
        for (int i=0;i<M;++i) {
            unsigned parity=0;
            for (int j=ptr[i];j<ptr[i+1];++j) parity^=state[cols[j]]<=0;
            count+=parity;
        }
        return count;
    }
    bool passed(sb_trace &r) const {
        ++r.tests;
        if (!crc16(state)) return false;
        if (syndrome()) { ++r.rejected; return false; }
        return true;
    }
    void init_state() {
        std::copy_n(channel,V,state);
        std::fill_n(state+V,E,0.f);
    }

    void decide(sb_trace &r,int64_t target) const {
        const int64_t left=period-(r.checkpoint-target);
        const int k=static_cast<int>(std::clamp<int64_t>((left-25000)/25000,0,40));
        const int i=std::min<int>(39,r.v/8);
        const int j=std::clamp<int>((r.u-r.v+192)/16,0,23);
        const float *a=grid+(24*i+j)*86, *b=a+43;
        const auto utility=[&](double risk) {
            return double(b[2+k])-a[2+k]+.45*risk*(double(a[0])-b[0])
                    -2.*std::max(0.,double(a[1])-b[1])-.008;
        };
        r.lo=utility(0.);
        r.hi=utility(1.);
        r.score=r.lo;
        if ((r.lo>0)!=(r.hi>0)) {
            float x[17], p[3];
            std::copy_n(history,12,x);
            x[12]=float((r.u-170)/100.);
            x[13]=float((r.v-170)/100.);
            x[14]=float(std::min(2.,(start-arrival)/1e6));
            x[15]=float(std::max(-1.,(period-(r.checkpoint-arrival))/1e6));
            x[16]=float(std::min(2.,load)-.5);
            if (!predict(model,x,p)) { r.safe=1; r.score=0; return; }
            r.inferred=1;
            for (int l=0;l<3;++l) r.p[l]=p[l];
            r.score=utility((r.p[0]+r.p[1]+r.p[2])/3.);
        }
        r.switched=r.score>0;
    }
};

sb_context *sb_open(const int32_t *ptr,size_t nr,const int32_t *cols,size_t ne,
                    const float *grid,size_t ng,const float *model,size_t nw,
                    float factor,int low,int high,size_t trace_size) {
    if (trace_size!=sizeof(sb_trace) || nr!=M+1 || ne!=E || !aligned(ptr) || !aligned(cols)
        || ptr[0]!=0 || ptr[M]!=E || !(factor>0 && factor<=1)
        || low<0 || low>=high || high>1000
        || (grid ? ng!=SB_GRID || !valid_table(grid) : ng!=0)
        || (model ? nw!=SB_WEIGHTS || !finite_array(model,nw) : nw!=0)) return nullptr;
    for (int i=0;i<M;++i) {
        if (ptr[i+1]<ptr[i]+2 || ptr[i+1]>E || ptr[i+1]>ptr[i]+10) return nullptr;
        for (int j=ptr[i];j<ptr[i+1];++j)
            if (cols[j]<0 || cols[j]>=V || (j>ptr[i] && cols[j]<=cols[j-1])) return nullptr;
    }
    auto c=std::unique_ptr<sb_context>(new(std::nothrow) sb_context{});
    if (!c) return nullptr;
    std::copy_n(ptr,nr,c->ptr);
    std::copy_n(cols,ne,c->cols);
    c->plan.prepare(c->ptr,c->cols);
    c->enabled=grid && model;
    if (c->enabled) {
        std::copy_n(grid,ng,c->grid);
        std::copy_n(model,nw,c->model);
    }
    c->factor=factor;
    c->lower=low*1000;
    c->upper=high*1000;
    return c.release();
}

void sb_destroy(sb_context *c) { delete c; }
void sb_reset(sb_context *c) {
    if (!c) return;
    c->pending=false;
    c->filled=0;
    c->load=0;
    c->earliest=0;
    std::fill_n(c->history,12,0.f);
}

int sb_decode(sb_context *c,const float *llr,size_t n,float *word,size_t nw,
              int64_t target,int64_t arrival,int64_t start,int direct,int mode,sb_trace *out) {
    if (!c || c->pending || n!=864 || nw!=B || !aligned(word) || !aligned(out) ||
        !finite_array(llr,n) || direct<0 || direct>1 || mode<0 || mode>SB_EARLY ||
        target<0 || arrival<target || start<arrival || start<c->earliest) return -1;
    const auto a=reinterpret_cast<uintptr_t>(llr), b=reinterpret_cast<uintptr_t>(word);
    if ((a<=b && b-a<n*sizeof(float)) || (a>b && a-b<nw*sizeof(float))) return -1;
    sb_trace r{};
    r.entry=tick();
    if (r.entry<start) return -1;
    c->start=start;
    c->arrival=arrival;
    // The outer gate runs before any LNMS iterations or optional syndrome counts.
    const bool eligible=!direct && mode!=SB_PLAIN && c->filled==6;
    r.safe=eligible && !c->enabled;
    r.armed=eligible && c->enabled && (mode==SB_LATE ||
        sb_window(period-(r.entry-target),c->lower,c->upper)==1);
    r.u=r.v=-1;
    std::fill_n(c->channel,72,0.f);
    std::fill(c->channel+B,c->channel+360,20.f);
    for (int i=0;i<864;++i) c->channel[i+(i<200?72:160)]=std::clamp(-llr[i],-20.f,20.f);
    if (!direct) {
        c->init_state();
        for (const int t:steps) {
            const int delta=t-int(r.nms);
            if (c->plan.run<false>(c->ptr,c->cols,c->channel,c->state,delta,c->factor)!=delta) return -2;
            r.nms=t;
            if (c->passed(r)) { r.stopped=t<20; break; }
            if (r.armed && t<=2) {
                const int64_t begin=tick();
                (t==1?r.u:r.v)=c->syndrome();
                const int64_t end=tick();
                r.stats_ns+=end-begin;
                if (t==2) {
                    r.checkpoint=end;
                    c->decide(r,target);
                    r.decision_ns=tick()-end;
                    if (r.switched) break;
                }
            }
            if (t==20) r.failed=1;
        }
    }
    if (direct || r.switched || r.failed) {
        c->init_state();
        for (const int t:steps) {
            const int delta=t-int(r.bp);
            if (c->plan.run<true>(c->ptr,c->cols,c->channel,c->state,delta,c->factor)!=delta) return -2;
            r.bp=t;
            if (t<20 && c->passed(r)) { r.stopped=1; break; }
        }
    }
    for (int i=0;i<B;++i) word[i]=float(c->state[i]<=0);
    *out=r;
    c->pending=true;
    c->earliest=tick();
    return 0;
}

int sb_finish(sb_context *c,int64_t ready) {
    if (!c || !c->pending || ready<c->earliest || ready<=c->start) return -1;
    const double t=std::min(4.,(ready-c->start)/1e6);
    c->load=.875*c->load+.125*t;
    for (int j=0;j<10;++j) c->history[j]=c->history[j+2];
    c->history[10]=float(std::min(4.,(c->start-c->arrival)/1e6));
    c->history[11]=float(t);
    c->filled=std::min(c->filled+1,6);
    c->earliest=ready;
    c->pending=false;
    return 0;
}
