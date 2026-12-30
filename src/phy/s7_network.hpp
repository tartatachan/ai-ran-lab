// Frozen Bench 03 Joint networks. Row-major tokens. Weights exported input-major.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#if defined(__APPLE__) && !defined(AIRAN_PORTABLE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace s7 {
constexpr int N=72, D=12;
using Complex=std::complex<float>;

inline void product(const float *a,const float *b,float *out,int n,int inner,int m,
                    int sa,int sb,int sc,bool transpose=false) {
#if defined(__APPLE__) && !defined(AIRAN_PORTABLE)
    cblas_sgemm(CblasRowMajor,CblasNoTrans,transpose?CblasTrans:CblasNoTrans,
                n,m,inner,1.f,a,sa,b,sb,0.f,out,sc);
#else
    for (int i=0;i<n;++i) for (int j=0;j<m;++j) {
        float x=0;
        for (int k=0;k<inner;++k) x+=a[sa*i+k]*b[transpose?sb*j+k:sb*k+j];
        out[sc*i+j]=x;
    }
#endif
}

template<int In,int Out,bool relu=false>
inline void linear(const float *x,float *y,const float *&p) {
    product(x,p,y,N,In,Out,In,Out,Out);
    p+=In*Out;
    for (int i=0;i<N;++i) for (int j=0;j<Out;++j) {
        float &a=y[Out*i+j];
        a+=p[j];
        if constexpr (relu) a=std::max(0.f,a);
    }
    p+=Out;
}

// With a two-token zero halo, overlapping 5-token windows are dense GEMM rows.
// A separate packed window avoids overlapping row strides in BLAS.
template<int In,int Out,bool relu>
inline void convolution(const float *x,float *y,const float *&p,float *windows) {
    for (int t=0;t<N;++t) {
        int lo=std::max(0,t-2),hi=std::min(N,t+3);
        float *row=windows+t*In*5;
        if (lo!=t-2 || hi!=t+3) std::fill_n(row,In*5,0.f);
        std::copy(x+lo*In,x+hi*In,row+(lo-t+2)*In);
    }
    linear<5*In,Out,relu>(windows,y,p);
}

inline void conv(const float *p,const float *x,float *out) {
    alignas(64) float a[N*16],b[N*16],windows[N*80];
    convolution<2,16,true>(x,a,p,windows);
    convolution<16,16,true>(a,b,p,windows);
    convolution<16,4,false>(b,out,p,windows);
}

inline void normalize(const float *x,float *y,const float *&p) {
    for (int i=0;i<N;++i,x+=D,y+=D) {
        float mean=std::accumulate(x,x+D,0.f)/D,ss=0;
        for (int j=0;j<D;++j) ss+=(x[j]-mean)*(x[j]-mean);
        const float scale=1.f/std::sqrt(ss/D+1e-5f);
        for (int j=0;j<D;++j) y[j]=(x[j]-mean)*scale*p[j]+p[D+j];
    }
    p+=2*D;
}

inline void attention(const float *p,const float *x,float *out) {
    alignas(64) float residual[N*D],tmp[N*D],hidden[N*3*D],mix[N*D],scores[N*N];
    linear<2,D>(x,residual,p);
    for (int i=0;i<N*D;++i) residual[i]+=p[i];
    p+=N*D;
    normalize(residual,tmp,p);
    linear<D,3*D>(tmp,hidden,p);
    for (int h=0;h<3;++h) {
        const float *q=hidden+h*4;
        product(q,q+D,scores,N,4,N,3*D,3*D,N,true);
        for (int i=0;i<N;++i) {
            float *r=scores+i*N;
            float m=*std::max_element(r,r+N);
            for (int j=0;j<N;++j) r[j]=.5f*(r[j]-m);
        }
#if defined(__APPLE__) && !defined(AIRAN_PORTABLE)
        const int count=N*N;
        vvexpf(scores,scores,&count);
#else
        for (float &a:scores) a=std::exp(a);
#endif
        for (int i=0;i<N;++i) {
            float *r=scores+i*N;
            float inv=1.f/std::accumulate(r,r+N,0.f);
            for (int j=0;j<N;++j) r[j]*=inv;
        }
        product(scores,q+2*D,mix+h*4,N,N,4,N,3*D,D);
    }
    linear<D,D>(mix,tmp,p);
    for (int i=0;i<N*D;++i) residual[i]+=tmp[i];
    normalize(residual,tmp,p);
    linear<D,3*D,true>(tmp,hidden,p);
    linear<3*D,D>(hidden,tmp,p);
    for (int i=0;i<N*D;++i) residual[i]+=tmp[i];
    linear<D,4>(residual,out,p);
}

inline void neural(int family,const float *net,const Complex *z,Complex *estimate) {
    float x[N*2],delta[N*4];
    for (int i=0;i<N;++i) { x[2*i]=z[i].real(); x[2*i+1]=z[i].imag(); }
    if (family==1) conv(net,x,delta); else attention(net,x,delta);
    for (int i=0;i<N;++i) {
        const Complex mid=.5f*(z[i]+z[std::min(i+1,N-1)]);
        estimate[2*i]=z[i]+Complex(delta[4*i],delta[4*i+1]);
        estimate[2*i+1]=mid+Complex(delta[4*i+2],delta[4*i+3]);
    }
}
} // namespace s7
