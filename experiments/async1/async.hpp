// AI-RAN Lab A1. Fixed slots are single-publication, owned until the worker joins.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <memory>
#include <mutex>
#include <thread>

namespace ahead {
using T=int64_t;
using Clock=T(*)();
constexpr int size=672, span=8, shard=216;
constexpr T reserve=10000;
struct Log {
    T offer=0, debit=0, dispatch=0, sent=0, due=0, published=0, cpu=0, lifetime=0;
    T use=0, mask=0, change=0, block=0, radio=0, local=0, shock=0, checked=0;
    float risk[16]{};
};
static_assert(sizeof(Log)==192);
struct Job {
    T key=0, due=0, done=0, cpu=0;
    float x[24]{}, risk[16]{};
    int policy[8]{};
    std::atomic<bool> ready{false};
};

inline T usage() {
    timespec t{};
    return clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0 ? T(t.tv_sec)*1000000000+t.tv_nsec : -1;
}
inline void infer(Job& j,const float* w) {
    float h[16]{};
    for(int k=0;k<24;k++)
        for(int i=0;i<16;i++) h[i]+=j.x[k]*w[16*k+i];
    for(int i=0;i<16;i++) h[i]=std::tanh(h[i]+w[384+i]);
    for(int k=0;k<16;k++) {
        float z=w[656+k];
        for(int i=0;i<16;i++) z+=h[i]*w[400+16*i+k];
        j.risk[k]=1.f/(1.f+std::exp(-std::clamp(z,-30.f,30.f)));
    }
    for(int i=0;i<8;i++)
        j.policy[i]=(j.risk[i]>=.30f ? 1:0) | (j.risk[i+8]>=.50f ? 2:0);
}

// One producer, one consumer. Drop on lock contention or full. No waiting by the receiver.
struct Mail {
    std::mutex mutex;
    std::condition_variable wake;
    Job *q[2]{};
    int head=0,count=0;
    bool stop=false;

    bool post(Job& j) {
        std::unique_lock<std::mutex> lock(mutex,std::try_to_lock);
        if(!lock || stop || count==2) return false;
        q[(head+count++)%2]=&j;
        lock.unlock();
        wake.notify_one();
        return true;
    }
    Job* take() {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock,[&]{return stop || count;});
        if(!count) return nullptr;
        --count;
        return q[head++%2];
    }
    void close() {
        {std::lock_guard<std::mutex> lock(mutex); stop=true;}
        wake.notify_one();
    }
};

struct Pipeline {
    const float *w;
    Log *log;
    T n;
    int variant;
    bool sim;
    Clock now;
    std::unique_ptr<Job[]> slots;
    Mail mail;
    T total=0;
    std::thread worker;
    Pipeline(const float* weights,Log* records,T len,int test,bool virt,Clock clk):
        w(weights),log(records),n(len),variant(test),sim(virt),now(clk),slots(new Job[len/8]) {
        if(!sim) worker=std::thread([this] {
            const T start=usage();
            while(auto *j=mail.take()) {
                const T before=usage();
                if(variant==2 && j->key%shard==8)
                    std::this_thread::sleep_for(std::chrono::microseconds(2500));
                infer(*j,w);
                j->cpu=usage()-before;
                j->done=now();
                j->ready.store(true,std::memory_order_release);
            }
            total=usage()-start;
        });
    }
    void close() {
        if(worker.joinable()) {mail.close(); worker.join();}
    }
    ~Pipeline() {close();}
    bool capped() const {return variant!=4;}
    bool room(T i,bool rf,bool full) const {
        int count=0;
        for(T k=1;k<=std::min<T>(31,i%shard);++k)
            count+=rf ? log[i-k].radio : log[i-k].local;
        return !capped() || count<(rf ? (full ? 1:4) : 2);
    }
    template<class Read>
    void offer(T i,T& balance,T stamp,T due,Read read) {
        if((i+1)%span || (i+1)%shard==0) return;
        auto& l=log[i];
        if(balance<155000+reserve) {l.offer=-1;return;}
        const T before=sim ? 0:usage();
        balance-=reserve;
        l.debit=reserve;
        auto& j=slots[(i+1)/span];
        j.key=i+1;
        l.due=j.due=due;
        read(j.x);
        l.sent=sim ? stamp:now();
        if(sim) {
            infer(j,w);
            if(i%shard==7 && (variant==1 || variant==2)) l.shock=variant==1 ? 98000:2500000;
            j.done=stamp+2000+l.shock;
            j.cpu=2000;
            j.ready.store(true,std::memory_order_release);
            l.offer=1;
        } else {
            l.offer=mail.post(j) ? 1:-2;
        }
        l.dispatch=sim ? 1000:usage()-before;
    }
    int decision(T i) {
        auto& l=log[i];
        if(i%shard<8) {l.use=-1;return 0;}
        auto& j=slots[i/span];
        if(log[i-i%span-1].offer!=1) {l.use=-2;return 0;}
        const bool ok=j.ready.load(std::memory_order_acquire);
        l.checked=sim ? j.due:now();
        if(!ok || j.key!=i-i%span || j.done>=j.due || j.done>l.checked) {l.use=-3;return 0;}
        if(variant==3) {l.use=-4;return 0;}
        l.use=1;
        l.mask=j.policy[i%span];
        return int(l.mask);
    }
    void finish() {
        close();
        log[0].lifetime=total;
        for(T i=7;i<n;i+=span) if(log[i].offer==1) {
            auto& j=slots[(i+1)/span];
            if(!j.ready.load() || j.key!=i+1 || j.cpu<0 || log[i].dispatch<0) throw -51;
            log[i].published=j.done;
            log[i].cpu=j.cpu;
            std::copy_n(j.risk,16,log[i].risk);
        }
    }
};
} // namespace ahead
