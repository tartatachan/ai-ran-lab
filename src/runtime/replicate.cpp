// Offline training and paced benchmark. The transmitter's payload never enters this ABI.
#include "receiver.cpp"
#include "airan/track.h"

namespace {
bool spans(const s6_view *v, size_t n, const std::vector<size_t>& sizes) {
    if (!aligned(v) || n!=sizes.size()) return false;
    for (size_t i=0;i<n;++i)
        if (!v[i].data || !aligned(static_cast<const float*>(v[i].data)) ||
            v[i].size!=sizes[i]) return false;
    return true;
}
bool permutation(const int32_t* map) {
    bool seen[864]{};
    for (int i=0;i<864;++i) {
        const int p=map[i];
        if (!p || p < -864 || p>864 || seen[std::abs(p)-1]) return false;
        seen[std::abs(p)-1]=true;
    }
    return true;
}
} // namespace

// Label both phase actions on one 1200-grant development trajectory.
extern "C" int phase_pairs(const s6_view* v, size_t n) try {
    constexpr int count=1200;
    if (!spans(v,n,{TR_WEIGHTS*4,665*4,3844*4,864*4,count*SF_IQ*4,
                    2*count*TR_TRACE*4,2*count*33})) return -1;
    const auto *map=static_cast<const int32_t*>(v[3].data);
    if (!permutation(map)) return -2;
    auto *trace=static_cast<float*>(const_cast<void*>(v[5].data));
    auto *out=static_cast<uint8_t*>(const_cast<void*>(v[6].data));
    std::fill_n(out,2*count*33,0);
    for (int mode=0;mode<2;++mode) {
        std::unique_ptr<tr_context,decltype(&tr_destroy)> front(
            tr_create(static_cast<const float*>(v[0].data),TR_WEIGHTS,.31622776601683794f,
                      mode?TR_PREDICT:TR_ADAPT),tr_destroy);
        std::unique_ptr<sb_context,decltype(&sb_destroy)> decoder(
            sb_open(static_cast<const int32_t*>(v[1].data),665,static_cast<const int32_t*>(v[2].data),
                    3844,nullptr,0,nullptr,0,.675f,100,550,sizeof(sb_trace)),sb_destroy);
        if (!front || !decoder) return -3;
        for (int i=0;i<count;++i) {
            alignas(64) float llr[864],bits[864],word[272];
            const int pos=mode*count+i;
            auto *iq=static_cast<const float*>(v[4].data)+i*SF_IQ;
            if (tr_run(front.get(),iq,SF_IQ,llr,864,trace+pos*TR_TRACE,TR_TRACE)) return -4;
            for (int j=0;j<864;++j) {
                const int p=map[j];
                bits[j]=p<0?-llr[-p-1]:llr[p-1];
            }
            sb_trace b{};
            const auto tick=airan_now();
            if (sb_decode(decoder.get(),bits,864,word,272,0,tick,tick,0,SB_PLAIN,&b) ||
                sb_finish(decoder.get(),airan_now())) return -5;
            out[pos*33]=pack(word,out+pos*33+1);
        }
    }
    return 0;
} catch (...) { return -6; }


// Only the three selectors may run against the wall clock. Intervention modes
// use the same front end but cannot issue budgeted or paced decisions.
extern "C" int repeat_window(int probe,int blocked,const s6_view* v,size_t n,int mode,
                             const float *code,size_t code_bytes,loop5::Event *out,size_t out_bytes) {
    if ((probe!=0 && probe!=1) || !aligned(v) || n!=11 ||
        !v[0].data || v[0].size!=sizeof(s8a::Options) ||
        (mode!=loop3::Full && !(probe && mode>=loop3::HP && mode<=loop3::C))) return -70;
    s8a::Options o{};
    std::memcpy(&o,v[0].data,sizeof(o));
    if (o.kind!=s8c::Hybrid || (probe && (blocked || o.pace))) return -71;
    return loop5_play(probe?1:2,blocked,v,n,mode,code,code_bytes,out,out_bytes,nullptr);
}
