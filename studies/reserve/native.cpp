// replicate.cpp is copied from the hash-checked CPU receiver at build time.
#include "replicate.cpp"

extern "C" int reserve_window(int probe, int blocked, const s6_view* v, size_t n, int mode,
                             const float *code, size_t code_bytes, loop5::Event *out, size_t out_bytes,
                             const float *models, size_t count, const float *prices, size_t entries,
                             int dynamic) try {
    if (probe || (dynamic != 0 && dynamic != 1) || !models || !prices ||
        !aligned(models) || !aligned(prices) || count != reserve::members * reserve::params ||
        entries != reserve::entries) return -91;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(models[i]) || std::abs(models[i]) > 1.e6f) return -92;
    for (size_t i = 0; i < entries; ++i)
        if (!(prices[i] >= 0.f && prices[i] <= 1.f)) return -93;
    const reserve::Input input{models, prices, dynamic != 0};
    reserve::Binding binding(input);
    return repeat_window(probe, blocked, v, n, mode, code, code_bytes, out, out_bytes);
} catch (...) { return -94; }
