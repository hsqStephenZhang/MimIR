#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

/// A schedule's program and the naive one run on equal arenas of pseudo-random cells and must leave equal arenas:
/// the inputs untouched, every cell of the outputs written.
inline int exec_agree(const char* name, void (*f)(float*), void (*ref)(float*), uint64_t cells) {
    std::vector<float> a(cells), b;
    uint64_t seed = 0x9e3779b97f4a7c15;
    for (auto& x : a) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        x    = float(double(seed >> 11) / double(1ull << 53) * 2 - 1);
    }
    b = a;
    f(a.data());
    ref(b.data());
    float scale = 1;
    for (auto x : b)
        if (std::isfinite(x)) scale = std::fmax(scale, std::fabs(x));
    int bad = 0;
    for (uint64_t i = 0; i != cells; ++i)
        if (!(std::fabs(a[i] - b[i]) <= 2e-4f * scale) && bad++ < 4)
            std::printf("%s: cell %llu is %g, the reference gives %g\n", name, (unsigned long long)i, a[i], b[i]);
    if (bad) std::printf("%s: %d of %llu cells differ\n", name, bad, (unsigned long long)cells);
    return bad != 0;
}

#define EXEC(x)                                                                                                        \
    extern "C" {                                                                                                       \
    void x(float*);                                                                                                    \
    void x##_ref(float*);                                                                                              \
    uint64_t x##_cells();                                                                                              \
    }
#define RUN(x) exec_agree(#x, x, x##_ref, x##_cells())
