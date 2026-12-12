#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>

#include <vector>

#ifndef TOL
#    define TOL 2e-4f
#endif

/// A schedule's program and the naive one run on arenas with equal pseudo-random inputs and different contents in the
/// outputs, which `outs` marks. Both must leave the inputs as they were and agree on every output cell, so an output
/// that one of them does not write differs.
inline int exec_agree(const char* name, void (*f)(float*), void (*ref)(float*), void (*outs)(float*), uint64_t cells) {
    std::vector<float> in(cells), mark(cells, 0.f);
    uint64_t seed = 0x9e3779b97f4a7c15;
    for (auto& x : in) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        x    = float(double(seed >> 11) / double(1ull << 53) * 2 - 1);
    }
    outs(mark.data());
    auto a = in, b = in;
    uint64_t n_out = 0;
    for (uint64_t i = 0; i != cells; ++i)
        if (mark[i] != 0) {
            a[i] = 3e30f, b[i] = -7e30f;
            ++n_out;
        }
    if (n_out == 0 || n_out == cells) {
        std::printf("%s: %llu of %llu cells are outputs\n", name, (unsigned long long)n_out, (unsigned long long)cells);
        return 1;
    }
    f(a.data());
    ref(b.data());
    int bad = 0;
    for (uint64_t i = 0; i != cells; ++i) {
        bool ok = mark[i] != 0 ? std::fabs(a[i] - b[i]) <= TOL * std::fmax(1.f, std::fabs(b[i]))
                               : a[i] == in[i] && b[i] == in[i];
        if (!ok && bad++ < 4)
            std::printf("%s: %s cell %llu is %g, the reference gives %g\n", name, mark[i] != 0 ? "output" : "input",
                        (unsigned long long)i, a[i], b[i]);
    }
    if (bad) std::printf("%s: %d of %llu cells differ\n", name, bad, (unsigned long long)cells);
    return bad != 0;
}

#define EXEC(x)            \
    extern "C" {           \
    void x(float*);        \
    void x##_ref(float*);  \
    void x##_outs(float*); \
    uint64_t x##_cells();  \
    }
#define RUN(x) exec_agree(#x, x, x##_ref, x##_outs, x##_cells())
