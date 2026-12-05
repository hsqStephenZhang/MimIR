#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

// `cvt.rna.tf32.f32` rounds to 10 mantissa bits, ties away from zero; wgmma truncates.
static float to_tf32(float f, bool trunc) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    x = (trunc ? x : x + 0x1000u) & ~0x1fffu;
    std::memcpy(&f, &x, 4);
    return f;
}

extern "C" {
void* gemm_nn(const float* a, const float* b);
void* gemm_nt(const float* a, const float* b);
void* gemm_odd(const float* a, const float* b);
void* gemm_batched(const float* a, const float* b);
void* gemm_bias(const float* a, const float* b, const float* bias);
void* gemm_wg(const float* a, const float* b);
}

// Inputs carry bits below TF32's precision, so truncating instead of rounding them misses the tolerance.
static std::vector<float> fill(size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = float(int((i * 7 + seed) % 13) - 6) * 0.125f + float((i * 37 + seed) % 64) * 0x1p-17f + 0x1p-12f;
    return v;
}

static void check(const char* name,
                  int B,
                  int M,
                  int N,
                  int K,
                  bool trans_b,
                  const float* a,
                  const float* b,
                  const float* bias,
                  const float* got,
                  bool trunc = false) {
    double max_err = 0.0;
    for (int bi = 0; bi < B; ++bi)
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double ref = bias ? double(bias[j]) : 0.0;
                for (int k = 0; k < K; ++k) {
                    float av = to_tf32(a[(bi * M + i) * K + k], trunc);
                    float bv = to_tf32(trans_b ? b[(bi * N + j) * K + k] : b[(bi * K + k) * N + j], trunc);
                    ref += double(av) * double(bv);
                }
                double err = std::fabs(double(got[(bi * M + i) * N + j]) - ref);
                if (err > max_err) max_err = err;
            }
    if (max_err > 1e-4) {
        std::fprintf(stderr, "FAIL %s: max_err=%.6g\n", name, max_err);
        std::exit(1);
    }
    std::printf("PASS %-12s max_err=%.2e\n", name, max_err);
}

// An argument says that `gemm_wg` runs on `mma.sync`, which rounds.
int main(int argc, char**) {
    {
        auto a = fill(128 * 64, 1), b = fill(64 * 128, 3);
        auto* out = static_cast<float*>(gemm_nn(a.data(), b.data()));
        check("gemm_nn", 1, 128, 128, 64, false, a.data(), b.data(), nullptr, out);
        std::free(out);
    }
    {
        auto a = fill(64 * 64, 4), b = fill(64 * 64, 7);
        auto* out = static_cast<float*>(gemm_nt(a.data(), b.data()));
        check("gemm_nt", 1, 64, 64, 64, true, a.data(), b.data(), nullptr, out);
        std::free(out);
    }
    {
        auto a = fill(53 * 40, 6), b = fill(40 * 72, 9);
        auto* out = static_cast<float*>(gemm_odd(a.data(), b.data()));
        check("gemm_odd", 1, 53, 72, 40, false, a.data(), b.data(), nullptr, out);
        std::free(out);
    }
    {
        auto a = fill(3 * 32 * 32, 8), b = fill(3 * 32 * 32, 11);
        auto* out = static_cast<float*>(gemm_batched(a.data(), b.data()));
        check("gemm_batched", 3, 32, 32, 32, false, a.data(), b.data(), nullptr, out);
        std::free(out);
    }
    {
        auto a = fill(64 * 32, 10), b = fill(32 * 64, 13);
        std::vector<float> bias(64);
        for (int j = 0; j < 64; ++j)
            bias[j] = float(j - 32) * 0.25f;
        auto* out = static_cast<float*>(gemm_bias(a.data(), b.data(), bias.data()));
        check("gemm_bias", 1, 64, 64, 32, false, a.data(), b.data(), bias.data(), out);
        std::free(out);
    }
    {
        auto a = fill(256 * 128, 1), b = fill(192 * 128, 3);
        auto* out = static_cast<float*>(gemm_wg(a.data(), b.data()));
        check("gemm_wg", 1, 256, 192, 128, true, a.data(), b.data(), nullptr, out, argc < 2);
        std::free(out);
    }
    return 0;
}
