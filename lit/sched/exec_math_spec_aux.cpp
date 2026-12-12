#include <cmath>
#include <cstdio>

#include <limits>
#include <vector>

extern "C" {
void gelu_torch(float*);
void gelu_strict(float*);
void gelu_fast(float*);
void gelu_tanh_torch(float*);

void ln_torch(float*);
void ln_strict(float*);
void ln_fast(float*);

void softmax_torch(float*);
void softmax_strict(float*);
void softmax_fast(float*);

void relu_torch(float*);
void relu_strict(float*);
void relu_fast(float*);

void rowmax_torch(float*);
void rowmax_strict(float*);
void rowmax_fast(float*);

void call_torch(float*);
void call_strict(float*);
void call_fast(float*);

void fma_strict(float*);
void fma_torch(float*);

void online_softmax_torch(float*);
void online_softmax_strict(float*);

void welford_ln_torch(float*);
void welford_ln_strict(float*);
void welford_ln_tile1_torch(float*);
}

namespace {

int fail = 0;

void check_close(const char* name, int i, float got, double ref, double rtol, double atol) {
    double diff = std::abs(double(got) - ref);
    if (!(diff <= atol + rtol * std::abs(ref))) {
        std::printf("FAIL %s[%d]: got %.9g, ref %.9g (diff %.3e > %.3e)\n", name, i, got, ref, diff,
                    atol + rtol * std::abs(ref));
        ++fail;
    }
}

void check_gelu(const char* name, void (*fn)(float*), double rtol, double atol) {
    constexpr int N  = 9;
    const float a[N] = {-3.0f, -1.5f, -0.7f, -0.1f, 0.0f, 0.1f, 0.7f, 1.5f, 3.0f};
    const float b[N] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> buf(3 * N, 0.0f);
    for (int i = 0; i < N; ++i) {
        buf[i]     = a[i];
        buf[N + i] = b[i];
    }
    fn(buf.data());
    constexpr double kSqrt1_2 = 0.70710678118654752440;
    for (int i = 0; i < N; ++i) {
        double v   = double(a[i]) + double(b[i]);
        double ref = 0.5 * v * (1.0 + std::erf(v * kSqrt1_2));
        check_close(name, i, buf[2 * N + i], ref, rtol, atol);
    }
}

void check_gelu_tanh() {
    constexpr int N  = 9;
    const float a[N] = {-3.0f, -1.5f, -0.7f, -0.1f, 0.0f, 0.1f, 0.7f, 1.5f, 3.0f};
    std::vector<float> buf(3 * N, 0.0f);
    for (int i = 0; i < N; ++i)
        buf[i] = a[i];
    gelu_tanh_torch(buf.data());
    constexpr double kBeta  = 0.7978845608028654;
    constexpr double kKappa = 0.044715;
    for (int i = 0; i < N; ++i) {
        double v   = double(a[i]);
        double ref = 0.5 * v * (1.0 + std::tanh(kBeta * (v + kKappa * v * v * v)));
        check_close("gelu_tanh_torch", i, buf[2 * N + i], ref, 1.3e-6, 1e-5);
    }
}

void check_layernorm(const char* name, void (*fn)(float*), double rtol, double atol) {
    // 3 rows x 4 cols; row 0 = [0, 4, 0, 4] has mean=2, biased var=4, std=2 => [-1, +1, -1, +1].
    constexpr int R = 3, C = 4;
    const float x[R * C] = {
        0.0f, 4.0f, 0.0f, 4.0f, -2.0f, -1.0f, 1.0f, 6.0f, 10.0f, 10.5f, 11.0f, 12.5f,
    };
    // Params in arena: x (12), inv (1), out (12).
    std::vector<float> buf(R * C + 1 + R * C, 0.0f);
    for (int i = 0; i < R * C; ++i)
        buf[i] = x[i];
    buf[R * C] = 1.0f / float(C);
    fn(buf.data());
    const float* out = buf.data() + R * C + 1;
    for (int r = 0; r < R; ++r) {
        double mean = 0.0;
        for (int c = 0; c < C; ++c)
            mean += x[r * C + c];
        mean /= C;
        double var = 0.0;
        for (int c = 0; c < C; ++c) {
            double d = x[r * C + c] - mean;
            var += d * d;
        }
        var /= C; // biased variance (ddof=0), matching PyTorch LayerNorm
        double rstd = 1.0 / std::sqrt(var + 1e-5);
        for (int c = 0; c < C; ++c) {
            double ref = (x[r * C + c] - mean) * rstd;
            check_close(name, r * C + c, out[r * C + c], ref, rtol, atol);
        }
    }
}

void check_softmax(const char* name, void (*fn)(float*), double rtol, double atol) {
    constexpr int R = 2, C = 5;
    const float x[R * C] = {
        -2.0f, -0.5f, 0.0f, 1.25f, 3.0f, 10.0f, 10.0f, 9.5f, 11.0f, 8.0f,
    };
    std::vector<float> buf(2 * R * C, 0.0f);
    for (int i = 0; i < R * C; ++i)
        buf[i] = x[i];
    fn(buf.data());
    const float* out = buf.data() + R * C;
    for (int r = 0; r < R; ++r) {
        double m = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < C; ++c)
            m = std::max(m, double(x[r * C + c]));
        double s = 0.0;
        for (int c = 0; c < C; ++c)
            s += std::exp(double(x[r * C + c]) - m);
        for (int c = 0; c < C; ++c) {
            double ref = std::exp(double(x[r * C + c]) - m) / s;
            check_close(name, r * C + c, out[r * C + c], ref, rtol, atol);
        }
    }
}

void check_relu_nan(const char* name, void (*fn)(float*), bool expect_nan, bool strict_sz) {
    constexpr int N  = 6;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> buf(2 * N, 0.0f);
    buf[0] = -2.5f;
    buf[1] = -0.0f;
    buf[2] = +0.0f;
    buf[3] = 3.25f;
    buf[4] = qnan;
    buf[5] = -1e-6f;
    fn(buf.data());
    const float* out = buf.data() + N;
    check_close(name, 0, out[0], 0.0, 0.0, 0.0);
    check_close(name, 1, out[1], 0.0, 0.0, 0.0);
    if (strict_sz && std::signbit(out[1])) {
        std::printf("FAIL %s[1]: relu(-0.0) preserved negative zero\n", name);
        ++fail;
    }
    check_close(name, 3, out[3], 3.25, 0.0, 0.0);
    if (expect_nan) {
        if (!std::isnan(out[4])) {
            std::printf("FAIL %s[4]: relu(NaN) = %g, expected NaN\n", name, out[4]);
            ++fail;
        }
    } else {
        check_close(name, 4, out[4], 0.0, 0.0, 0.0);
    }
}

void check_rowmax_nan(const char* name, void (*fn)(float*), bool expect_nan, bool strict_sz) {
    constexpr int R = 4, C = 3;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    // Row 0: normal; Row 1: NaN first; Row 2: NaN middle; Row 3: -0.0 and +0.0.
    std::vector<float> buf(R * C + R, 0.0f);
    const float x[R * C] = {
        -3.0f, 2.5f, 1.0f, qnan, 1.0f, 2.0f, 1.0f, qnan, 2.0f, -0.0f, -0.0f, +0.0f,
    };
    for (int i = 0; i < R * C; ++i)
        buf[i] = x[i];
    fn(buf.data());
    const float* out = buf.data() + R * C;
    check_close(name, 0, out[0], 2.5, 0.0, 0.0);
    if (expect_nan) {
        if (!std::isnan(out[1]) || !std::isnan(out[2])) {
            std::printf("FAIL %s: expected NaN propagation, got (%g, %g)\n", name, out[1], out[2]);
            ++fail;
        }
        if (out[3] != 0.0f || (strict_sz && std::signbit(out[3]))) {
            std::printf("FAIL %s[3]: max(-0.0, +0.0) gave unexpected zero\n", name);
            ++fail;
        }
    } else {
        check_close(name, 1, out[1], 2.0, 0.0, 0.0);
        check_close(name, 2, out[2], 2.0, 0.0, 0.0);
    }
}

void check_call(const char* name, void (*fn)(float*), bool expect_nan, double rtol, double atol) {
    constexpr int N  = 4;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    // Params: a (4), b (4), c (4), y (4); y = max(exp(a + b), c).
    std::vector<float> buf(4 * N, 0.0f);
    const float a[N] = {0.25f, -2.0f, qnan, 0.0f};
    const float b[N] = {0.50f, 0.5f, 0.0f, 0.0f};
    const float c[N] = {0.00f, 1.0f, 1.5f, qnan};
    for (int i = 0; i < N; ++i) {
        buf[i]         = a[i];
        buf[N + i]     = b[i];
        buf[2 * N + i] = c[i];
    }
    fn(buf.data());
    const float* out = buf.data() + 3 * N;
    check_close(name, 0, out[0], std::exp(0.75), rtol, atol);
    check_close(name, 1, out[1], 1.0, rtol, atol);
    if (expect_nan) {
        if (!std::isnan(out[2]) || !std::isnan(out[3])) {
            std::printf("FAIL %s: expected NaN propagation in Call, got (%g, %g)\n", name, out[2], out[3]);
            ++fail;
        }
    } else {
        check_close(name, 2, out[2], 1.5, rtol, atol);
        check_close(name, 3, out[3], 1.0, rtol, atol);
    }
}

void check_fma_strict() {
    // (1 + 2^-23) * (1 - 2^-23) + (-1): uncontracted F32 rounds product to 1.0f => 0.0f; FMA gives -2^-46.
    constexpr int N = 2;
    std::vector<float> buf(4 * N, 0.0f);
    buf[0] = 1.0f + 0x1p-23f;
    buf[1] = 2.0f;
    buf[2] = 1.0f - 0x1p-23f;
    buf[3] = 3.0f;
    buf[4] = -1.0f;
    buf[5] = 4.0f;
    fma_strict(buf.data());
    const float* out = buf.data() + 3 * N;
    if (out[0] != 0.0f) {
        std::printf("FAIL fma_strict[0]: got %.9g, expected exact 0.0 (no FMA contraction)\n", out[0]);
        ++fail;
    }
    check_close("fma_strict", 1, out[1], 10.0, 0.0, 0.0);

    fma_torch(buf.data());
    check_close("fma_torch", 1, out[1], 10.0, 0.0, 0.0);
}

void check_online_softmax_masked(const char* name, void (*fn)(float*), double rtol, double atol) {
    // 3x4 scores x (12), 4x4 identity v (16), 3x4 output y (12).
    constexpr int R = 3, C = 4;
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> buf(R * C + C * C + R * C, 0.0f);
    const float x[R * C] = {
        ninf, ninf, 0.0f, 1.0f, 0.0f, 1.0f, ninf, ninf, ninf, ninf, ninf, ninf,
    };
    for (int i = 0; i < R * C; ++i)
        buf[i] = x[i];
    for (int c = 0; c < C; ++c)
        buf[R * C + c * C + c] = 1.0f;
    fn(buf.data());
    const float* out = buf.data() + R * C + C * C;
    const double e0  = std::exp(-1.0) / (std::exp(-1.0) + 1.0);
    const double e1  = 1.0 / (std::exp(-1.0) + 1.0);
    // Row 0: [-inf, -inf, 0, 1]
    check_close(name, 0, out[0], 0.0, rtol, atol);
    check_close(name, 1, out[1], 0.0, rtol, atol);
    check_close(name, 2, out[2], e0, rtol, atol);
    check_close(name, 3, out[3], e1, rtol, atol);
    // Row 1: [0, 1, -inf, -inf]
    check_close(name, 4, out[4], e0, rtol, atol);
    check_close(name, 5, out[5], e1, rtol, atol);
    check_close(name, 6, out[6], 0.0, rtol, atol);
    check_close(name, 7, out[7], 0.0, rtol, atol);
    // Row 2: all -inf => NaN (0 / 0)
    for (int c = 0; c < C; ++c)
        if (!std::isnan(out[8 + c])) {
            std::printf("FAIL %s[%d]: all -inf row gave %g, expected NaN\n", name, 8 + c, out[8 + c]);
            ++fail;
        }
}

void check_welford_large_mean(const char* name, void (*fn)(float*), double rtol, double atol) {
    // 2 rows x 4 cols, tiled by 2: mean = 10001 and 100001, variance = 1.0 => [-1, +1, -1, +1].
    constexpr int R = 2, C = 4;
    const float x[R * C] = {
        10000.0f, 10002.0f, 10000.0f, 10002.0f, 100000.0f, 100002.0f, 100000.0f, 100002.0f,
    };
    std::vector<float> buf(R * C + 1 + R * C, 0.0f);
    for (int i = 0; i < R * C; ++i)
        buf[i] = x[i];
    buf[R * C] = 1.0f / float(C);
    fn(buf.data());
    const float* out  = buf.data() + R * C + 1;
    const double rstd = 1.0 / std::sqrt(1.0 + 1e-5);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double ref = (c % 2 == 0 ? -1.0 : 1.0) * rstd;
            check_close(name, r * C + c, out[r * C + c], ref, rtol, atol);
        }
}

void check_welford_tile1() {
    // 1 row x 2 cols [10000, 10002] split into 2 tiles of 1 => variance = 1.0, output = [-rstd, +rstd].
    std::vector<float> buf(2 + 1 + 2, 0.0f);
    buf[0] = 10000.0f;
    buf[1] = 10002.0f;
    buf[2] = 0.5f;
    welford_ln_tile1_torch(buf.data());
    const float* out  = buf.data() + 3;
    const double rstd = 1.0 / std::sqrt(1.0 + 1e-5);
    check_close("welford_ln_tile1_torch", 0, out[0], -rstd, 1e-5, 1e-5);
    check_close("welford_ln_tile1_torch", 1, out[1], +rstd, 1e-5, 1e-5);
}

} // namespace

int main() {
    check_gelu("gelu_torch", gelu_torch, 1.3e-6, 1e-5);
    check_gelu("gelu_strict", gelu_strict, 1e-6, 1e-6);
    check_gelu("gelu_fast", gelu_fast, 1e-5, 1e-5);
    check_gelu_tanh();

    check_layernorm("ln_torch", ln_torch, 1.3e-6, 1e-5);
    check_layernorm("ln_strict", ln_strict, 1e-6, 1e-6);
    check_layernorm("ln_fast", ln_fast, 1e-5, 1e-5);

    check_softmax("softmax_torch", softmax_torch, 1e-4, 1e-5);
    check_softmax("softmax_strict", softmax_strict, 1e-4, 1e-5);
    check_softmax("softmax_fast", softmax_fast, 1e-3, 1e-4);

    check_relu_nan("relu_torch", relu_torch, true, false);
    check_relu_nan("relu_strict", relu_strict, true, true);
    check_relu_nan("relu_fast", relu_fast, false, false);

    check_rowmax_nan("rowmax_torch", rowmax_torch, true, false);
    check_rowmax_nan("rowmax_strict", rowmax_strict, true, true);
    check_rowmax_nan("rowmax_fast", rowmax_fast, false, false);

    check_call("call_torch", call_torch, true, 1.3e-6, 1e-5);
    check_call("call_strict", call_strict, true, 1e-6, 1e-6);
    check_call("call_fast", call_fast, false, 1e-5, 1e-5);

    check_fma_strict();

    check_online_softmax_masked("online_softmax_torch", online_softmax_torch, 1e-5, 1e-5);
    check_online_softmax_masked("online_softmax_strict", online_softmax_strict, 1e-5, 1e-5);
    check_welford_large_mean("welford_ln_torch", welford_ln_torch, 1e-5, 1e-5);
    check_welford_large_mean("welford_ln_strict", welford_ln_strict, 1e-5, 1e-5);
    check_welford_tile1();
    return fail != 0;
}
