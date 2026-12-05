#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

extern "C" {
float* conv_pad(float*, float*);
float* conv_s2(float*, float*);
float* conv_1x1(float*, float*);
float* conv_rgb(float*, float*);
float* gemm_flat(float*, float*);
}

// `cvt.rna.tf32.f32`: round to 10 mantissa bits, ties away from zero.
static double to_tf32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    x = (x + 0x1000u) & ~0x1fffu;
    std::memcpy(&f, &x, 4);
    return f;
}

static std::vector<float> fill(size_t n, int p, int q) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int((i * p) % q) - q / 2) / 8.0f + float((i * 37) % 64) * 0x1p-17f + 0x1p-12f;
    return v;
}

// `tf32` rounds the inputs as the Tensor Cores do; a convolution that misses them is exact in F32.
static int check(const char* name,
                 float* (*f)(float*, float*),
                 int n,
                 int ci,
                 int h,
                 int w,
                 int co,
                 int kh,
                 int kw,
                 int s,
                 int p,
                 bool tf32) {
    int oh = (h + 2 * p - kh) / s + 1, ow = (w + 2 * p - kw) / s + 1;
    auto x = fill(size_t(n) * ci * h * w, 7, 11), k = fill(size_t(co) * ci * kh * kw, 5, 13);
    auto r         = [&](float v) { return tf32 ? to_tf32(v) : double(v); };
    float* got     = f(x.data(), k.data());
    double max_err = 0;
    for (int b = 0; b != n; ++b)
        for (int o = 0; o != co; ++o)
            for (int y = 0; y != oh; ++y)
                for (int z = 0; z != ow; ++z) {
                    double want = 0;
                    for (int c = 0; c != ci; ++c)
                        for (int i = 0; i != kh; ++i)
                            for (int j = 0; j != kw; ++j) {
                                int iy = y * s + i - p, iz = z * s + j - p;
                                if (iy < 0 || iy >= h || iz < 0 || iz >= w) continue;
                                want += r(x[((b * ci + c) * h + iy) * w + iz]) * r(k[((o * ci + c) * kh + i) * kw + j]);
                            }
                    max_err = std::fmax(max_err, std::fabs(got[((b * co + o) * oh + y) * ow + z] - want));
                }
    std::free(got);
    if (max_err > 1e-4) {
        std::printf("FAIL %s: max_err=%.6g\n", name, max_err);
        return 1;
    }
    std::printf("PASS %-4s max_err=%.2e\n", name, max_err);
    return 0;
}

int main() {
    int bad = check("pad", conv_pad, 2, 8, 14, 15, 32, 3, 3, 1, 1, true);
    bad += check("s2", conv_s2, 1, 16, 17, 18, 24, 3, 3, 2, 1, true);
    bad += check("1x1", conv_1x1, 2, 32, 9, 10, 48, 1, 1, 1, 0, true);
    bad += check("rgb", conv_rgb, 1, 3, 20, 20, 16, 3, 3, 1, 1, false);
    {
        auto a = fill(64 * 40, 7, 11), b = fill(72 * 40, 5, 13);
        float* got     = gemm_flat(a.data(), b.data());
        double max_err = 0;
        for (int m = 0; m != 64; ++m)
            for (int n = 0; n != 72; ++n) {
                double want = 0;
                for (int k = 0; k != 40; ++k)
                    want += to_tf32(a[m * 40 + k]) * to_tf32(b[n * 40 + k]);
                max_err = std::fmax(max_err, std::fabs(got[m * 72 + n] - want));
            }
        std::free(got);
        std::printf("%s flat max_err=%.2e\n", max_err > 1e-4 ? "FAIL" : "PASS", max_err);
        bad += max_err > 1e-4;
    }
    return bad;
}
