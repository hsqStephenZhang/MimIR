#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
float* gemm_m49(float*, float*);
float* gemm_m64(float*, float*);
float* gemm_n49(float*, float*);
float* gemm_m64_bias(float*, float*, float*);
}

static int check(const char* name, float* c, const std::vector<float>& a, const std::vector<float>& b, const float* bias,
                 int m, int k, int n) {
    int bad = 0;
    for (int i = 0; i != m; ++i)
        for (int j = 0; j != n; ++j) {
            double s = bias ? bias[j] : 0.0;
            for (int p = 0; p != k; ++p) s += double(a[i * k + p]) * b[p * n + j];
            if (std::fabs(c[i * n + j] - s) > 1e-3 * (1.0 + std::fabs(s))) ++bad;
        }
    if (bad) std::printf("FAIL %s bad=%d\n", name, bad);
    std::free(c);
    return bad;
}

static std::vector<float> values(size_t n, int p) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i) v[i] = float(int(i % p) - p / 2) / 8.0f;
    return v;
}

int main() {
    int bad = 0;
    {
        auto a = values(49 * 4608, 7), b = values(4608 * 512, 5);
        bad += check("m49", gemm_m49(a.data(), b.data()), a, b, nullptr, 49, 4608, 512);
    }
    {
        auto a = values(64 * 2048, 7), b = values(2048 * 256, 5), bias = values(256, 3);
        bad += check("m64", gemm_m64(a.data(), b.data()), a, b, nullptr, 64, 2048, 256);
        bad += check("m64_bias", gemm_m64_bias(a.data(), b.data(), bias.data()), a, b, bias.data(), 64, 2048, 256);
    }
    {
        auto a = values(512 * 4608, 7), b = values(4608 * 49, 5);
        bad += check("n49", gemm_n49(a.data(), b.data()), a, b, nullptr, 512, 4608, 49);
    }
    if (!bad) std::printf("all split-K shapes passed\n");
    return bad != 0;
}
