#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
float* gemm_512(float*, float*);
float* gemm_507(float*, float*);
float* gemm_200(float*, float*);
float* gemm_384(float*, float*);
float* gemm_2048(float*, float*);
}

static int check(const char* name, float* c, const std::vector<float>& a, const std::vector<float>& b, int m, int k, int n) {
    int bad = 0;
    for (int i = 0; i != m; ++i)
        for (int j = 0; j != n; ++j) {
            double s = 0.0;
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
        auto a = values(512 * 64, 7), b = values(64 * 512, 5);
        bad += check("512", gemm_512(a.data(), b.data()), a, b, 512, 64, 512);
    }
    {
        auto a = values(507 * 48, 11), b = values(48 * 520, 13);
        bad += check("507", gemm_507(a.data(), b.data()), a, b, 507, 48, 520);
    }
    {
        auto a = values(200 * 40, 7), b = values(40 * 136, 3);
        bad += check("200", gemm_200(a.data(), b.data()), a, b, 200, 40, 136);
    }
    {
        auto a = values(384 * 32, 5), b = values(32 * 320, 9);
        bad += check("384", gemm_384(a.data(), b.data()), a, b, 384, 32, 320);
    }
    {
        auto a = values(2048 * 16, 7), b = values(16 * 2048, 11);
        bad += check("2048", gemm_2048(a.data(), b.data()), a, b, 2048, 16, 2048);
    }
    if (!bad) std::printf("all warp-tile shapes passed\n");
    return bad != 0;
}
