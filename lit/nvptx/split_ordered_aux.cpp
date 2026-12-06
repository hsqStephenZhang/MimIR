#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

extern "C" {
float* gemm_strict(float*, float*);
float* gemm_ord(float*, float*);
float* gemm_any(float*, float*);
}

constexpr int M = 49, K = 4608, N = 512;

static int check(const char* name, const float* c, const std::vector<float>& a, const std::vector<float>& b) {
#ifdef TF32
    const double tol = 2e-3;
#else
    const double tol = 1e-5;
#endif
    int bad = 0;
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j) {
            double s = 0.0, mag = 0.0;
            for (int p = 0; p != K; ++p) {
                double t = double(a[i * K + p]) * b[p * N + j];
                s += t;
                mag += std::fabs(t);
            }
            if (std::fabs(c[i * N + j] - s) > tol * mag) ++bad;
        }
    if (bad) std::printf("FAIL %s bad=%d\n", name, bad);
    return bad;
}

int main() {
    std::vector<float> a(M * K), b(K * N);
    // Values with many significant bits, so that a different order of the additions changes the last bits.
    for (size_t i = 0; i != a.size(); ++i)
        a[i] = std::sin(0.37f * float(i)) * 3.1f;
    for (size_t i = 0; i != b.size(); ++i)
        b[i] = std::cos(0.11f * float(i)) * 1.7f;

    int bad = 0;
    struct Gemm {
        const char* name;
        float* (*f)(float*, float*);
    };
    for (auto [name, f] : {Gemm{"strict", gemm_strict}, Gemm{"ordered", gemm_ord}}) {
        float* c0 = f(a.data(), b.data());
        int same  = 0;
        for (int r = 1; r != 4; ++r) {
            float* c = f(a.data(), b.data());
            same += std::memcmp(c, c0, sizeof(float) * M * N) == 0;
            std::free(c);
        }
        if (same == 3) std::printf("%s: 4 runs identical\n", name);
        bad += same != 3;
        bad += check(name, c0, a, b);
        std::free(c0);
    }

    float* c = gemm_any(a.data(), b.data());
    bad += check("any", c, a, b);
    std::free(c);
    if (!bad) std::printf("all split sums passed\n");
    return bad != 0;
}
