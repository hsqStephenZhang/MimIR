#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* cube(float*, float*);

int main() {
    const int n = 48;
    std::vector<float> a(n * n), b(n * n);
    for (int i = 0; i != n * n; ++i) {
        a[i] = float((i * 7) % 11 - 5) / 8.0f;
        b[i] = float((i * 5) % 13 - 6) / 16.0f;
    }
    auto mul = [&](const std::vector<double>& x) {
        std::vector<double> r(n * n);
        for (int i = 0; i != n; ++i)
            for (int j = 0; j != n; ++j) {
                double s = 0;
                for (int k = 0; k != n; ++k)
                    s += x[i * n + k] * b[k * n + j];
                r[i * n + j] = s;
            }
        return r;
    };
    auto want  = mul(mul(mul(std::vector<double>(a.begin(), a.end()))));
    float* got = cube(a.data(), b.data());
    int bad    = 0;
    for (int i = 0; i != n * n; ++i)
        if (std::fabs(got[i] - want[i]) > 1e-3 * (1.0 + std::fabs(want[i]))) ++bad;
    if (bad) std::printf("cube: %d wrong\n", bad);
    std::free(got);
    return bad != 0;
}
