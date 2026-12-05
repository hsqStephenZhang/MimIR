#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" float* window(float*, float*);

int main() {
    int M = 64, K = 72, N = 99, bad = 0;
    std::vector<float> w(M * K), x(K * N);
    for (int i = 0; i != M * K; ++i) w[i] = float(i % 7 - 3) / 4.0f;
    for (int i = 0; i != K * N; ++i) x[i] = float(i % 5 - 2) / 2.0f;
    float* y = window(w.data(), x.data());
    for (int m = 0; m != M; ++m)
        for (int n = 0; n != N; ++n) {
            double s = 0;
            for (int k = 0; k != K; ++k) s += double(w[m * K + k]) * x[k * N + n];
            if (std::fabs(y[m * N + n] - s) > 1e-3 * (1 + std::fabs(s))) ++bad;
        }
    std::free(y);
    if (bad) std::printf("FAIL bad=%d\n", bad);
    else std::printf("reshaped weights passed\n");
    return bad != 0;
}
