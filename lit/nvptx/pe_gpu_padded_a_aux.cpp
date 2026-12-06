#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" float* padded(float*, float*);

int main() {
    int M = 64, R = 4, C = 10, P = 14, K = R * C, N = 99, bad = 0;
    std::vector<float> w(M * R * P), x(K * N);
    for (int i = 0; i != M * R * P; ++i) w[i] = i % P < C ? float(i % 7 - 3) / 4.0f : 1000.0f;
    for (int i = 0; i != K * N; ++i) x[i] = float(i % 5 - 2) / 2.0f;
    float* y = padded(w.data(), x.data());
    for (int m = 0; m != M; ++m)
        for (int n = 0; n != N; ++n) {
            double s = 0;
            for (int k = 0; k != K; ++k) s += double(w[(m * R + k / C) * P + k % C]) * x[k * N + n];
            if (std::fabs(y[m * N + n] - s) > 1e-3 * (1 + std::fabs(s))) ++bad;
        }
    std::free(y);
    if (bad) std::printf("FAIL bad=%d\n", bad);
    else std::printf("padded rows passed\n");
    return bad != 0;
}
