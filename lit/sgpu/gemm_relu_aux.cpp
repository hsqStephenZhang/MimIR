#include <cmath>
#include <cstdio>

#include <algorithm>
#include <vector>

extern "C" void gemm_relu(float*, float*, float*, float*);

int main() {
    const int M = 64, N = 64, K = 64;
    std::vector<float> a(M * K), b(K * N), e(N), y(M * N, 7.f);
    for (int i = 0; i != M * K; ++i)
        a[i] = float((i * 7) % 11 - 5) / 8;
    for (int i = 0; i != K * N; ++i)
        b[i] = float((i * 5) % 13 - 6) / 16;
    for (int i = 0; i != N; ++i)
        e[i] = float(i % 9 - 4) / 4;
    gemm_relu(a.data(), b.data(), e.data(), y.data());
    int bad = 0, positive = 0;
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j) {
            double s = 0;
            for (int k = 0; k != K; ++k)
                s += double(a[i * K + k]) * b[k * N + j];
            s = std::max(0.0, s + e[j]);
            positive += s > 0;
            if (!(std::fabs(y[i * N + j] - s) <= 1e-3 * (1 + std::fabs(s)))) ++bad;
        }
    std::printf("gemm_relu: %d of %d cells wrong, %d positive\n", bad, M * N, positive);
    return bad != 0 || positive == 0 || positive == M * N;
}
