#include <cmath>
#include <cstdio>

#include <vector>
extern "C" void gemm(float*, float*, float*);
int main() {
    const int M = 64, N = 48, K = 32;
    std::vector<float> a(M * K), b(K * N), c(M * N, 7.f);
    for (int i = 0; i != M * K; ++i)
        a[i] = float((i * 7) % 11 - 5) / 8;
    for (int i = 0; i != K * N; ++i)
        b[i] = float((i * 5) % 13 - 6) / 16;
    gemm(a.data(), b.data(), c.data());
    int bad = 0;
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j) {
            double s = 0;
            for (int k = 0; k != K; ++k)
                s += double(a[i * K + k]) * b[k * N + j];
            if (!(std::fabs(c[i * N + j] - s) <= 1e-4 * (1 + std::fabs(s))) && bad++ < 4)
                std::printf("c[%d,%d] = %g, expected %g\n", i, j, c[i * N + j], s);
        }
    std::printf("%d of %d cells wrong\n", bad, M * N);
    return bad != 0;
}
