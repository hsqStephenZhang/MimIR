#include <cmath>
#include <cstdio>

#include <vector>
extern "C" void chain(float*, float*, float*, float*);
int main() {
    const int M = 64, N = 48, K = 32, P = 40;
    std::vector<float> a(M * K), b(K * N), w(N * P), y(M * P, 7.f);
    for (int i = 0; i != M * K; ++i)
        a[i] = float((i * 7) % 11 - 5) / 8;
    for (int i = 0; i != K * N; ++i)
        b[i] = float((i * 5) % 13 - 6) / 16;
    for (int i = 0; i != N * P; ++i)
        w[i] = float((i * 3) % 7 - 3) / 4;
    chain(a.data(), b.data(), w.data(), y.data());
    int bad = 0;
    for (int i = 0; i != M; ++i) {
        std::vector<double> t(N, 0);
        for (int j = 0; j != N; ++j)
            for (int k = 0; k != K; ++k)
                t[j] += double(a[i * K + k]) * b[k * N + j];
        for (int q = 0; q != P; ++q) {
            double s = 0;
            for (int j = 0; j != N; ++j)
                s += t[j] * w[j * P + q];
            if (!(std::fabs(y[i * P + q] - s) <= 1e-4 * (1 + std::fabs(s))) && bad++ < 4)
                std::printf("y[%d,%d] = %g, expected %g\n", i, q, y[i * P + q], s);
        }
    }
    if (bad) std::printf("%d of %d cells wrong\n", bad, M * P);
    return bad != 0;
}
