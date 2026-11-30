#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* joined(float*, float*);

static const int M = 40, N = 48;

int main() {
    std::vector<float> a(M * N), b(N * N);
    for (int i = 0; i != M * N; ++i)
        a[i] = float((i * 7) % 11 - 5) / 8.0f;
    for (int i = 0; i != N * N; ++i)
        b[i] = float((i * 5) % 13 - 6) / 16.0f;
    std::vector<double> y(M * N), z(M * N);
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j)
            for (int k = 0; k != N; ++k)
                y[i * N + j] += double(a[i * N + k]) * b[k * N + j];
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j)
            for (int k = 0; k != N; ++k)
                z[i * N + j] += y[i * N + k] * b[k * N + j];
    int bad = 0;
    auto c  = joined(a.data(), b.data());
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != 2 * N; ++j) {
            double want = j < N ? y[i * N + j] : z[i * N + j - N];
            if (!(std::fabs(c[i * 2 * N + j] - want) <= 1e-3 * (1.0 + std::fabs(want)))) ++bad;
        }
    std::free(c);
    if (bad) std::printf("joined: %d wrong\n", bad);
    return bad != 0;
}
