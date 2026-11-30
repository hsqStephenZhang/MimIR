#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* layer(float*, float*);

static const int N = 48;

int main() {
    std::vector<float> w(N * N), x(N * N);
    for (int i = 0; i != N * N; ++i)
        w[i] = float((i * 5) % 13 - 6) / 16.0f;
    int bad = 0;
    // The weight is uploaded by the first call only, the input by every one.
    for (int rep = 0; rep != 3; ++rep) {
        for (int i = 0; i != N * N; ++i)
            x[i] = float((i * 7 + rep) % 11 - 5) / 8.0f;
        auto y = layer(w.data(), x.data());
        for (int i = 0; i != N; ++i)
            for (int j = 0; j != N; ++j) {
                double s = 0;
                for (int k = 0; k != N; ++k)
                    s += double(x[i * N + k]) * w[k * N + j];
                if (!(std::fabs(y[i * N + j] - s) <= 1e-3 * (1.0 + std::fabs(s)))) ++bad;
            }
        std::free(y);
    }
    if (bad) std::printf("layer: %d wrong\n", bad);
    return bad != 0;
}
