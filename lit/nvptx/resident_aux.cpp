#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* chain(float*, float*);
extern "C" float* padded(float*, float*);
extern "C" float* both(float*, float*, float);

static const int N = 48;

static std::vector<double> mul(const std::vector<double>& x, const std::vector<float>& b) {
    std::vector<double> r(N * N);
    for (int i = 0; i != N; ++i)
        for (int j = 0; j != N; ++j) {
            double s = 0;
            for (int k = 0; k != N; ++k)
                s += x[i * N + k] * b[k * N + j];
            r[i * N + j] = s;
        }
    return r;
}

static int diff(const char* name, const float* got, const std::vector<double>& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (!(std::fabs(got[i] - want[i]) <= 1e-3 * (1.0 + std::fabs(want[i])))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    return bad;
}

int main() {
    std::vector<float> a(N * N), b(N * N);
    for (int i = 0; i != N * N; ++i) {
        a[i] = float((i * 7) % 11 - 5) / 8.0f;
        b[i] = float((i * 5) % 13 - 6) / 16.0f;
    }
    auto y  = mul(std::vector<double>(a.begin(), a.end()), b);
    auto z  = mul(y, b);
    int bad = 0;
    // Twice: the second call must not see what the first left on the device.
    for (int rep = 0; rep != 2; ++rep) {
        auto c = chain(a.data(), b.data());
        bad += diff("chain", c, mul(z, b));
        std::free(c);

        std::vector<double> pad(52 * 50), want(53 * 51);
        for (int i = 0; i != 52; ++i)
            for (int j = 0; j != 50; ++j) {
                int r = i - 1, s = j - 2;
                pad[i * 50 + j] = r >= 0 && r < N && s >= 0 && s < N ? y[r * N + s] : 7.0;
            }
        for (int i = 0; i != 53; ++i)
            for (int j = 0; j != 51; ++j)
                want[i * 51 + j] = 2 * pad[(i == 0 ? 0 : i - 1) * 50 + (j == 50 ? 49 : j)];
        auto p = padded(a.data(), b.data());
        bad += diff("padded", p, want);
        std::free(p);

        std::vector<double> half(N * N);
        for (int i = 0; i != N * N; ++i)
            half[i] = 0.5 * y[i];
        auto g   = mul(y, a);
        auto sum = mul(half, std::vector<float>(g.begin(), g.end()));
        auto h   = both(a.data(), b.data(), 0.5f);
        bad += diff("both", h, sum);
        std::free(h);
    }
    return bad != 0;
}
