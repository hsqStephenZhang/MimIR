#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
struct Pair {
    float* a;
    float* b;
};
Pair shared_f(float*);
float* shared_g(float*);
float* branches(float*, bool);
float* halo(float*);
}

static std::vector<float> fill(size_t n, unsigned p) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(((i * 2654435761u + p) >> 8) % 2001) / 1000.0f - 1.0f;
    return v;
}

static int check(const char* name, float* got, const std::vector<double>& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-4 * (1.0 + std::fabs(want[i]))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    std::free(got);
    return bad;
}

int main() {
    const int R = 37, C = 53;
    int bad = 0;
    auto x  = fill(R * C, 1);
    auto w  = std::exp(0.5);
    std::vector<double> sum(R, 0), mx(R, -INFINITY), mw(R, -INFINITY), se(R, 0), me(R, -INFINITY);
    for (int i = 0; i != R; ++i)
        for (int j = 0; j != C; ++j) {
            double v = x[i * C + j], e = std::exp(v);
            sum[i] += v + w;
            mx[i] = std::fmax(mx[i], v + w);
            mw[i] = std::fmax(mw[i], v * w);
            se[i] += e;
            me[i] = std::fmax(me[i], e * e);
        }
    auto f = shared_f(x.data());
    bad += check("shared_f sum", f.a, sum);
    bad += check("shared_f max", f.b, mx);
    bad += check("shared_g", shared_g(x.data()), mw);
    bad += check("branches yes", branches(x.data(), true), se);
    bad += check("branches no", branches(x.data(), false), me);

    const int CH = 2, W = 55, WO = 53;
    auto y = fill(CH * R * W, 2);
    std::vector<double> pool(CH * R * WO);
    for (int c = 0; c != CH; ++c)
        for (int h = 0; h != R; ++h)
            for (int j = 0; j != WO; ++j) {
                double m = -INFINITY;
                for (int k = 0; k != 3; ++k)
                    m = std::fmax(m, std::fmax(double(y[(c * R + h) * W + j + k]), 0.0));
                pool[(c * R + h) * WO + j] = m;
            }
    bad += check("halo", halo(y.data()), pool);
    return bad != 0;
}
