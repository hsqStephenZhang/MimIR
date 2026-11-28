#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* bias_exp(float*, float*);
float* window_sum(float*);
}

static std::vector<float> fill(size_t n, int p, int q) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int((i * p) % q) - q / 2) / 8.0f;
    return v;
}

static int check(const char* name, float* got, const std::vector<double>& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-3 * (1.0 + std::fabs(want[i]))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    std::free(got);
    return bad;
}

int main() {
    int bad = 0;
    {
        auto x = fill(200 * 512, 7, 11), b = fill(512, 5, 13);
        std::vector<double> want(200 * 512);
        for (int i = 0; i != 200; ++i)
            for (int j = 0; j != 512; ++j)
                want[i * 512 + j] = x[i * 512 + j] + std::exp(double(b[j]));
        bad += check("bias_exp", bias_exp(x.data(), b.data()), want);
    }
    {
        auto a = fill(512 * 64, 3, 17);
        std::vector<double> p(512), want(510);
        for (int i = 0; i != 512; ++i)
            for (int j = 0; j != 64; ++j)
                p[i] += a[i * 64 + j];
        for (int i = 0; i != 510; ++i)
            want[i] = p[i] + p[i + 1] + p[i + 2];
        bad += check("window_sum", window_sum(a.data()), want);
    }
    return bad != 0;
}
