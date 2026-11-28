#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <vector>

extern "C" float* relu_cat(float*, float*);

static std::vector<float> fill(size_t n, int p, int q) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int((i * p) % q) - q / 2) / 8.0f;
    return v;
}

int main() {
    auto x = fill(30 * 64, 7, 11), y = fill(50 * 64, 5, 13);
    auto got = relu_cat(x.data(), y.data());
    int bad  = 0;
    for (int i = 0; i != 80; ++i)
        for (int j = 0; j != 64; ++j) {
            float v = i < 30 ? x[i * 64 + j] : y[(i - 30) * 64 + j];
            if (std::fabs(got[i * 64 + j] - std::max(v, 0.0f)) > 1e-6f) ++bad;
        }
    if (bad) std::printf("relu_cat: %d wrong\n", bad);
    std::free(got);
    return bad != 0;
}
