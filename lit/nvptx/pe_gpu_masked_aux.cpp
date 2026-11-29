#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* masked_sum(bool*, float*);

int main() {
    const int m = 13, k = 40;
    std::vector<float> x(m * k);
    auto mask = static_cast<bool*>(std::malloc(m * k));
    for (int i = 0; i != m * k; ++i) {
        x[i]    = float((i * 7) % 19 - 9) * 0.25f;
        mask[i] = (i * 5) % 3 != 0;
    }
    float* got = masked_sum(mask, x.data());
    int bad    = 0;
    for (int i = 0; i != m; ++i) {
        double want = 0;
        for (int j = 0; j != k; ++j)
            if (mask[i * k + j]) want += x[i * k + j];
        if (std::fabs(got[i] - want) > 1e-3) ++bad;
    }
    if (bad) std::printf("masked_sum: %d wrong\n", bad);
    std::free(got);
    std::free(mask);
    return bad != 0;
}
