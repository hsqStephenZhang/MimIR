#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* bmm(float*, float*);

int main() {
    std::vector<float> a(64 * 16), b(16);
    for (size_t i = 0; i != a.size(); ++i)
        a[i] = float(int(i * 7 % 11) - 5) / 8;
    for (size_t i = 0; i != b.size(); ++i)
        b[i] = float(int(i * 5 % 13) - 6) / 8;
    auto c  = bmm(a.data(), b.data());
    int bad = 0;
    for (int i = 0; i != 64; ++i) {
        double w = 0;
        for (int k = 0; k != 16; ++k)
            w += a[i * 16 + k] * b[k];
        for (int j = 0; j != 64; ++j)
            bad += std::fabs(c[i * 64 + j] - w) > 1e-3;
    }
    if (bad) std::printf("bmm: %d wrong\n", bad);
    std::free(c);
    return bad != 0;
}
