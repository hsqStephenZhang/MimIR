#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* lane_mm(float*, float*);
float* lane_bmm(float*, float*);
}

static std::vector<float> fill(size_t n, int p) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int(i * p % 7) - 3);
    return v;
}

int main() {
    int bad = 0;
    auto a = fill(37 * 29, 3), b = fill(29 * 13, 5);
    float* c = lane_mm(a.data(), b.data());
    for (size_t i = 0; i != 37; ++i)
        for (size_t j = 0; j != 13; ++j) {
            float want = 0;
            for (size_t k = 0; k != 29; ++k)
                want += a[i * 29 + k] * b[k * 13 + j];
            bad += c[i * 13 + j] != want;
        }
    std::free(c);
    auto x = fill(19 * 5 * 7, 3), y = fill(19 * 7 * 11, 5);
    float* z = lane_bmm(x.data(), y.data());
    for (size_t n = 0; n != 19; ++n)
        for (size_t i = 0; i != 5; ++i)
            for (size_t j = 0; j != 11; ++j) {
                float want = 0;
                for (size_t k = 0; k != 7; ++k)
                    want += x[(n * 5 + i) * 7 + k] * y[(n * 7 + k) * 11 + j];
                bad += z[(n * 5 + i) * 11 + j] != want;
            }
    std::free(z);
    if (bad) std::printf("%d wrong\n", bad);
    return bad != 0;
}
