#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

extern "C" float* pitched(uint16_t*, uint16_t*);

static const int M = 141, N = 152, K = 136;

static uint16_t f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return uint16_t(((x >> 16) & 0x8000u) | ((((x >> 23) & 0xffu) - 112) << 10) | ((x >> 13) & 0x3ffu));
}

int main() {
    std::vector<uint16_t> a(M * K), b(K * N);
    std::vector<float> fa(M * K), fb(K * N);
    // Positive values exact in F16, so the rebiased exponent and the truncated mantissa are exact.
    for (int i = 0; i != M * K; ++i)
        a[i] = f16(fa[i] = float((i * 7) % 11 - 5) / 8.0f + 4.0f);
    for (int i = 0; i != K * N; ++i)
        b[i] = f16(fb[i] = float((i * 5) % 13 - 6) / 16.0f + 4.0f);
    int bad = 0;
    // Twice: a resident operand is uploaded at the first call only.
    for (int rep = 0; rep != 2; ++rep) {
        auto c = pitched(b.data(), a.data());
        for (int i = 0; i != M; ++i)
            for (int j = 0; j != N; ++j) {
                double s = 0;
                for (int k = 0; k != K; ++k)
                    s += double(fa[i * K + k]) * fb[k * N + j];
                if (!(std::fabs(c[i * N + j] - s) <= 1e-3 * (1.0 + std::fabs(s)))) ++bad;
            }
        std::free(c);
    }
    if (bad) std::printf("%d wrong\n", bad);
    return bad ? 1 : 0;
}
