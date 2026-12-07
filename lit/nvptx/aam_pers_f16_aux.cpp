#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <vector>

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint16_t sign = (x >> 16) & 0x8000u;
    int exp       = int((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return sign;
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint16_t(exp) << 10) | uint16_t(mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, x = sign;
    if (exp != 0) x = sign | ((exp + 112) << 23) | (mant << 13);
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

extern "C" void* pers_f16(const uint16_t* a, const uint16_t* b);

// Checks all columns of every 61st row and of the last row against an exact reference, to F16 precision.
int main() {
    constexpr int M = 4096, N = 2000, K = 512;
    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = f32_to_f16(float(int((i * 7 + 1) % 13) - 6) * 0.125f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = f32_to_f16(float(int((i * 5 + 3) % 11) - 5) * 0.125f);
    auto* got    = static_cast<uint16_t*>(pers_f16(a.data(), b.data()));
    long bad     = 0;
    double worst = 0.0;
    for (int i = 0; i < M; i = i == M - 1 ? M : std::min(M - 1, i + 61))
        for (int j = 0; j < N; ++j) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += double(f16_to_f32(a[size_t(i) * K + k])) * double(f16_to_f32(b[size_t(k) * N + j]));
            double err = std::fabs(ref - f16_to_f32(got[size_t(i) * N + j])) / (std::fabs(ref) * 2e-3 + 1e-2);
            worst      = std::fmax(worst, err);
            bad += err >= 1;
        }
    std::free(got);
    if (bad) {
        std::fprintf(stderr, "FAIL pers_f16: %ld bad, max_err=%.3g\n", bad, worst);
        return 1;
    }
    std::printf("PASS pers_f16 max_err=%.3g\n", worst);
    return 0;
}
