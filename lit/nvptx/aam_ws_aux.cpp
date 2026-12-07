#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x    = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            x = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

extern "C" void* ws_deep(const uint16_t* a, const uint16_t* b);

int main() {
    constexpr int M = 256, N = 256, K = 2048;
    std::vector<uint16_t> a(M * K), b(K * N);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = f32_to_f16(float(int((i * 7 + 1) % 13) - 6) * 0.125f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = f32_to_f16(float(int((i * 5 + 3) % 11) - 5) * 0.125f);
    auto* got      = static_cast<float*>(ws_deep(a.data(), b.data()));
    double max_err = 0.0;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += double(f16_to_f32(a[i * K + k])) * double(f16_to_f32(b[k * N + j]));
            max_err = std::fmax(max_err, std::fabs(double(got[i * N + j]) - ref));
        }
    std::free(got);
    if (max_err > 1e-2) {
        std::fprintf(stderr, "FAIL ws_deep: max_err=%.6g\n", max_err);
        return 1;
    }
    std::printf("PASS ws_deep max_err=%.2e\n", max_err);
    return 0;
}
