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
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, x = sign;
    if (exp != 0) x = sign | ((exp + 112) << 23) | (mant << 13);
    float out;
    std::memcpy(&out, &x, 4);
    return out;
}

extern "C" {
void* narrow_odd_m(const uint16_t* a, const uint16_t* b);
void* narrow_bias(const uint16_t* a, const uint16_t* b, const uint16_t* bias);
}

static std::vector<uint16_t> fill(int n, int salt) {
    std::vector<uint16_t> v(n);
    for (int i = 0; i < n; ++i) v[i] = f32_to_f16(float((i * 7 + salt) % 13 - 6) * 0.125f);
    return v;
}

static int check(const char* name, int M, int N, int K, const uint16_t* a, const uint16_t* b, const uint16_t* bias, const uint16_t* got) {
    double max_err = 0;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double ref = bias ? f16_to_f32(bias[j]) : 0.0;
            for (int k = 0; k < K; ++k) ref += double(f16_to_f32(a[i * K + k])) * double(f16_to_f32(b[k * N + j]));
            max_err = std::fmax(max_err, std::fabs(ref - f16_to_f32(got[i * N + j])) / (std::fabs(ref) * 2e-3 + 1e-2));
        }
    std::printf("%s %s max_err=%.3g\n", max_err < 1 ? "PASS" : "FAIL", name, max_err);
    return max_err < 1 ? 0 : 1;
}

int main() {
    int fails = 0;
    {
        auto a = fill(141 * 136, 1), b = fill(136 * 152, 3);
        auto* out = static_cast<uint16_t*>(narrow_odd_m(a.data(), b.data()));
        fails += check("narrow_odd_m", 141, 152, 136, a.data(), b.data(), nullptr, out);
        std::free(out);
    }
    {
        auto a = fill(128 * 128, 5), b = fill(128 * 256, 7), bias = fill(256, 9);
        auto* out = static_cast<uint16_t*>(narrow_bias(a.data(), b.data(), bias.data()));
        fails += check("narrow_bias", 128, 256, 128, a.data(), b.data(), bias.data(), out);
        std::free(out);
    }
    return fails;
}
