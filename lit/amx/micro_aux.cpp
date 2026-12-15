#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <sys/syscall.h>
#include <unistd.h>

extern "C" void gemm_16x32(uint16_t*, uint16_t*, float*, int64_t);

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

int main() {
    if (syscall(SYS_arch_prctl, 0x1023, 18)) return std::puts("no AMX permission"), 2;
    const int M = 16, N = 32, K = 96;
    std::vector<uint16_t> a(M * K), b(K * N), bp(K * N);
    std::vector<float> c(M * N);
    for (int i = 0; i != M * K; ++i) a[i] = bf16(float((i * 7) % 11 - 5) / 8);
    for (int i = 0; i != K * N; ++i) b[i] = bf16(float((i * 5) % 13 - 6) / 16);
    for (int k = 0; k != K; ++k)
        for (int n = 0; n != N; ++n) bp[(k / 2) * 2 * N + 2 * n + k % 2] = b[k * N + n];
    gemm_16x32(a.data(), bp.data(), c.data(), K);
    int bad = 0;
    for (int i = 0; i != M; ++i)
        for (int j = 0; j != N; ++j) {
            double s = 0;
            for (int k = 0; k != K; ++k) s += double(f32(a[i * K + k])) * f32(b[k * N + j]);
            if (!(std::fabs(c[i * N + j] - s) <= 1e-4 * (1 + std::fabs(s)))) ++bad;
        }
    std::printf("amx micro 16x32x%d: %d of %d cells wrong\n", K, bad, M * N);
    return bad != 0;
}
