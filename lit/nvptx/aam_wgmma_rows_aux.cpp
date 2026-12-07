#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

extern "C" float* rows_nt(uint16_t*, uint16_t*, float*);
extern "C" float* rows_nn(uint16_t*, uint16_t*);
extern "C" float* rows_batched(uint16_t*, uint16_t*);
extern "C" float* rows_tf32(float*, float*);

static const int B = 3, S = 100, M = B * S, N = 192, K = 64;

static uint16_t f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint16_t sign = (x >> 16) & 0x8000u;
    int exp       = int((x >> 23) & 0xffu) - 127 + 15;
    if (exp <= 0) return sign;
    return uint16_t(sign | (uint16_t(exp) << 10) | uint16_t((x & 0x7fffffu) >> 13));
}

static float val(int i, int salt) { return float(int((i * (37 + salt)) % (89 + salt)) - 44) / 64.f; }

static int check(const char* name, const float* got, const std::vector<double>& want, double tol) {
    int bad = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (!(std::fabs(got[i] - want[i]) <= tol * (1 + std::fabs(want[i]))) && bad++ < 5)
            std::fprintf(stderr, "%s[%zu]: got %g want %g\n", name, i, got[i], want[i]);
    std::printf("%s: %d bad\n", name, bad);
    return bad;
}

int main() {
    // Values in multiples of 1/64 below 1 are exact in F16 and TF32.
    std::vector<uint16_t> x(M * K), wt(N * K), wn(K * N), wb(B * N * K);
    std::vector<float> xf(M * K), wf(N * K), bias(N);
    for (int i = 0; i < M * K; ++i) x[i] = f16(xf[i] = val(i, 0));
    for (int i = 0; i < N * K; ++i) wt[i] = wn[i] = f16(wf[i] = val(i, 3));
    for (int i = 0; i < B * N * K; ++i) wb[i] = f16(val(i, 7));
    for (int n = 0; n < N; ++n) bias[n] = float(n % 7) - 3.f;

    std::vector<double> nt(M * N), nn(M * N), bt(M * N);
    for (int r = 0; r < M; ++r)
        for (int n = 0; n < N; ++n) {
            double a = 0, c = 0, d = 0;
            for (int k = 0; k < K; ++k) {
                a += double(xf[r * K + k]) * wf[n * K + k];
                c += double(xf[r * K + k]) * wf[k * N + n];
                d += double(xf[r * K + k]) * val((r / S * N + n) * K + k, 7);
            }
            nt[r * N + n] = a + bias[n];
            nn[r * N + n] = c;
            bt[r * N + n] = d;
        }
    int bad = 0;
    float* o;
    bad += check("rows_nt", o = rows_nt(x.data(), wt.data(), bias.data()), nt, 1e-4), std::free(o);
    bad += check("rows_nn", o = rows_nn(x.data(), wn.data()), nn, 1e-4), std::free(o);
    bad += check("rows_batched", o = rows_batched(x.data(), wb.data()), bt, 1e-4), std::free(o);
    std::vector<double> tf(nt);
    for (int r = 0; r < M; ++r)
        for (int n = 0; n < N; ++n)
            tf[r * N + n] -= bias[n];
    bad += check("rows_tf32", o = rows_tf32(xf.data(), wf.data()), tf, 1e-4), std::free(o);
    return bad != 0;
}
