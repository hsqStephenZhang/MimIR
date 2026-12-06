#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vector>

extern "C" float* attn(float*, float*, float*, float*);

static float tf32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x1000u) & 0xffffe000u;
    std::memcpy(&x, &u, 4);
    return x;
}

int main() {
    const int B = 2, S = 100, H = 2, D = 64;
    std::vector<float> q(B * S * H * D), k(q.size()), v(q.size()), mask(S * S);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float(int(i * 37 % 101) - 50) * 0.02f;
        k[i] = float(int(i * 53 % 97) - 48) * 0.02f;
        v[i] = float(int(i * 29 % 89) - 44) * 0.05f;
    }
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            mask[i * S + j] = j <= i ? 1.f : 0.f;
    float* o = attn(q.data(), k.data(), v.data(), mask.data());
    auto at = [&](const std::vector<float>& x, int b, int s, int h, int d) { return x[((b * S + s) * H + h) * D + d]; };
    int bad = 0;
    double worst = 0;
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < S; ++i) {
                std::vector<double> p(S);
                double mx = -INFINITY, sum = 0;
                for (int j = 0; j < S; ++j) {
                    double s = 0;
                    for (int d = 0; d < D; ++d)
                        s += double(tf32(at(q, b, i, h, d))) * tf32(at(k, b, j, h, d));
                    p[j] = mask[i * S + j] == 0.f ? -INFINITY : s * 0.125;
                    mx   = std::fmax(mx, p[j]);
                }
#ifdef ARGMAX
                // The kernel sums in single precision, so any key within rounding of the maximum may be its largest.
                int hit = -1;
                for (int j = 0; j < S && hit < 0; ++j) {
                    if (p[j] < mx - 1e-4) continue;
                    hit = j;
                    for (int d = 0; d < D; ++d)
                        if (std::fabs(o[((b * H + h) * S + i) * D + d] - tf32(at(v, b, j, h, d))) > 2e-3) hit = -1;
                }
                if (hit < 0) hit = 0;
                for (int j = 0; j < S; ++j)
                    sum += p[j] = j == hit ? 1 : 0;
#else
                for (int j = 0; j < S; ++j)
                    sum += p[j] = std::exp(p[j] - mx);
#endif
                for (int d = 0; d < D; ++d) {
                    double ref = 0;
                    for (int j = 0; j < S; ++j)
                        ref += p[j] / sum * tf32(at(v, b, j, h, d));
                    double got = o[((b * H + h) * S + i) * D + d];
                    double err = std::fabs(got - ref);
                    worst      = std::fmax(worst, err);
                    if (!(err <= 2e-3 * (1 + std::fabs(ref))) && bad++ < 5)
                        std::fprintf(stderr, "attn[%d, %d, %d, %d]: got %g want %g\n", b, h, i, d, got, ref);
                }
            }
    std::printf("max err %g, %d bad\n", worst, bad);
    std::free(o);
    return bad != 0;
}
