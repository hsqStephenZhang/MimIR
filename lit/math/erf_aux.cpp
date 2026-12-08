#include <cmath>
#include <cstdio>
#include <initializer_list>

extern "C" float erf_f32(float);
extern "C" float aerf_f32(float);

static double ulps(float y, double want) {
    float w = std::fabs(float(want));
    float u = std::nextafter(w, INFINITY) - w;
    if (!(u > 0)) u = 0x1p-149f;
    return std::fabs(double(y) - want) / u;
}

int main() {
    int bad = 0;
    double worst = 0;
    for (int i = 0; i <= 400000; ++i) {
        float x     = -5.0f + 10.0f * float(i) / 400000;
        double want = std::erf(double(x));
        if (erf_f32(x) != float(want)) ++bad;
        worst = std::fmax(worst, ulps(aerf_f32(x), want));
    }
    for (int e = -149; e < 0; ++e) {
        float x = std::ldexp(1.37f, e);
        worst   = std::fmax(worst, std::fmax(ulps(aerf_f32(x), std::erf(double(x))), ulps(aerf_f32(-x), std::erf(-double(x)))));
    }
    // The bound measured over all floats is 1.07 ulp.
    if (worst > 1.08) ++bad;
    for (float x : {0x1p-140f, -0x1p-30f, 0.999999f, 1.0f, 3.9f, 4.5f, 1e30f})
        if (erf_f32(x) != float(std::erf(double(x)))) ++bad;
    for (auto f : {erf_f32, aerf_f32})
        if (!std::isnan(f(NAN)) || f(INFINITY) != 1.0f || f(-INFINITY) != -1.0f || !std::signbit(f(-0.0f))
            || f(0.0f) != 0.0f || f(3.92f) != 1.0f || f(-1e30f) != -1.0f)
            ++bad;
    if (bad) std::printf("%d wrong, worst %.3f ulp\n", bad, worst);
    return bad != 0;
}
