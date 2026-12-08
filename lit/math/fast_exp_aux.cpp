#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

extern "C" float fexp(float);
extern "C" float sexp(float);
extern "C" float aexp(float);

static double ulps(float y, double want) {
    float w = std::fabs(float(want));
    float u = std::nextafter(w, INFINITY) - w;
    if (!(u > 0) || std::isinf(u)) u = 0x1p-149f;
    return std::fabs(double(y) - want) / u;
}

int main() {
    int bad = 0;
    double worst = 0;
    for (int i = 0; i <= 2000000; ++i) {
        float x     = -105.0f + 195.0f * float(i) / 2000000;
        double want = std::exp(double(x));
        if (sexp(x) != float(want)) ++bad;
        if (std::isinf(float(want))) {
            if (aexp(x) != INFINITY || fexp(x) != INFINITY) ++bad;
            continue;
        }
        worst = std::fmax(worst, std::fmax(ulps(aexp(x), want), ulps(fexp(x), want)));
    }
    // The bound measured over all floats is 0.853 ulp.
    if (worst > 0.86) ++bad;
    for (float x : {-104.5f, -103.9f, -88.0f, 88.7f, 88.8f, 0x1p-140f, -0.0f})
        if (sexp(x) != float(std::exp(double(x)))) ++bad;
    for (float x : {-103.97f, -103.9f, -100.0f, -90.0f, -87.4f, 0x1p-140f, -0.0f, 88.72283f})
        if (aexp(x) != float(std::exp(double(x)))) ++bad;
    if (!std::isnan(sexp(NAN)) || sexp(INFINITY) != INFINITY || sexp(-INFINITY) != 0.0f) ++bad;
    if (fexp(-INFINITY) != 0.0f || fexp(INFINITY) != INFINITY || fexp(0.0f) != 1.0f) ++bad;
    if (!std::isnan(aexp(NAN)) || aexp(INFINITY) != INFINITY || aexp(89.0f) != INFINITY || aexp(-INFINITY) != 0.0f
        || aexp(-104.0f) != 0.0f || aexp(-1e30f) != 0.0f)
        ++bad;
    if (bad) std::printf("%d wrong, worst %.3f ulp\n", bad, worst);
    return bad != 0;
}
