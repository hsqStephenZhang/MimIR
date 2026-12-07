#include <cmath>
#include <cstdio>
#include <initializer_list>

extern "C" float erf_f32(float);

int main() {
    int bad = 0;
    for (int i = 0; i <= 400000; ++i) {
        float x    = -5.0f + 10.0f * float(i) / 400000;
        float want = float(std::erf(double(x)));
        if (erf_f32(x) != want) ++bad;
    }
    for (float x : {0x1p-140f, -0x1p-30f, 0.999999f, 1.0f, 3.9f, 4.5f, 1e30f})
        if (erf_f32(x) != float(std::erf(double(x)))) ++bad;
    if (!std::isnan(erf_f32(NAN)) || erf_f32(INFINITY) != 1.0f || erf_f32(-INFINITY) != -1.0f
        || !std::signbit(erf_f32(-0.0f)))
        ++bad;
    if (bad) std::printf("%d wrong\n", bad);
    return bad != 0;
}
