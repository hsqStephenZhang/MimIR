#include <cmath>
#include <cstdio>
#include <cstdlib>

extern "C" {
float* scale_row(float*);
float* twice(float*);
}

int main() {
    int bad = 0;
    float x[256], sum = 0;
    for (int i = 0; i != 256; ++i) sum += x[i] = float(i % 7) / 8.0f;
    float* y = scale_row(x);
    for (int i = 0; i != 256; ++i)
        if (std::fabs(y[i] - x[i] * 2 * sum) > 1e-3f * (1.0f + std::fabs(x[i] * 2 * sum))) ++bad;
    std::free(y);
    float one = 1.5f;
    float* z  = twice(&one);
    if (*z != 3.0f) ++bad;
    std::free(z);
    if (bad) std::printf("FAIL bad=%d\n", bad);
    else std::printf("single row passed\n");
    return bad != 0;
}
