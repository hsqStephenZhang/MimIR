#include <stdio.h>
#include <stdlib.h>

extern float* flip2(float* x);
extern float* flip_sq(float* x);

int main(void) {
    float x[5 * 4];
    for (int i = 0; i < 5 * 4; ++i)
        x[i] = (float)i;
    float* a = flip2(x);
    float* b = flip_sq(x);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j) {
            float h = 2.f * (float)(4 - i);
            if (a[i * 4 + j] != h + x[i * 4 + j] || b[i * 4 + j] != h * h) {
                printf("[%d][%d]: %g %g, expected %g %g\n", i, j, a[i * 4 + j], b[i * 4 + j], h + x[i * 4 + j], h * h);
                return 1;
            }
        }
    puts("ok");
    return 0;
}
