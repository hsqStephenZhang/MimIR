#include <stdio.h>
#include <stdlib.h>

extern float* flip_sum(float* x);

int main(void) {
    float x[5 * 4];
    for (int i = 0; i < 5 * 4; ++i)
        x[i] = (float)i;
    float* out = flip_sum(x);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j)
            if (out[i * 4 + j] != 2.f * x[(4 - i) * 4 + j]) {
                printf("out[%d][%d] = %g, expected %g\n", i, j, out[i * 4 + j], 2.f * x[(4 - i) * 4 + j]);
                return 1;
            }
    puts("ok");
    return 0;
}
