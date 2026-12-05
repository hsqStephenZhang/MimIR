#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" float* twice_big(float*);

int main() {
    std::vector<float> x(10000003);
    for (size_t i = 0; i != x.size(); ++i)
        x[i] = float(i % 1000003);
    int bad = 0;
    for (int rep = 0; rep != 2; ++rep) {
        float* y = twice_big(x.data());
        for (size_t i = 0; i != x.size(); ++i)
            if (y[i] != 2 * x[i] && bad++ < 5) std::fprintf(stderr, "y[%zu] = %g, want %g\n", i, y[i], 2 * x[i]);
        std::free(y);
    }
    return bad != 0;
}
