#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
float* softmax_few(float*);
float* softmax_wide(float*);
float* softmax_many(float*);
float* log_softmax(float*);
float* layer_norm(float*);
float* col_norm(float*);
}

enum Kind { Softmax, LogSoftmax, LayerNorm };

static int check(const char* name, float* (*f)(float*), Kind kind, int rows, int cols) {
    std::vector<float> x(size_t(rows) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 37 % 101) - 50) * 0.1f;
    float* y = f(x.data());
    int bad  = 0;
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[size_t(r) * cols];
        double mx = -INFINITY, sum = 0, mean = 0, var = 0;
        for (int c = 0; c < cols; ++c) mx = std::fmax(mx, xr[c]), mean += xr[c];
        mean /= cols;
        for (int c = 0; c < cols; ++c) sum += std::exp(xr[c] - mx), var += (xr[c] - mean) * (xr[c] - mean);
        var /= cols;
        for (int c = 0; c < cols; ++c) {
            double ref = kind == Softmax    ? std::exp(xr[c] - mx) / sum
                       : kind == LogSoftmax ? xr[c] - mx - std::log(sum)
                                            : (xr[c] - mean) / std::sqrt(var + 1e-5);
            double got = y[size_t(r) * cols + c];
            if (std::fabs(got - ref) > 1e-4 * (1 + std::fabs(ref)) && bad++ < 5)
                std::fprintf(stderr, "%s[%d, %d]: got %g want %g\n", name, r, c, got, ref);
        }
    }
    std::free(y);
    return bad;
}

static int check_cols() {
    int rows = 300, cols = 64, bad = 0;
    std::vector<float> x(size_t(rows) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(i * 13 % 7 + 1);
    float* y = col_norm(x.data());
    for (int c = 0; c < cols; ++c) {
        double s = 0;
        for (int r = 0; r < rows; ++r) s += x[size_t(r) * cols + c];
        for (int r = 0; r < rows; ++r)
            if (std::fabs(y[size_t(r) * cols + c] - x[size_t(r) * cols + c] / s) > 1e-6 && bad++ < 5)
                std::fprintf(stderr, "col_norm[%d, %d]: got %g\n", r, c, y[size_t(r) * cols + c]);
    }
    std::free(y);
    return bad;
}

int main() {
    int bad = check("softmax_few", softmax_few, Softmax, 37, 3000);
    bad += check("softmax_wide", softmax_wide, Softmax, 16, 2048);
    bad += check("softmax_many", softmax_many, Softmax, 3 * 3003, 197);
    bad += check("log_softmax", log_softmax, LogSoftmax, 9000, 64);
    bad += check("layer_norm", layer_norm, LayerNorm, 9000, 96);
    bad += check_cols();
    return bad != 0;
}
