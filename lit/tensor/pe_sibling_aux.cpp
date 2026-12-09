#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* softmax(float*);
float* softmax_big(float*);
float* layer(float*);
float* layer_big(float*);
}

static std::vector<float> fill(size_t n, int p, int q) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int((i * p) % q) - q / 2) / 8.0f;
    return v;
}

// allclose against an FP32 reference: |got - want| <= 1e-5 + 1e-4 |want|.
static int check(const char* name, float* got, const std::vector<float>& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (!(std::fabs(got[i] - want[i]) <= 1e-5f + 1e-4f * std::fabs(want[i]))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    std::free(got);
    return bad;
}

static std::vector<float> softmax_ref(const std::vector<float>& x, int R, int C) {
    std::vector<float> y(R * C);
    for (int i = 0; i != R; ++i) {
        float mx = -INFINITY, s = 0;
        for (int j = 0; j != C; ++j)
            mx = std::fmax(mx, x[i * C + j]);
        for (int j = 0; j != C; ++j)
            s += std::exp(x[i * C + j] - mx);
        for (int j = 0; j != C; ++j)
            y[i * C + j] = std::exp(x[i * C + j] - mx) / s;
    }
    return y;
}

static std::vector<float> norm_ref(const std::vector<float>& x, int R, int C) {
    std::vector<float> y(R * C);
    for (int i = 0; i != R; ++i) {
        float m = 0, v = 0;
        for (int j = 0; j != C; ++j)
            m += x[i * C + j];
        m /= float(C);
        for (int j = 0; j != C; ++j)
            v += (x[i * C + j] - m) * (x[i * C + j] - m);
        v /= float(C);
        for (int j = 0; j != C; ++j)
            y[i * C + j] = (x[i * C + j] - m) * (1.0f / std::sqrt(v + 1e-5f));
    }
    return y;
}

int main() {
    int bad = 0;
    auto x  = fill(37 * 53, 7, 11);
    auto xb = fill(256 * 1000, 7, 23);
    bad += check("softmax", softmax(x.data()), softmax_ref(x, 37, 53));
    bad += check("softmax_big", softmax_big(xb.data()), softmax_ref(xb, 256, 1000));
    bad += check("layer", layer(x.data()), norm_ref(x, 37, 53));
    bad += check("layer_big", layer_big(xb.data()), norm_ref(xb, 256, 1000));
    return bad != 0;
}
