#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* relu_chain(float*, float*, float*);
}

using Mat = std::vector<double>;

static std::vector<float> fill(size_t n, int p, int q) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(int((i * p) % q) - q / 2) / 8.0f;
    return v;
}

static Mat dbl(const std::vector<float>& v) { return Mat(v.begin(), v.end()); }

static Mat mm(const Mat& a, const Mat& b, int M, int K, int N) {
    Mat c(M * N);
    for (int i = 0; i != M; ++i)
        for (int k = 0; k != K; ++k)
            for (int j = 0; j != N; ++j)
                c[i * N + j] += a[i * K + k] * b[k * N + j];
    return c;
}

static Mat relu(Mat a) {
    for (auto& x : a)
        x = x < 0 ? 0.0 : x;
    return a;
}

static int check(const char* name, float* got, const Mat& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-3 * (1.0 + std::fabs(want[i]))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    std::free(got);
    return bad;
}

int main() {
    auto a = fill(40 * 24, 7, 11), b = fill(24 * 36, 5, 13), e = fill(36 * 20, 5, 9);
    auto ab = mm(dbl(a), dbl(b), 40, 24, 36);
    return check("relu_chain", relu_chain(a.data(), b.data(), e.data()), mm(relu(ab), dbl(e), 40, 36, 20)) != 0;
}
