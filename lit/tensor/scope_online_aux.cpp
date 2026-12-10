#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* sm_online(float*);
float* fl_online(float*, float*, float*);
}

static std::vector<float> fill(size_t n, unsigned p) {
    std::vector<float> v(n);
    for (size_t i = 0; i != n; ++i)
        v[i] = float(((i * 2654435761u + p) >> 8) % 2001) / 1000.0f - 1.0f;
    return v;
}

static int check(const char* name, float* got, const std::vector<double>& want) {
    int bad = 0;
    for (size_t i = 0; i != want.size(); ++i)
        if (std::fabs(got[i] - want[i]) > 1e-4 * (1.0 + std::fabs(want[i]))) ++bad;
    if (bad) std::printf("%s: %d wrong\n", name, bad);
    std::free(got);
    return bad;
}

static void softmax_rows(std::vector<double>& x, int r, int c) {
    for (int i = 0; i != r; ++i) {
        double m = -INFINITY, l = 0;
        for (int j = 0; j != c; ++j) m = std::fmax(m, x[i * c + j]);
        for (int j = 0; j != c; ++j) l += std::exp(x[i * c + j] - m);
        for (int j = 0; j != c; ++j) x[i * c + j] = std::exp(x[i * c + j] - m) / l;
    }
}

int main() {
    const int R = 37, C = 53, K = 24, M = 20;
    int bad = 0;
    auto x  = fill(R * C, 1);
    std::vector<double> sm(x.begin(), x.end());
    softmax_rows(sm, R, C);
    bad += check("sm_online", sm_online(x.data()), sm);

    auto q = fill(R * K, 2), k = fill(K * C, 3), v = fill(C * M, 4);
    std::vector<double> s(R * C), o(R * M);
    for (int i = 0; i != R; ++i)
        for (int j = 0; j != C; ++j)
            for (int d = 0; d != K; ++d) s[i * C + j] += double(q[i * K + d]) * k[d * C + j];
    softmax_rows(s, R, C);
    for (int i = 0; i != R; ++i)
        for (int j = 0; j != C; ++j)
            for (int d = 0; d != M; ++d) o[i * M + d] += s[i * C + j] * v[j * M + d];
    bad += check("fl_online", fl_online(q.data(), k.data(), v.data()), o);
    return bad != 0;
}
