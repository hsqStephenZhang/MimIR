#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

struct Two {
    float* a;
    float* b;
};

extern "C" {
float* softmax(float*);
float* mm_mm(float*, float*, float*);
Two two_stats(float*);
float* layer_norm(float*);
Two prod_stats(float*, float*);
float* flash_shape(float*, float*, float*);
float* online_shape(float*);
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

int main() {
    int bad     = 0;
    const int R = 37, C = 53, K = 24, N = 16, M = 20;
    auto x = fill(R * C, 1), a = fill(R * K, 2), b = fill(K * N, 3), d = fill(N * M, 4);

    std::vector<double> sm(R * C), mm(R * M), sum(R), max(R);
    for (int i = 0; i != R; ++i) {
        double mx = -INFINITY, s = 0;
        for (int j = 0; j != C; ++j)
            mx = std::fmax(mx, x[i * C + j]);
        for (int j = 0; j != C; ++j)
            s += std::exp(x[i * C + j] - mx);
        for (int j = 0; j != C; ++j)
            sm[i * C + j] = std::exp(x[i * C + j] - mx) / s;
        sum[i] = 0, max[i] = -INFINITY;
        for (int j = 0; j != C; ++j)
            sum[i] += std::exp(double(x[i * C + j])), max[i] = std::fmax(max[i], std::exp(double(x[i * C + j])));
        for (int m = 0; m != M; ++m) {
            double acc = 0;
            for (int n = 0; n != N; ++n) {
                double t = 0;
                for (int k = 0; k != K; ++k)
                    t += double(a[i * K + k]) * b[k * N + n];
                acc += t * d[n * M + m];
            }
            mm[i * M + m] = acc;
        }
    }
    std::vector<double> ln(R * C);
    for (int i = 0; i != R; ++i) {
        double mean = 0, var = 0;
        for (int j = 0; j != C; ++j)
            mean += x[i * C + j];
        mean /= C;
        for (int j = 0; j != C; ++j)
            var += (x[i * C + j] - mean) * (x[i * C + j] - mean);
        var /= C;
        for (int j = 0; j != C; ++j)
            ln[i * C + j] = (x[i * C + j] - mean) / std::sqrt(var + 0.00001);
    }
    bad += check("layer_norm", layer_norm(x.data()), ln);
    auto b2 = fill(K * C, 5);
    std::vector<double> ps(R), pm(R, -INFINITY);
    for (int i = 0; i != R; ++i)
        for (int j = 0; j != C; ++j) {
            double t = 0;
            for (int k = 0; k != K; ++k)
                t += double(a[i * K + k]) * b2[k * C + j];
            ps[i] += t, pm[i] = std::fmax(pm[i], t);
        }
    auto st = prod_stats(a.data(), b2.data());
    bad += check("prod_stats.sum", st.a, ps);
    bad += check("prod_stats.max", st.b, pm);
    auto v2 = fill(C * M, 6);
    std::vector<double> fs(R, -INFINITY), os(R * C);
    for (int i = 0; i != R; ++i) {
        std::vector<double> srow(C);
        for (int j = 0; j != C; ++j)
            for (int k = 0; k != K; ++k)
                srow[j] += double(a[i * K + k]) * b2[k * C + j];
        for (int m = 0; m != M; ++m) {
            double t = 0;
            for (int j = 0; j != C; ++j)
                t += srow[j] * v2[j * M + m];
            fs[i] = std::fmax(fs[i], t);
        }
        double mx = -INFINITY;
        for (int j = 0; j != C; ++j)
            mx = std::fmax(mx, x[i * C + j]);
        for (int j = 0; j != C; ++j)
            os[i * C + j] = x[i * C + j] - mx;
    }
    bad += check("flash_shape", flash_shape(a.data(), b2.data(), v2.data()), fs);
    bad += check("online_shape", online_shape(x.data()), os);
    bad += check("softmax", softmax(x.data()), sm);
    bad += check("mm_mm", mm_mm(a.data(), b.data(), d.data()), mm);
    auto two = two_stats(x.data());
    bad += check("two_stats.sum", two.a, sum);
    bad += check("two_stats.max", two.b, max);
    return bad != 0;
}
