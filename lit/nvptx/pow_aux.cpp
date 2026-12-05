#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <limits>

extern "C" {
float* pow_f32(float*, float*);
double* pow_f64(double*, double*);
float* cube_f32(float*);
float* cbrt_f32(float*);
float* tgamma_f32(float*);
float* lgamma_f32(float*);
}

constexpr int N = 24;

template<class T>
void inputs(T* x, T* y) {
    T inf   = std::numeric_limits<T>::infinity();
    T xs[N] = {-2.5, -2.5, -2.5, -2, 0, 0, -0., 0, 1, 1, 2, 2, 3.5, 0.5, -1, -1, 2, 10, 1e-3, -inf, inf, -3, 7, 1.5};
    T ys[N]
        = {3,    2,   0.5, -3,  0, -1, -1, 3,       inf, std::numeric_limits<T>::quiet_NaN(), -inf, 0.5, 2.25, -2, inf,
           -inf, 100, -30, 1.5, 3, -2, 1,  1.0 / 3, 31};
    for (int i = 0; i != N; ++i)
        x[i] = xs[i], y[i] = ys[i];
}

template<class T>
int check(const char* name, T* got, const T* x, const T* y, T rel) {
    int bad = 0;
    for (int i = 0; i != N; ++i) {
        T want  = std::pow(x[i], y[i]);
        bool ok = std::isnan(want)              ? std::isnan(got[i])
                : std::isinf(want) || want == 0 ? got[i] == want && std::signbit(got[i]) == std::signbit(want)
                                                : std::abs(got[i] - want) <= rel * std::abs(want);
        if (!ok)
            ++bad, std::fprintf(stderr, "%s: pow(%g, %g) = %g, want %g\n", name, double(x[i]), double(y[i]),
                                double(got[i]), double(want));
    }
    return bad;
}

int main() {
    float xf[N], yf[N];
    double xd[N], yd[N];
    inputs(xf, yf);
    inputs(xd, yd);
    int bad = check("f32", pow_f32(xf, yf), xf, yf, 4e-7f) + check("f64", pow_f64(xd, yd), xd, yd, 1e-15);
    float three[N];
    for (int i = 0; i != N; ++i)
        three[i] = 3;
    bad += check("cube", cube_f32(xf), xf, three, 4e-7f);
    return bad != 0;
}
