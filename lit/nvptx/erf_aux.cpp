#include <cmath>
#include <cstdlib>

extern "C" {
float* erf_f32(float*);
float* erfc_f32(float*);
double* erf_f64(double*);
double* erfc_f64(double*);
}

template<class T, class F>
bool check(T* (*kernel)(T*), F reference, T tolerance) {
    T input[17];
    for (int i = 0; i != 17; ++i)
        input[i] = T(i - 8) / T(4);
    auto output = kernel(input);
    bool ok     = true;
    for (int i = 0; i != 17; ++i)
        ok &= std::abs(output[i] - reference(input[i])) <= tolerance;
    std::free(output);
    return ok;
}

int main() {
    return !(check(
                 erf_f32, [](float x) { return std::erf(x); }, 1e-6f)
             && check(
                 erfc_f32, [](float x) { return std::erfc(x); }, 1e-6f)
             && check(
                 erf_f64, [](double x) { return std::erf(x); }, 1e-14)
             && check(erfc_f64, [](double x) { return std::erfc(x); }, 1e-14));
}
