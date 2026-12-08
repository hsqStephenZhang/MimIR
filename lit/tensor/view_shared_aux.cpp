// Checks `shared` (padded by 2) and `handed` against a reference product; without NO_COUNT, also that each leaves only its result allocated.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vector>

extern "C" {
float* shared(float*, float*);
float* handed(float*, float*);

#ifndef NO_COUNT
void* __real_malloc(size_t);
void* __real_aligned_alloc(size_t, size_t);
void* __real_calloc(size_t, size_t);
void __real_free(void*);

static bool counting = false;
static int mallocs = 0, frees = 0;

void* __wrap_malloc(size_t n) {
    if (counting) ++mallocs;
    return __real_malloc(n);
}

void* __wrap_aligned_alloc(size_t a, size_t n) {
    if (counting) ++mallocs;
    return __real_aligned_alloc(a, n);
}

void* __wrap_calloc(size_t n, size_t k) {
    if (counting) ++mallocs;
    return __real_calloc(n, k);
}

void __wrap_free(void* p) {
    if (counting && p) ++frees;
    __real_free(p);
}
#else
static bool counting = false;
static int mallocs = 1, frees = 0;
#endif
}

static int check(const char* name, float* (*f)(float*, float*), float scale, int off) {
    std::vector<float> a(8 * 16), b(16 * 12);
    for (int i = 0; i != 8 * 16; ++i) a[i] = float(i % 7) - 3.0f;
    for (int i = 0; i != 16 * 12; ++i) b[i] = float(i % 5) - 2.0f;
    mallocs = 0, frees = 0;
    counting = true;
    float* y = f(a.data(), b.data());
    counting = false;
    int bad = 0;
    for (int i = 0; i != 8; ++i)
        for (int j = 0; j != 12; ++j) {
            float r = 0;
            for (int k = 0; k != 16; ++k) r += a[i * 16 + k] * b[k * 12 + j];
            if (std::fabs(y[off + i * 12 + j] - scale * r) > 1e-3f) ++bad;
        }
    std::free(y);
#ifndef NO_COUNT
    if (frees + 1 != mallocs) {
        std::printf("%s made %d allocations but freed %d; only its result may stay allocated\n", name, mallocs, frees);
        return 1;
    }
#endif
    if (bad) std::printf("%s: %d wrong cells\n", name, bad);
    return bad != 0;
}

int main() { return check("shared", shared, 3.0f, 2) | check("handed", handed, 1.0f, 0); }
