#include <chrono>

template<class... Args>
static double elapsed(int n, void (*fn)(Args...), Args... args) {
    using Clock = std::chrono::steady_clock;
    auto t      = Clock::now();
    for (int i = 0; i < n; ++i)
        fn(args...);
    return std::chrono::duration<double, std::nano>(Clock::now() - t).count();
}

extern "C" double bench(int n, int argc, void* fn, float* x, float* a, float* b, float* c) {
    using Mim   = void (*)(float*);
    using Two   = void (*)(const float*, float*, float*);
    using Three = void (*)(const float*, float*, float*, float*);
    if (argc == 1) return elapsed(n, reinterpret_cast<Mim>(fn), x);
    if (argc == 3) return elapsed(n, reinterpret_cast<Two>(fn), static_cast<const float*>(x), a, b);
    return elapsed(n, reinterpret_cast<Three>(fn), static_cast<const float*>(x), a, b, c);
}
