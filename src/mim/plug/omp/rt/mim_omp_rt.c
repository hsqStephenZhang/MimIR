// Runtime wrapper for the MimIR `omp` plugin; see `ll/rt/mim_rt.c` for how such wrappers reach the output.

#include <omp.h>
#include <stdatomic.h>
#include <stdint.h>

#ifdef __GLIBC__
#    include <malloc.h>
#endif

/// Keeps freed buffers in the heap: a kernel allocates its scratch on every call, and by default glibc maps
/// and faults in every large one anew.
static void mim_keep_heap(void) {
#ifdef __GLIBC__
    static atomic_flag done = ATOMIC_FLAG_INIT;
    if (atomic_flag_test_and_set(&done)) return;
    mallopt(M_MMAP_THRESHOLD, 1 << 30);
    mallopt(M_TRIM_THRESHOLD, 1 << 30);
    mallopt(M_TOP_PAD, 1 << 28);
#endif
}

/// Runs `body` over `[begin, end)` with stride `step`, handing every thread one contiguous chunk `[lo, hi)`.
/// Each thread's chunk holds the same number of iterations (up to one), so a uniform loop nest stays balanced.
void mim_par_for(int64_t begin, int64_t end, int64_t step, void (*body)(void*, int64_t, int64_t), void* env) {
    if (step <= 0 || begin >= end) return;
    mim_keep_heap();
    int64_t n = 1 + (end - begin - 1) / step;
    if (n == 1 || omp_get_max_threads() == 1 || omp_in_parallel()) {
        body(env, begin, end);
        return;
    }

#pragma omp parallel
    {
        int64_t t     = omp_get_thread_num();
        int64_t nt    = omp_get_num_threads();
        int64_t chunk = n / nt;
        int64_t rem   = n % nt;
        int64_t lo    = t * chunk + (t < rem ? t : rem);
        int64_t hi    = lo + chunk + (t < rem ? 1 : 0);
        if (lo < hi) body(env, begin + lo * step, hi == n ? end : begin + hi * step);
    }
}
