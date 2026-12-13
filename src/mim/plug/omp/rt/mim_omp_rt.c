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

/// Runs `body` over `[begin, end)` with stride `step`, using hybrid-aware guided work-stealing.
/// Small-to-medium tile counts dispatch 1 tile at a time so fast P-cores claim more tiles than slower E-cores
/// (and uneven workloads like causal attention stay balanced); large iteration counts use guided chunks to keep
/// dispatch overhead O(log n).
void mim_par_for(int64_t begin, int64_t end, int64_t step, void (*body)(void*, int64_t, int64_t), void* env) {
    if (step <= 0 || begin >= end) return;
    mim_keep_heap();
    int64_t n = 1 + (end - begin - 1) / step;
    if (n == 1 || omp_get_max_threads() == 1 || omp_in_parallel()) {
        body(env, begin, end);
        return;
    }

    _Atomic int64_t next = 0;
#pragma omp parallel
    {
        int64_t tid = omp_get_thread_num();
        int64_t nt  = omp_get_num_threads();
        if (tid < n) {
            int64_t hi = tid + 1;
            body(env, begin + tid * step, hi == n ? end : begin + hi * step);
        }
        int64_t rem_total = n - nt;
        if (rem_total > 0) {
            if (n <= 4 * nt) {
                for (;;) {
                    int64_t off = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
                    if (off >= rem_total) break;
                    int64_t cur = nt + off;
                    int64_t hi  = cur + 1;
                    body(env, begin + cur * step, hi == n ? end : begin + hi * step);
                }
            } else {
                for (;;) {
                    int64_t off = atomic_load_explicit(&next, memory_order_relaxed);
                    if (off >= rem_total) break;
                    int64_t rem   = rem_total - off;
                    int64_t chunk = rem / (3 * nt);
                    if (chunk < 1) chunk = 1;
                    if (atomic_compare_exchange_weak_explicit(&next, &off, off + chunk, memory_order_relaxed,
                                                              memory_order_relaxed)) {
                        int64_t cur = nt + off;
                        int64_t hi  = cur + chunk;
                        if (hi > n) hi = n;
                        body(env, begin + cur * step, hi == n ? end : begin + hi * step);
                    }
                }
            }
        }
    }
}
