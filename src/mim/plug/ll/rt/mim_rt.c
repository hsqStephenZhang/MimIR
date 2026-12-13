// Runtime wrappers for the MimIR `ll` backend.
//
// The functions in this file are implemented in C, compiled to textual LLVM IR by `clang`
// at build time (see `add_mim_runtime` in `cmake/Mim.cmake`), and then either embedded into
// or linked with the module emitted by the `ll` backend (selected via `-X ll:rt=embed|extern`).
//
// This lets the emitter offload complex or platform-dependent lowerings to `clang` instead of
// hand-writing raw LLVM IR; see issue #486.
// Wrappers must expose a flat, scalar ABI (no C aggregates across the boundary) so that the
// emitter can lower a Mim intrinsic to a single `call`.

#include <setjmp.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__linux__)
#    include <sys/mman.h>
#endif
#ifdef __GLIBC__
#    include <malloc.h>
#endif

/// Size in bytes of a `jmp_buf`, used by `clos.alloc_jmpbuf` to reserve stack space.
/// The size is platform- and libc-dependent, so we let the C compiler compute it rather than
/// hard-coding it in the backend.
int64_t mim_jmpbuf_size(void) { return (int64_t)sizeof(jmp_buf); }

/// Allocates @p n bytes, rounded up to whole 2 MiB pages, aligned to and advised for transparent huge pages.
/// Keeps freed huge buffers in the brk heap and caches advised `(ptr, size)` pairs so repeated kernel calls
/// avoid `mmap`/`munmap` TLB shootdowns and redundant `madvise` kernel syscalls.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((malloc))
#endif
void* mim_alloc_huge(int64_t n) {
#if defined(_WIN32)
    return malloc((size_t)n);
#else
#    ifdef __GLIBC__
    static atomic_flag kept = ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set(&kept)) {
        mallopt(M_MMAP_THRESHOLD, 1 << 30);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
        mallopt(M_TOP_PAD, 1 << 28);
    }
#    endif
    const int64_t huge = INT64_C(2) << 20;
    int64_t size       = (n + huge - 1) / huge * huge;
    void* p            = NULL;
    // Not `aligned_alloc`, which the emitted module may declare itself.
    if (posix_memalign(&p, (size_t)huge, (size_t)size)) return NULL;
#    if defined(__linux__) && defined(MADV_HUGEPAGE)
    enum { kCache = 16 };
    static _Atomic(uintptr_t) seen_ptr[kCache];
    static _Atomic(int64_t) seen_sz[kCache];
    static _Atomic(unsigned) seen_next = 0;
    uintptr_t up                       = (uintptr_t)p;
    int already                        = 0;
    for (int i = 0; i < kCache; ++i) {
        if (atomic_load_explicit(&seen_ptr[i], memory_order_relaxed) == up
            && atomic_load_explicit(&seen_sz[i], memory_order_relaxed) >= size) {
            already = 1;
            break;
        }
    }
    if (!already) {
        madvise(p, (size_t)size, MADV_HUGEPAGE);
        unsigned slot = atomic_fetch_add_explicit(&seen_next, 1, memory_order_relaxed) % kCache;
        atomic_store_explicit(&seen_ptr[slot], up, memory_order_relaxed);
        atomic_store_explicit(&seen_sz[slot], size, memory_order_relaxed);
    }
#    endif
    return p;
#endif
}
