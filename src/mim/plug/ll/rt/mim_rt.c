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

#if !defined(_WIN32)
typedef struct {
    void* ptr;
    int64_t cap;
    _Atomic(int) in_use;
} MimPoolEntry;

enum { kMimHugePool = 32, kMimTlsPool = 32 };
static MimPoolEntry mim_huge_pool[kMimHugePool];
static atomic_flag mim_huge_lock = ATOMIC_FLAG_INIT;

typedef struct {
    void* ptr;
    int64_t cap;
    int in_use;
} MimTlsEntry;

static _Thread_local MimTlsEntry mim_tls_pool[kMimTlsPool];
static _Thread_local unsigned mim_tls_evict = 0;

static void mim_huge_lock_acquire(void) {
    while (atomic_flag_test_and_set_explicit(&mim_huge_lock, memory_order_acquire)) {}
}
static void mim_huge_lock_release(void) { atomic_flag_clear_explicit(&mim_huge_lock, memory_order_release); }
#endif

/// Allocates @p n bytes, rounded up to whole 2 MiB pages, aligned to and advised for transparent huge pages.
/// Reuses freed huge buffers from a persistent pool so repeated kernel calls avoid `mmap`/`munmap` TLB shootdowns
/// and kernel page-zeroing (`clear_page_erms`).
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
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
        mallopt(M_TOP_PAD, 32 << 20);
    }
#    endif
    const int64_t huge = INT64_C(2) << 20;
    int64_t size       = (n + huge - 1) / huge * huge;

    // Fast path: reuse a previously freed huge buffer of matching capacity.
    mim_huge_lock_acquire();
    int best = -1, empty = -1, evict = -1;
    for (int i = 0; i < kMimHugePool; ++i) {
        if (!mim_huge_pool[i].ptr) {
            if (empty < 0) empty = i;
            continue;
        }
        if (atomic_load_explicit(&mim_huge_pool[i].in_use, memory_order_relaxed)) continue;
        if (mim_huge_pool[i].cap >= size && mim_huge_pool[i].cap <= size * 2) {
            if (best < 0 || mim_huge_pool[i].cap < mim_huge_pool[best].cap) best = i;
        } else if (evict < 0) {
            evict = i;
        }
    }
    if (best >= 0) {
        atomic_store_explicit(&mim_huge_pool[best].in_use, 1, memory_order_relaxed);
        void* p = mim_huge_pool[best].ptr;
        mim_huge_lock_release();
        return p;
    }
    mim_huge_lock_release();

    void* p = NULL;
    // Not `aligned_alloc`, which the emitted module may declare itself.
    if (posix_memalign(&p, (size_t)huge, (size_t)size)) return NULL;
#    if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(p, (size_t)size, MADV_HUGEPAGE);
#    endif

    mim_huge_lock_acquire();
    int slot = -1;
    void* to_free = NULL;
    for (int i = 0; i < kMimHugePool; ++i) {
        if (!mim_huge_pool[i].ptr) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        for (int i = 0; i < kMimHugePool; ++i) {
            if (!atomic_load_explicit(&mim_huge_pool[i].in_use, memory_order_relaxed)) {
                to_free = mim_huge_pool[i].ptr;
                slot    = i;
                break;
            }
        }
    }
    if (slot >= 0) {
        mim_huge_pool[slot].ptr = p;
        mim_huge_pool[slot].cap = size;
        atomic_store_explicit(&mim_huge_pool[slot].in_use, 1, memory_order_relaxed);
    }
    mim_huge_lock_release();
    if (to_free) free(to_free);
    return p;
#endif
}

/// Allocates a 64-byte-aligned per-thread workspace buffer (`> 4 KiB` and `< 2 MiB`) from a lock-free
/// thread-local persistent cache, eliminating repeated `mmap`/`munmap` and glibc arena contention inside OpenMP loops.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((malloc))
#endif
void* mim_alloc_ws(int64_t n) {
#if defined(_WIN32)
    return malloc((size_t)n);
#else
    int64_t size = (n + 63) / 64 * 64;
    int best = -1, empty = -1;
    for (int i = 0; i < kMimTlsPool; ++i) {
        if (!mim_tls_pool[i].ptr) {
            if (empty < 0) empty = i;
            continue;
        }
        if (mim_tls_pool[i].in_use) continue;
        if (mim_tls_pool[i].cap >= size && mim_tls_pool[i].cap <= size * 2) {
            if (best < 0 || mim_tls_pool[i].cap < mim_tls_pool[best].cap) best = i;
        }
    }
    if (best >= 0) {
        mim_tls_pool[best].in_use = 1;
        return mim_tls_pool[best].ptr;
    }

    void* p = NULL;
    if (posix_memalign(&p, 64, (size_t)size)) return NULL;

    int slot = empty;
    if (slot < 0) {
        for (int k = 0; k < kMimTlsPool; ++k) {
            int idx = (int)((mim_tls_evict + (unsigned)k) % kMimTlsPool);
            if (!mim_tls_pool[idx].in_use) {
                free(mim_tls_pool[idx].ptr);
                slot          = idx;
                mim_tls_evict = (unsigned)(idx + 1) % kMimTlsPool;
                break;
            }
        }
    }
    if (slot >= 0) {
        mim_tls_pool[slot].ptr    = p;
        mim_tls_pool[slot].cap    = size;
        mim_tls_pool[slot].in_use = 1;
    }
    return p;
#endif
}

/// Returns a buffer allocated by `mim_alloc_ws`, `mim_alloc_huge`, `aligned_alloc`, or `malloc` to its pool or libc.
void mim_free_buf(void* p) {
    if (!p) return;
#if !defined(_WIN32)
    for (int i = 0; i < kMimTlsPool; ++i) {
        if (mim_tls_pool[i].ptr == p) {
            mim_tls_pool[i].in_use = 0;
            return;
        }
    }
    mim_huge_lock_acquire();
    for (int i = 0; i < kMimHugePool; ++i) {
        if (mim_huge_pool[i].ptr == p) {
            atomic_store_explicit(&mim_huge_pool[i].in_use, 0, memory_order_release);
            mim_huge_lock_release();
            return;
        }
    }
    mim_huge_lock_release();
#endif
    free(p);
}
