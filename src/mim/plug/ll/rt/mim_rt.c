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
#include <stdint.h>
#include <stdlib.h>

#if defined(__linux__)
#    include <sys/mman.h>
#endif

/// Size in bytes of a `jmp_buf`, used by `clos.alloc_jmpbuf` to reserve stack space.
/// The size is platform- and libc-dependent, so we let the C compiler compute it rather than
/// hard-coding it in the backend.
int64_t mim_jmpbuf_size(void) { return (int64_t)sizeof(jmp_buf); }

/// Allocates @p n bytes, rounded up to whole 2 MiB pages, aligned to and advised for transparent huge pages.
/// A fresh buffer then faults once per huge page instead of once per 4 KiB page.
void* mim_alloc_huge(int64_t n) {
#if defined(_WIN32)
    return malloc((size_t)n);
#else
    const int64_t huge = INT64_C(2) << 20;
    int64_t size       = (n + huge - 1) / huge * huge;
    void* p            = NULL;
    // Not `aligned_alloc`, which the emitted module may declare itself.
    if (posix_memalign(&p, (size_t)huge, (size_t)size)) return NULL;
#    if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(p, (size_t)size, MADV_HUGEPAGE);
#    endif
    return p;
#endif
}
