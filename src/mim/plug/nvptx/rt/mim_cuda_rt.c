// Runtime wrappers for the MimIR `nvptx` backend.
//
// Like `ll`'s `mim_rt.c`, this file is compiled to textual LLVM IR by `clang` at build time (see
// `add_mim_runtime` in `cmake/Mim.cmake`) and embedded into or linked with the host module emitted
// by the `nvptx` backend (`-X nvptx:rt=embed|extern`); see issue #486.
//
// It intentionally does not include <cuda.h>: the wrappers only touch values that the backend
// already has in hand, so they stay self-contained and build without the CUDA toolkit.

#include <stdio.h>
#include <stdlib.h>

/// Aborts the program if a CUDA Driver API call returned a non-zero `CUresult`.
/// The backend emits a call to this after every driver call instead of open-coding error handling.
void mim_cu_check(int result) {
    if (result != 0) {
        fprintf(stderr, "MimIR: CUDA driver error: CUresult %d\n", result);
        abort();
    }
}

struct mim_cu_copy {
    const void* host;
    size_t bytes;
    unsigned long long dptr;
};

static struct mim_cu_copy* mim_cu_copies;
static size_t mim_cu_num_copies, mim_cu_cap_copies;

/// The device copy that `mim_cu_resident_add` recorded for the `bytes` at `host`, or 0.
unsigned long long mim_cu_resident_find(const void* host, size_t bytes) {
    for (size_t i = 0; i != mim_cu_num_copies; ++i)
        if (mim_cu_copies[i].host == host && mim_cu_copies[i].bytes == bytes) return mim_cu_copies[i].dptr;
    return 0;
}

/// Records `dptr` as the device copy of the `bytes` at `host` for the rest of the process.
void mim_cu_resident_add(const void* host, size_t bytes, unsigned long long dptr) {
    if (mim_cu_num_copies == mim_cu_cap_copies) {
        mim_cu_cap_copies = mim_cu_cap_copies ? 2 * mim_cu_cap_copies : 64;
        mim_cu_copies     = realloc(mim_cu_copies, mim_cu_cap_copies * sizeof *mim_cu_copies);
        if (!mim_cu_copies) abort();
    }
    mim_cu_copies[mim_cu_num_copies++] = (struct mim_cu_copy){host, bytes, dptr};
}

struct mim_cu_block {
    size_t bytes;
    unsigned long long dptr;
};

static struct mim_cu_block* mim_cu_pool;
static size_t mim_cu_num_pool, mim_cu_cap_pool;

/// A device block of `bytes` that `mim_cu_pool_give` returned, or 0.
unsigned long long mim_cu_pool_take(size_t bytes) {
    for (size_t i = mim_cu_num_pool; i-- != 0;)
        if (mim_cu_pool[i].bytes == bytes) {
            unsigned long long dptr = mim_cu_pool[i].dptr;
            mim_cu_pool[i]          = mim_cu_pool[--mim_cu_num_pool];
            return dptr;
        }
    return 0;
}

/// Keeps the device block `dptr` of `bytes` for a later `mim_cu_pool_take` instead of freeing it.
void mim_cu_pool_give(unsigned long long dptr, size_t bytes) {
    if (mim_cu_num_pool == mim_cu_cap_pool) {
        mim_cu_cap_pool = mim_cu_cap_pool ? 2 * mim_cu_cap_pool : 64;
        mim_cu_pool     = realloc(mim_cu_pool, mim_cu_cap_pool * sizeof *mim_cu_pool);
        if (!mim_cu_pool) abort();
    }
    mim_cu_pool[mim_cu_num_pool++] = (struct mim_cu_block){bytes, dptr};
}
