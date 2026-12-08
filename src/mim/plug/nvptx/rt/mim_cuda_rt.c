// Runtime wrappers for the MimIR `nvptx` backend.
//
// Like `ll`'s `mim_rt.c`, this file is compiled to textual LLVM IR by `clang` at build time (see
// `add_mim_runtime` in `cmake/Mim.cmake`) and embedded into or linked with the host module emitted
// by the `nvptx` backend (`-X nvptx:rt=embed|extern`); see issue #486.
//
// It intentionally does not include <cuda.h>: the wrappers only touch values that the backend
// already has in hand, so they stay self-contained and build without the CUDA toolkit.

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

#ifndef MADV_POPULATE_WRITE
#    define MADV_POPULATE_WRITE 23
#endif

int cuMemcpyDtoH_v2(void* dst, unsigned long long src, size_t bytes);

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

struct mim_cu_memcpy2d {
    size_t src_x, src_y;
    int src_type;
    const void* src_host;
    unsigned long long src_dev;
    void* src_array;
    size_t src_pitch, dst_x, dst_y;
    int dst_type;
    void* dst_host;
    unsigned long long dst_dev;
    void* dst_array;
    size_t dst_pitch, width, height;
};

int cuMemcpy2D_v2(const struct mim_cu_memcpy2d* copy);

/// Copies the `rows` rows of `row_bytes` at `src` (on the host if `host` is not null) to `dst`, whose rows lie `pitch`
/// bytes apart.
void mim_cu_copy2d(unsigned long long dst,
                   unsigned long long src,
                   const void* host,
                   size_t rows,
                   size_t row_bytes,
                   size_t pitch) {
    // CU_MEMORYTYPE_HOST and CU_MEMORYTYPE_DEVICE
    struct mim_cu_memcpy2d copy = {.src_type  = host ? 1 : 2,
                                   .src_host  = host,
                                   .src_dev   = src,
                                   .src_pitch = row_bytes,
                                   .dst_type  = 2,
                                   .dst_dev   = dst,
                                   .dst_pitch = pitch,
                                   .width     = row_bytes,
                                   .height    = rows};
    mim_cu_check(cuMemcpy2D_v2(&copy));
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

enum { Mim_Cu_Page = 4096, Mim_Cu_Chunk = 16 << 20, Mim_Cu_Chunks = 256, Mim_Cu_Threads = 2 };

struct mim_cu_fault {
    char* begin;
    char* end;
    size_t chunk;
    size_t num;
    atomic_size_t next;
    atomic_bool done[Mim_Cu_Chunks];
};

static void* mim_cu_fault_in(void* arg) {
    struct mim_cu_fault* f = arg;
    for (size_t i; (i = atomic_fetch_add(&f->next, 1)) < f->num;) {
        char* p = f->begin + i * f->chunk;
        char* q = f->end - p > f->chunk ? p + f->chunk : f->end;
        if (madvise(p, q - p, MADV_POPULATE_WRITE) != 0)
            for (char* r = p; r < q; r += Mim_Cu_Page)
                *(volatile char*)r = 0;
        atomic_store_explicit(&f->done[i], 1, memory_order_release);
    }
    return NULL;
}

/// `cuMemcpyDtoH` into pageable memory that may not be faulted in yet, such as a fresh `malloc` of the output.
/// Helper threads fault a large destination in chunk by chunk ahead of the copy, overlapping the page faults with the
/// kernels still running and with the copy itself.
int mim_cu_copy_to_host(void* host, unsigned long long dev, size_t bytes) {
    if (bytes < Mim_Cu_Chunk) return cuMemcpyDtoH_v2(host, dev, bytes);

    char *lo = host, *hi = lo + bytes;
    struct mim_cu_fault f = {
        .begin = (char*)(((uintptr_t)lo + Mim_Cu_Page - 1) & ~(uintptr_t)(Mim_Cu_Page - 1)),
        .end   = (char*)((uintptr_t)hi & ~(uintptr_t)(Mim_Cu_Page - 1)),
    };
    size_t pages = (f.end - f.begin) / Mim_Cu_Page, max_pages = Mim_Cu_Chunk / Mim_Cu_Page;
    if (pages > max_pages * Mim_Cu_Chunks) max_pages = (pages + Mim_Cu_Chunks - 1) / Mim_Cu_Chunks;
    f.chunk = max_pages * Mim_Cu_Page;
    f.num   = (pages + max_pages - 1) / max_pages;

    pthread_t threads[Mim_Cu_Threads];
    int num_threads = 0;
    while (num_threads != Mim_Cu_Threads && pthread_create(&threads[num_threads], NULL, mim_cu_fault_in, &f) == 0)
        ++num_threads;
    if (num_threads == 0) mim_cu_fault_in(&f);

    int res = 0;
    for (size_t i = 0; i != f.num && res == 0; ++i) {
        while (!atomic_load_explicit(&f.done[i], memory_order_acquire))
            sched_yield();
        char* p = i == 0 ? lo : f.begin + i * f.chunk;
        char* q = i + 1 == f.num ? hi : f.begin + (i + 1) * f.chunk;
        res     = cuMemcpyDtoH_v2(p, dev + (unsigned long long)(p - lo), q - p);
    }
    atomic_store(&f.next, f.num);
    for (int t = 0; t != num_threads; ++t)
        pthread_join(threads[t], NULL);
    return res;
}
