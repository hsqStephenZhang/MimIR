#include <cstdint>
#include <cstdio>
#include <cstring>

#include <vector>

#include <cuda.h>

struct KernelHandle {
    CUmodule mod;
    CUfunction fn;
    int grid;
    int threads;
    int dyn_smem;
    int nptrs;
};

static std::vector<KernelHandle> g_kernels;

extern "C" {

int mimir_load(const char* cubin_path, const char* entry, int grid, int threads, int dyn_smem, int nptrs) {
    if (nptrs <= 0 || nptrs > 64) return -1;
    CUmodule mod  = nullptr;
    CUfunction fn = nullptr;
    CUresult r    = cuModuleLoad(&mod, cubin_path);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuModuleLoad(%s) failed: %d\n", cubin_path, r);
        return -1;
    }
    r = cuModuleGetFunction(&fn, mod, entry);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuModuleGetFunction(%s) failed: %d\n", entry, r);
        return -2;
    }
    if (dyn_smem > 0) {
        r = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "cuFuncSetAttribute(dyn_smem=%d) failed: %d\n", dyn_smem, r);
            return -3;
        }
        cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
    }
    int id = (int)g_kernels.size();
    g_kernels.push_back({mod, fn, grid, threads, dyn_smem, nptrs});
    return id;
}

// Launch a multi-kernel e2e model in one C++ call (zero Python per-layer dispatch overhead)
int mimir_launch_seq(int n_steps, const int* kids, const uint64_t* ptr_table, int stride, uint64_t stream_u64) {
    CUstream stream = (CUstream)(uintptr_t)stream_u64;
    uint64_t arg_buf[64];
    for (int s = 0; s < n_steps; ++s) {
        const auto& k = g_kernels[kids[s]];
        std::memset(arg_buf, 0, sizeof(arg_buf));
        const uint64_t* row = ptr_table + (size_t)s * stride;
        int lim             = k.nptrs < stride ? k.nptrs : stride;
        for (int i = 0; i < lim; ++i)
            arg_buf[i] = row[i];
        void* params[] = {arg_buf};
        CUresult r     = cuLaunchKernel(k.fn, k.grid, 1, 1, k.threads, 1, 1, k.dyn_smem, stream, params, nullptr);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "cuLaunchKernel(step=%d, kid=%d) failed: %d\n", s, kids[s], r);
            return (int)r;
        }
    }
    return 0;
}

} // extern "C"
