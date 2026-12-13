#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#define CHECK(x)                                         \
    do {                                                 \
        int rc = (x);                                    \
        if (rc) {                                        \
            fprintf(stderr, "%s failed (%d)\n", #x, rc); \
            exit(2);                                     \
        }                                                \
    } while (0)
template<int count>
bool measure(cublasHandle_t blas,
             int m,
             int n,
             int k,
             const char* const (&names)[count],
             const int (&blocks)[count],
             const int (&threads)[count],
             const int (&dyns)[count]) {
    int sms;
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    printf("shape %dx%dx%d\n", m, n, k);
    const int sizes[] = {m * k, k * n, m * n};
    const int cells = m * n, bytes = 2 * cells;
    std::mt19937 gen(37);
    std::vector<unsigned short> data, ref;
    CUdeviceptr args[6] = {};
    for (int i = 0; i < 3; i++) {
        data.resize(sizes[i]);
        CHECK(cuMemAlloc(&args[i], 2 * sizes[i]));
        // Small integers keep every exact partial sum inside FP32.
        constexpr unsigned short halfBits[] = {0xc200, 0xc000, 0xbc00, 0, 0x3c00, 0x4000, 0x4200};
        for (auto& h : data)
            h = halfBits[gen() % 7];
        CHECK(cuMemcpyHtoD(args[i], data.data(), 2 * sizes[i]));
    }
    CUmodule mod[count]  = {};
    CUfunction fn[count] = {};
    void* params[]       = {args};

    float alpha = 1, beta = 0;
    auto run = [&](int i) {
        if (i == 0) {
            CHECK(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, (void*)args[1], CUDA_R_16F, n,
                               (void*)args[0], CUDA_R_16F, k, &beta, (void*)args[2], CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            CHECK(cuLaunchKernel(fn[i], blocks[i], 1, 1, threads[i], 1, 1, dyns[i], nullptr, params, nullptr));
        }
    };
    bool valid[count] = {};
    for (int i = 0; i < count; i++) {
        if (i) {
            CHECK(cuModuleLoad(&mod[i], (std::string(names[i]) + ".cubin").c_str()));
            CHECK(cuModuleGetFunction(&fn[i], mod[i], "gemm_kernel"));
            if (dyns[i] > 0) {
                CHECK(cuFuncSetAttribute(fn[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyns[i]));
                CHECK(cuFuncSetAttribute(fn[i], CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100));
            }
            int active;
            CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn[i], threads[i], dyns[i]));
            printf("%s grid %d SMs %d max_blocks_per_sm %d\n", names[i], blocks[i], sms, active);
        }
        valid[i] = true;
        for (int trial = 0; trial < 3; trial++) {
            CHECK(cuMemsetD16(args[2], 0x7e00, cells));
            run(i);
            CHECK(cuMemcpyDtoH(data.data(), args[2], bytes));
            if (!i && !trial) ref = data;
            for (int j = 0; j < cells; j++)
                if (data[j] != ref[j]) {
                    printf("%s mismatch at %d: %04x vs %04x\n", names[i], j, data[j], ref[j]);
                    valid[i] = false;
                    break;
                }
        }
    }
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    std::vector<float> times[count];
    const int reps = n == 4096 ? 8 : 32;
    for (int round = -10; round < 25; round++) {
        for (int offset = 0; offset < count; offset++) {
            int i = (round + 10 * count + offset) % count;
            if (!valid[i]) continue;
            CHECK(cudaEventRecord(start));
            for (int j = 0; j < reps; j++)
                run(i);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            if (round >= 0) times[i].push_back(ms / reps);
        }
    }
    for (int i = 0; i < count; i++)
        if (valid[i]) {
            auto& t = times[i];
            std::sort(t.begin(), t.end());
            printf("%s median %.6f ms  %.2f TF/s  p10 %.6f p90 %.6f ms\n", names[i], t[12],
                   2. * m * n * k / t[12] / 1e9, t[2], t[22]);
        }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    for (int i = 1; i < count; i++)
        CHECK(cuModuleUnload(mod[i]));
    for (int i = 0; i < 3; i++)
        CHECK(cuMemFree(args[i]));
    return !std::all_of(valid, valid + count, [](bool v) { return v; });
}

int main() {
    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(nullptr));
    cublasHandle_t blas;
    CHECK(cublasCreate(&blas));
    bool failed = false;
#include "cases.inc"
    CHECK(cublasDestroy(blas));
    return failed;
}
