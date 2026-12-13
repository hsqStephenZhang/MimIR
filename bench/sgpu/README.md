# SM86 GEMM schedule sweep

From the repository root, build the plugins and generate the payload on the compiler host.

```sh
cmake --build ../build-sched-gpu-opt --target mim_all_plugins
python3 -I bench/sgpu/prepare.py ../build-sched-gpu-opt --size 2048
```

On an RTX 3090, run `bash run.sh` inside the generated payload. Set
`CUDA_BENCH_HOME` if CUDA is installed outside /usr/local/cuda-12.1.
The payload can also run via gpu_dispatch.py submit --gpu 3090.
It contains PTX, a CUDA driver benchmark and the launch dimensions.
The compiler host keeps the original .mim, host IR and build logs beside the payload.
The launch buffer has six pointer slots for Tensor Core kernels and four for
the SIMT fallback. Both use the first three slots for A, B and C.

Kernel names start with MxNxK. For example, b128x128w64x32k32s2 means
a 128×128 CTA, 64×32 warp, 32-wide K panel and two pipeline stages.
All candidates use FP16 inputs and output with FP32 accumulation.
The reference is cuBLAS GEMM with CUBLAS_COMPUTE_32F. All inputs are small
integers in [-3,3] so every FP32 partial sum is exact. Each candidate must
match all output bits on three runs with the destination reset to NaNs.
These cases test indexing and synchronization, not general FP error bounds.

CUDA events time 25 batches after 10 warmup rounds. Candidate order rotates
each round. Each batch contains 32 launches (8 for 4096). Compare medians
within a run. Timing excludes copies, module loading and validation. See
artifacts/summary.txt for the distribution and the per-kernel logs for SASS
and resource usage.

## Fused model benchmarks

Run the following from the GPU worktree. The generator builds the three
sequence lengths and the kernels for four layers of GeGLU and ConvNet.

```sh
python3 -I bench/sgpu/models/prepare.py ../build-sched-gpu-opt --jobs 6
```

Run `bash run.sh` inside the resulting payload on a 3090 with CUDA 12.1
and PyTorch 2.4.1. Set `COMPARE_COMPILE=1` to include GeGLU max-autotune.
The runner compares CUDA Graph replays on the same stream. Max-autotune
uses the compiled callable directly. Inputs, the contiguous K transpose
and graph capture are prepared outside the timed interval. Attention uses
pre-scaled Q and scale 1.0. GeGLU checks against FP16 eager with tanh GELU.
The fused epilogue keeps intermediate accumulators in FP32, so eager and
fused rounding can differ. ConvNet uses channels-last FP32 with TF32 disabled.
The driver checks generated launch dimensions and parameter slots during
preparation. Results go to `artifacts/summary.txt`.

## Small and rectangular matrices on RTX 3090

Generate a single schedule per shape with the measured heuristic or sweep
the alternatives with `--small --stages 2 3`. Both accept `--size` or
`--shapes` (M×N×K, row major). The generator prints the payload directory.
The sweep requires whole tiles, enough K panels to prime the pipeline and
at most 99 KiB of shared memory. Above 48 KiB the launcher opts in to
dynamic shared memory. When no candidate fits, only `--auto-3090` uses
a SIMT fallback. A CTA handles one row. Its 128 lanes iterate over actual
columns and consume the exact K extent. This covers odd dimensions without
padding inputs. It does not provide Tensor Core throughput on large tails.

```sh
python3 -I bench/sgpu/prepare.py ../build-sched-gpu-opt --auto-3090 --shapes 256x256x256 128x1024x1024
python3 -I bench/sgpu/prepare.py ../build-sched-gpu-opt --small --stages 2 3 --jobs 8 \
  --shapes 128x128x128 256x256x256 512x512x512 768x768x768 1024x1024x1024 \
  128x1024x1024 1024x128x1024 64x2048x512
```

The current SM86 heuristic uses 64×64 tiles for medium square shapes through
2048² and 128×128 above that. It favors three stages except on 128×128.
The earlier measurements below predate the swizzled GEMM schedules.

The local Triton matmul tutorial motivated the narrow CTA shapes. The
multistage CuTe GEMM in LeetCUDA illustrates priming the pipeline before
the loop. In sgpu, depth 3 with two independent async fills and a static
trip count of at least two primes two groups. Each iteration issues panel
t+2, consumes t and waits for all but the newest group before a CTA barrier.
Empty commits drain the tail. Other fill patterns keep the old path.

Run 1212-213108-sgpu-ab3 checked all 186 aligned candidates. Each row
reports median microseconds from that run. The baseline uses the previous
128×128 CTA, 64×32 warp, BK 32, depth 2. The two middle columns use
the same new tiling and differ only in pipeline depth.

| M×N×K | Baseline | CTA / warp / BK | Depth 2 | Depth 3 | cuBLAS |
| --- | ---: | --- | ---: | ---: | ---: |
| 128³ | 11.200 | 32×16 / 16×8 / 32 | 3.520 | **2.944** | 7.616 |
| 256³ | 16.704 | 32×32 / 16×16 / 64 | 4.960 | **4.096** | 5.280 |
| 512³ | 28.512 | 64×64 / 32×32 / 32 | 13.184 | **11.616** | 7.776 |
| 768³ | 48.384 | 64×64 / 32×32 / 32 | **28.160** | 28.160 | 17.280 |
| 1024³ | 58.016 | 128×128 / 64×32 / 32 | **58.016** | 62.624 | 39.584 |
| 128×1024×1024 | 55.424 | 32×64 / 16×32 / 32 | 18.656 | **13.728** | 12.032 |
| 1024×128×1024 | 55.808 | 64×32 / 32×16 / 32 | 19.264 | **15.168** | 12.896 |
| 64×2048×512 | n/a | 32×64 / 16×32 / 32 | 10.752 | **8.448** | 8.032 |

The first run (1212-212813-sgpu-small) checked 94 two-stage kernels.
For very small shapes the observed time includes any gaps between launches
in the batch. The comparison uses the driver API for MimIR and a library
call for cuBLAS. These numbers characterize this benchmark, including
dispatch costs. They do not isolate device execution latency.

### Independent run with automatic selection

Run 1212-213338-sgpu-auto rebuilt one kernel per shape with `--auto-3090`.
All 16 passed. Only the first eight shapes informed the heuristic.
Use the paired cuBLAS measurement in this table for this run.

| M×N×K | Schedule | MimIR (µs) | cuBLAS (µs) |
| --- | --- | ---: | ---: |
| 128×128×128 | b32x16w16x8k32s3 | 2.912 | 7.264 |
| 256×256×256 | b32x32w16x16k64s3 | 4.672 | 5.024 |
| 512×512×512 | b64x64w32x32k32s3 | 13.056 | 8.736 |
| 768×768×768 | b64x64w32x32k32s2 | 31.680 | 19.392 |
| 1024×1024×1024 | b128x128w64x32k32s2 | 64.928 | 44.064 |
| 128×1024×1024 | b32x64w16x32k32s3 | 15.392 | 13.408 |
| 1024×128×1024 | b64x32w32x16k32s3 | 15.040 | 12.768 |
| 64×2048×512 | b32x64w16x32k32s3 | 8.352 | 7.936 |
| 64×64×64 | b32x16w16x8k32s2 | 2.271 | 4.960 |
| 384×384×384 | b32x64w16x32k32s3 | 7.392 | 6.560 |
| 256×512×256 | b32x64w16x32k32s3 | 5.312 | 5.248 |
| 512×256×1024 | b64x32w32x16k32s3 | 14.176 | 12.096 |
| 256×1024×512 | b64x64w32x32k32s3 | 11.616 | 8.320 |
| 1024×256×512 | b64x64w32x32k32s3 | 12.064 | 8.288 |
| 32×4096×1024 | b32x64w16x32k32s3 | 18.944 | 15.616 |
| 4096×32×1024 | b64x32w32x16k32s3 | 21.472 | 16.128 |

## 2026-12-12 measurements on ss420e

The archived .gpu-runs payloads identify the inputs to each comparison.
The SM86 runs used a GeForce RTX 3090, driver 535.230.02. The previous
109.55 TFLOP/s cuBLAS number at 2048 used CUBLAS_COMPUTE_16F, so it
does not measure the FP32 accumulation contract used here.

In 1212-211358-sgpu-c4-ab (2048³), the original kernel took 0.4162 ms.
Batching independent prologue fills took 0.4097 ms. Adding paired stores took
0.3988 ms. The two changes together improved throughput by 4.4%. The
peer cuBLAS run took 0.2958 ms. PTX-only experiments with XOR panel addressing
took 0.4768 ms alone and 0.4476 ms combined with other PTX edits. The branch
retains the original panel layout. The XOR result applies only to that
particular mapping and instruction sequence.

Across the two 2048 runs, even cuBLAS varied from 58.07 to 66.30 TFLOP/s.
Use within-run ratios. The 1024 and 4096 runs also included the archived d1
and c8 kernels from 1212-203757-sgpu-warm. The default sweep rebuilds all
nine current variants without the archived binaries.

| Run | Size | Best schedule (TFLOP/s) | cuBLAS (TFLOP/s) | Relative |
| --- | ---: | ---: | ---: | ---: |
| 1212-211948-sgpu-f1024 | 1024 | 36.77 | 54.30 | 67.7% |
| 1212-211535-sgpu-c4-shapes | 2048 | 50.99 | 66.30 | 76.9% |
| 1212-211805-sgpu-f4096 | 4096 | 65.74 | 65.83 | 99.9% |

All three runs selected b128x128w64x32k32 and passed full output checks.
The archived versions reached 34.17 and 62.79 TFLOP/s at 1024 and 4096.
At 1024, the selected schedule launches only 64 CTAs. A 64×128 CTA
with a 32×32 warp doubles the grid but reaches 36.47 TFLOP/s, so grid
size alone does not explain the gap.
