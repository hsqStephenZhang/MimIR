#pragma once

#include <cstdint>
#include <utility>

#include "mim/plug/sched/fusion.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/target.h"

namespace mim::plug::sched::ir::fusion {

inline u64 ceil_div_u64(u64 a, u64 b) { return b ? (a + b - 1) / b : 0; }

struct Occupancy {
    u64 ctas_per_sm = 0;
    u64 waves       = 0;
    double wave_eff = 0.0;
};

/// Compute GPU CTA occupancy and wave quantization strictly from `TargetSpec`.
Occupancy compute_occupancy(const TargetSpec& target, u64 nt, u64 smem_bytes, u64 regs_per_thr, u64 grid_ctas);

/// Logical vs physical (sector/cache-line amplified) memory bytes for one affine `Access` over `tile_ranges` (09 §5.2).
/// Returns `{logical_bytes, physical_bytes}`.
std::pair<u64, u64> physical_access_bytes(const Spec& spec,
                                          size_t consumer_v,
                                          const Access& access,
                                          const Ranges& tile_ranges,
                                          u64 elem_bytes,
                                          u64 sector_bytes);

/// Compute the true on-chip scratch peak in elements from a lowered `Prog`:
/// - GPU: exact `peak_smem_bytes(prog, target)` divided by `elem_bytes` (matching `plan_smem` / `verify`).
/// - CPU: exact peak live non-parameter scratch buffer cells across lexical scopes.
u64 lowered_scratch_cells(const Prog& prog, const TargetSpec& target, u64 elem_bytes);

/// Structured hardware metrics for evaluating one GPU stage via the unified roofline + sector + wave model.
struct GpuStageMetrics {
    double matrix_flops      = 0.0; ///< Tensor Core FMA ops (0 for SIMT stages).
    double scalar_flops      = 0.0; ///< SIMT FP32/ALU ops.
    double sfu_flops         = 0.0; ///< Transcendental / softmax / rescaling FP32 ops.
    double ideal_hbm_bytes   = 0.0; ///< Compulsory (minimum cold) HBM bytes.
    double cta_logical_bytes = 0.0; ///< Logical bytes requested across all CTAs.
    double cta_phys_bytes    = 0.0; ///< Sector-amplified physical bytes across all CTAs.
    double working_set_bytes = 0.0; ///< Shared read-only working set candidate for L2 residency.
    u64 smem_bytes           = 0;
    u64 regs_per_thr         = 32;
    u64 nt                   = 128;
    u64 grid_ctas            = 1;
    u64 warps_per_cta        = 4;
    u64 k_steps              = 1; ///< Inner reduction loop steps (barriers / async waits).
    u64 pipe_stages          = 1; ///< Software pipeline depth (1 = synchronous).
    u64 mma_tile_n           = 0; ///< 16 for paired m16n16k16, 8 for m16n8k16, 0 for SIMT.
    u64 warp_m               = 0;
    u64 warp_n               = 0;
    u64 reg_tile_m           = 1; ///< SIMT per-thread register tile M (for arithmetic intensity).
    u64 reg_tile_n           = 1; ///< SIMT per-thread register tile N.
    u64 elem_bytes             = 4;
    u64 bk_step                = 0;     ///< Reduction tile size BK (0 if non-tiled).
    u64 stage_smem_bytes       = 0;     ///< Per-stage SMEM payload loaded per K-step per CTA (0 -> smem_bytes / pipe_stages).
    bool o2_ring               = false; ///< True when `sgpu.mim:o2_ring_exec` double-buffers k-group fragments + overlaps wait/bar.
    double smem_bank_conflicts = 1.0;   ///< Worst-case SMEM 32-bank conflict factor (1.0 = conflict-free).
    double fill_copy_eff       = 1.0;   ///< Effective thread utilization of `fill_16` async copy (`std::gcd(nt, cols/8)`).
};

/// Evaluate one GPU stage strictly from `TargetSpec` and physical metrics (zero ad-hoc class offsets).
Cost evaluate_gpu_stage(const TargetSpec& target, const GpuStageMetrics& m);

/// Structured hardware metrics for evaluating one CPU stage via the unified cache + SIMD + OpenMP model.
struct CpuStageMetrics {
    double flops             = 0.0;
    double epi_ops           = 0.0;
    double dram_logical_b    = 0.0;
    double dram_phys_b       = 0.0;
    double pack_a_bytes      = 0.0;
    double pack_b_bytes      = 0.0;
    bool pack_b_parallel     = true;
    double l1_work_bytes     = 0.0;
    double l2_work_bytes     = 0.0;
    u64 scratch_cells        = 0;
    u64 mr                   = 1;
    u64 nr                   = 1;
    u64 par_tasks            = 1;
    u64 barriers             = 0;
    u64 active_m             = 1;
    u64 active_n             = 1;
    bool unpacked_a_conflict = false;
    bool unpacked_b_conflict = false;
    bool is_vectorized       = true;
    double extra_compute_us  = 0.0; ///< Additional non-GEMM compute (e.g., online softmax / DWConv).
};

/// Evaluate one CPU stage strictly from `TargetSpec` and physical metrics.
Cost evaluate_cpu_stage(const TargetSpec& target, const CpuStageMetrics& m);

/// Combine two sequential stage costs into a multi-stage total cost (adding optional inter-stage DRAM/HBM traffic).
Cost combine_stage_costs(const Cost& a, const Cost& b, const TargetSpec& target, u64 inter_stage_bytes = 0);

} // namespace mim::plug::sched::ir::fusion
