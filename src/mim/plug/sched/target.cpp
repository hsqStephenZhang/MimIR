#include "mim/plug/sched/target.h"

#include <algorithm>

namespace mim::plug::sched::ir {

namespace {

std::vector<AtomSpec> scalar_atoms() {
    return {
        {0, "scalar", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
        {1, "scalar_broadcast", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
        {2, "scalar_load", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
        {3, "scalar_store", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
    };
}

std::vector<AtomSpec> sm75_atoms() {
    using P = OperandContract::Placement;
    const OperandContract any_op{P::Any, {}, 1, 1};
    auto atoms = scalar_atoms();
    // SM75 (Turing): synchronous SIMT copy + warp-wide shuffle reduction; no Ampere cp.async / m16n8k16_ldm.
    atoms.push_back({73, "fill_16_simt", AtomKind::Copy, 2, 1, {1, 8}, {}, {any_op}, 0, {1, 1}, false});
    atoms.push_back({74, "warp_reduce_32", AtomKind::CollectiveReduce, 2, 32, {}, {}, {any_op}, 32, {1, 1}, false});
    return atoms;
}

std::vector<AtomSpec> sm80_atoms() {
    // Ampere m16n8k* warp fragment: lane `l` owns rows `l/4, l/4+8` and cols `2*(l%4), 2*(l%4)+1`.
    const FragLayout mma_frag{{{8, 1}, {8, 2}}, 1};
    // Quad-replicated row fragment: lane `l` owns rows `l/4, l/4+8`, replicated across the 4 lanes of each quad.
    const FragLayout quad_row_frag{{{8, 1}}, 4};

    using P = OperandContract::Placement;
    const OperandContract any_op{P::Any, {}, 1, 1};
    // `ldmatrix.b16` loads 8 contiguous F16 elements (16 bytes) per lane from CTA-shared memory.
    const OperandContract smem_ldm_b{P::Shared, {}, 8, 8};
    const OperandContract reg_or_smem_a{P::RegOrShared, mma_frag, 8, 8};
    const OperandContract reg_mma_in{P::Reg, mma_frag, 1, 1};
    const OperandContract copy_16b_in{P::Any, {}, 8, 8};

    auto atoms = scalar_atoms();
    // 64: mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
    atoms.push_back({64, "mma_m16n8k8_tf32", AtomKind::Mma, 2, 32, {16, 8, 8}, mma_frag, {any_op, any_op}, 0, {1, 1}, false});
    // 65: SIMT reference of m16n8k8
    atoms.push_back({65, "mma_m16n8k8_simt", AtomKind::Mma, 2, 32, {16, 8, 8}, mma_frag, {any_op, any_op}, 0, {1, 1}, false});
    // 66: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (direct scalar pair loads)
    atoms.push_back({66, "mma_m16n8k16_f16", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {any_op, any_op}, 0, {1, 1}, false});
    // 67: SIMT reference of m16n8k16
    atoms.push_back({67, "mma_m16n8k16_simt", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {any_op, any_op}, 0, {1, 1}, false});
    // 68: mma.sync.aligned.m16n8k16 with ldmatrix.x4 (or register MMA fragment) for A, ldmatrix.x2.trans for B
    atoms.push_back({68, "mma_m16n8k16_ldm", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {reg_or_smem_a, smem_ldm_b}, 0,
                     {1, 1}, false});
    // 69: paired mma.m16n8k16 (16x16x16) with ldmatrix.x4 (or reg fragment) for A, single ldmatrix.x4.trans for B
    atoms.push_back({69, "mma_m16n16k16_ldm", AtomKind::Mma, 2, 32, {16, 16, 16}, mma_frag, {reg_or_smem_a, smem_ldm_b}, 0,
                     {1, 1}, false});
    // 72: cp.async.cg.shared.global 16B asynchronous copy (requires commit/wait visibility)
    atoms.push_back({72, "fill_16", AtomKind::Copy, 2, 1, {1, 8}, {}, {copy_16b_in}, 0, {1, 1}, true});
    // 73: synchronous SIMT fallback for 16B copy
    atoms.push_back({73, "fill_16_simt", AtomKind::Copy, 2, 1, {1, 8}, {}, {any_op}, 0, {1, 1}, false});
    // 74: warp-wide butterfly reduction of 32 elements into an unpartitioned shared accumulator
    atoms.push_back({74, "warp_reduce_32", AtomKind::CollectiveReduce, 2, 32, {}, {}, {any_op}, 32, {1, 1}, false});
    // 75: 4-lane quad butterfly reduction of an MMA-fragment register buffer into a quad-replicated row carry
    atoms.push_back({75, "quad_reduce_4", AtomKind::CollectiveReduce, 2, 32, {}, quad_row_frag, {reg_mma_in}, 4, {8, 2}, false});
    return atoms;
}

} // namespace

const AtomSpec* TargetSpec::find_atom(u64 id) const {
    auto it = std::ranges::find(atoms, id, &AtomSpec::id);
    return it == atoms.end() ? nullptr : &*it;
}

std::vector<const AtomSpec*> TargetSpec::atoms_of(AtomKind kind) const {
    std::vector<const AtomSpec*> out;
    for (const auto& a : atoms)
        if (a.kind == kind) out.push_back(&a);
    return out;
}

const AtomSpec* TargetSpec::find_copy_atom(bool prefer_async) const {
    const AtomSpec* sync = nullptr;
    for (const auto& a : atoms) {
        if (a.kind != AtomKind::Copy) continue;
        if (prefer_async && a.is_async) return &a;
        if (!a.is_async) sync = &a;
    }
    return sync;
}

const AtomSpec* TargetSpec::find_reduce_atom(Int group, bool from_frag) const {
    for (const auto& a : atoms) {
        if (a.kind != AtomKind::CollectiveReduce || a.reduce_group != group) continue;
        bool expects_frag = !a.in_contracts.empty() && a.in_contracts[0].space == OperandContract::Placement::Reg;
        if (expects_frag == from_frag) return &a;
    }
    return nullptr;
}

const TargetSpec& sm75_target() {
    static const TargetSpec spec = [] {
        TargetSpec t;
        t.name                 = "sm75";
        t.is_gpu               = true;
        t.sm                   = 75;
        t.cta_level            = 1;
        t.thread_level         = 2;
        t.warp_size            = 32;
        t.num_exec_units       = 20; // GTX 1650 SUPER
        t.max_cta_threads      = 1024;
        t.max_threads_per_unit = 1024;
        t.max_ctas_per_unit    = 16;
        t.max_smem_bytes       = 65536; // 64 KiB on Turing
        t.max_regs_per_thread  = 255;
        t.max_regs_per_cta     = 65536;
        t.l1_bytes             = 32768;
        t.l2_bytes             = 1ULL * 1024 * 1024;
        t.sector_bytes         = 32;
        t.dram_gbps            = 192.0;
        t.l2_gbps              = 500.0;
        t.sm_clock_ghz         = 1.725;
        t.l2_lat_clk           = 230.0;
        t.fill_bw_b_per_clk    = 14.5;
        t.peak_matrix_tflops   = 0.0; // No Ampere MMA atoms in SM75 target
        t.peak_scalar_tflops   = 4.4;
        t.launch_us            = 4.0;
        t.atoms                = sm75_atoms();
        return t;
    }();
    return spec;
}

const TargetSpec& sm80_target() {
    static const TargetSpec spec = [] {
        TargetSpec t;
        t.name                 = "sm80";
        t.is_gpu               = true;
        t.sm                   = 80;
        t.cta_level            = 1;
        t.thread_level         = 2;
        t.warp_size            = 32;
        t.num_exec_units       = 108; // A100
        t.max_cta_threads      = 1024;
        t.max_threads_per_unit = 2048;
        t.max_ctas_per_unit    = 32;
        t.max_smem_bytes       = 166912; // 163 KiB opt-in dynamic SMEM on Ampere SM80
        t.max_regs_per_thread  = 255;
        t.max_regs_per_cta     = 65536;
        t.l1_bytes             = 81920; // ~80 KiB for 2 CTAs/SM
        t.l2_bytes             = 30ULL * 1024 * 1024; // Effective L2 capacity (40 MiB split across 2 partitions w/ dup)
        t.sector_bytes         = 32;
        t.dram_gbps            = 1555.0; // A100-PCIE-40GB HBM2e
        t.l2_gbps              = 3400.0; // Measured sustained A100 L2 read bandwidth (~3.2-3.5 TB/s)
        t.sm_clock_ghz         = 1.41;   // A100 P0 sustained SM clock (1410 MHz)
        t.l2_lat_clk           = 289.0;  // Measured A100 L2 hit latency (chase.cu)
        t.fill_bw_b_per_clk    = 29.0;   // Measured A100 per-SM cp.async L2 fill rate (fill.cu)
        t.peak_matrix_tflops   = 312.0;
        t.peak_scalar_tflops   = 19.5;
        t.launch_us            = 3.5;
        t.atoms                = sm80_atoms();
        return t;
    }();
    return spec;
}

const TargetSpec& sm86_target() {
    static const TargetSpec spec = [] {
        TargetSpec t           = sm80_target();
        t.name                 = "sm86";
        t.sm                   = 86;
        t.num_exec_units       = 82; // RTX 3090
        t.max_threads_per_unit = 1536;
        t.max_ctas_per_unit    = 16;
        t.max_smem_bytes       = 101376; // 99 KiB opt-in dynamic SMEM on SM86
        t.l1_bytes             = 49152;  // ~48 KiB for >= 2 CTAs/SM
        t.l2_bytes             = 6ULL * 1024 * 1024;
        t.dram_gbps            = 820.0;  // Measured sustained RTX 3090 GDDR6X read bandwidth (~809 GB/s)
        t.l2_gbps              = 2350.0; // Measured sustained RTX 3090 L2 read bandwidth (~2346 GB/s)
        t.sm_clock_ghz         = 1.695;  // RTX 3090 boost SM clock (1695 MHz)
        t.l2_lat_clk           = 260.0;  // GA102 L2 hit latency
        t.fill_bw_b_per_clk    = 16.9;   // 2350 GB/s / 82 SMs / 1.695 GHz
        t.peak_matrix_tflops   = 71.0;
        t.peak_scalar_tflops   = 35.6;
        t.launch_us            = 3.5;
        return t;
    }();
    return spec;
}

const TargetSpec& sm89_target() {
    static const TargetSpec spec = [] {
        TargetSpec t           = sm80_target();
        t.name                 = "sm89";
        t.sm                   = 89;
        t.num_exec_units       = 128;
        t.max_threads_per_unit = 2048;
        t.max_ctas_per_unit    = 32;
        t.max_smem_bytes       = 166912;
        t.l1_bytes             = 81920;
        t.l2_bytes             = 50ULL * 1024 * 1024;
        t.dram_gbps            = 2000.0;
        t.l2_gbps              = 5000.0;
        t.sm_clock_ghz         = 2.52;
        t.l2_lat_clk           = 270.0;
        t.fill_bw_b_per_clk    = 15.5;
        t.peak_matrix_tflops   = 330.0;
        t.peak_scalar_tflops   = 60.0;
        t.launch_us            = 3.5;
        return t;
    }();
    return spec;
}

TargetSpec gpu_target(u64 sm) {
    if (sm < 80) {
        auto t = sm75_target();
        t.sm   = sm ? sm : 75;
        return t;
    }
    if (sm == 80) return sm80_target();
    if (sm >= 89) {
        auto t = sm89_target();
        t.sm   = sm;
        return t;
    }
    auto t = sm86_target();
    t.sm   = sm;
    return t;
}

TargetSpec cpu_target(u64 simd_lanes, u64 cores) {
    TargetSpec t;
    t.name                 = simd_lanes >= 16 ? "cpu_avx512" : (simd_lanes >= 8 ? "cpu_avx2" : "cpu_scalar");
    t.is_gpu               = false;
    t.sm                   = 0;
    t.cta_level            = 1; // OpenMP core level
    t.thread_level         = 2;
    t.warp_size            = 1;
    t.simd_lanes           = std::max<u64>(1, simd_lanes);
    t.num_vec_regs         = t.simd_lanes >= 16 ? 32 : 16;
    t.num_exec_units       = std::max<u64>(1, cores);
    t.max_cta_threads      = 1;
    t.max_threads_per_unit = 1;
    t.max_ctas_per_unit    = 1;
    t.max_smem_bytes       = 512ULL * 1024; // Per-core L2 soft working set
    t.max_regs_per_thread  = t.num_vec_regs;
    t.max_regs_per_cta     = t.num_vec_regs;
    t.l1_bytes             = 32ULL * 1024;
    t.l2_bytes             = 512ULL * 1024;
    t.l3_bytes             = 16ULL * 1024 * 1024;
    t.sector_bytes         = 64; // x86/ARM cache line
    t.dram_gbps            = 55.0;
    t.l2_gbps              = 110.0; // per-core L2
    t.l1_gbps              = 260.0; // per-core L1
    t.peak_matrix_tflops   = 0.0;
    // Single-core peak FMA TFLOPS: 2 FMA pipes * simd_lanes * 2 ops/FMA * 3.5 GHz
    t.peak_scalar_tflops   = 2.0 * double(t.simd_lanes) * 2.0 * 3.5e-3;
    t.launch_us            = 3.5; // OpenMP fork-join barrier
    t.reg_mem              = 0;
    t.shared_mem           = 1; // L1
    t.l2_mem               = 2; // L2
    t.l3_mem               = 3; // L3
    t.atoms                = scalar_atoms();
    return t;
}

TargetSpec amx_target(u64 cores) {
    using P = OperandContract::Placement;
    auto t  = cpu_target(16, cores);
    t.name  = "cpu_amx";
    t.l1_bytes          = 48ULL * 1024;
    t.l2_bytes          = 2ULL * 1024 * 1024;
    t.peak_matrix_tflops = 2.0 * 16 * 16 * 32 / 16 * 2.7e-3;
    // 80: tdpbf16ps, a 16x16 F32 tile += 16x32 BF16 tile times a pair-interleaved 16x32 BF16 tile.
    t.num_tiles = 8;
    using enum MmaAxis;
    // 80: tdpbf16ps; B row r holds the K pair (2r, 2r + 1) of 16 columns, so its column j is (k mod 2, n).
    t.atoms.push_back({80, "tdpbf16ps", AtomKind::Mma, 0, 0, {16, 16, 32}, {}, {{P::Any, {}, 32, 32}, {P::Any, {}, 32, 32}}, 0,
                       {1, 1}, false,
                       {{16, 32, 2, {{false, 16, M, 1}, {true, 32, K, 1}}},
                        {16, 32, 2, {{false, 16, K, 2}, {true, 2, K, 1}, {true, 16, N, 1}}},
                        {16, 16, 4, {{false, 16, M, 1}, {true, 16, N, 1}}}}});
    return t;
}

} // namespace mim::plug::sched::ir
