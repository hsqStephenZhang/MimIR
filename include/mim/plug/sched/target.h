#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <salg/foot.h>

#include "mim/plug/sched/ir.h"

namespace mim::plug::sched::ir {

using salg::foot::Int;

/// Single source of truth for buffer layout encodings shared across lowering and fusion search.
namespace lay {
inline constexpr u64 Rows         = 0;
inline constexpr u64 Comb         = u64(1) << 20;
inline constexpr u64 Swizzle      = u64(1) << 21;
inline constexpr u64 SwizzleParam = u64(1) << 22;
inline constexpr u64 Pair         = u64(1) << 23;

constexpr u64 panel(u64 axis_pos, u64 w) { return 1 + axis_pos + 8 * w; }
constexpr u64 comb(u64 axis_pos, u64 w) { return Comb + 1 + axis_pos + 8 * w; }
constexpr u64 swizzle_bms(u64 b, u64 m_elems_shift, u64 s) {
    return SwizzleParam | ((b & 0xFu) << 0) | ((m_elems_shift & 0xFu) << 4) | ((s & 0xFu) << 8);
}
/// Panels of `w` along `panel_pos` whose cells hold `v` consecutive cells of `pair_pos` innermost: VNNI for `v = 2`.
/// With `log_blk > 0`, `pair_pos` is cut into blocks of `2^log_blk` cells outermost, each holding all panels.
constexpr u64 pair(u64 panel_pos, u64 w, u64 pair_pos, u64 v, u64 log_blk = 0) {
    return Pair | panel_pos | (pair_pos << 3) | (v << 6) | (w << 12) | (log_blk << 24);
}
constexpr bool is_pair(u64 lay_id) { return (lay_id & Pair) && (lay_id >> 29) == 0; }
constexpr bool is_swizzle_param(u64 lay_id) { return (lay_id & SwizzleParam) != 0; }
constexpr bool is_swizzle(u64 lay_id) { return lay_id == Swizzle || is_swizzle_param(lay_id); }
constexpr u64 swizzle_b(u64 lay_id) { return lay_id & 0xFu; }
constexpr u64 swizzle_m(u64 lay_id) { return (lay_id >> 4) & 0xFu; }
constexpr u64 swizzle_s(u64 lay_id) { return (lay_id >> 8) & 0xFu; }
} // namespace lay

/// Per-axis distribution of a hardware register fragment: threads in a team tile along `period` in contiguous
/// chunks of `group` elements (so `period / group` lanes cooperate along that axis).
struct FragAxis {
    Int period = 1;
    Int group  = 1;

    bool operator==(const FragAxis&) const = default;
};

/// Complete register-fragment layout owned by an executing team (e.g. a warp).
/// When `repl > 1`, every logical element is replicated identically across `repl` lanes (e.g. 4 lanes per MMA quad).
struct FragLayout {
    std::vector<FragAxis> axes;
    Int repl = 1;

    bool empty() const { return axes.empty(); }

    /// Number of lanes forming one cooperative team for this fragment.
    Int team_lanes() const {
        Int n = repl;
        for (const auto& a : axes)
            n *= a.period / a.group;
        return n;
    }

    /// Compare two fragment layouts, ignoring leading unit (`{1, 1}`) batch axes.
    bool matches_trailing(const std::vector<Int>& frag_p, const std::vector<Int>& frag_g, Int other_repl) const {
        if (repl != other_repl || frag_p.size() != frag_g.size() || frag_p.size() < axes.size()) return false;
        size_t lead = frag_p.size() - axes.size();
        for (size_t i = 0; i != lead; ++i)
            if (frag_p[i] != 1 || frag_g[i] != 1) return false;
        for (size_t i = 0; i != axes.size(); ++i)
            if (frag_p[lead + i] != axes[i].period || frag_g[lead + i] != axes[i].group) return false;
        return true;
    }

    bool operator==(const FragLayout&) const = default;
};

/// Formal semantic category of a target hardware atom.
enum class AtomKind {
    Scalar,           ///< Plain scalar / SIMT loop body (id 0).
    Mma,              ///< Cooperative warp/warpgroup matrix multiply-accumulate.
    Copy,             ///< Hardware memory copy / async fill into shared memory.
    CollectiveReduce, ///< Cooperative intra-team reduction (warp or sub-warp quad).
};

/// Placement, alignment, and layout contract required of one input operand of a hardware atom.
struct OperandContract {
    enum class Placement {
        Any,         ///< Accepts Global, Shared, or compatible Register operand.
        Shared,      ///< Must reside in CTA-shared memory (e.g. `ldmatrix` B operand).
        Reg,         ///< Must reside in thread registers matching `reg_frag`.
        RegOrShared, ///< May reside in SMEM or in thread registers (if Reg, must match `reg_frag`).
    };

    Placement space      = Placement::Any;
    FragLayout reg_frag;
    /// Minimum contiguous element alignment on the innermost axis when placed in memory (`1` = unconstrained).
    Int align_elems      = 1;
    /// Minimum innermost row stride (extent) in elements when placed in SMEM (`1` = unconstrained).
    Int min_row_stride   = 1;
};

/// The logical axes of a matrix atom `C[m, n] += Σ_k A[m, k] · B[k, n]`.
enum class MmaAxis : u8 { M, N, K };

/// One mixed-radix digit of a tile slot: `extent` consecutive values of the row (or column) index step `axis` by `coef`.
struct TileDigit {
    bool col     = false;
    Int extent   = 1;
    MmaAxis axis = MmaAxis::M;
    Int coef     = 1;
};

/// A two-dimensional operand of a matrix atom: `rows` rows of `row_elems` contiguous elements, any row stride.
/// `digits` map a slot `(row, col)` to the logical cell it holds, innermost digit of each index first.
struct TilePort {
    Int rows       = 0;
    Int row_elems  = 0;
    Int elem_bytes = 0;
    std::vector<TileDigit> digits;
};

/// Target-owned formal specification of a single hardware atom (`sched.atom(id, v)`).
/// Serves as the single source of truth for lowering, layout contract verification, and `Machine` execution.
struct AtomSpec {
    u64 id               = 0;
    std::string_view name;
    AtomKind kind        = AtomKind::Scalar;
    /// Required execution view `(level, units)` — e.g. SM80 warp `(2, 32)` or lane `(2, 1)`.
    u64 level            = 0;
    u64 units            = 0;
    /// Expected micro-tile extents: `{M, N, K}` for `Mma`, `{1, elems}` for `Copy`, empty when unconstrained.
    std::vector<Int> tile_shape;
    /// Register fragment layout produced/accumulated by this atom (empty for unpartitioned / SMEM outputs).
    FragLayout out_frag;
    /// Per-operand placement, alignment, and layout contracts (indexed by `Val::reads`).
    std::vector<OperandContract> in_contracts;
    /// For `CollectiveReduce`: number of lanes reduced together (`32` for warp, `4` for quad).
    Int reduce_group     = 0;
    /// For fragment-input `CollectiveReduce`: required `(period, group)` of the input fragment along the reduction axis.
    FragAxis reduce_axis = {1, 1};
    /// True when the atom issues an asynchronous memory operation requiring explicit wait/commit visibility (e.g. `cp.async`).
    bool is_async        = false;
    /// For a tile `Mma`: the ports of `A`, `B` and the accumulator `C`, in this order.
    std::vector<TilePort> tile_ports;
};

/// Formal description of a hardware target's hierarchy, memory physics, and collective atom set (09 §2.3, §5.2).
struct TargetSpec {
    std::string_view name;
    bool is_gpu              = true;
    u64 sm                   = 80;  ///< GPU SM version (0 for CPU targets).
    u64 cta_level            = 1;   ///< GPU CTA level (or CPU core level).
    u64 thread_level         = 2;
    u64 warp_size            = 32;
    u64 simd_lanes           = 1;   ///< CPU FP32 SIMD vector lanes (1 on GPU SIMT).
    u64 num_vec_regs         = 0;   ///< CPU vector register file count (e.g. 16 YMM, 32 ZMM).
    u64 num_exec_units       = 108; ///< GPU SM count or CPU core count.
    u64 max_cta_threads      = 1024;
    u64 max_threads_per_unit = 2048; ///< GPU max resident threads/SM.
    u64 max_ctas_per_unit    = 32;   ///< GPU max resident CTAs/SM.
    u64 max_smem_bytes       = 166912; ///< Max shared memory per CTA (163 KiB SM80; 99 KiB SM86; 64 KiB SM75).
    u64 max_regs_per_thread  = 255;    ///< Architectural per-thread 32-bit register limit.
    u64 max_regs_per_cta     = 65536;  ///< Per-CTA / per-SM register file limit (32-bit registers).
    u64 l1_bytes             = 81920;  ///< GPU 2-CTA soft SMEM threshold or CPU per-core L1d capacity.
    u64 l2_bytes             = 40ULL * 1024 * 1024; ///< GPU L2 cache or CPU per-core L2 capacity.
    u64 l3_bytes             = 0;      ///< CPU shared L3 capacity.
    u64 sector_bytes         = 32;     ///< Coalescing transaction granule: 32B GPU sector / 64B CPU cache line.
    double dram_gbps         = 1555.0; ///< HBM / DRAM sustained bandwidth (GB/s).
    double l2_gbps           = 4000.0; ///< Aggregate L2 bandwidth (GB/s) on GPU, or per-core L2 (GB/s) on CPU.
    double l1_gbps           = 260.0;  ///< Per-core L1 bandwidth (GB/s) on CPU.
    double sm_clock_ghz      = 1.41;   ///< Sustained GPU SM clock (GHz) for cycle-accurate pipeline stall modeling.
    double l2_lat_clk        = 289.0;  ///< GPU L2 hit latency in SM clocks (measured via pointer chase on SM80).
    double fill_bw_b_per_clk = 29.0;   ///< Sustained per-SM L2->SMEM `cp.async` fill bandwidth (bytes/clk/SM).
    double peak_matrix_tflops = 312.0; ///< Tensor Core FP16->FP32 peak throughput (TFLOPS).
    double peak_scalar_tflops = 19.5;  ///< SIMT FP32 total TFLOPS (GPU) or single-core FP32 TFLOPS (CPU).
    double launch_us         = 3.5;    ///< GPU kernel launch or CPU OpenMP fork-join barrier latency (us).
    u64 reg_mem              = 0;
    u64 shared_mem           = 1;      ///< GPU SMEM or CPU L1.
    u64 l2_mem               = 2;      ///< CPU L2.
    u64 l3_mem               = 3;      ///< CPU L3.
    /// Tile registers of a tile `Mma` target, shared by accumulators and operands.
    u64 num_tiles            = 0;
    std::vector<AtomSpec> atoms;

    const AtomSpec* find_atom(u64 id) const;
    std::vector<const AtomSpec*> atoms_of(AtomKind kind) const;
    const AtomSpec* find_copy_atom(bool prefer_async = true) const;
    const AtomSpec* find_reduce_atom(Int group, bool from_frag) const;

    bool is_collective(u64 id) const {
        const auto* a = find_atom(id);
        return a != nullptr && a->kind != AtomKind::Scalar;
    }
};

/// NVIDIA Turing SM75 target specification (e.g. GTX 1650 SUPER, SIMT-only, 64 KiB SMEM).
const TargetSpec& sm75_target();

/// Built-in Ampere SM80 target specification matching `sched.sm80` (A100, 163 KiB SMEM).
const TargetSpec& sm80_target();

/// Built-in Ampere SM86 target specification (RTX 3090, 99 KiB SMEM).
const TargetSpec& sm86_target();

/// Built-in Ada/Hopper+ SM89+ target specification (163 KiB SMEM).
const TargetSpec& sm89_target();

/// Construct a GPU target specification for the given SM architecture number.
TargetSpec gpu_target(u64 sm);

/// Construct a CPU target specification for the given FP32 SIMD vector width and core count.
TargetSpec cpu_target(u64 simd_lanes, u64 cores);

/// A Sapphire Rapids core with AVX-512 and the AMX tile unit.
TargetSpec amx_target(u64 cores);

} // namespace mim::plug::sched::ir
