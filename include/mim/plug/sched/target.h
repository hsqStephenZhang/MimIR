#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <salg/foot.h>

#include "mim/plug/sched/ir.h"

namespace mim::plug::sched::ir {

using salg::foot::Int;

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
};

/// Formal description of a hardware target's hierarchy and collective atom set.
struct TargetSpec {
    std::string_view name;
    u64 cta_level       = 1;
    u64 thread_level    = 2;
    u64 warp_size       = 32;
    u64 max_cta_threads     = 1024;
    u64 max_smem_bytes      = 166912; ///< Max shared memory per CTA (163 KiB opt-in on SM80; 99 KiB on SM86; 64 KiB on SM75).
    u64 max_regs_per_thread = 255;    ///< Architectural per-thread 32-bit register limit.
    u64 max_regs_per_cta    = 65536;  ///< Per-CTA register file limit (32-bit registers).
    u64 reg_mem             = 0;
    u64 shared_mem          = 1;
    std::vector<AtomSpec> atoms;

    const AtomSpec* find_atom(u64 id) const;
    bool is_collective(u64 id) const {
        const auto* a = find_atom(id);
        return a != nullptr && a->kind != AtomKind::Scalar;
    }
};

/// Built-in Ampere (SM80 / SM86) target specification matching `sched.sm80`.
const TargetSpec& sm80_target();

} // namespace mim::plug::sched::ir
