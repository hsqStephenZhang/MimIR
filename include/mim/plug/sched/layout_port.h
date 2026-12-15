#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "mim/plug/sched/target.h"

namespace mim::plug::sched::ir::port {

struct Coord {
    u64 r = 0;
    u64 c = 0;

    bool operator==(const Coord&) const = default;
    auto operator<=>(const Coord&) const = default;
};

struct ExecCoord {
    u64 cta  = 0;
    u64 warp = 0;
    u64 lane = 0;

    bool operator==(const ExecCoord&) const = default;
    auto operator<=>(const ExecCoord&) const = default;
};

enum class Space {
    Global,
    Shared,
    Reg,
};

struct StoreCoord {
    Space space   = Space::Global;
    u64 arena     = 0;
    u64 byte_off  = 0;
    u64 byte_len  = 0;

    bool operator==(const StoreCoord&) const = default;
    auto operator<=>(const StoreCoord&) const = default;
};

struct Place {
    ExecCoord exec;
    StoreCoord store;

    bool operator==(const Place&) const = default;
    auto operator<=>(const Place&) const = default;
};

Place mem_place(Space space, u64 cta, u64 arena, u64 byte_off, u64 byte_len);
Place reg_place(u64 cta, u64 warp, u64 lane, u64 arena, u64 slot, u64 elem_bytes);

bool phys_overlap(const Place& a, const Place& b);
bool reachable(const ExecCoord& exec, const Place& place);

/// SM80 16x16 F16/F32 fragment coordinate for a given `(lane, slot)` in `32 x 8 = 256` slots.
Coord mma_slot_coord(u64 m0, u64 n0, u64 lane, u64 slot);

struct StrideMode {
    u64 shape  = 1;
    u64 stride = 0;

    bool operator==(const StrideMode&) const = default;
    auto operator<=>(const StrideMode&) const = default;
};

/// Generic CuTe swizzle on byte addresses: XORs bits `[m_bits, m_bits+b_bits)` with `[m_bits+s_bits, m_bits+s_bits+b_bits)`.
u64 swizzle_bits(u64 b_bits, u64 m_bits, u64 s_bits, u64 addr);

struct LayoutTerm {
    struct Empty {};

    struct RowMajor {
        Space space    = Space::Global;
        u64 arena      = 0;
        u64 cta        = 0;
        u64 rows       = 0;
        u64 cols       = 0;
        u64 elem_bytes = 2;
    };

    struct PanelCol {
        Space space    = Space::Shared;
        u64 arena      = 0;
        u64 cta        = 0;
        u64 rows       = 0;
        u64 cols       = 0;
        u64 width      = 8;
        u64 elem_bytes = 2;
    };

    struct PanelRow {
        Space space    = Space::Shared;
        u64 arena      = 0;
        u64 cta        = 0;
        u64 rows       = 0;
        u64 cols       = 0;
        u64 width      = 8;
        u64 elem_bytes = 2;
    };

    struct Swizzle {
        Space space       = Space::Shared;
        u64 arena         = 0;
        u64 cta           = 0;
        u64 rows          = 0;
        u64 cols          = 0;
        u64 elem_bytes    = 2;
        u64 block_elems   = 8;
    };

    /// Hierarchical `(shape, stride)` algebraic layout (`CuTe`-style inner-to-outer mixed radix).
    struct ShapeStride {
        Space space    = Space::Shared;
        u64 arena      = 0;
        u64 cta        = 0;
        u64 rows       = 0;
        u64 cols       = 0;
        u64 elem_bytes = 2;
        std::vector<StrideMode> row_modes;
        std::vector<StrideMode> col_modes;
    };

    /// Explicit two-stage SMEM layout `M = S ∘ m`: applies `swizzle_bits(b, m, s)` to `base` byte offsets.
    struct SwizzleComp {
        u64 b_bits = 0;
        u64 m_bits = 4;
        u64 s_bits = 0;
        std::shared_ptr<const LayoutTerm> base;
    };

    struct MmaFrag {
        u64 cta        = 0;
        u64 warp       = 0;
        u64 arena      = 0;
        u64 m0         = 0;
        u64 n0         = 0;
        u64 elem_bytes = 4;
    };

    struct MmaFragSplitWarp {
        u64 cta        = 0;
        u64 warp0      = 0;
        u64 warp1      = 1;
        u64 arena      = 0;
        u64 m0         = 0;
        u64 n0         = 0;
        u64 elem_bytes = 4;
    };

    struct Replicate {
        std::vector<std::shared_ptr<const LayoutTerm>> replicas;
    };

    using Node = std::variant<Empty,
                              RowMajor,
                              PanelCol,
                              PanelRow,
                              Swizzle,
                              ShapeStride,
                              SwizzleComp,
                              MmaFrag,
                              MmaFragSplitWarp,
                              Replicate>;
    Node node  = Empty{};

    static LayoutTerm empty() { return {Empty{}}; }
    static LayoutTerm row_major(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 elem_bytes);
    static LayoutTerm panel_col(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 width, u64 elem_bytes);
    static LayoutTerm panel_row(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 width, u64 elem_bytes);
    static LayoutTerm swizzle(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 elem_bytes, u64 block_elems = 8);
    static LayoutTerm shape_stride(Space space,
                                   u64 arena,
                                   u64 cta,
                                   u64 rows,
                                   u64 cols,
                                   u64 elem_bytes,
                                   std::vector<StrideMode> row_modes,
                                   std::vector<StrideMode> col_modes);
    static LayoutTerm swizzle_comp(u64 b_bits, u64 m_bits, u64 s_bits, LayoutTerm base);
    static LayoutTerm mma_frag(u64 cta, u64 warp, u64 arena, u64 m0, u64 n0, u64 elem_bytes);
    static LayoutTerm mma_frag_split_warp(u64 cta, u64 warp0, u64 warp1, u64 arena, u64 m0, u64 n0, u64 elem_bytes);
    static LayoutTerm replicate(std::vector<LayoutTerm> replicas);

    std::vector<Place> locations(Coord coord) const;
    std::optional<Coord> decode(const Place& place) const;
    std::vector<Coord> domain() const;
};

/// Canonical GF(2) linear layout (`Triton`-style): `eval(x) = XOR_{i: bit i of x is 1} basis[i]`.
struct LinearLayout {
    std::vector<u64> basis;

    u64 eval(u64 x) const;
    bool canonical_equal(const LinearLayout& other) const;
    u64 rank() const;
    u64 repl_factor() const;
};

/// Compile a power-of-2 `LayoutTerm` into its canonical GF(2) `LinearLayout` (physical-index → flat logical coord).
std::optional<LinearLayout> to_linear_layout(const LayoutTerm& term);

/// Convert legacy bit-packed `lay::*` encoding into a closed `LayoutTerm`, rejecting ambiguous or silent-downgrade bits.
std::expected<LayoutTerm, std::string> from_legacy_lay(u64 lay_id,
                                                       Space space,
                                                       u64 arena,
                                                       u64 cta,
                                                       u64 rows,
                                                       u64 cols,
                                                       u64 elem_bytes,
                                                       std::optional<u64> swizzle_block_elems = std::nullopt);

/// Verify `Inv-L2` (injective decode per place) and `Inv-L3` (encode/decode round-trip) over `term.domain()`.
std::optional<std::string> check_layout_invariants(const LayoutTerm& term);

enum class ConflictKind {
    AtomNotFound,
    MissingValue,
    NotReachable,
    Misaligned,
    NonContiguous,
    CrossWarp,
    AccessMismatch,
    BoundaryConflict,
    AsyncNotReady,
    BudgetExceeded,
    Unsat,
};

struct PortConflict {
    ConflictKind kind = ConflictKind::BoundaryConflict;
    std::string detail;
};

enum class BufPhase {
    Ready,
    InFlight,
    Consumed,
};

struct BufState {
    BufPhase phase = BufPhase::Ready;
    u64 bar_id     = 0;

    bool operator==(const BufState&) const = default;
};

struct ByteRegion {
    ExecCoord exec;
    Space space = Space::Global;
    u64 arena   = 0;
    u64 lo      = 0;
    u64 hi      = 0; // half-open [lo, hi)

    bool operator==(const ByteRegion&) const = default;
    auto operator<=>(const ByteRegion&) const = default;
};

struct InFlightInterval {
    ByteRegion region;
    u64 bar_id = 0;

    bool operator==(const InFlightInterval&) const = default;
    auto operator<=>(const InFlightInterval&) const = default;
};

struct BoundaryCtx {
    std::map<size_t, LayoutTerm> layouts;
    std::map<size_t, BufState> phases;
    std::map<size_t, u64> versions;
    std::map<size_t, std::vector<ByteRegion>> ready_regions;
    std::map<size_t, std::vector<InFlightInterval>> inflight_regions;

    std::optional<PortConflict> bind(size_t val, LayoutTerm layout);
    const LayoutTerm* find(size_t val) const;
    BufState phase_of(size_t val) const;
    void set_phase(size_t val, BufState state);
    bool is_readable(size_t val) const;
    bool is_place_readable(size_t val, const Place& place) const;
    bool is_region_inflight(size_t val, const Place& place) const;
    u64 published_bytes(size_t val) const;
    std::optional<PortConflict> mark_async_write(size_t val, std::span<const Place> dst_places, u64 bar_id);
    BoundaryCtx commit_wait(u64 bar_id) const;
    std::optional<std::pair<size_t, Coord>> owner_of(const Place& place) const;
    bool contains_all(const BoundaryCtx& sub) const;
    bool disjoint_from(const BoundaryCtx& other) const;
};

/// Single witness shared between port binding verification and code emission (`Inv-P4`).
struct BoundAtom {
    u64 atom_id     = 0;
    bool is_partial = false; // true when witness covers only a subset of atom ports (e.g., MMA A-port only)
    std::string name;
    ExecCoord exec;
    size_t src_val = 0;
    size_t dst_val = 0;
    u64 byte_len   = 0;
    std::vector<Place> src_places;
    std::vector<Place> dst_places;
    std::vector<u64> witness_src_offsets;
    std::vector<u64> witness_dst_offsets;
};

std::expected<BoundAtom, PortConflict> bind_copy_16b(const TargetSpec& target,
                                                     u64 atom_id,
                                                     const BoundaryCtx& pre,
                                                     size_t src_val,
                                                     size_t dst_val,
                                                     u64 row,
                                                     u64 col_base,
                                                     ExecCoord exec);

std::vector<u64> infer_feasible_panel_widths(const TargetSpec& target,
                                             u64 atom_id,
                                             Space dst_space,
                                             u64 rows,
                                             u64 cols,
                                             u64 elem_bytes,
                                             std::span<const u64> candidates);

std::expected<BoundAtom, PortConflict> bind_mma_a_port(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t a_val,
                                                       size_t dst_val,
                                                       ExecCoord team_warp,
                                                       const std::function<Coord(Coord)>& access_map);

std::expected<BoundAtom, PortConflict> bind_mma_a_port(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t a_val,
                                                       size_t dst_val,
                                                       ExecCoord team_warp,
                                                       const Access& access);

using PhysState = std::map<Place, int64_t>;
using LogState  = std::map<std::pair<size_t, Coord>, int64_t>;

/// Check `Inv-B1`: every place owned by `ctx` holds the logical value of its decoded coordinate.
std::optional<std::string> check_refines(const BoundaryCtx& ctx, const PhysState& phys, const LogState& log);

struct TypedComp {
    BoundaryCtx pre;
    BoundaryCtx post;
    std::vector<BoundAtom> witnesses;
    std::function<PhysState(const PhysState&)> phys_step;
    std::function<LogState(const LogState&)> log_step;
    std::vector<Place> write_footprint;

    static TypedComp atom(BoundaryCtx pre,
                          BoundaryCtx post,
                          BoundAtom witness,
                          std::function<PhysState(const PhysState&)> phys_step,
                          std::function<LogState(const LogState&)> log_step);

    static std::expected<TypedComp, PortConflict> seq(const TypedComp& first, const TypedComp& second);
    static std::expected<TypedComp, PortConflict> par(const TypedComp& left, const TypedComp& right);
    static std::expected<TypedComp, PortConflict> scope(const TypedComp& body, const BoundaryCtx& frame);
};

/// Hexcute-style instruction equation specification: verifies `f ∘ p⁻¹ = g ∘ q⁻¹` across `n_slots`.
struct InstPortSpec {
    u64 n_slots = 0;
    std::function<Place(u64)> src_place;
    std::function<Place(u64)> dst_place;
    std::function<Coord(u64)> f;
    std::function<Coord(u64)> g;
    std::function<u64(u64)> p;
    std::function<u64(u64)> q;
    std::function<u64(u64)> p_inv;
    std::function<u64(u64)> q_inv;
};

/// Generic instruction-equation port binder producing a shared `BoundAtom` witness (`Inv-P4`).
std::expected<BoundAtom, PortConflict> bind_by_inst_eq(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t src_val,
                                                       size_t dst_val,
                                                       ExecCoord exec,
                                                       const InstPortSpec& spec);

/// Contiguity requirement of one SMEM producer/consumer port (`axis = 0` row-contiguous, `axis = 1` col-contiguous).
struct PortStrideReq {
    u64 axis       = 1;
    u64 vec_elems  = 8;
    u64 elem_bytes = 2;
};

struct SmemSynthResult {
    LayoutTerm layout;
    u64 s_row                     = 0;
    u64 s_col                     = 0;
    u64 swizzle_b                 = 0;
    u64 swizzle_m                 = 4;
    u64 swizzle_s                 = 0;
    u64 max_bank_conflicts        = 1;
    u64 unswizzled_bank_conflicts = 1;
};

/// Measure worst-case 32-bank conflict factor for a 32-lane warp accessing SMEM along `access_axis` (0 = col, 1 = row).
u64 measure_smem_bank_conflicts(const LayoutTerm& layout, u64 rows, u64 cols, u64 access_axis, u64 elem_bytes);

/// Two-stage SMEM synthesis (`M = S ∘ m`): solves linear strides `m`, then searches swizzle `S(B, M, S)` minimizing bank conflicts.
std::expected<SmemSynthResult, PortConflict> synthesize_smem_layout(Space space,
                                                                    u64 arena,
                                                                    u64 cta,
                                                                    u64 rows,
                                                                    u64 cols,
                                                                    u64 elem_bytes,
                                                                    std::span<const PortStrideReq> reqs);

/// Issue an async 16B copy, returning the `BoundAtom` witness and post-boundary with `dst_val` in `InFlight(bar_id)`.
std::expected<std::pair<BoundAtom, BoundaryCtx>, PortConflict> bind_copy_16b_async(const TargetSpec& target,
                                                                                   u64 atom_id,
                                                                                   const BoundaryCtx& pre,
                                                                                   size_t src_val,
                                                                                   size_t dst_val,
                                                                                   u64 row,
                                                                                   u64 col_base,
                                                                                   ExecCoord exec,
                                                                                   u64 bar_id);

/// Multi-stage ring buffer (`slot = iter % num_stages`) typestate specification.
struct AsyncRingSpec {
    u64 num_stages    = 2;
    u64 total_iters   = 4;
    u64 wait_distance = 1;
};

std::optional<PortConflict> verify_async_ring(const AsyncRingSpec& spec);

enum class TransferKind {
    Zero,
    RegPermute,
    WarpShuffle,
    SmemStage,
    GlobalCopy,
};

enum class LayoutRelation {
    SameLocation, // identical physical places (same space, scope, arena, offsets, widths)
    SameIndexMap, // identical coordinate->offset mapping in different arena/scope (requires copy unless co-located)
    Different,
};

u64 transfer_cost(TransferKind kind);
LayoutRelation classify_layout_relation(const LayoutTerm& src, const LayoutTerm& dst);
TransferKind classify_transfer(const LayoutTerm& src, const LayoutTerm& dst);

struct ResourceBudget {
    u64 max_regs_per_thread = 255;
    u64 max_smem_bytes      = 98304;
    u64 max_repl            = 4;
};

struct LayoutCandidate {
    std::string label;
    LayoutTerm layout;
    u64 node_cost       = 0;
    u64 regs_per_thread = 0;
    u64 smem_bytes      = 0;
    u64 repl_factor     = 1;
};

struct LayoutNode {
    size_t id = 0;
    std::string name;
    std::vector<LayoutCandidate> candidates;
    std::optional<size_t> pinned_candidate;
};

struct LayoutEdge {
    size_t src     = 0;
    size_t dst     = 0;
    u64 scope_freq = 1;
    std::optional<u64> remat_cost;
};

struct LayoutGraph {
    std::vector<LayoutNode> nodes;
    std::vector<LayoutEdge> edges;
};

struct EdgeSolution {
    size_t src            = 0;
    size_t dst            = 0;
    TransferKind transfer = TransferKind::Zero;
    bool used_remat       = false;
    u64 weighted_cost     = 0;
};

struct LayoutSolution {
    std::map<size_t, size_t> chosen;
    std::vector<EdgeSolution> edge_solutions;
    u64 total_cost = 0;
};

/// Scope-aware global layout solver minimizing `sum(node_cost) + sum(scope_freq * transfer_or_remat_cost)` under `budget`.
std::expected<LayoutSolution, PortConflict> solve_layout_graph(const LayoutGraph& graph, const ResourceBudget& budget);

} // namespace mim::plug::sched::ir::port
