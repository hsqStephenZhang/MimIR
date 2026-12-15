#pragma once

#include <cstddef>
#include <optional>
#include <set>
#include <vector>

#include "mim/plug/sched/cost.h"
#include "mim/plug/sched/fusion.h"
#include "mim/plug/sched/layout_port.h"
#include "mim/plug/sched/target.h"

namespace mim::plug::sched::ir::fusion {

/// Deep-copy a schedule IR tree.
NodeP clone_node(const Node& n);

/// Extracted subgraph `Spec` with bidirectional value and axis remapping tables.
struct SubSpec {
    Spec spec;
    std::vector<size_t> orig_val; ///< sub_v -> orig_v
    std::vector<size_t> orig_ax;  ///< sub_d -> orig_d
};

/// Extract the induced `SubSpec` for `stage_vals` producing `stage_outs`.
SubSpec extract_subspec(const Spec& spec, const std::set<size_t>& stage_vals, const std::vector<size_t>& stage_outs);

/// Remap a schedule tree built on a `SubSpec` back to the parent `Spec`'s value & axis IDs.
NodeP remap_node(const Node& n, const std::vector<size_t>& orig_val, const std::vector<size_t>& orig_ax);

/// Geometric classification of a 2D (or batched) matrix contraction `C[B..., m, n] = sum_k op(A, B)`.
struct ContractionRole {
    size_t v       = 0;
    size_t a_v     = 0;
    size_t b_v     = 0;
    size_t m_axis  = 0;
    size_t n_axis  = 0;
    size_t k_axis  = 0;
    std::vector<size_t> batch_axes;
    size_t a_m_pos    = 0;
    size_t b_n_pos    = 0;
    bool a_k_inner    = false;
    bool b_n_inner    = false;
    bool b_transposed = false; ///< True when B is `(..., n, k)` rather than `(..., k, n)`.
};

/// Classify value `v` as a 2D/batched contraction purely from its affine access geometry.
std::optional<ContractionRole> classify_contraction(const Spec& spec, size_t v);

/// Local coupled-reduction subgraph eligible for `Lift(online_softmax, over j_axis)` (Layer 0, 09 §3.2).
/// Does NOT assume the entire graph consists exclusively of attention; works on arbitrary subgraphs
/// including scaled/masked/biased attention, standalone softmax, and multi-layer DAGs.
struct OnlineSoftmaxLift {
    size_t score_in = 0; ///< Input to `mx = max_j(score_in)` (either contraction or pointwise pre-chain).
    std::optional<size_t> score_red; ///< Upstream score contraction `Q @ K^T` if present.
    std::vector<size_t> pre_chain;   ///< Pointwise ops between `score_red` and `score_in` (scale, bias, mask).
    size_t mx_v = 0;                 ///< `max_j(score_in)`
    size_t p_v  = 0;                 ///< `exp_sub(score_in, mx)`
    size_t l_v  = 0;                 ///< `sum_j(p)`
    std::vector<size_t> o_vs;        ///< Downstream `sum_j(p * V_k)` contractions (empty for standalone softmax).
    std::vector<size_t> v_vs;        ///< Corresponding `V_k` operand values.
    std::vector<size_t> norm_outs;   ///< `div(o_k, l)` or `div(p, l)` normalization nodes.
    std::vector<size_t> epi_chain;   ///< Downstream direct-read pointwise epilogue ops (bias, residual, act).
    size_t j_axis = 0;               ///< Reduction axis lifted into single-pass online state.
    std::set<size_t> all_vals;       ///< All compute values inside this lifted region.
};

/// Discover all local `online_softmax` liftable subgraphs in `spec` (only among `live` nodes).
std::vector<OnlineSoftmaxLift> discover_online_softmax_lifts(const Spec& spec, const std::vector<bool>& live);

/// Bottom-up layout unification decision at a producer->consumer handoff (09 §2.2 Observation A).
enum class HandoffSpace {
    Inline,    ///< Recompute pointwise producer inline in consumer.
    RegFrag,   ///< Direct register-fragment handoff (`prod_frag == cons_contract.reg_frag`, zero SMEM/L2).
    OnChipMem, ///< Materialize in on-chip memory (`SMEM` on GPU, `L1/L2/L3` on CPU) with unified layout.
};

struct LayoutDecision {
    HandoffSpace space = HandoffSpace::OnChipMem;
    u64 mem_level      = 1;
    std::optional<u64> layout_id;
    u64 copy_atom_id                   = 0;
    std::optional<port::LayoutTerm> layout_term;
    u64 smem_bank_conflicts            = 1;
    u64 smem_unswizzled_bank_conflicts = 1;
    port::TransferKind transfer_kind   = port::TransferKind::Zero;
};

/// Derive handoff storage space, buffer layout, and copy atom strictly from `TargetSpec` + `OperandContract`
/// using the two-stage SMEM layout synthesizer (`port::synthesize_smem_layout`).
LayoutDecision unify_layout(const TargetSpec& target,
                            const std::optional<FragLayout>& prod_frag,
                            const OperandContract& cons_contract,
                            bool direct_identity,
                            bool is_f16,
                            u64 inner_extent,
                            u64 tile_cols,
                            u64 panel_axis_pos,
                            u64 panel_w,
                            bool is_simt_b = false,
                            u64 tile_rows  = 32);

/// Reachability & consumer graph helpers shared by Layer 1 and Layer 2/3.
std::vector<bool> reachable_from_outs(const Spec& spec);
std::vector<std::vector<size_t>> build_users(const Spec& spec);
std::vector<size_t> topo_deps(const Spec& spec, const std::vector<size_t>& roots);
bool is_direct_read_epilogue(const Spec& spec,
                             const std::set<size_t>& anchor_set,
                             const std::vector<size_t>& spatial_dims,
                             const std::vector<size_t>& epi_vals);

/// A target-lowered candidate schedule produced by Layer 2/3 before/after verification.
struct TargetCandidate {
    NodeP sched;
    Cost cost;
    u64 nt                  = 1;
    u64 smem_bytes          = 0;
    u64 bucket_key          = 0; ///< Diversity bucket key: `(stages, primary_atom, has_lift, scratch_tier)`.
    u64 smem_bank_conflicts = 1; ///< Worst-case synthesized SMEM bank conflicts across staged operands.
    /// The metrics `cost` was priced from, kept so that verification can price the candidate again
    /// with the shared memory and the thread count the lowered program really has.
    std::optional<GpuStageMetrics> metrics{};
};

/// Observability counters collected during target-aware layout synthesis & candidate search.
struct LayoutPortSearchStats {
    u64 smem_syntheses            = 0;
    u64 smem_conflicts_eliminated = 0; ///< Count of syntheses where swizzle reduced bank conflicts.
    u64 graph_solves              = 0;
    u64 graph_solve_pruned        = 0; ///< Count of candidate tiles pruned by `solve_layout_graph` budget/transfer.
    u64 async_ring_checks         = 0;
    u64 async_ring_rejected       = 0;
    u64 multi_hop_chains_fused    = 0; ///< Count of >=3-reduction contraction chains fused into 1 stage.
};

/// Reset and read thread-local `LayoutPortSearchStats` for A/B benchmarking.
void reset_layout_port_stats();
LayoutPortSearchStats get_layout_port_stats();

/// Map a single fused region (`spec`) to target-specific candidate schedules using `TargetSpec` data
/// and bottom-up layout unification.
std::vector<TargetCandidate> map_region_to_target(const Spec& spec,
                                                  const Options& opts,
                                                  const TargetSpec& target,
                                                  const std::optional<OnlineSoftmaxLift>& lift_hint = std::nullopt);

/// Verify one candidate with `ir::lower` + `ir::plan_smem` + `ir::verify(target)` and update real `cost.peak`.
bool verify_target_candidate(const Spec& spec, const Options& opts, const TargetSpec& target, TargetCandidate& cand);

/// Verify diverse top-k candidates (`opts.top_k`) and construct the final target Pareto/top-k frontier.
Result finalize_target_frontier(const Spec& spec,
                                const Options& opts,
                                const TargetSpec& target,
                                std::vector<TargetCandidate>& cands);

/// Parallelize the outermost parallel axis of a logical SIMD schedule for multi-core CPU execution.
NodeP try_parallelize_cpu_plan(const Spec& spec, const Plan& plan, const TargetSpec& target);

} // namespace mim::plug::sched::ir::fusion
