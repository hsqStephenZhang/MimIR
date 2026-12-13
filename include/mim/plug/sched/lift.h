#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "mim/plug/sched/ir.h"

namespace mim::plug::sched::ir {

/// Algebraic law ids matching `sched.laws`.
namespace LiftLaw {
inline constexpr u64 OnlineSoftmax = 3;
inline constexpr u64 Welford       = 4;
inline constexpr u64 LogSumExp     = 5;
} // namespace LiftLaw

/// A lifted reduction group declared by `sched.lift(vs, law, axis)`.
struct LiftRule {
    std::vector<size_t> vs;
    u64 law = 0;
};

/// Formal lowering/execution plan for an inner `online_softmax` tile scope.
/// Shared by both the reference schedule interpreter (`run.cpp`) and the loop lowerer (`lower.cpp`)
/// so the 2-accumulator (deferred merge) vs 1-accumulator (FA2 in-place rescaling) choice has a single source of truth.
struct SoftmaxInplacePlan {
    bool active       = false; ///< True when `o` accumulates directly into an outer carry and must be rescaled in-place.
    size_t max_v      = 0;     ///< Running maximum value id (`rule.vs[0]`).
    size_t sum_v      = 0;     ///< Denominator sum value id (`rule.vs[1]`).
    size_t acc_v      = 0;     ///< Weighted output accumulator value id (`rule.vs[2]`).
    bool sum_in_scope = false; ///< True when `sum_v` has an inner tile carry (e.g. `quad_reduce_4` scratch).
};

/// Decide whether an inner block containing a newly completed carry for `max_v` triggers FlashAttention-2
/// single-accumulator in-place rescaling.
///
/// Trigger contract:
///   1. `rule` is `LiftLaw::OnlineSoftmax` with at least 3 lifted values `(mx, l, o)` and `max_v == rule.vs[0]`.
///   2. `o` (`rule.vs[2]`) is NOT re-carried in this inner scope, and HAS an enclosing `Carry` binding.
///   3. `l` (`rule.vs[1]`) has an enclosing `Carry` binding (outer carry below inner carry if re-carried, or active carry).
template<class InScopePred, class HasOuterCarryPred>
SoftmaxInplacePlan analyze_softmax_inplace(const LiftRule* rule,
                                           size_t max_v,
                                           InScopePred&& in_scope,
                                           HasOuterCarryPred&& has_outer_carry) {
    SoftmaxInplacePlan plan;
    if (!rule || rule->law != LiftLaw::OnlineSoftmax || rule->vs.size() < 3 || rule->vs[0] != max_v) return plan;
    size_t lv = rule->vs[1], ov = rule->vs[2];
    if (in_scope(ov) || !has_outer_carry(ov, false)) return plan;
    bool l_in = in_scope(lv);
    if (!has_outer_carry(lv, l_in)) return plan;
    plan.active       = true;
    plan.max_v        = max_v;
    plan.sum_v        = lv;
    plan.acc_v        = ov;
    plan.sum_in_scope = l_in;
    return plan;
}

} // namespace mim::plug::sched::ir
