#pragma once

#include <span>

#include "mim/plug/sched/elab.h"
#include "mim/plug/sched/math_spec.h"

/// R, the reference interpreter: the synchronous semantics of a schedule, executed directly.
namespace mim::plug::sched::ir {

/// The outputs of the specification computed directly, one row-major array per value, over pseudo-random inputs.
std::vector<std::vector<double>> evaluate(const Spec& spec, MathSpec ms = MathSpec::Torch);

/// Runs `root` once per choice of its `Either`s and compares the outputs with `evaluate`.
/// @returns the number of runs; throws a Violation for the first rule a run breaks or an output that differs.
size_t replay(const Spec& spec, const Node& root, std::span<const u64> holes, MathSpec ms = MathSpec::Torch);

} // namespace mim::plug::sched::ir
