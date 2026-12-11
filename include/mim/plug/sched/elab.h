#pragma once

#include <map>
#include <span>
#include <string>
#include <vector>

#include <salg/foot.h>

#include "mim/plug/sched/ir.h"

/// E, the elaboration of design 09: what a schedule leaves implicit, derived from the specification and the enclosing
/// scopes.
namespace mim::plug::sched::ir {

using salg::foot::Int;
using salg::foot::Interval;
using Ranges = std::vector<Interval>;

/// A schedule the reference semantics rejects, with the reason.
struct Violation {
    std::string what;
};

/// Facts about the values that do not depend on where in the schedule they are used.
struct Facts {
    /// Read for an input, Write for a pointwise value, Contribute for a reduction.
    std::vector<salg::foot::Effect> effect;
    /// Recomputed at each read: a pointwise value that no `atom` computes and no `keep` holds.
    std::vector<bool> inlined;
    /// The number of reduction points that complete one cell.
    std::vector<u64> need;
};

/// With `choice`, only the chosen alternative of each `Either` counts.
Facts facts(const Spec& spec, const Node& root, const std::map<const Node*, size_t>* choice = nullptr);

u64 size_of(const Size& s, std::span<const u64> holes, Interval range);
/// The tiles of an `Over` in the order it launches them, each as the ranges of all axes.
std::vector<Ranges> tiles_of(const Node& over, const Ranges& ranges, std::span<const u64> holes);
/// The segments of a `Peel`, each as the ranges of all axes.
std::vector<Ranges> segments_of(const Node& peel, const Ranges& ranges);

/// The ranges a `Keep`'s producer runs over: the box of each kept value is what the readers in `rest` need, the whole
/// of its own axes if it is an output, and its reduction axes are whole.
Ranges keep_ranges(const Spec& spec,
                   const Facts& facts,
                   std::span<const u64> holes,
                   const Node& keep,
                   std::span<const NodeP> rest,
                   const Ranges& ranges);

/// The most bytes of `mem` that the `Keep`s hold at once on the first tile of every `Over`, from their event lifetimes.
u64 peak(const Spec& spec, const Facts& facts, const Node& root, std::span<const u64> holes, u64 mem);

} // namespace mim::plug::sched::ir
