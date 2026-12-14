#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <mim/def.h>

#include "mim/plug/sched/autogen.h"

/// The schedule IR and the specification as C++ data, decoded from closed `sched.Sched` and `sched.Spec` values.
namespace mim::plug::sched::ir {

struct Size {
    nat_t kind = Size_ctor::Auto;
    u64 n = 0, h = 0;
};

struct Term {
    size_t d = 0;
    u64 c    = 0;

    bool operator==(const Term&) const = default;
};

/// `⌊(Σ c·x + shift) / den⌋`.
struct Cut {
    std::vector<Term> terms;
    u64 shift = 0, den = 1;

    bool operator==(const Cut&) const = default;
};

struct Tile {
    size_t d = 0;
    Size ts;
};

struct Node;
using NodeP = std::unique_ptr<Node>;

/// One `Sched` constructor; the fields a constructor does not have stay empty.
struct Node {
    nat_t kind = Sched_ctor::Hole;
    std::vector<NodeP> kids;
    std::vector<size_t> vs;
    std::vector<Tile> tiles;
    bool par       = false;
    /// The view a parallel `Over` runs at: a level of the target and how many of its units form one executor.
    u64 at = 0, at_n = 0;
    /// Optional unit count of `Mode#Par (view, units)` (e.g., CTA thread count).
    Size par_units;
    nat_t order    = Order_ctor::Lex;
    size_t order_d = 0;
    Size group;
    size_t axis   = 0;
    bool has_axis = false;
    u64 law = 0, atom = 0;
    std::optional<u64> mem, lay, slide;
    bool pre = false;
    Size u;
    std::vector<Cut> cuts;
    Size ts, depth;
    /// The number of roles of a `Pipeline`; no lowering realizes them yet.
    size_t roles = 0;
    /// Internal Split variant for schedules that permit reassociating the lane merge.
    bool tree_merge = false;
};

/// Fold opposite halves, keeping lane 0 as the result. Unpaired lanes advance unchanged.
template<class T, class Combine>
T merge_halves(std::vector<T> lanes, Combine combine) {
    for (size_t n = lanes.size(); n > 1; n = (n + 1) / 2) {
        auto half = (n + 1) / 2;
        for (size_t i = 0; i < n / 2; ++i)
            lanes[i] = combine(lanes[i], lanes[i + half]);
    }
    return lanes.front();
}

struct Access {
    size_t v = 0;
    std::vector<Cut> idx;
    std::vector<u64> off;
    bool pad = false;

    /// Syntactic equality: the same cells of the same value, written the same way.
    bool operator==(const Access&) const = default;
};

struct Val {
    bool input = true;
    std::vector<size_t> dims;
    u64 op = 0;
    std::vector<Access> reads;
    std::vector<size_t> red;
    u64 comb = 0;
    /// The operator as a function `«3; F32» → F32`, in place of `op`.
    const Def* fn = nullptr;
};

struct Spec {
    std::vector<u64> ext;
    std::vector<Val> vals;
    std::vector<size_t> outs;
};

/// Nothing while a part is not yet a literal.
NodeP decode_sched(const Def* s, size_t V, size_t X);
std::optional<Spec> decode_spec(const Def* spec, size_t V, size_t X);
/// The `n` elements of a closed `«n; Nat»`.
std::optional<std::vector<u64>> decode_nats(const Def* a, size_t n);

} // namespace mim::plug::sched::ir
