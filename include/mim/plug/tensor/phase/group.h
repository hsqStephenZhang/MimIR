#pragma once

#include <deque>
#include <optional>
#include <ostream>
#include <string>

#include <mim/def.h>

namespace mim::plug::tensor::phase {

/// What `LowerToMem` stages in each root operation it tiles, as first-order data: `-X tensor:groups=<file>` prints it.
/// A member is an operation of a group and a slot a tensor that members read or write.
/// The tile table of a member lists the stagings of its tree with their static bounds.
class Groups {
public:
    struct Read {
        size_t slot;
        const Def* map; ///< `tensor.Aff (rn, r)`, or `nullptr` where the member reads through the closure of its tile.
        u64 r;
    };

    struct Member {
        size_t op;
        std::string name, family;
        u64 ro = 0, rn = 0, work = 0, uses = 0;
        bool contraction = false;
        const Def* loops = nullptr; ///< The extents of its `rn` loops, the `ro` output loops first.
        fe::Vector<u64> inv;        ///< The dimension of its result that each output loop indexes.
        fe::Vector<Read> reads;
        size_t writes   = 0;
        const Def* tree = nullptr; ///< A closed `tensor.SchedTree`, or `nullptr` where only PE builds it.
        const Def* caps = nullptr;
        const Def* dyn  = nullptr;
    };

    struct Slot {
        std::optional<size_t> by; ///< The member that produces an internal slot.
        std::optional<size_t> op; ///< The operation whose materialised result an external slot holds.
        std::string what;
        u64 uses = 0, bytes = 0;
        bool root = false;
    };

    struct Group {
        fe::Vector<Member> members;
        fe::Vector<Slot> slots;
        DefMap<size_t> external; ///< The slot of each old tensor that a buffer holds.
        bool live = true;
    };

    Group* open() { return &groups_.emplace_back(); }
    /// The number of the old operation @p def, counted in the order the groups meet them.
    size_t op(const Def* def) { return ops_.emplace(def, ops_.size()).first->second; }

    void print(std::ostream&) const;

private:
    std::deque<Group> groups_;
    DefMap<size_t> ops_;
};

/// Element @p i of the @p n-tuple @p def, or `nullptr` where only a new `Extract` would give it.
const Def* elem(const Def* def, size_t n, size_t i);

/// The bytes of an element of type @p T, or `0` if its size is not a literal.
u64 elem_bytes(const Def* T);

} // namespace mim::plug::tensor::phase
