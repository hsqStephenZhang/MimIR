#pragma once

#include <optional>
#include <string>

#include <fe/worklist.h>

#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/nom.h>
#include <mim/plugin.h>
#include <mim/single.h>
#include <mim/tuple.h>
#include <mim/world.h>

#include <mim/plug/btensor/btensor.h>

#include "mim/plug/tensor/autogen.h"

namespace mim::plug::tensor {

inline const Nom* type_tensor(const Def* r, const Def* s, const Def* T) {
    auto& w = r->world();
    return w.app(w.app(w.app(w.annex<Tensor>(), r), s), T)->as<Nom>();
}

inline flags_t tensor_key(World& w) {
    auto ctor = w.annex<Tensor>();
    while (auto lam = ctor->isa_mut<Lam>())
        ctor = lam->body();
    return ctor->as<Nom>()->key();
}

struct TensorType {
    const Def *r, *s, *T;

    static std::optional<TensorType> isa(const Def* type) {
        if (auto nom = type->isa<Nom>())
            if (nom->key() == tensor_key(type->world())) return decode(nom);
        return {};
    }

    static TensorType decode(const Nom* nom) {
        auto [r, s, tag] = nom->op()->proj(2, 0)->as<Single>()->op()->projs<3>();
        return {r, s, tag->type()};
    }
};

inline const Def* op_from_array(const Def* type, const Def* array) {
    auto [r, s, T] = *TensorType::isa(type);
    auto& w        = array->world();
    return w.app(w.app(w.annex<from_array>(), {r, s, T}), array);
}

inline const Def* op_get(const Def* tensor, const Def* index) {
    auto [r, s, T] = *TensorType::isa(tensor->type());
    auto& w        = tensor->world();
    return w.app(w.app(w.annex<get>(), {r, s, T}), {tensor, index});
}

inline const Def* op_set(const Def* tensor, const Def* index, const Def* value) {
    auto [r, s, T] = *TensorType::isa(tensor->type());
    auto& w        = tensor->world();
    return w.app(w.app(w.annex<set>(), {r, s, T}), {tensor, index, value});
}

/// The map from `«n; affine.Index»` to `«m; affine.Index»` that the `tensor.Aff` @p f describes, as a function.
const Def* aff_lam(const Def* f, const Def* n, const Def* m);

/// `aff` with the literal values in its rows and its run-time values as symbols, which the static analyses of an `Aff`
/// expect, or `nullptr` unless it is data of a literal rank whose rows decode.
const Def* aff_canon(const Def* aff, const Def* n, const Def* m);

/// The loop each coordinate of the output map @p map_out over @p Rn loops writes, if they are distinct ones of the
/// first @p Ro.
std::optional<fe::Vector<u64>> out_loops(const Def* map_out, const Def* Rn, const Def* Ro);

/// Whether the `tensor.Aff` @p aff over @p n loops is the identity.
bool aff_identity(const Def* aff, const Def* n, const Def* m);

/// Whether the `tensor.Aff` @p aff over @p n loops reads every loop and each row one injectively, so that it reads each
/// element at most once.
bool aff_reads_once(const Def* aff, const Def* n, const Def* m);

/// The loop the last row of the `tensor.Aff` @p aff is, if it is one.
std::optional<u64> aff_last_dim(const Def* aff, const Def* n, const Def* m);

/// @p aff over @p n loops of the sizes @p extents, with every division and remainder that these sizes decide as an
/// affine expression.
const Def* aff_digits(const Def* aff, const Def* n, const Def* m, const Def* extents);
/// The `tensor.StageLay` that merges the trailing coordinates of `aff` which are the digits of one linear form in the
/// row-major `shape`.
const Def* stage_layout(const Def* aff, const Def* n, const Def* m, const Def* shape, const Def* extents);

/// Whether the primitive @p op is an add or mul that reassociates, exactly or by its math mode.
bool reassociates(const Def* op);
/// Whether both the add and the mul of the `tensor.Ring` @p ring reassociate.
bool ring_reassociates(const Def* ring);

/// The meta of a `tensor.map_reduce_post` with its access maps as functions, so that they can be applied and inspected.
/// The maps stay `tensor.Aff` where the number of inputs is not a literal.
btensor::MapRedPost map_red(const App* callee);

/// Is @p comb `tensor.copy`, so that a map_reduce built on it is a pure re-indexed read of its input?
inline bool is_copy_comb(const Def* comb) { return static_cast<bool>(Axm::isa<copy, 1>(comb)); }

/// Is @p post the neutral epilogue `tensor.id`?
inline bool is_identity_post(const Def* post) { return static_cast<bool>(Axm::isa<id, 1>(post)); }

/// A pure re-indexed read: the source tensor, the access map into it (over the read's output
/// coordinates), and the source's element type/rank/shape.
struct PureRead {
    const Def* src = nullptr;
    const Def* aff = nullptr;
    const Def* n   = nullptr;
    const Def* T   = nullptr;
    const Def* R   = nullptr;
    const Def* S   = nullptr;
};

/// If `value` is a pure re-indexed read — a copy-combiner map_reduce without reduction loops that
/// writes its full loop domain through the identity output map (reshape/transpose/slice/flip/repeat
/// lower to these) — returns its single access map and source.
/// `fuse_tensor`'s read-through absorbs exactly these into the consuming op's access maps.
inline std::optional<PureRead> is_pure_read(const Def* value) {
    auto mr = Axm::isa<tensor::map_reduce_post>(value);
    if (!mr) return {};
    auto [nis_nps, meta, shapes, in_tys, comb_init, map_out, maps_all, is_all] = mr->uncurry_args<8>();

    auto [nis, nps] = nis_nps->projs<2>();
    // No reduction loops: the total loop count Rn equals the output rank Ro.
    if (Lit::isa(nis) != 1 || Lit::isa(nps) != 0 || meta->proj(5, 2) != meta->proj(5, 3)) return {};
    auto [So, Sr, sched] = shapes->projs<3>();
    if (Sr != So) return {};
    auto Rn = meta->proj(5, 3);
    if (!aff_identity(map_out, Rn, Rn)) return {};
    auto [comb, init, post] = comb_init->projs<3>();
    if (!is_copy_comb(comb) || !is_identity_post(post)) return {};

    auto sole = [](const Def* d, u64 n, u64 i) { return d->proj(n, i)->proj(1, 0); };
    return PureRead{sole(is_all, 2, 0), sole(maps_all, 2, 0), Rn,
                    sole(in_tys, 6, 0), sole(in_tys, 6, 1),   sole(in_tys, 6, 2)};
}

/// The literal values of @p def's @p n projections, or nothing if one of them is not a literal.
inline std::optional<fe::Vector<u64>> lit_projs(const Def* def, u64 n) {
    auto res = fe::Vector<u64>(n);
    for (u64 i = 0; i != n; ++i)
        if (auto l = Lit::isa<u64>(def->proj(n, i)))
            res[i] = *l;
        else
            return {};
    return res;
}

/// @p perm as literals, if it is literal.
inline std::optional<fe::Vector<u64>> lit_perm(const Def* perm) {
    if (auto r = Lit::isa(perm->arity())) return lit_projs(perm, *r);
    return {};
}

/// The permutation of a `transpose` app, if it is literal.
inline std::optional<fe::Vector<u64>> transpose_perm(const App* app) {
    return lit_perm(app->decurry()->decurry()->arg());
}

/// The input of a 2-D transpose `transpose (1, 0)`, or `nullptr`.
inline const Def* isa_transpose_2d(const Def* def) {
    if (auto app = Axm::isa<tensor::transpose>(def)) {
        auto perm = app->decurry()->decurry()->arg();
        if (Lit::isa(perm->arity()) == 2) {
            auto [p0, p1] = perm->projs<2>();
            if (Lit::isa(p0) == 1 && Lit::isa(p1) == 0) return app->arg();
        }
    }
    return nullptr;
}

/// The facts `tensor.cpu_tree` builds a contraction's `SchedTree` from.
struct PeCpu {
    u64 bytes;
    const Def* a;      ///< `Idx 2`: the input that reads the `M` loop.
    const Def* dep;    ///< `«2; «Rn; Bool»»`: whether each input reads each loop.
    const Def* unit_b; ///< `Bool`: whether the other input reads the `N` loop at unit stride.
    /// `Nat`: the stride of the other input's last coordinate along the `N` loop, `0` if an earlier one moves with it.
    const Def* step_b;
    /// `Nat`: the rows the other input reads the `N` loop in when it reads it flattened, else `1` or `0`.
    const Def* per_b;
    /// `tensor.StageLay Rn`: the shape and map in which input `a` is read without the digits of a reshape, if any.
    const Def* lay_a;
    const Def* maps; ///< `«i: 2; tensor.Aff (Rn, Ris#i)»`: each input's access map as data.
};

/// The facts `tensor.run_levels` needs for a map-reduce that is not a contraction.
struct PeGeneric {
    const Def* maps;     ///< `«i: nis; tensor.Aff (Rn, Ris#i)»`: each input's access map as data.
    const Def* red_unit; ///< Whether every input reads the innermost loop at unit stride.
    const Def* out_unit; ///< Whether every input reads the last output loop at unit stride.
    const Def* wdim;     ///< The loop the output is contiguous along.
    const Def* rdim;     ///< The loop an input that reads `wdim` at a stride is contiguous along, else `wdim`.
    const Def* merge;    ///< The combiner's `[To, To] → To` when partial results may be combined, else `nullptr`.
    const Def* lanes;    ///< How many partial results a vector register holds, `0` without `merge`.
    const Def* bytes;    ///< The size of an output element.
    const Def* outer; ///< Whether one input reads the second last output loop but not the last, which the other reads
                      ///< at unit stride.
};

/// Whether `tensor.run_levels` covers a `tensor.map_reduce_post` with meta @p callee whose output is a permutation of
/// the leading loops and whose reduction extents are static; on success, @p plan receives its facts.
/// With @p bounded, run-time extents are fine, since whoever runs it bounds them.
bool pe_generic_plan(const App* callee, PeGeneric* plan, bool bounded = false);

/// Whether `tensor.run_levels` covers the `tensor.map_reduce_post` with meta @p callee: `tt`, `ff`, or `nullptr` while
/// undecided. On `tt`, @p plan receives the facts the lowering builds its `SchedTree` from.
/// A lowering passes @p final, which takes values that are not literals yet as run-time ones and so always decides.
const Def* pe_cpu_plan(const App* callee, PeCpu* plan = nullptr, bool final = false);

/// Counts the consumers of every def of @p world matched by @p pred.
/// Tuples and packs are transparent argument wrappers, so a wrapped def is charged to the enclosing
/// non-tuple consumer - a shared argument tuple charges each of its users, and a def used twice in one
/// argument list counts twice.
/// A phase whose world does not track uses needs this up front; `visit_consumers` hands each such use to @p f.
void visit_consumers(const World& world, std::predicate<const Def*> auto pred, auto f) {
    auto charge = [&](this auto&& charge, const Def* consumer, const Def* d) -> void {
        if (pred(d))
            f(consumer, d);
        else if (d->isa<Tuple>() || d->isa<Pack>())
            for (auto op : d->ops())
                if (op) charge(consumer, op);
    };

    auto wl = fe::BFSWorklist<DefSet>();
    wl.push(world.externals().muts());

    while (!wl.empty()) {
        auto def         = wl.pop();
        auto transparent = def->isa<Tuple>() || def->isa<Pack>();
        for (auto op : def->ops())
            if (op) {
                if (!transparent) charge(def, op);
                wl.push(op);
            }
        if (def->type()) wl.push(def->type());
    }
}

DefMap<u64> count_consumers(const World& world, std::predicate<const Def*> auto pred) {
    auto counts = DefMap<u64>();
    visit_consumers(world, pred, [&](const Def*, const Def* d) { ++counts[d]; });
    return counts;
}

/// A tuple by its elements, since a tuple of equal elements would print as a pack.
std::string show_elems(const Def* def, size_t n);

/// Appends a `tensor.SchedTree` as one indented node per line, e.g. `Split 0, 8, Fixed` above `Stage 0` above `Leaf 1`.
void show_tree(std::string& out, const Def* tree, size_t depth);

/// The state `tensor.run_levels` starts a tree in, as the line that `proofs/sched` checks the tree against.
std::string show_root(const Def* ro,
                      const Def* lanes,
                      const Def* sizes,
                      const Def* caps,
                      const Def* dyn,
                      const Def* fuse,
                      const Def* reads,
                      size_t rn,
                      size_t nis);

/// The access maps and the shapes of the slots' buffers in prefix notation, for the line of show_root().
std::string show_maps(const Def* maps, const Def* shapes, const Def* Ris, size_t nis);

} // namespace mim::plug::tensor
