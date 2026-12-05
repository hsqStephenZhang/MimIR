#include "mim/plug/tensor/phase/fuse.h"

#include <cmath>

#include <optional>

#include <mim/def.h>
#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/tuple.h>

#include <mim/util/types.h>

#include <mim/plug/btensor/btensor.h>
#include <mim/plug/core/core.h>
#include <mim/plug/cps/cps.h>

#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor::phase {

/// `inner ∘ outer` for `inner: Aff (k, m)` and `outer: Aff (n, k)`: feeds the outer op's read coordinates for one input
/// into the inner op's access map.
static const Def* compose_map(World& w, const Def* inner, const Def* outer, const Def* n, const Def* k, const Def* m) {
    return w.app(w.app(w.annex<tensor::aff_compose>(), {n, k, m}), {inner, outer});
}

/// The five parallel per-slot lists of a `map_reduce_post` input group: element type, rank, shape,
/// access map, and the tensor itself.
struct Slots {
    DefVec T, R, S, maps, is;

    void push(const Def* t, const Def* r, const Def* s, const Def* m, const Def* v) {
        T.emplace_back(t), R.emplace_back(r), S.emplace_back(s), maps.emplace_back(m), is.emplace_back(v);
    }
};

/// Does a slot that declares @p value in shape @p S read it in the shape it is produced in?
/// Size-1 axes collapse out of the type, so they may differ - and then their maps do not compose.
static bool reads_as_produced(const Def* value, const Def* S) {
    if (auto mr = Axm::isa<tensor::map_reduce_post>(value)) {
        auto shapes = mr->uncurry_args<8>()[2];
        return shapes->proj(3, 0) == S;
    }
    if (auto bc = Axm::isa<tensor::broadcast>(value)) return bc->arg()->proj(3, 1) == S;
    if (auto sp = Axm::isa<tensor::splat>(value)) return sp->arg()->proj(2, 0) == S;
    return true;
}

/// If `value` is a pure re-indexed read — a copy-combiner map_reduce (reshape/transpose/slice/
/// flip/repeat lower to these) or a `tensor.broadcast` — returns its source and access map, to be
/// composed behind the consuming slot's map. Such reads perform no computation, so reading through
/// them needs neither an injectivity gate nor a consumer count.
static std::optional<PureRead> read_through(World& w, const Def* value, const Def* S) {
    if (!reads_as_produced(value, S)) return {};
    if (auto pr = is_pure_read(value)) {
        if (!TensorType::isa(pr->src->type())) return {};
        return pr;
    }

    // A splat reads the one element of its value, like a broadcast along every axis.
    auto sp = Axm::isa<tensor::splat>(value);
    auto bc = Axm::isa<tensor::broadcast>(value);
    if (!sp && !bc) return {};
    auto [T, r] = (sp ? sp->callee() : bc->callee())->as<App>()->args<2>();
    auto r_l    = Lit::isa<u64>(r);
    if (!r_l) return {};
    auto s_out       = sp ? sp->arg()->proj(2, 0) : bc->arg()->proj(3, 1);
    auto s_in        = sp ? w.pack(r, w.lit_nat_1()) : bc->arg()->proj(3, 0);
    const Def* input = sp ? w.app(sp->callee(), {s_in, sp->arg()->proj(2, 1)}) : bc->arg()->proj(3, 2);
    if (input == value || !TensorType::isa(input->type())) return {};

    // Source axis d reads o#d where the sizes agree and index 0 where the source axis is 1
    // (expressed as `o#d · 0`, like `bid_aff`). Bail on axes where neither is provable.
    auto rs   = DefVec{r, w.lit_nat_0()};
    auto mul0 = w.app(w.app(w.annex<tensor::aff_num>(), w.lit_nat_0()), w.lit_nat_0());
    DefVec elems(*r_l);
    for (u64 d = 0; d < *r_l; ++d) {
        auto in_d = s_in->proj(*r_l, d);
        auto o_d  = w.app(w.app(w.annex<tensor::aff_dim>(), rs), w.lit_idx(*r_l, d));
        if (in_d == s_out->proj(*r_l, d))
            elems[d] = o_d;
        else if (auto l = Lit::isa<u64>(in_d); l && *l == 1)
            elems[d] = w.app(w.app(w.annex<tensor::aff_mul>(), rs), {o_d, mul0});
        else
            return {};
    }
    auto aff = w.app(w.app(w.annex<tensor::aff_map>(), {r, r, w.lit_nat_0()}), {w.tuple(Defs{}), w.tuple(elems)});
    return PureRead{input, aff, r, T, r, s_in};
}

/// The value the combiner @p comb returns for @p arg as a direct-style term, if it states one.
static const Def* direct_value(World& w, const Def* comb, const Def* arg) {
    auto [acc, xs] = arg->projs<2>();
    if (Axm::isa<tensor::fold_of, 1>(comb)) {
        auto [op, h] = comb->as<App>()->args<2>();
        return w.app(op, {acc, w.app(h, xs)});
    }
    if (Axm::isa<tensor::map_of, 1>(comb)) return w.app(comb->as<App>()->arg(), xs);
    if (Axm::isa<tensor::copy, 1>(comb)) return xs;
    return nullptr;
}

/// Is @p T `math.F16` or `math.BF16`, the inputs the GPU's Tensor Core kernels take?
static bool half_float(const Def* T) {
    if (auto app = T->isa<App>(); app && app->callee()->isa<Axm>() && app->callee()->sym() == "math.F") {
        auto [p, e] = app->arg()->projs<2>([](const Def* op) { return Lit::isa(op); });
        return p && e && ((*p == 10 && *e == 5) || (*p == 7 && *e == 8));
    }
    return false;
}

/// Whether an input of @p im reads a coordinate that is not a single loop, such as a convolution's window.
static bool reads_window(World& w, const btensor::MapRedPost& im) {
    auto nis = Lit::isa(im.nis);
    auto n   = Lit::isa(im.Rn);
    if (!nis || !n) return true;
    for (u64 k = 0; k != *nis; ++k) {
        auto R    = im.Ris->proj(*nis, k);
        auto r    = Lit::isa(R);
        auto data = r ? aff_canon(im.maps->proj(*nis, k), im.Rn, R) : nullptr;
        if (!data) return true;
        auto loops = lit_projs(w.app(w.app(w.annex<tensor::aff_perm_raw>(), {im.Rn, R}), data)->proj(2, 1), *r);
        if (!loops || std::ranges::any_of(*loops, [&](u64 l) { return l >= *n; })) return true;
    }
    return false;
}

/// Whether @p im is a contraction whose output fills less than a wave of 32×32 tiles on the GPU over a reduction long
/// enough for the GPU to split, which only a contraction without epilogue may do.
static bool wants_split(World& w, const btensor::MapRedPost& im) {
    auto nis = Lit::isa(im.nis);
    auto ro  = Lit::isa(im.Ro);
    auto rn  = Lit::isa(im.Rn);
    if (nis != 2 || !ro || !rn || *rn == *ro) return false;
    auto extents = lit_projs(im.Sr, *rn);
    if (!extents) return false;
    u64 cells = 1, k = 1;
    for (u64 d = 0; d != *rn; ++d)
        (d < *ro ? cells : k) *= (*extents)[d];
    auto sms = w.driver().arg_nat("gpu", "sms").value_or(132);
    return cells < sms * 32 * 32 && k >= 512;
}

/// On a GPU, a pointwise producer of a half-float contraction's first input `(i, k)` is mapped tile by tile inside the
/// Tensor Core kernel (`gpu.tc_wgmma_kernel`'s prologue), so it is fused although the product reads it `N` times.
/// `-X gpu:prologue=2` always fuses; the default `1` fuses only where the producer's own pass would cost more than the
/// kernel's per-tile map, both fitted on an H200 (3.6 µs per million elements, 0.15 µs per K step and wave of 128×128
/// tiles at 2 per SM).
static bool gpu_prologue(World& w, const btensor::MapRedPost& mr, u64 nis, u64 k, const btensor::MapRedPost& im) {
    auto mode = w.driver().arg_nat("gpu", "prologue").value_or(1);
    if (!w.driver().is_loaded("gpu") || mode == 0 || nis != 2 || k != 0) return false;
    if (Lit::isa<u64>(mr.Ro) != 2 || Lit::isa<u64>(mr.Rn) != 3 || Lit::isa<u64>(im.nis) != 1) return false;
    if (!half_float(mr.Tis->proj(2, 0)) || im.To != im.Tis) return false;
    if (!aff_identity(im.maps->proj(1, 0), im.Rn, im.Ris->proj(1, 0))) return false;
    auto R    = mr.Ris->proj(2, 0);
    auto data = Lit::isa(R) == 2 ? aff_canon(mr.maps->proj(2, 0), mr.Rn, R) : nullptr;
    if (!data) return false;
    auto loops = lit_projs(w.app(w.app(w.annex<tensor::aff_perm_raw>(), {mr.Rn, R}), data)->proj(2, 1), 2);
    if (!loops || (*loops)[0] != 0 || (*loops)[1] != 2) return false;
    if (mode == 2) return true;
    auto [M, N, K] = mr.Sr->projs<3>([](const Def* d) { return Lit::isa<u64>(d); });
    if (!M || !N || !K) return false;
    double tiles = double((*M + 127) / 128 * ((*N + 127) / 128));
    double waves = std::ceil(tiles / 264.0);
    double steps = double((*K + 63) / 64);
    return double(*M) * double(*K) * 3.6e-6 > waves * steps * 0.15;
}

// Fuses an outer `tensor.map_reduce` with any number of its inputs — and, recursively, any
// fusible inputs of those inputs — whenever each such input is itself a `tensor.map_reduce`
// without reduction loops (`Rr = 0`) that writes its full loop domain through the identity output
// map (`Sr = So`, an identity `map_out`), *and* the outer reads that input injectively (its
// access map uses every loop index, see `aff_reads_once`). Reading such an inner tensor at a
// position is then just a single call to the inner combination function, with each inner access
// map composed behind the outer's access map for that input; injectivity guarantees that this
// inlining performs each inner computation at most once, so fusion never duplicates work.
//
// Outer:    map_reduce nis_o (To, Ro, Rr) (So, Sr) (Tis_o, Ris_o, Sis_o) (f_o, init_o) map_out maps_o is_o
// Inner:    map_reduce nis_k (To_k, Ro_k, 0) (So_k, So_k) (Tis_k, Ris_k, Sis_k) (f_k, init_k) id maps_k is_k
//           for every fusible input — possibly nested inside another fusible input
//
// Result:   map_reduce nis_new (To, Ro, Rr) (So, Sr) (Tis_new, Ris_new, Sis_new) (f_new, init_o)
//           map_out maps_new is_new
//
// The collection phase walks the tree of fusible inner ops below `app` once, producing a flat list
// of *leaves* (the surviving tensor inputs of the fused op) and *inner nodes* (the inner combiners
// that must run before `f_o`). Each fusible input is replaced by its inner's inputs, with access
// maps composed behind the outer map at that position; the composition nests across levels. The
// new combination function `f_new` invokes every inner combiner in post-order — each starting from
// its own init — and finally invokes `f_o`, threading inner results into the corresponding outer
// input slots.
const Def* Fuse::fuse_map_reduce(const App* app) {
    auto mr            = btensor::MapRedPost::of(rewrite(app->callee())->as<App>());
    auto [is, post_is] = rewrite(app->arg())->projs<2>();

    log().d("consider for fusion: comb = {}, init = {}, To = {}, Ro = {}", mr.comb, mr.init, mr.To, mr.Ro);
    log().d("    inputs: nis = {}, Tis = {}, Ris = {}, Sis = {}, is = {}", mr.nis, mr.Tis, mr.Ris, mr.Sis, is);

    auto& w = new_world();

    auto nis_lit = Lit::isa<u64>(mr.nis);
    if (!nis_lit) return nullptr;
    auto nis_nat = *nis_lit;

    struct InnerInfo {
        const Def* comb;
        const Def* init;
        const Def* Tis;
        const Def* Ris;
        const Def* Sis;
        const Def* To;
        const Def* Rn;
        const Def* maps;
        u64 nis;
        const Def* is;
    };

    fe::Vector<std::optional<InnerInfo>> infos(nis_nat);

    for (u64 k = 0; k < nis_nat; ++k) {
        auto inner = Axm::isa<tensor::map_reduce_post>(is->proj(nis_nat, k));
        if (!inner) continue;

        auto im       = btensor::MapRedPost::of(inner->callee()->as<App>());
        auto inner_is = inner->arg()->proj(2, 0);

        auto inner_nis_nat = Lit::isa<u64>(im.nis);
        if (!inner_nis_nat || im.So != mr.Sis->proj(nis_nat, k)) continue; // see reads_as_produced

        // Epilogue inputs on the inner would have to be re-read inside the fused combiner; only
        // epilogue-free inners fuse (their identity post is checked below).
        auto inner_nps_nat = Lit::isa<u64>(im.nps);
        if (!inner_nps_nat || *inner_nps_nat != 0) continue;

        // We can only fuse when the inner has no reduction loops and writes every cell of its full
        // loop domain through the identity output map. In that case the inner tensor at any
        // position is just a single call of `inner_comb` at that position.
        auto inner_ro = Lit::isa<u64>(im.Ro);
        auto inner_rn = Lit::isa<u64>(im.Rn);
        if (!inner_ro || !inner_rn || *inner_ro != *inner_rn) continue;
        if (im.Sr != im.So) continue;
        if (!aff_identity(im.map_out, im.Rn, im.Ro)) continue;

        // A non-identity inner epilogue cannot be dropped when the inner combiner is inlined;
        // threading it through the fused combiner chain is future work.
        if (!is_identity_post(im.post)) continue;

        // Fusing inlines the inner combiner once per iteration of the outer's *full* loop nest.
        // Unless the outer reads input k injectively, the same inner element is recomputed once
        // for every iteration of each loop its access map ignores — e.g. a matrix product reads
        // its first input at `(i, k)`, so a fused producer would be recomputed for every `j`.
        // In that case keep the producer materialized instead.
        auto once = aff_reads_once(mr.maps->proj(nis_nat, k), mr.Rn, mr.Ris->proj(nis_nat, k));
        if (!once && !gpu_prologue(w, mr, nis_nat, k, im)) continue;

        infos[k] = InnerInfo{.comb = im.comb,
                             .init = im.init,
                             .Tis  = im.Tis,
                             .Ris  = im.Ris,
                             .Sis  = im.Sis,
                             .To   = im.To,
                             .Rn   = im.Rn,
                             .maps = im.maps,
                             .nis  = *inner_nis_nat,
                             .is   = inner_is};
    }

    if (std::ranges::none_of(infos, [](const auto& info) { return info.has_value(); })) return nullptr;

    // Each fusible outer input k is replaced by `infos[k].nis` slots in the fused input list;
    // every non-fusible input retains exactly one slot. `new_pos[i]` is the start of input i's
    // slot range in the fused list.
    fe::Vector<u64> new_pos(nis_nat);
    u64 new_nis_nat = 0;
    for (u64 i = 0; i < nis_nat; ++i) {
        new_pos[i] = new_nis_nat;
        new_nis_nat += infos[i] ? infos[i]->nis : 1;
    }

    auto slots = Slots();
    for (u64 i = 0; i < nis_nat; ++i) {
        if (auto& info = infos[i]) {
            auto outer_map_i = mr.maps->proj(nis_nat, i);
            // Inlining a shared inner forwards its consumers to its inputs: they are no longer
            // sole-consumed for the epilogue guard.
            bool shared = !sole_consumer(is->proj(nis_nat, i));
            for (u64 l = 0; l < info->nis; ++l) {
                auto v = info->is->proj(info->nis, l);
                if (shared) shared_.insert(v);
                // The inner reads at its own output coordinates; those are the outer's read
                // coordinates for input i, so the fused access map is the composition.
                slots.push(info->Tis->proj(info->nis, l), info->Ris->proj(info->nis, l), info->Sis->proj(info->nis, l),
                           compose_map(w, info->maps->proj(info->nis, l), outer_map_i, mr.Rn, info->Rn,
                                       info->Ris->proj(info->nis, l)),
                           v);
            }
        } else {
            slots.push(mr.Tis->proj(nis_nat, i), mr.Ris->proj(nis_nat, i), mr.Sis->proj(nis_nat, i),
                       mr.maps->proj(nis_nat, i), is->proj(nis_nat, i));
        }
    }

    auto new_Tis  = w.tuple(slots.T);
    auto new_Ris  = w.tuple(slots.R);
    auto new_Sis  = w.tuple(slots.S);
    auto new_maps = w.tuple(slots.maps);
    auto new_is   = w.tuple(slots.is);

    auto new_nis_def = w.lit_nat(new_nis_nat);

    // The fused map_reduce; the loop domain, output map, init and epilogue (including the epilogue inputs) are the
    // outer's.
    auto rebuild = [&](const Def* new_comb) {
        auto res = w.annex<tensor::map_reduce_post>();
        res      = w.app(res, {new_nis_def, mr.nps});
        res      = w.app(res, mr.meta);
        res      = w.app(res, mr.shapes);
        res      = w.app(res, {new_Tis, new_Ris, new_Sis, mr.Tps, mr.Rps, mr.Sps});
        res      = w.app(res, {new_comb, mr.init, mr.post});
        res      = w.app(res, mr.map_out);
        res      = w.app(res, {new_maps, mr.post_maps});
        return w.app(res, {new_is, post_is});
    };

    // Build the fused combination function:
    //
    //   cn f_new(data: [To, [new_Tis ...]], ret: cn To) =
    //       cn inner_ret_<r>(value_<r>: inner_To_<r>) = ...
    //       f_<fused[0]>((init_<fused[0]>, inner_inputs_<fused[0]>), inner_ret_0)
    //
    //   inner_ret_<r>(value_<r>):
    //       if r is not the last fused input:
    //           f_<fused[r+1]>((init_<fused[r+1]>, inner_inputs_<fused[r+1]>), inner_ret_<r+1>)
    //       else:
    //           f_o((acc, outer_inputs), ret)
    //
    // `outer_inputs[i]` is `value_<r>` when input i is the r-th fused input, and the
    // corresponding `new_in` slot otherwise. Each `inner_ret_<r>` closes over the prior
    // `value_<j>`s as free variables — those are bound by the dynamic call chain.
    auto inputs_sigma = w.sigma(slots.T);
    fe::Vector<u64> fused_indices;
    for (u64 i = 0; i < nis_nat; ++i)
        if (infos[i]) fused_indices.emplace_back(i);

    // A combiner that states its form keeps it, so that a reduction may still merge partial results by its operation.
    auto fold = Axm::isa<tensor::fold_of, 1>(mr.comb);
    auto map  = Axm::isa<tensor::map_of, 1>(mr.comb);
    if (fold || map || is_copy_comb(mr.comb)) {
        auto new_h  = w.mut_lam(inputs_sigma, mr.To)->set("fused_h");
        auto in     = new_h->var();
        auto outer  = DefVec(nis_nat);
        bool direct = true;
        for (u64 i = 0; i < nis_nat && direct; ++i) {
            if (auto& info = infos[i]) {
                DefVec ins(info->nis, [&](size_t l) { return in->proj(new_nis_nat, new_pos[i] + l); });
                outer[i] = direct_value(w, info->comb, w.tuple({info->init, w.tuple(ins)}));
                direct   = outer[i] != nullptr;
            } else {
                outer[i] = in->proj(new_nis_nat, new_pos[i]);
            }
        }
        if (direct) {
            auto xs = w.tuple(outer);
            if (fold) {
                auto [op, h] = mr.comb->as<App>()->args<2>();
                new_h->set(true, w.app(h, xs));
                return rebuild(w.app(w.app(w.annex<tensor::fold_of>(), {mr.To, inputs_sigma}), {op, new_h}));
            }
            // A copy of a copy stays one, so that a consumer still reads it through.
            if (!map && xs == in) return rebuild(w.app(w.annex<tensor::copy>(), mr.To));
            new_h->set(true, map ? w.app(mr.comb->as<App>()->arg(), xs) : xs);
            return rebuild(w.app(w.app(w.annex<tensor::map_of>(), {mr.To, inputs_sigma}), new_h));
        }
    }

    auto data_sigma          = w.sigma({mr.To, inputs_sigma});
    auto ret_cn_type         = w.cn(mr.To);
    auto new_comb            = w.mut_con({data_sigma, ret_cn_type})->set("fused_comb");
    auto [new_data, new_ret] = new_comb->vars<2>();
    auto [new_acc, new_in]   = new_data->projs<2>();

    fe::Vector<Lam*> inner_rets(fused_indices.size(),
                                [&](size_t r) { return w.mut_con(infos[fused_indices[r]]->To)->set("inner_ret"); });

    // Map each outer input position to its value at the f_o call site.
    DefVec outer_inputs_vec(nis_nat);
    for (u64 i = 0, r = 0; i < nis_nat; ++i)
        outer_inputs_vec[i] = infos[i] ? inner_rets[r++]->var() : new_in->proj(new_nis_nat, new_pos[i]);

    // Chain: caller for fused step r is new_comb (r==0) or inner_rets[r-1] (otherwise).
    for (size_t r = 0; r < fused_indices.size(); ++r) {
        const auto& info = *infos[fused_indices[r]];
        DefVec inner_inputs_vec(info.nis,
                                [&](size_t l) { return new_in->proj(new_nis_nat, new_pos[fused_indices[r]] + l); });
        Lam* caller = r == 0 ? new_comb : inner_rets[r - 1];
        caller->app(true, info.comb, {w.tuple({info.init, w.tuple(inner_inputs_vec)}), inner_rets[r]});
    }

    // After every inner combiner has produced its value, call the outer combiner.
    inner_rets.back()->app(true, mr.comb, {w.tuple({new_acc, w.tuple(outer_inputs_vec)}), new_ret});
    return rebuild(new_comb);
}

/// Is `map` the row-major reshape read `tensor.reshape_aff (s_in, s_out)` - the map that reads a PACKED producer (its
/// output strip-mined to `s_in`) at the unpacked coordinates `s_out`?
static bool
is_unpack_read(World& w, const Def* map, const Def* r_in, const Def* s_in, const Def* r_out, const Def* s_out) {
    // Over extents of 1 a broadcast read is the same map as a reshape, so the number of cells tells them apart.
    auto ri = Lit::isa(r_in), ro = Lit::isa(r_out);
    auto si = ri ? lit_projs(s_in, *ri) : std::nullopt;
    auto so = ro ? lit_projs(s_out, *ro) : std::nullopt;
    if (si && so
        && std::ranges::fold_left(*si, u64(1), std::multiplies{})
               != std::ranges::fold_left(*so, u64(1), std::multiplies{}))
        return false;
    auto expected = w.app(w.app(w.annex<tensor::reshape_aff>(), {r_in, r_out}), {s_in, s_out});
    auto a        = aff_canon(map, r_out, r_in);
    return a && a == aff_canon(expected, r_out, r_in);
}

// Is `d` (a new-world map_reduce) consumed by exactly one node? Resolved via the old-world app it
// replaces; `new2old_` covers every map_reduce the phase has rewritten. Defs in `shared_` gained
// consumers by a read-through of a shared read, which the old-world count cannot see.
bool Fuse::sole_consumer(const Def* d) const {
    if (shared_.contains(d)) return false;
    auto old_it = new2old_.find(d);
    if (old_it == new2old_.end()) return false;
    auto cnt = mr_consumers_.find(old_it->second);
    return cnt != mr_consumers_.end() && cnt->second == 1;
}

// Fuses a trailing elementwise map into the reducing `tensor.map_reduce` producing one of its
// inputs — the reverse of `fuse_map_reduce` and the direction the producer gate deliberately
// rejects for `Rr > 0`: a reduction must not be inlined into a consumer's combiner (it would rerun
// per fold step), but it *can* absorb the consumer into its per-output-cell `post` epilogue (the
// GEMM-epilogue pattern, e.g. `relu(add(conv, bias))`).
//
// The producer input `k0` must be read elementwise over the map's whole domain (identity access
// map, `Sis#k0 = So`, with the map's `Rr = 0`, `Sr = So` and identity `map_out`) — anything else
// changes coordinates or drops cells and would need map inversion. All *other* inputs of the map —
// and the map's own epilogue inputs — become epilogue inputs of the producer, read once per output
// cell at their (arbitrary) access maps: those maps take the map's loop vector, which under the
// identity-read gate is exactly the producer's output-cell coordinate system.
//
// Result: the producer with
//   post    := (x, extras) ↦ post_o(f_o(init_o, extras[k0 ↦ post_i(x, extras_i)]), extras_o)
//   post_is := inner post_is ++ outer is \ k0 ++ outer post_is    (maps concatenated likewise)
//
// The producer must be consumed by this map alone (checked via its old-world consumer count):
// otherwise it stays materialized for the other consumers and additionally runs fused —
// duplicating the whole reduction loop nest.
//
// `callee`/`arg` are new-world (already rewritten): the caller iterates this on freshly fused apps.
const Def* Fuse::fuse_epilogue(const App* callee, const Def* arg) {
    auto mr = btensor::MapRedPost::of(callee);

    auto& w = new_world();

    auto nis_lit = Lit::isa<u64>(mr.nis);
    auto nps_lit = Lit::isa<u64>(mr.nps);
    auto ro_lit  = Lit::isa<u64>(mr.Ro);
    auto rn_lit  = Lit::isa<u64>(mr.Rn);
    if (!nis_lit || !nps_lit || !ro_lit || !rn_lit || *ro_lit != *rn_lit) return nullptr;
    auto nis_nat = *nis_lit;
    auto nps_nat = *nps_lit;
    if (nis_nat == 0) return nullptr;
    if (mr.Sr != mr.So) return nullptr;

    if (!aff_identity(mr.map_out, mr.Rn, mr.Ro)) return nullptr;

    // A consumer that computes nothing (a pure re-indexed read) is read-through's job — sinking it
    // would re-wrap the producer forever (the unpack path below emits exactly such a copy on top).
    if (nis_nat == 1 && nps_nat == 0 && is_copy_comb(mr.comb) && is_identity_post(mr.post)) return nullptr;

    auto [is, ps] = arg->projs<2>();

    // Find the producer: the first input that is a map_reduce read elementwise over the whole
    // domain — at identity coordinates (input shape == So), or through the row-major reshape that
    // unpacks a strip-mined (packed) producer — and consumed by this map alone.
    u64 k0               = 0;
    const Def* inner_def = nullptr;
    bool unpack          = false;
    for (u64 k = 0; k < nis_nat && !inner_def; ++k) {
        auto cand = Axm::isa<tensor::map_reduce_post>(is->proj(nis_nat, k));
        if (!cand || !sole_consumer(cand) || !reads_as_produced(cand, mr.Sis->proj(nis_nat, k))) continue;

        auto m = mr.maps->proj(nis_nat, k);
        if (aff_identity(m, mr.Rn, mr.Ris->proj(nis_nat, k)) && mr.Sis->proj(nis_nat, k) == mr.So) {
            k0        = k;
            inner_def = cand;
        } else if (mr.Sis->proj(nis_nat, k) != mr.So
                   && is_unpack_read(w, m, mr.Ris->proj(nis_nat, k), mr.Sis->proj(nis_nat, k), mr.Ro, mr.So)) {
            k0        = k;
            inner_def = cand;
            unpack    = true;
        }
    }
    if (!inner_def) return nullptr;

    // Reading through the unpack: the fused epilogue runs at the producer's PACKED cell
    // coordinates, so every map carried over from this consumer — its other combiner inputs and
    // its own epilogue inputs, all taking unpacked cell coordinates — is composed behind the
    // inverse reshape (packed cell → unpacked cell).
    const Def* to_cells = nullptr;
    if (unpack)
        to_cells = w.app(w.app(w.annex<tensor::reshape_aff>(), {mr.Ro, mr.Ris->proj(nis_nat, k0)}),
                         {mr.So, mr.Sis->proj(nis_nat, k0)});
    auto inner = Axm::isa<tensor::map_reduce_post>(inner_def);

    auto im           = btensor::MapRedPost::of(inner->callee()->as<App>());
    auto [i_is, i_ps] = inner->arg()->projs<2>();

    auto i_nps_lit = Lit::isa<u64>(im.nps);
    if (!i_nps_lit) return nullptr;
    auto i_nps_nat = *i_nps_lit;

    // Measured on H200: a GPU convolution kernel with an epilogue takes twice as long, a separate elementwise kernel
    // next to nothing; a product's epilogue costs less than the extra pass over its output unless it keeps K unsplit.
    if (w.driver().is_loaded("gpu") && !w.driver().arg_nat("tensor", "gpu-epilogue").value_or(0)
        && (reads_window(w, im) || wants_split(w, im)))
        return nullptr;

    log().d("fuse trailing map {} {} into the epilogue of {}", callee, arg, inner_def);

    // Concatenated epilogue inputs: the inner's own, then the map's other combiner inputs, then the
    // map's epilogue inputs. The maps' access maps carry over verbatim — their domain (the map's
    // loop vector) is the producer's output-cell coordinate system.
    auto new_nps = i_nps_nat + (nis_nat - 1) + nps_nat;
    auto to_cell = [&](const Def* m, const Def* R) {
        return to_cells ? compose_map(w, m, to_cells, mr.Ris->proj(nis_nat, k0), mr.Ro, R) : m;
    };
    auto eps = Slots();
    for (u64 j = 0; j < i_nps_nat; ++j)
        eps.push(im.Tps->proj(i_nps_nat, j), im.Rps->proj(i_nps_nat, j), im.Sps->proj(i_nps_nat, j),
                 im.post_maps->proj(i_nps_nat, j), i_ps->proj(i_nps_nat, j));
    for (u64 i = 0; i < nis_nat; ++i)
        if (i != k0)
            eps.push(mr.Tis->proj(nis_nat, i), mr.Ris->proj(nis_nat, i), mr.Sis->proj(nis_nat, i),
                     to_cell(mr.maps->proj(nis_nat, i), mr.Ris->proj(nis_nat, i)), is->proj(nis_nat, i));
    for (u64 j = 0; j < nps_nat; ++j)
        eps.push(mr.Tps->proj(nps_nat, j), mr.Rps->proj(nps_nat, j), mr.Sps->proj(nps_nat, j),
                 to_cell(mr.post_maps->proj(nps_nat, j), mr.Rps->proj(nps_nat, j)), ps->proj(nps_nat, j));

    // The composed epilogue as a CPS chain: inner post → map combiner → map post. Identity hops are
    // called through anyway — their always-true filters inline them.
    auto fused_post              = w.mut_con({w.sigma({im.To, w.sigma(eps.T)}), w.cn(mr.Tp)})->set("fused_post");
    auto after_ip                = w.mut_con(im.Tp)->set("afterInnerPost");
    auto after_comb              = w.mut_con(mr.To)->set("afterComb");
    auto [fused_data, fused_ret] = fused_post->vars<2>();
    auto [x, extras]             = fused_data->projs<2>();

    DefVec i_extras(i_nps_nat, [&](size_t j) { return extras->proj(new_nps, j); });
    fused_post->app(true, im.post, {w.tuple({x, w.tuple(i_extras)}), after_ip});

    DefVec comb_inputs(nis_nat);
    for (u64 i = 0, r = 0; i < nis_nat; ++i)
        comb_inputs[i] = i == k0 ? after_ip->var() : extras->proj(new_nps, i_nps_nat + r++);
    after_ip->app(true, mr.comb, {w.tuple({mr.init, w.tuple(comb_inputs)}), after_comb});

    DefVec o_extras(nps_nat, [&](size_t j) { return extras->proj(new_nps, i_nps_nat + (nis_nat - 1) + j); });
    after_comb->app(true, mr.post, {w.tuple({after_comb->var(), w.tuple(o_extras)}), fused_ret});

    // The producer, keeping its loop nest untouched; only the epilogue (inputs) and the out-element
    // type change.
    auto res = w.annex<tensor::map_reduce_post>();
    res      = w.app(res, {im.nis, w.lit_nat(new_nps)});
    res      = w.app(res, {im.To, mr.Tp, im.Ro, im.Rn, im.TSched});
    res      = w.app(res, im.shapes);
    res      = w.app(res, {im.Tis, im.Ris, im.Sis, w.tuple(eps.T), w.tuple(eps.R), w.tuple(eps.S)});
    res      = w.app(res, {im.comb, im.init, fused_post});
    res      = w.app(res, im.map_out);
    res      = w.app(res, {im.maps, w.tuple(eps.maps)});
    res      = w.app(res, {i_is, w.tuple(eps.is)});

    if (unpack) {
        // The fused op still materializes PACKED; re-wrap it in the unpacking reshape — expanded
        // via the impl so the wrapper is again a pure copy-mr that consumers read through (or a
        // plain copy at a graph boundary). The copy-consumer guard above keeps this wrapper from
        // being sunk right back.
        auto impl = w.annex<tensor::reshape_impl>();
        impl      = w.app(impl, {mr.Tp, mr.Ris->proj(nis_nat, k0), mr.Ro});
        impl      = w.app(impl, mr.Sis->proj(nis_nat, k0));
        impl      = w.app(impl, mr.So);
        res       = w.app(impl, res);
    }

    return res;
}

// Rewires every input slot — combiner and epilogue alike — that is a pure re-indexed read
// (a copy-combiner map_reduce or a `tensor.broadcast`, see `read_through`) to read the underlying
// source directly, with the read's access map composed behind the slot's map. This absorbs
// reshape/transpose/slice/flip/repeat/broadcast chains into the access maps of the consuming
// map_reduce, so they never materialize; the bypassed op dies with cleanup unless someone else
// still reads it (in which case the rewiring is still free — it removes no sharing, only a copy).
const Def* Fuse::fuse_read_through(const App* callee, const Def* arg) {
    auto mr = btensor::MapRedPost::of(callee);

    auto nis_lit = Lit::isa<u64>(mr.nis);
    auto nps_lit = Lit::isa<u64>(mr.nps);
    if (!nis_lit || !nps_lit) return nullptr;
    auto nis_nat = *nis_lit;
    auto nps_nat = *nps_lit;

    auto& w = new_world();

    auto [is, ps] = arg->projs<2>();

    bool changed = false;
    auto rewire  = [&](u64 n, const Def* Rd, const Def* Sd, const Def* Ts, const Def* Rs, const Def* Ss, const Def* ms,
                       const Def* vs) {
        auto slots = Slots();
        for (u64 i = 0; i < n; ++i) {
            auto T = Ts->proj(n, i), R = Rs->proj(n, i), S = Ss->proj(n, i);
            auto m = ms->proj(n, i), v = vs->proj(n, i);
            if (auto rt = read_through(w, v, S)) {
                log().d("read input {} of {} through {}", i, callee, v);
                // The bypassed read forwards its consumers to the source: a shared (or uncounted,
                // e.g. broadcast) read leaves the source multiply-consumed for the epilogue guard.
                if (!sole_consumer(v)) shared_.insert(rt->src);
                m = aff_digits(compose_map(w, rt->aff, m, Rd, R, rt->R), Rd, rt->R, Sd);
                T = rt->T, R = rt->R, S = rt->S, v = rt->src;
                changed = true;
            }
            slots.push(T, R, S, m, v);
        }
        return slots;
    };

    auto ins = rewire(nis_nat, mr.Rn, mr.Sr, mr.Tis, mr.Ris, mr.Sis, mr.maps, is);
    auto eps = rewire(nps_nat, mr.Ro, mr.So, mr.Tps, mr.Rps, mr.Sps, mr.post_maps, ps);
    if (!changed) return nullptr;

    auto res = w.annex<tensor::map_reduce_post>();
    res      = w.app(res, mr.nis_nps);
    res      = w.app(res, mr.meta);
    res      = w.app(res, mr.shapes);
    res = w.app(res, {w.tuple(ins.T), w.tuple(ins.R), w.tuple(ins.S), w.tuple(eps.T), w.tuple(eps.R), w.tuple(eps.S)});
    res = w.app(res, mr.comb_init);
    res = w.app(res, mr.map_out);
    res = w.app(res, {w.tuple(ins.maps), w.tuple(eps.maps)});
    res = w.app(res, {w.tuple(ins.is), w.tuple(eps.is)});

    return res;
}

namespace {

bool is_mr(const Def* d) { return static_cast<bool>(Axm::isa<tensor::map_reduce_post>(d)); }

} // namespace

void Fuse::start() {
    // The epilogue direction needs to know whether a map_reduce is consumed by exactly one other node.
    mr_consumers_ = count_consumers(old_world(), is_mr);
    RWPhase::start();
}

const Def* Fuse::rewrite_imm_App(const App* app) {
    if (Axm::isa<tensor::map_reduce_post>(app)) {
        const App* cur = nullptr;
        if (auto res = fuse_map_reduce(app)) {
            log().d("fused map_reduce {} → {}", app, res);
            cur = res->as<App>();
        }
        // Read-throughs and the epilogue direction, to a fixpoint: each round may absorb pure
        // re-indexed reads into access maps or sink the current map — first the plainly rewritten
        // one, then the producer-fused result, then each fused result — into the producer of one
        // of its inputs. Terminates quickly: rewiring walks strictly down the producer DAG, and a
        // fused reduction fails the Rr = 0 outer gate on the next round.
        auto callee = cur ? cur->callee()->as<App>() : rewrite(app->callee())->as<App>();
        auto arg    = cur ? cur->arg() : rewrite(app->arg());
        for (bool progress = true; progress;) {
            progress       = false;
            const Def* res = fuse_read_through(callee, arg);
            if (!res) {
                res = fuse_epilogue(callee, arg);
                if (res) log().d("fused trailing map {} into its producer's epilogue → {}", app, res);
            }
            if (res) {
                cur      = res->as<App>();
                callee   = cur->callee()->as<App>();
                arg      = cur->arg();
                progress = true;
            }
        }
        auto result = cur ? cur : RWPhase::rewrite_imm_App(app);
        // Remember which old app this (possibly fused) map_reduce replaces, so later epilogue
        // rounds of its consumers can look up its consumer count.
        if (is_mr(result)) {
            new2old_[result] = app;
            // An epilogue sink into a PACKED producer wraps the fused op in an unpack copy (see
            // fuse_epilogue). Register the wrapped producer under the same old app — its sole
            // consumer is the wrapper, which stands for this app — so the NEXT trailing map (which
            // producer-fuses the wrapper away and reads the packed op directly) can sink too.
            if (auto pr = is_pure_read(result); pr && is_mr(pr->src) && !new2old_.contains(pr->src))
                new2old_[pr->src] = app;
        }
        return result;
    }
    return RWPhase::rewrite_imm_App(app);
}

} // namespace mim::plug::tensor::phase
