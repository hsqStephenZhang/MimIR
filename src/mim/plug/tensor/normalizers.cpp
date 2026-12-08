
#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <vector>

#include <fe/format.h>

#include <mim/check.h>
#include <mim/def.h>
#include <mim/driver.h>
#include <mim/nom.h>
#include <mim/plugin.h>
#include <mim/tuple.h>
#include <mim/variant.h>
#include <mim/world.h>

#include <mim/plug/affine/affine.h>
#include <mim/plug/btensor/btensor.h>
#include <mim/plug/core/core.h>
#include <mim/plug/math/math.h>

#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor {

namespace {

const Def* read_through(const Def* base, const Def* index) {
    auto& w = base->world();
    const Def *input, *s_in, *s_out, *rank;
    bool wraps;
    if (auto rep = Axm::isa<tensor::repeat>(base)) {
        auto [Tr, in, out] = rep->callee()->as<App>()->uncurry_args<3>();
        input = rep->arg(), s_in = in, s_out = out, rank = Tr->proj(2, 1), wraps = true;
    } else if (auto bc = Axm::isa<tensor::broadcast>(base)) {
        auto [in, out, i] = bc->args<3>();
        auto [_, r]       = bc->callee()->as<App>()->args<2>();
        input = i, s_in = in, s_out = out, rank = r, wraps = false;
    } else {
        return nullptr;
    }
    auto r = Lit::isa<u64>(rank);
    if (!r) return nullptr;

    auto mapped = DefVec(*r);
    for (u64 d = 0; d != *r; ++d) {
        auto in  = s_in->proj(*r, d);
        auto out = s_out->proj(*r, d);
        auto idx = index->proj(*r, d);
        if (in == out)
            mapped[d] = idx;
        else if (Lit::isa(in) == 1)
            mapped[d] = w.lit_idx(1, 0);
        else if (auto e = Lit::isa(in), x = Lit::isa(idx); wraps && e && *e && x)
            mapped[d] = w.lit_idx(*e, *x % *e);
        else
            return nullptr;
    }
    return op_get(input, w.tuple(mapped));
}

} // namespace

const Def* normalize_get(const Def*, const Def* callee, const Def* arg) {
    auto [tensor, index] = arg->projs<2>();
    if (auto array = Axm::isa<tensor::from_array>(tensor)) return arg->world().extract(array->arg(), index);
    if (auto scalar = Axm::isa<tensor::scalar>(tensor)) return scalar->arg();
    if (auto set = Axm::isa<tensor::set>(tensor)) {
        auto [base, written, value] = set->args<3>();
        if (written == index) return value;
        if (auto rank = Lit::isa<u64>(callee->as<App>()->arg(3, 0))) {
            auto a = lit_projs(written, *rank);
            auto b = lit_projs(index, *rank);
            if (a && b && *a != *b) return op_get(base, index);
        }
    }
    return read_through(tensor, index);
}

const Def* normalize_set(const Def*, const Def* callee, const Def* arg) {
    auto [tensor, index, value] = arg->projs<3>();
    if (auto array = Axm::isa<tensor::from_array>(tensor)) {
        auto data = array->arg();
        auto rank = Lit::isa<u64>(callee->as<App>()->arg(3, 0));
        if (data->is_closed() && rank && lit_projs(index, *rank) && value->isa<Lit>()) {
            auto& w = arg->world();
            auto op = w.app(w.annex<tensor::from_array>(), callee->as<App>()->arg());
            return w.app(op, w.insert(data, index, value));
        }
    }
    return nullptr;
}

const Def* normalize_scalar(const Def* type, const Def*, const Def* arg) {
    if (auto item = Axm::isa<tensor::item>(arg))
        if (item->arg()->type() == type) return item->arg();
    return nullptr;
}

const Def* normalize_item(const Def*, const Def*, const Def* arg) {
    if (auto scalar = Axm::isa<tensor::scalar>(arg)) return scalar->arg();
    if (auto array = Axm::isa<tensor::from_array>(arg)) return array->arg();
    if (auto set = Axm::isa<tensor::set>(arg)) return set->arg()->proj(3, 2);
    return nullptr;
}

const Def* normalize_broadcast(const Def* type, const Def* c, const Def* arg) {
    auto& w = c->world();

    auto [s_in, s_out, input] = arg->projs<3>();
    auto callee               = c->as<App>();
    auto [T, r]               = callee->args<2>();
    w.log().d("broadcast: input = {}: {}, T = {}, r = {}, s_in = {}, s_out = {}", input, input->type(), T, r, s_in,
              s_out);

    if (s_in == s_out || input->type() == type) return input;

    return nullptr;
}

const Def* normalize_broadcast_in_dim(const Def*, const Def*, const Def*) { return nullptr; }

const Def* normalize_repeat(const Def* type, const Def* c, const Def* arg) {
    // Identity repeat: if the input and output shapes agree, the repeat is a no-op.
    auto [Tr, s_in, s_out] = c->as<App>()->uncurry_args<3>();
    if (s_in == s_out || arg->type() == type) return arg;
    return nullptr;
}

const Def* normalize_reshape(const Def* type, const Def* c, const Def* arg) {
    // Identity reshape: if the input and output shapes agree, the reshape is a no-op.
    auto [Trr, s_in, s_out] = c->as<App>()->uncurry_args<3>();
    if (s_in == s_out || arg->type() == type) return arg;
    return nullptr;
}

const Def* normalize_transpose(const Def*, const Def* c, const Def* arg) {
    auto callee = c->as<App>()->decurry();
    auto perm   = lit_perm(callee->arg());
    if (!perm) return nullptr;
    auto r = perm->size();
    if (std::ranges::equal(*perm, std::views::iota(u64(0), u64(r)))) return arg;

    auto app = Axm::isa<tensor::transpose>(arg);
    if (!app) return nullptr;
    auto inner = transpose_perm(app);
    if (!inner || inner->size() != r) return nullptr;

    // Axis `j` of the inner input ends up at `perm#(inner#j)`; an identity composite collapses in the rebuilt app.
    auto& w   = c->world();
    auto comp = DefVec(r, [&](size_t j) { return w.lit_idx(r, (*perm)[(*inner)[j]]); });
    return w.app(w.app(w.app(callee->callee(), w.tuple(comp)), app->decurry()->arg()), app->arg());
}

const Def* normalize_slice(const Def*, const Def* c, const Def* arg) {
    // Identity slice: every axis starts at 0 with step 1 and keeps its full extent (s_out == s_in) -> the input itself.
    auto [Tr, s_in, params]   = c->as<App>()->uncurry_args<3>();
    auto [start, step, s_out] = params->projs<3>();
    if (s_out != s_in) return nullptr;
    auto r = Lit::isa<u64>(Tr->proj(2, 1));
    if (!r) return nullptr;
    for (u64 d = 0; d != *r; ++d) {
        auto st = Lit::isa<u64>(start->proj(*r, d));
        auto sp = Lit::isa<u64>(step->proj(*r, d));
        if (!st || *st != 0 || !sp || *sp != 1) return nullptr;
    }
    return arg;
}

const Def* normalize_flip(const Def*, const Def*, const Def*) { return nullptr; }

const Def* normalize_pad(const Def*, const Def* c, const Def* arg) {
    // Identity pad: every axis has lo == hi == 0 (so s_out == s_in) -> the input itself (the fill value is irrelevant).
    auto [Tr, s_in, params] = c->as<App>()->uncurry_args<3>();
    auto [mode, lo, hi]     = params->projs<3>();
    auto r                  = Lit::isa<u64>(Tr->proj(2, 1));
    if (!r) return nullptr;
    for (u64 d = 0; d != *r; ++d) {
        auto l = Lit::isa<u64>(lo->proj(*r, d));
        auto h = Lit::isa<u64>(hi->proj(*r, d));
        if (!l || *l != 0 || !h || *h != 0) return nullptr;
    }
    return arg->proj(2, 0); // input (arg = (input, value))
}

const Def* normalize_concat(const Def*, const Def*, const Def*) { return nullptr; }

const Def* normalize_if_static(const Def*, const Def*, const Def* arg) {
    // `tensor.if_static (k, s, d)` picks `s` once `k` has folded to a literal; a still-symbolic `k`
    // keeps the App stuck, and the tensor lowerings residualize it to `d` (by lowering time,
    // undecided means runtime).
    auto [k, s, d] = arg->projs<3>();
    if (Lit::isa(k)) return s;
    return nullptr;
}

const Def* normalize_fastest_axis(const Def*, const Def*, const Def* arg) {
    // `tensor.fastest_axis (r, t)` names the fastest-varying (unit-stride) axis of the tensor actually read once
    // `fuse_tensor`'s read-through has absorbed a pure re-indexed read behind `t`: without one, `t`'s own last axis;
    // behind one, the loop the last row of the read's access map is, if it is one. Unknown answers the sentinel `r`.
    auto& w     = arg->world();
    auto [r, t] = arg->projs<2>();
    auto r_l    = Lit::isa<u64>(r);
    if (!r_l || *r_l == 0) return r;
    auto pr = is_pure_read(t);
    if (!pr) return w.lit_nat(*r_l - 1);
    // One level only: a source that is itself absorbed would need the composed analysis.
    if (is_pure_read(pr->src) || Axm::isa<tensor::broadcast>(pr->src)) return r;
    // `r` is not type-coupled to `t`; a mismatched rank must answer unknown.
    if (Lit::isa<u64>(pr->n) != r_l) return r;
    auto d = aff_last_dim(pr->aff, pr->n, pr->R);
    return d ? w.lit_nat(*d) : r;
}

/// The vector widths `-X tensor:vec-width` accepts.
constexpr std::array Vec_widths = {1_u64, 4_u64, 8_u64, 16_u64};

const Def* normalize_vec_width(const Def*, const Def*, const Def* arg) {
    // Read off the Driver so one graph can be re-emitted for another target by another Driver.
    auto& w = arg->world();
    auto n  = w.driver().arg_nat("tensor", "vec-width");
    if (!n) return arg;
    if (std::ranges::find(Vec_widths, *n) == Vec_widths.end()) {
        w.log().w("ignoring `-X tensor:vec-width={}`: not one of {}", *n, fe::Join(Vec_widths, ", "));
        return arg;
    }
    return w.lit_nat(*n);
}

namespace {

/// Rebuilds an `Aff` with its literal values in its rows and its run-time values as symbols, in the order they first
/// occur.
class AffCanon {
public:
    using E = AffE_ctor;
    using K = AffK_ctor;

    AffCanon(World& w, const Def* n, const Def* vals, size_t s)
        : w_(w)
        , n_(n)
        , vals_(vals)
        , s_(s) {}

    bool scan(const Def* e) {
        auto inj = decode(e);
        if (!inj) return false;
        auto v = inj->value();
        switch (inj->index()) {
            case E::Dim: return Lit::isa(v).has_value();
            case E::Sym:
            case E::Lit: {
                auto c = value(inj, E::Lit);
                if (!c) return false;
                dirty_ |= Lit::isa(c).has_value() != (inj->index() == E::Lit);
                return sym(c), true;
            }
            case E::Add:
            case E::Sub:
                dirty_ |= zero(v->proj(2, 1)) || (inj->index() == E::Add && zero(v->proj(2, 0)));
                return scan(v->proj(2, 0)) && scan(v->proj(2, 1));
            default: {
                auto k = decode(v->proj(2, 1));
                auto c = k ? value(k, K::Num) : nullptr;
                if (!c) return false;
                auto l = Lit::isa(c);
                dirty_ |= l.has_value() != (k->index() == K::Num) || l == 1 || (l == 0 && inj->index() == E::Mul);
                // `build` drops the operand of `x · 0` and `x mod 1`, so its symbols must not reach `vals`.
                if ((l == 0 && inj->index() == E::Mul) || (l == 1 && inj->index() == E::Mod)) return true;
                sym(c);
                return scan(v->proj(2, 0));
            }
        }
    }

    const Def* build(const Def* e) {
        auto inj  = decode(e);
        auto v    = inj->value();
        auto zero = ctor<tensor::aff_lit>(w_.lit_nat_0());
        switch (inj->index()) {
            case E::Dim: return ctor<tensor::aff_dim>(v);
            case E::Sym:
            case E::Lit: {
                auto c = value(inj, E::Lit);
                return Lit::isa(c) ? ctor<tensor::aff_lit>(c) : ctor<tensor::aff_sym>(idx(index(c)));
            }
            case E::Add: {
                auto x = build(v->proj(2, 0)), y = build(v->proj(2, 1));
                return x == zero ? y : y == zero ? x : ctor<tensor::aff_add>({x, y});
            }
            case E::Sub: {
                auto x = build(v->proj(2, 0)), y = build(v->proj(2, 1));
                return y == zero ? x : ctor<tensor::aff_sub>({x, y});
            }
            default: {
                auto c  = value(decode(v->proj(2, 1)), K::Num);
                auto l  = Lit::isa(c);
                auto op = inj->index();
                // `x · 0` reads index 0 along a broadcast axis; a factor or divisor 1 is no operation.
                if ((op == E::Mul && l == 0) || (op == E::Mod && l == 1)) return zero;
                auto x = build(v->proj(2, 0));
                if (op != E::Mod && l == 1) return x;
                auto s    = w_.lit_nat(syms_.size());
                auto coef = l ? w_.app(w_.app(w_.annex<tensor::aff_num>(), s), c)
                              : w_.app(w_.app(w_.annex<tensor::aff_var>(), s), idx(index(c)));
                switch (op) {
                    case E::Mul: return ctor<tensor::aff_mul>({x, coef});
                    case E::FDiv: return ctor<tensor::aff_fdiv>({x, coef});
                    case E::CDiv: return ctor<tensor::aff_cdiv>({x, coef});
                    default: return ctor<tensor::aff_mod>({x, coef});
                }
            }
        }
    }

    const DefVec& syms() const { return syms_; }
    /// Whether the canonical form differs from the input with values @p vals beyond its symbols.
    bool dirty() const { return dirty_; }

private:
    /// Whether @p e is the literal 0, which an addition drops.
    bool zero(const Def* e) const {
        auto inj = decode(e);
        if (!inj || (inj->index() != E::Lit && inj->index() != E::Sym)) return false;
        auto c = value(inj, E::Lit);
        return c && Lit::isa(c) == 0;
    }
    static const Inj* decode(const Def* e) {
        auto name = e->isa<Name>();
        return name ? name->op()->isa<Inj>() : nullptr;
    }
    /// The value of the case @p literal (`Num` resp. `Lit`), or the value the other case refers to if its index is a
    /// literal.
    const Def* value(const Inj* x, nat_t literal) const {
        auto v = x->value();
        if (x->index() == literal) return v;
        auto j = Lit::isa(v);
        return j && *j < s_ ? vals_->proj(s_, *j) : nullptr;
    }
    void sym(const Def* v) {
        if (!Lit::isa(v) && std::ranges::find(syms_, v) == syms_.end()) syms_.emplace_back(v);
    }
    size_t index(const Def* v) const { return std::ranges::find(syms_, v) - syms_.begin(); }
    const Def* idx(size_t k) const { return w_.lit_idx(syms_.size(), k); }

    template<class Id>
    const Def* ctor(Defs args) {
        return w_.app(w_.app(w_.annex<Id>(), {n_, w_.lit_nat(syms_.size())}), args);
    }
    template<class Id>
    const Def* ctor(const Def* arg) {
        return w_.app(w_.app(w_.annex<Id>(), {n_, w_.lit_nat(syms_.size())}), arg);
    }

    World& w_;
    const Def* n_;
    const Def* vals_;
    size_t s_;
    DefVec syms_;
    bool dirty_ = false;
};

/// The canonical `tensor.Aff (n, m)` with the rows @p rows over the values @p vals, or `nullptr` unless they decode.
const Def* canon_aff(const Def* n, const Def* m, const Def* s, const Def* vals, const Def* rows) {
    auto& w = n->world();
    auto r  = Lit::isa(m);
    auto ns = Lit::isa(s);
    if (!r || !ns) return nullptr;
    auto canon = AffCanon(w, n, vals, *ns);
    for (size_t j = 0; j != *r; ++j)
        if (!canon.scan(rows->proj(*r, j))) return nullptr;
    // Already canonical: its values are the symbols, in order, and no row folds.
    auto same = !canon.dirty() && canon.syms().size() == *ns
             && std::ranges::equal(canon.syms(), DefVec(*ns, [&](size_t k) { return vals->proj(*ns, k); }));
    if (same) return w.app(w.app(w.annex<tensor::aff_mk>(), {n, m, s}), {vals, rows});
    auto new_rows = DefVec(*r, [&](size_t j) { return canon.build(rows->proj(*r, j)); });
    auto mk       = w.app(w.annex<tensor::aff_mk>(), {n, m, w.lit_nat(canon.syms().size())});
    return w.app(mk, {w.tuple(canon.syms()), w.tuple(new_rows)});
}

} // namespace

bool reassociates(const Def* op) {
    auto& w = op->world();
    if (op == w.annex(core::nat::add) || op == w.annex(core::nat::mul)) return true;
    // The primitive with its mode and implicit applied; its mode is the first of them.
    auto mode = [&]() { return Lit::isa(op->as<App>()->callee()->as<App>()->arg()); };
    if (auto ar = Axm::isa<math::arith, 1>(op)) {
        if (ar.id() != math::arith::add && ar.id() != math::arith::mul) return false;
        return mode() && (*mode() & std::to_underlying(math::Mode::reassoc));
    }
    if (auto wr = Axm::isa<core::wrap, 1>(op))
        return (wr.id() == core::wrap::add || wr.id() == core::wrap::mul) && mode() == 0;
    return false;
}

bool ring_reassociates(const Def* ring) {
    auto [_, zero, add, mul] = ring->projs<4>();
    return reassociates(add) && reassociates(mul);
}

namespace {

// Whether the primitive `op` reassociates exactly or by its math mode and has `init` as its unit.
bool monoid_op(const Def* op, const Def* init) {
    auto& w   = op->world();
    auto unit = [&](f64 v) {
        auto width = math::isa_f(init->type());
        return width && init == math::lit_f(w, *width, v);
    };
    if (auto ar = Axm::isa<math::arith, 1>(op)) {
        if (!reassociates(op)) return false;
        return (ar.id() == math::arith::add && unit(0.0)) || (ar.id() == math::arith::mul && unit(1.0));
    }
    if (auto ex = Axm::isa<math::extrema, 1>(op)) {
        bool max = ex.id() == math::extrema::iM || ex.id() == math::extrema::IM;
        return unit(max ? -std::numeric_limits<f64>::infinity() : std::numeric_limits<f64>::infinity());
    }
    if (auto wr = Axm::isa<core::wrap, 1>(op)) {
        if (!reassociates(op)) return false;
        return (wr.id() == core::wrap::add && Lit::isa(init) == 0)
            || (wr.id() == core::wrap::mul && Lit::isa(init) == 1);
    }
    return false;
}

// The operation `⊕` that a `tensor.fold_of` combiner keeps, if it is a monoid with unit `init`, or `nullptr`.
const Def* reduce_monoid(const Def* comb, const Def* init) {
    auto& w = comb->world();
    if (Axm::isa<tensor::fold_of, 1>(comb)) {
        auto [op, _] = comb->as<App>()->args<2>();
        return w.app(w.app(w.annex<tensor::monoid_of>(), init->type()), {op, init}) == w.lit_tt() ? op : nullptr;
    }
    return nullptr;
}

} // namespace

namespace {

/// The rule `tensor.pe_select` picks for a map-reduce, with the canonical maps of its slots, its merge, and its element
/// size.
struct Selection {
    bool decided     = false;
    const Def* rule  = nullptr; ///< A `tensor.PeRule`, `nullptr` for its `None`.
    const Def* maps  = nullptr;
    const Def* merge = nullptr;
    u64 bytes        = 0;

    /// The payload of @p ctor if the rule is that one.
    const Def* as(nat_t ctor) const {
        auto inj = rule ? rule->as<Name>()->op()->as<Inj>() : nullptr;
        return inj && inj->index() == ctor ? inj->value() : nullptr;
    }
};

// C++ only gathers the literal facts; `tensor.pe_select` decides on them.
// @p kernel asks whether a GPU pipeline tiles the map-reduce in a kernel, which takes what a CPU contraction takes.
Selection pick_rule(const App* callee, bool final, bool bounded, bool kernel = false) {
    auto& w    = callee->world();
    auto mr    = map_red(callee);
    auto raw   = btensor::MapRedPost::of(callee);
    auto ranks = mr.ranks();
    if (!ranks || !lit_projs(mr.Ris, ranks->nis)) return {final};
    u64 nis = ranks->nis, ro = ranks->ro, rn = ranks->nloops();

    // A fact that fails while it may still change keeps the choice open, else a generic impl would decide for good.
    bool open  = false;
    auto check = [&](bool ok, Defs deps) {
        open |= !ok && !w.tuple(deps)->is_closed();
        return ok;
    };
    bool decoded = true;
    auto data    = [&](const Def* aff, const Def* R) {
        auto d = aff_canon(aff, mr.Rn, R);
        open |= !aff->is_closed() && (!d || !final);
        decoded &= d != nullptr;
        return d;
    };

    auto size    = Lit::isa(w.app(w.annex(core::trait::size), mr.To));
    auto gpu     = w.driver().is_loaded("gpu");
    auto cpu     = gpu ? kernel && w.driver().arg_nat("gpu", "pe-simt").value_or(1)
                       : w.driver().arg_nat("tensor", "pe-cpu").value_or(1) != 0;
    auto typed   = check(Check::test_alpha(mr.init->type(), mr.To), {mr.init->type(), mr.To});
    auto sched   = w.app(w.annex<btensor::mk_sched>(), {mr.Rn, w.lit_nat_0()});
    auto dflt    = check(Check::test_alpha(mr.TSched, w.annex<btensor::SchedT>()) && Check::test_alpha(mr.sched, sched),
                         {mr.TSched, mr.sched});
    auto map_out = data(raw.map_out, mr.Ro);
    auto affs    = DefVec(nis, [&](size_t i) { return data(raw.maps->proj(nis, i), mr.Ris->proj(nis, i)); });
    check(size.has_value(), {mr.To});
    if (open && !final) return {};
    if (!decoded) return {true};

    auto loops = out_loops(map_out, mr.Rn, mr.Ro);
    auto lv    = DefVec(ro, w.lit_nat_0());
    auto eq    = DefVec(ro, w.lit_ff());
    for (u64 k = 0; k != ro && loops; ++k) {
        auto so = mr.So->proj(ro, k), sr = mr.Sr->proj(rn, (*loops)[k]);
        lv[k] = w.lit_nat((*loops)[k]);
        eq[k] = w.lit_bool(check(so == sr, {so, sr}));
    }
    auto lit_ext  = DefVec(rn, [&](size_t d) { return w.lit_bool(Lit::isa(mr.Sr->proj(rn, d)).has_value()); });
    auto zero_ext = DefVec(rn, [&](size_t d) { return w.lit_bool(Lit::isa(mr.Sr->proj(rn, d)) == 0); });
    auto reads = DefVec(nis), units = DefVec(nis), steps = DefVec(nis), pers = DefVec(nis);
    for (size_t i = 0; i != nis; ++i) {
        auto R    = mr.Ris->proj(nis, i);
        reads[i]  = w.app(w.app(w.annex<tensor::aff_reads_raw>(), {mr.Rn, R}), affs[i]);
        auto unit = w.app(w.annex<tensor::aff_unit_raw>(), {mr.Rn, R});
        units[i]  = w.tuple(DefVec(rn, [&](size_t d) { return w.app(unit, {affs[i], w.lit_idx(rn, d)}); }));
        auto step = w.app(w.annex<tensor::aff_step_raw>(), {mr.Rn, R});
        steps[i]  = w.tuple(DefVec(rn, [&](size_t d) { return w.app(step, {affs[i], w.lit_idx(rn, d)}); }));
        auto per  = w.app(w.annex<tensor::aff_per_raw>(), {mr.Rn, R});
        pers[i]   = w.tuple(DefVec(rn, [&](size_t d) { return w.app(per, {affs[i], w.lit_idx(rn, d)}); }));
    }
    // Only `Generic` asks for a monoid, and it is selected under `final` alone.
    auto merge = reduce_monoid(mr.comb, mr.init);
    if (open && !final) return {};

    auto sel = w.app(w.annex<tensor::pe_select>(), {mr.nis, mr.Rn, mr.Ro});
    sel      = w.app(sel, {w.lit_bool(cpu), w.lit_nat(size.value_or(0)), w.lit_nat(btensor::vec_regs(w.driver()).bytes),
                           w.lit_bool(mr.To != w.type_nat()), w.lit_bool(typed), w.lit_bool(dflt),
                           w.lit_bool(merge != nullptr), w.lit_bool(bounded)});
    sel      = w.app(w.app(sel, w.tuple(lit_ext)), w.tuple(zero_ext));
    sel      = w.app(sel, {w.lit_bool(loops.has_value()), w.tuple(lv), w.tuple(eq)});
    auto rule = w.app(w.app(w.app(sel, w.tuple(reads)), w.tuple(units)), w.tuple(steps));
    rule      = w.app(rule, w.tuple(pers));
    // Facts that are no literals leave the rule open; a lowering takes them as failed.
    if (!rule->isa<Name>()) {
        if (final) w.log().w("pe_select stays stuck on literal facts of the map-reduce over {}", mr.Sr);
        return {final};
    }
    auto res = Selection{true, rule, w.tuple(affs), merge, size.value_or(0)};
    if (res.as(PeRule_ctor::None)) res.rule = nullptr;
    return res;
}

} // namespace

const Def* pe_cpu_plan(const App* callee, PeCpu* plan, bool final) {
    auto& w  = callee->world();
    auto sel = pick_rule(callee, final, false);
    if (!sel.decided) return final ? w.lit_ff() : nullptr;
    auto cpu = sel.as(PeRule_ctor::Cpu);
    if (!cpu) return w.lit_ff();
    auto [a, dep, unit_b, step_b, per_b] = cpu->projs<5>();
    if (plan) {
        auto mr  = btensor::MapRedPost::of(callee);
        auto ai  = Lit::as(a);
        auto lay = stage_layout(sel.maps->proj(2, ai), mr.Rn, mr.Ris->proj(2, ai), mr.Sis->proj(2, ai), mr.Sr);
        *plan    = {sel.bytes, a, dep, unit_b, step_b, per_b, lay, sel.maps};
    }
    return w.lit_tt();
}

bool pe_generic_plan(const App* callee, PeGeneric* plan, bool bounded) {
    auto& w  = callee->world();
    auto sel = pick_rule(callee, true, bounded);
    auto gen = sel.as(PeRule_ctor::Generic);
    if (!gen) return false;
    auto [red_unit, out_unit, wdim, rdim, outer, lanes] = gen->projs<6>();
    if (plan) *plan = {sel.maps, red_unit, out_unit, wdim, rdim, sel.merge, lanes, w.lit_nat(sel.bytes), outer};
    return true;
}

const Def* aff_canon(const Def* aff, const Def* n, const Def* m) {
    if (auto name = aff->isa<Name>(); name && name->op()->num_projs() == 3) {
        auto [s, vals, rows] = name->op()->projs<3>();
        return canon_aff(n, m, s, vals, rows);
    }
    return nullptr;
}

const Def* normalize_aff_canonical(const Def*, const Def* c, const Def* f) {
    auto [n, m] = c->as<App>()->args<2>();
    return aff_canon(f, n, m);
}

// Rows that do not decode yet stay as they are, but as data, whose fields Mim code reads.
const Def* normalize_aff_map(const Def*, const Def* c, const Def* arg) {
    auto& w           = arg->world();
    auto [n, m, s]    = c->as<App>()->args<3>();
    auto [vals, rows] = arg->projs<2>();
    if (auto canon = canon_aff(n, m, s, vals, rows)) return canon;
    return w.app(w.app(w.annex<tensor::aff_mk>(), {n, m, s}), {vals, rows});
}

std::optional<fe::Vector<u64>> out_loops(const Def* map_out, const Def* Rn, const Def* Ro) {
    auto& w  = Rn->world();
    auto aff = aff_canon(map_out, Rn, Ro);
    auto ro  = Lit::isa(Ro);
    if (!aff || !ro) return {};
    auto [ok, loops] = w.app(w.app(w.annex<tensor::aff_perm_raw>(), {Rn, Ro}), aff)->projs<2>();
    if (ok != w.lit_tt()) return {};
    return lit_projs(loops, *ro);
}

bool aff_identity(const Def* aff, const Def* n, const Def* m) {
    auto rn = Lit::isa(n);
    if (!rn || Lit::isa(m) != rn) return false;
    auto loops = out_loops(aff, n, m);
    if (!loops) return false;
    for (u64 k = 0; k != *rn; ++k)
        if ((*loops)[k] != k) return false;
    return true;
}

bool aff_reads_once(const Def* aff, const Def* n, const Def* m) {
    auto& w = n->world();
    if (!Lit::isa(n) || !Lit::isa(m)) return false;
    auto data = aff_canon(aff, n, m);
    return data && w.app(w.app(w.annex<tensor::aff_injective_raw>(), {n, m}), data) == w.lit_tt();
}

std::optional<u64> aff_last_dim(const Def* aff, const Def* n, const Def* m) {
    auto& w   = n->world();
    auto rn   = Lit::isa(n);
    auto r    = Lit::isa(m);
    auto data = rn && r && *r != 0 ? aff_canon(aff, n, m) : nullptr;
    if (!data) return {};
    auto loop = Lit::isa(w.app(w.app(w.annex<tensor::aff_perm_raw>(), {n, m}), data)->proj(2, 1)->proj(*r, *r - 1));
    if (!loop || *loop >= *rn) return {};
    return loop;
}

namespace {

/// Rewrites the divisions and remainders of an `AffE` that the extents of its loops decide.
class AffDigits {
public:
    using E = AffE_ctor;

    struct Lin {
        std::vector<u64> coefs;
        u64 offset = 0;
    };

    AffDigits(World& w, const Def* n, const Def* s, std::vector<std::optional<u64>> extents)
        : w_(w)
        , n_(n)
        , s_(s)
        , extents_(std::move(extents)) {}

    const Def* build(const Def* e) {
        auto inj = decode(e);
        if (!inj || inj->index() < E::Add) return e;
        if (divides(e))
            if (auto l = lin(e)) return emit(*l);
        auto v = inj->value();
        auto x = build(v->proj(2, 0));
        auto y = inj->index() == E::Add || inj->index() == E::Sub ? build(v->proj(2, 1)) : v->proj(2, 1);
        if (x == v->proj(2, 0) && y == v->proj(2, 1)) return e;
        switch (inj->index()) {
            case E::Add: return ctor<tensor::aff_add>({x, y});
            case E::Sub: return ctor<tensor::aff_sub>({x, y});
            case E::Mul: return ctor<tensor::aff_mul>({x, y});
            case E::FDiv: return ctor<tensor::aff_fdiv>({x, y});
            case E::CDiv: return ctor<tensor::aff_cdiv>({x, y});
            default: return ctor<tensor::aff_mod>({x, y});
        }
    }

    /// The first of the trailing `rows` that are the digits of one linear form in the row-major `shape`, with that form
    /// less the multiples of their size.
    std::optional<std::pair<size_t, const Def*>> merged(const Def* rows, std::span<const u64> shape) {
        auto m = shape.size();
        if (m < 2) return {};
        auto digit = [&](size_t i, u64 stride) -> std::optional<Lin> {
            auto mod = decode(rows->proj(m, i));
            if (!mod || mod->index() != E::Mod || num(mod->value()->proj(2, 1)) != shape[i]) return {};
            auto x = mod->value()->proj(2, 0);
            if (stride != 1) {
                auto div = decode(x);
                if (!div || div->index() != E::FDiv || num(div->value()->proj(2, 1)) != stride) return {};
                x = div->value()->proj(2, 0);
            }
            return lin(x);
        };
        auto form = digit(m - 1, 1);
        if (!form) return {};
        auto size = shape[m - 1];
        auto j    = m - 1;
        for (; j != 0; --j) {
            auto l = digit(j - 1, size);
            if (!l || l->coefs != form->coefs || l->offset != form->offset) break;
            if (!mul_to(size, shape[j - 1])) return {};
        }
        if (j == m - 1 || size == 0) return {};
        auto rest = Lin{std::vector<u64>(extents_.size(), 0), form->offset % size};
        auto hi   = rest.offset;
        for (size_t i = 0; i != extents_.size(); ++i) {
            if (form->coefs[i] % size == 0) continue;
            if (!extents_[i] || *extents_[i] == 0) return {};
            rest.coefs[i] = form->coefs[i];
            if (!add_span(hi, form->coefs[i], *extents_[i])) return {};
        }
        if (hi >= size) return {};
        return std::pair{j, emit(rest)};
    }

private:
    // An overflow leaves the form unproven, so that callers keep the row or copy.
    static bool add_to(u64& x, u64 y) { return !__builtin_add_overflow(x, y, &x); }
    static bool mul_to(u64& x, u64 y) { return !__builtin_mul_overflow(x, y, &x); }
    static bool add_span(u64& hi, u64 coef, u64 extent) {
        auto span = coef;
        return mul_to(span, extent - 1) && add_to(hi, span);
    }

    static const Inj* decode(const Def* e) {
        auto name = e->isa<Name>();
        return name ? name->op()->isa<Inj>() : nullptr;
    }

    static std::optional<u64> num(const Def* k) {
        auto inj = decode(k);
        return inj && inj->index() == AffK_ctor::Num ? Lit::isa(inj->value()) : std::nullopt;
    }

    bool divides(const Def* e) const {
        auto inj = decode(e);
        if (!inj || inj->index() < E::Add) return false;
        if (inj->index() == E::FDiv || inj->index() == E::Mod) return true;
        auto v = inj->value();
        return divides(v->proj(2, 0)) || ((inj->index() == E::Add || inj->index() == E::Sub) && divides(v->proj(2, 1)));
    }

    std::optional<Lin> lin(const Def* e) const {
        auto inj = decode(e);
        if (!inj) return {};
        auto v   = inj->value();
        auto res = Lin{std::vector<u64>(extents_.size(), 0), 0};
        switch (inj->index()) {
            case E::Dim: {
                auto k = Lit::isa(v);
                if (!k || *k >= extents_.size()) return {};
                res.coefs[*k] = 1;
                return res;
            }
            case E::Lit: {
                auto c = Lit::isa(v);
                if (!c) return {};
                res.offset = *c;
                return res;
            }
            case E::Add: {
                auto x = lin(v->proj(2, 0)), y = lin(v->proj(2, 1));
                if (!x || !y) return {};
                for (size_t i = 0; i != extents_.size(); ++i)
                    if (!add_to(res.coefs[i] = x->coefs[i], y->coefs[i])) return {};
                if (!add_to(res.offset = x->offset, y->offset)) return {};
                return res;
            }
            case E::Mul:
            case E::FDiv:
            case E::Mod: {
                auto x = lin(v->proj(2, 0));
                auto c = num(v->proj(2, 1));
                if (!x || !c) return {};
                if (inj->index() == E::Mul) {
                    for (auto& coef : x->coefs)
                        if (!mul_to(coef, *c)) return {};
                    if (!mul_to(x->offset, *c)) return {};
                    return x;
                }
                if (*c == 0) return {};
                // `c·a + b` with `0 ≤ b < c` has the quotient `a` and the remainder `b`.
                auto quot = res, rem = res;
                quot.offset = x->offset / *c, rem.offset = x->offset % *c;
                auto hi = rem.offset;
                for (size_t i = 0; i != extents_.size(); ++i) {
                    if (x->coefs[i] % *c == 0) {
                        quot.coefs[i] = x->coefs[i] / *c;
                    } else {
                        if (!extents_[i] || *extents_[i] == 0) return {};
                        rem.coefs[i] = x->coefs[i];
                        if (!add_span(hi, x->coefs[i], *extents_[i])) return {};
                    }
                }
                if (hi >= *c) return {};
                return inj->index() == E::FDiv ? quot : rem;
            }
            default: return {};
        }
    }

    const Def* emit(const Lin& l) {
        const Def* res = nullptr;
        auto add       = [&](const Def* x) { res = res ? ctor<tensor::aff_add>({res, x}) : x; };
        for (size_t i = 0; i != l.coefs.size(); ++i) {
            if (l.coefs[i] == 0) continue;
            auto dim = ctor<tensor::aff_dim>(w_.lit_idx(l.coefs.size(), i));
            auto k   = w_.app(w_.app(w_.annex<tensor::aff_num>(), s_), w_.lit_nat(l.coefs[i]));
            add(l.coefs[i] == 1 ? dim : ctor<tensor::aff_mul>({dim, k}));
        }
        if (l.offset != 0 || !res) add(ctor<tensor::aff_lit>(w_.lit_nat(l.offset)));
        return res;
    }

    template<class Id>
    const Def* ctor(Defs args) {
        return w_.app(w_.app(w_.annex<Id>(), {n_, s_}), args);
    }
    template<class Id>
    const Def* ctor(const Def* arg) {
        return w_.app(w_.app(w_.annex<Id>(), {n_, s_}), arg);
    }

    World& w_;
    const Def* n_;
    const Def* s_;
    std::vector<std::optional<u64>> extents_;
};

} // namespace

const Def* aff_digits(const Def* aff, const Def* n, const Def* m, const Def* extents) {
    auto& w   = n->world();
    auto rn   = Lit::isa(n);
    auto r    = Lit::isa(m);
    auto data = rn && r ? aff_canon(aff, n, m) : nullptr;
    auto name = data ? data->isa<Name>() : nullptr;
    if (!name || name->op()->num_projs() != 3) return aff;
    auto [s, vals, rows] = name->op()->projs<3>();
    auto ext             = std::vector<std::optional<u64>>(*rn);
    for (size_t i = 0; i != *rn; ++i)
        ext[i] = Lit::isa(extents->proj(*rn, i));
    auto digits   = AffDigits(w, n, s, std::move(ext));
    auto new_rows = DefVec(*r, [&](size_t j) { return digits.build(rows->proj(*r, j)); });
    if (std::ranges::equal(new_rows, DefVec(*r, [&](size_t j) { return rows->proj(*r, j); }))) return aff;
    return w.app(w.app(w.annex<tensor::aff_map>(), {n, m, s}), {vals, w.tuple(new_rows)});
}

const Def* normalize_aff_digits_in(const Def*, const Def* c, const Def* arg) {
    auto [n, m]   = c->as<App>()->args<2>();
    auto [ext, f] = arg->projs<2>();
    auto rn       = Lit::isa(n);
    if (!rn || !Lit::isa(m) || !aff_canon(f, n, m)) return nullptr;
    for (size_t i = 0; i != *rn; ++i)
        if (!Lit::isa(ext->proj(*rn, i))) return nullptr;
    return aff_digits(f, n, m, ext);
}

const Def* normalize_aff_same(const Def*, const Def* c, const Def* arg) {
    auto& w     = arg->world();
    auto [n, m] = c->as<App>()->args<2>();
    auto [f, g] = arg->projs<2>();
    auto x = aff_canon(f, n, m), y = aff_canon(g, n, m);
    if (!x || !y || !x->is_closed() || !y->is_closed()) return nullptr;
    return w.lit_bool(x == y);
}

const Def* stage_layout(const Def* aff, const Def* n, const Def* m, const Def* shape, const Def* extents) {
    auto& w   = n->world();
    auto none = w.app(w.annex<tensor::stage_box>(), n);
    auto rn = Lit::isa(n), r = Lit::isa(m);
    auto data = rn && r ? aff_canon(aff, n, m) : nullptr;
    auto name = data ? data->isa<Name>() : nullptr;
    if (!name || name->op()->num_projs() != 3) return none;
    auto [s, vals, rows] = name->op()->projs<3>();
    if (Lit::isa(s) != 0) return none;
    auto dims = std::vector<u64>(*r);
    for (size_t i = 0; i != *r; ++i) {
        auto d = Lit::isa(shape->proj(*r, i));
        if (!d) return none;
        dims[i] = *d;
    }
    auto ext = std::vector<std::optional<u64>>(*rn);
    for (size_t i = 0; i != *rn; ++i)
        ext[i] = Lit::isa(extents->proj(*rn, i));
    auto digits = AffDigits(w, n, s, std::move(ext));
    auto merged = digits.merged(rows, dims);
    if (!merged) return none;
    auto [keep, row] = *merged;
    auto size        = u64(1);
    for (size_t i = keep; i != *r; ++i)
        size *= dims[i];
    auto r2    = w.lit_nat(keep + 1);
    auto s2    = w.tuple(DefVec(keep + 1, [&](size_t i) { return w.lit_nat(i == keep ? size : dims[i]); }));
    auto rows2 = w.tuple(DefVec(keep + 1, [&](size_t i) { return i == keep ? row : rows->proj(*r, i); }));
    auto use   = w.app(w.app(w.annex<tensor::aff_map>(), {n, r2, s}), {vals, rows2});
    // Only a layout that the interpreter's own test accepts is proposed.
    auto shown = w.app(w.app(w.annex<tensor::reshape_aff>(), {m, r2}), {shape, s2});
    auto back  = w.app(w.app(w.annex<tensor::aff_compose>(), {n, r2, m}), {shown, use});
    auto same  = w.app(w.app(w.annex<tensor::aff_same>(), {n, m}),
                       {data, w.app(w.app(w.annex<tensor::aff_digits_in>(), {n, m}), {extents, back})});
    if (same != w.lit_tt()) return none;
    return w.app(w.app(w.annex<tensor::stage_lay>(), n), {r2, s2, use});
}

const Def* aff_lam(const Def* f, const Def* n, const Def* m) {
    auto& w = f->world();
    // `aff_eval` unfolds only static rows.
    if (auto canon = aff_canon(f, n, m)) f = canon;
    return w.app(w.app(w.annex<tensor::aff_eval_map>(), {n, m}), f);
}

btensor::MapRedPost map_red(const App* callee) {
    auto mr  = btensor::MapRedPost::of(callee);
    auto nis = Lit::isa(mr.nis), nps = Lit::isa(mr.nps);
    if (!nis || !nps) return mr;
    auto& w    = callee->world();
    mr.map_out = aff_lam(mr.map_out, mr.Rn, mr.Ro);
    mr.maps    = w.tuple(
        DefVec(*nis, [&](size_t i) { return aff_lam(mr.maps->proj(*nis, i), mr.Rn, mr.Ris->proj(*nis, i)); }));
    mr.post_maps = w.tuple(
        DefVec(*nps, [&](size_t j) { return aff_lam(mr.post_maps->proj(*nps, j), mr.Ro, mr.Rps->proj(*nps, j)); }));
    mr.maps_all = w.tuple({mr.maps, mr.post_maps});
    return mr;
}

// Only a primitive operation states its laws; a function's body is not inspected.
const Def* normalize_monoid_of(const Def*, const Def*, const Def* arg) {
    auto& w         = arg->world();
    auto [op, unit] = arg->projs<2>();
    if ((!op->isa_mut<Lam>() && !op->is_closed()) || !unit->is_closed()) return nullptr;
    return w.lit_bool(monoid_op(op, unit));
}

const Def* normalize_id(const Def*, const Def*, const Def* arg) {
    auto [data, ret] = arg->projs<2>();
    return arg->world().app(ret, data->proj(2, 0));
}

const Def* normalize_copy(const Def*, const Def*, const Def* arg) {
    auto [data, ret] = arg->projs<2>();
    return arg->world().app(ret, data->proj(2, 1));
}

const Def* normalize_map_of(const Def*, const Def* c, const Def* arg) {
    auto& w          = arg->world();
    auto app         = c->as<App>()->arg();
    auto [data, ret] = arg->projs<2>();
    auto xs          = data->proj(2, 1);
    auto lam         = app->isa_mut<Lam>();
    return w.app(ret, lam && lam->is_set() ? lam->reduce_body(xs) : w.app(app, xs));
}

const Def* normalize_fold_of(const Def*, const Def* c, const Def* arg) {
    auto& w          = arg->world();
    auto [op, h]     = c->as<App>()->args<2>();
    auto [data, ret] = arg->projs<2>();
    auto [acc, xs]   = data->projs<2>();
    // Like the body of a combiner, which inlines its operations.
    auto apply = [&](const Def* f, const Def* x) {
        auto lam = f->isa_mut<Lam>();
        return lam && lam->is_set() ? lam->reduce_body(x) : w.app(f, x);
    };
    return w.app(ret, apply(op, w.tuple({acc, apply(h, xs)})));
}

const Def* normalize_pe_cpu_candidate(const Def*, const Def*, const Def* producer) {
    auto app = Axm::isa<tensor::map_reduce_post>(producer);
    if (!app) return nullptr;
    // A GPU pipeline keeps the canonical contraction for its kernels.
    auto sel = pick_rule(app->callee()->as<App>(), false, false, true);
    return sel.decided ? producer->world().lit_bool(sel.as(PeRule_ctor::Cpu)) : nullptr;
}

const Def* normalize_cpu_knobs(const Def*, const Def* c, const Def*) {
    auto& w   = c->world();
    auto knob = [&](const char* name, u64 fallback) {
        return w.lit_nat(w.driver().arg_nat("tensor", name).value_or(fallback));
    };
    auto vr = btensor::vec_regs(w.driver());
    return w.tuple({w.lit_nat(vr.bytes), knob("group-registers", vr.count), knob("group-cache", 262144),
                    knob("cpu-mr", 0), knob("cpu-nr", 0), knob("cpu-mc", 0), knob("cpu-nc", 0), knob("cpu-kc", 0),
                    knob("cpu-order", 0), knob("cpu-dyn-k", 1), knob("cpu-pack-b", 0),
                    knob("cpu-conv", w.driver().is_loaded("gpu") ? 3 : 0), knob("cpu-pack-a", 0), knob("cpu-laps", 0),
                    knob("cpu-short", 0), knob("cpu-epi", 0)});
}

/// A tuple by its elements, since a tuple of equal elements would print as a pack.
std::string show_elems(const Def* def, size_t n) {
    return std::format("({})", fe::Join(DefVec(n, [&](size_t i) { return def->proj(n, i); }), ", "));
}

/// A `tensor.SchedTree` as one indented node per line, e.g. `Split 0, 8, Fixed` above `Stage 0` above `Leaf 1`.
void show_tree(std::string& out, const Def* tree, size_t depth) {
    static constexpr std::array names = {"Leaf", "Split", "Reduce", "Pack", "Stage", "Alloc", "Switch"};
    static constexpr std::array modes
        = {"Fixed", "Loop", "Peel", "Grid", "Threads", "Strided", "Chunked", "Piped", "Warps"};
    static_assert(names.size() == SchedTree_ctor::Switch + 1 && modes.size() == SplitMode_ctor::Warps + 1);
    auto indent = std::string(2 * depth, ' ');
    auto name   = tree->isa<Name>();
    auto inj    = name ? name->op()->isa<Inj>() : nullptr;
    if (!inj || inj->index() >= names.size()) {
        out += std::format("{}{}\n", indent, tree);
    } else if (inj->index() == SchedTree_ctor::Leaf) {
        auto [vdim, lane] = inj->value()->projs<2>();
        auto v = Lit::isa(vdim), l = Lit::isa(lane);
        if (v && l && *l != *v + 1)
            out += std::format("{}Leaf {}, {}\n", indent, *v, *l);
        else
            out += std::format("{}Leaf {}\n", indent, vdim);
    } else if (inj->index() == SchedTree_ctor::Stage) {
        auto [slot, lay, body] = inj->value()->projs<3>();
        auto name              = lay->isa<Name>();
        auto r                 = name && name->op()->num_projs() == 3 ? Lit::isa(name->op()->proj(3, 0)) : std::nullopt;
        auto view = r && *r != 0 ? std::format(", view {}", show_elems(name->op()->proj(3, 1), *r)) : std::string();
        out += std::format("{}Stage {}{}\n", indent, Lit::isa(slot).value_or(0), view);
        show_tree(out, body, depth + 1);
    } else {
        auto arg  = inj->value();
        auto n    = arg->num_projs();
        auto kids = inj->index() == SchedTree_ctor::Switch ? 2_u64 : 1_u64;
        auto args = std::vector<std::string>(n - kids);
        for (size_t i = 0; i != n - kids; ++i) {
            auto field = arg->proj(n, i);
            auto mode  = field->isa<Name>() ? field->as<Name>()->op()->isa<Inj>() : nullptr;
            auto lit   = Lit::isa(field);
            auto elems = field->num_projs();
            args[i]    = mode && mode->index() < modes.size() ? std::string(modes[mode->index()])
                       : lit                                  ? std::to_string(*lit)
                       : elems > 1                            ? show_elems(field, elems)
                                                              : std::format("{}", field);
        }
        out += std::format("{}{} {}\n", indent, names[inj->index()], fe::Join(args, ", "));
        for (auto i = n - kids; i != n; ++i)
            show_tree(out, arg->proj(n, i), depth + 1);
    }
}

std::string show_root(const Def* ro,
                      const Def* lanes,
                      const Def* sizes,
                      const Def* caps,
                      const Def* dyn,
                      const Def* fuse,
                      const Def* reads,
                      size_t rn,
                      size_t nis) {
    auto slots = std::vector<std::string>(nis);
    for (size_t i = 0; i != nis; ++i)
        slots[i] = show_elems(reads->proj(nis, i), rn);
    return std::format("ro {} lanes {} sizes {} caps {} dyn {} fuse {} reads {}", ro, lanes, show_elems(sizes, rn),
                       show_elems(caps, rn), show_elems(dyn, rn), show_elems(fuse, nis), fe::Join(slots, " "));
}

namespace {

/// A `tensor.AffE` in prefix notation, e.g. `add dim 0 mul dim 2 3`; a symbol without a static value stays `sym`.
void show_aff(std::string& out, const Def* e, const Def* vals, size_t s) {
    static constexpr std::array ops = {"dim", "sym", "lit", "add", "mul", "fdiv", "cdiv", "mod", "sub"};
    static_assert(ops.size() == AffE_ctor::Sub + 1);
    auto name = e->isa<Name>();
    auto inj  = name ? name->op()->isa<Inj>() : nullptr;
    if (!inj || inj->index() >= ops.size()) {
        out += " ?";
        return;
    }
    auto i = inj->index();
    auto v = inj->value();
    if (i == AffE_ctor::Sym) {
        auto k   = Lit::isa(v);
        auto val = k && *k < s ? Lit::isa(vals->proj(s, *k)) : std::nullopt;
        out += val ? std::format(" lit {}", *val) : std::string(" sym");
    } else if (i == AffE_ctor::Dim || i == AffE_ctor::Lit) {
        auto l = Lit::isa(v);
        out += l ? std::format(" {} {}", ops[i], *l) : std::string(" ?");
    } else {
        out += std::format(" {}", ops[i]);
        show_aff(out, v->proj(2, 0), vals, s);
        if (i == AffE_ctor::Add || i == AffE_ctor::Sub) {
            show_aff(out, v->proj(2, 1), vals, s);
        } else {
            auto k   = v->proj(2, 1)->isa<Name>();
            auto num = k ? k->op()->isa<Inj>() : nullptr;
            auto c   = num && num->index() == AffK_ctor::Num ? Lit::isa(num->value()) : std::nullopt;
            out += c ? std::format(" {}", *c) : std::string(" ?");
        }
    }
}

} // namespace

std::string show_maps(const Def* maps, const Def* shapes, const Def* Ris, size_t nis) {
    auto rows = std::string(), dims = std::string();
    for (size_t i = 0; i != nis; ++i) {
        auto r    = Lit::isa(Ris->proj(nis, i));
        auto map  = maps->proj(nis, i);
        auto name = map->isa<Name>();
        auto body = name ? name->op() : map;
        rows += " slot";
        dims += " slot";
        if (!r || body->num_projs() != 3) {
            rows += " row ?";
            continue;
        }
        auto [s, vals, es] = body->projs<3>();
        auto ns            = Lit::isa(s);
        for (size_t j = 0; j != *r; ++j) {
            rows += " row";
            if (ns)
                show_aff(rows, es->proj(*r, j), vals, *ns);
            else
                rows += " ?";
            auto n = Lit::isa(shapes->proj(nis, i)->proj(*r, j));
            dims += n ? std::format(" {}", *n) : std::string(" ?");
        }
    }
    return std::format("rows{} shapes{}", rows, dims);
}

const Def* normalize_sched_show(const Def*, const Def* callee, const Def* arg) {
    auto& w                                 = arg->world();
    auto [N, Rn]                            = callee->as<App>()->args<2>();
    auto [ro, caps, dyn, fuse, reads, tree] = arg->projs<6>();
    auto nis = Lit::isa(N), rn = Lit::isa(Rn);
    if (!nis || !rn) return nullptr;
    for (size_t d = 0; d != *rn; ++d)
        if (!Lit::isa(caps->proj(*rn, d)) || !Lit::isa(dyn->proj(*rn, d))) return nullptr;
    auto name = tree->isa<Name>();
    if (!name || !name->op()->isa<Inj>()) return nullptr;
    auto text = std::string();
    show_tree(text, tree, 0);
    w.log().v("schedule tree: {}\n{}", show_root(ro, w.lit_nat_0(), caps, caps, dyn, fuse, reads, *rn, *nis), text);
    return tree;
}

MIM_tensor_NORMALIZER_IMPL

} // namespace mim::plug::tensor
