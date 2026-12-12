#include <format>
#include <map>

#include <mim/lam.h>
#include <mim/nom.h>
#include <mim/variant.h>
#include <mim/world.h>

#include <mim/plug/core/core.h>
#include <mim/plug/math/math.h>
#include <mim/plug/tensor/tensor.h>

#include "mim/plug/sched/elab.h"
#include "mim/plug/sched/ir.h"
#include "mim/plug/sched/sched.h"

namespace mim::plug::sched {

namespace {

using ir::Int;
using ir::Violation;

u64 lit(const Def* d) {
    if (auto l = Lit::isa(d)) return *l;
    throw Violation{std::format("`{}` is not a literal yet", d)};
}

std::vector<const Def*> projs(const Def* d, size_t n) {
    std::vector<const Def*> res;
    for (size_t i = 0; i != n; ++i)
        if (auto pack = d->isa<Pack>(); pack && n == 1)
            res.push_back(pack->has_var() ? pack->reduce(d->world().lit_idx(1, 0)) : pack->body());
        else
            res.push_back(n == 1 ? d : d->proj(n, i));
    return res;
}

std::vector<u64> nats(const Def* d, size_t n) {
    std::vector<u64> res;
    for (auto e : projs(d, n))
        res.push_back(lit(e));
    return res;
}

const Def* unname(const Def* d) {
    if (auto name = d->isa<Name>()) return name->op();
    return d;
}

/// `Σ c·x + k` over the loop coordinates of one operation.
struct Lin {
    std::map<size_t, Int> c;
    Int k = 0;

    std::optional<size_t> dim() const {
        if (k == 0 && c.size() == 1 && c.begin()->second == 1) return c.begin()->first;
        return {};
    }
};

Lin lin(const Def* e) {
    auto inj = unname(e)->isa<Inj>();
    if (!inj) throw Violation{std::format("the access map row `{}` is not literal", e)};
    auto v = inj->value();
    switch (inj->index()) {
        case 0: return {{{lit(v), 1}}, 0};
        case 2: return {{}, Int(lit(v))};
        case 3:
        case 4: {
            auto [a, b] = v->projs<2>([](const Def* d) { return lin(d); });
            Int sign    = inj->index() == 3 ? 1 : -1;
            for (auto [d, c] : b.c)
                a.c[d] += sign * c;
            a.k += sign * b.k;
            return a;
        }
        case 5: {
            auto a = lin(v->proj(2, 0));
            auto k = unname(v->proj(2, 1))->isa<Inj>();
            if (!k || k->index() != 0) throw Violation{"an access map scales by a run-time symbol"};
            auto f = Int(lit(k->value()));
            for (auto& [d, c] : a.c)
                c *= f;
            a.k *= f;
            return a;
        }
        default: throw Violation{"an access map divides or takes a remainder; only affine maps are bridged"};
    }
}

std::vector<Lin> rows(const Def* aff, size_t n) {
    std::vector<Lin> res;
    for (auto r : projs(unname(aff)->proj(3, 2), n))
        res.push_back(lin(r));
    return res;
}

struct In {
    const Def* tensor;
    std::vector<u64> shape;
    std::vector<Lin> rows;
    /// Zero padding in front of each axis; the rows index the padded tensor.
    std::vector<u64> pad = {};
    /// The value, when it is not `tensor`'s.
    std::optional<size_t> v = {};
};

class Bridge {
public:
    Bridge(World& w, Lam* fn)
        : w_(w)
        , fn_(fn) {
        auto n = fn->num_vars();
        for (size_t i = 0; i != n; ++i) {
            memo_[fn->var(n, i)] = spec.vals.size();
            spec.vals.emplace_back();
            fresh_.push_back(true);
        }
    }

    ir::Spec spec;

    void all_read() const {
        for (size_t i = 0; i != fn_->num_vars(); ++i)
            if (fresh_[i])
                throw Violation{
                    std::format("the parameter {} is never read, so the specification cannot give it its shape", i)};
    }

    size_t value(const Def* t) {
        if (auto i = memo_.find(t); i != memo_.end()) return i->second;
        if (auto cast = Axm::isa<core::bitcast>(t)) return memo_[t] = value(cast->arg());
        size_t v;
        if (auto mr = Axm::isa<tensor::map_reduce_post>(t))
            v = map(mr->as<App>());
        else if (auto p = Axm::isa<tensor::product_2d>(t))
            v = product(p->as<App>());
        else if (auto d = Axm::isa<tensor::dot_product>(t))
            v = dot(d->as<App>());
        else if (auto c = Axm::isa<tensor::conv>(t))
            v = conv(c->as<App>(), false);
        else if (auto g = Axm::isa<tensor::conv_grouped>(t))
            v = conv(g->as<App>(), true);
        else if (auto u = Axm::isa<tensor::unary>(t))
            v = pointwise(u->as<App>(), 1);
        else if (auto b = Axm::isa<tensor::binary>(t))
            v = pointwise(b->as<App>(), 2);
        else
            throw Violation{std::format("`{}` is neither a parameter nor an operation the bridge knows", t)};
        return memo_[t] = v;
    }

private:
    size_t axis(u64 ext) {
        spec.ext.push_back(ext);
        return spec.ext.size() - 1;
    }

    /// An operator `«3; F32» → F32` that hands its first `n` operands to `f`.
    const Def* op(const Def* f, size_t n) {
        auto f32 = w_.annex<math::F32>();
        auto lam = w_.mut_lam(w_.arr(3, f32), f32);
        DefVec args;
        for (size_t i = 0; i != n; ++i)
            args.push_back(lam->var(3, i));
        lam->set(true, f ? w_.app(f, n == 1 ? args[0] : w_.tuple(args)) : args[0]);
        return lam;
    }

    /// Reads through casts and broadcasts, which only re-index.
    In direct(In in) {
        for (;;) {
            if (auto cast = Axm::isa<core::bitcast>(in.tensor)) {
                in.tensor = cast->arg();
            } else if (auto bc = Axm::isa<tensor::broadcast_in_dim>(in.tensor)) {
                auto [s_in, s_out, input, index] = bc->args<4>();
                auto r                           = lit(bc->decurry()->arg()->proj(3, 1));
                auto from                        = nats(s_in, r);
                auto at                          = nats(index, r);
                std::vector<Lin> rows;
                std::vector<u64> pad;
                for (size_t i = 0; i != r; ++i) {
                    if (from[i] != in.shape[at[i]])
                        throw Violation{"a `broadcast_in_dim` that stretches an axis of extent 1 is not bridged"};
                    rows.push_back(in.rows[at[i]]);
                    if (!in.pad.empty()) pad.push_back(in.pad[at[i]]);
                }
                in = {input, std::move(from), std::move(rows), std::move(pad)};
            } else {
                return in;
            }
        }
    }

    /// One loop nest over `bounds`, whose first `ro` loops are the axes of the result.
    size_t node(const std::vector<u64>& bounds, size_t ro, std::vector<In> ins, const Def* f, u64 comb) {
        std::vector<size_t> outs;
        for (size_t d = 0; d != ro; ++d)
            outs.push_back(d);
        return node(bounds, outs, std::move(ins), f, comb);
    }

    /// One loop nest over `bounds`, whose loops `outs` are the axes of the result, in order, and the others reduce.
    size_t
    node(const std::vector<u64>& bounds, const std::vector<size_t>& outs, std::vector<In> ins, const Def* f, u64 comb) {
        if (ins.size() > 3) throw Violation{"an operation reads more than three tensors"};
        for (auto& in : ins) {
            if (!in.v) in = direct(std::move(in));
            for (auto& row : in.rows)
                if (row.c.size() > 1) std::erase_if(row.c, [&](const auto& dc) { return bounds[dc.first] == 1; });
        }
        std::vector<size_t> vs;
        for (const auto& in : ins)
            vs.push_back(in.v ? *in.v : value(in.tensor));
        std::vector<size_t> axes;
        for (size_t d = 0; d != bounds.size(); ++d) {
            std::optional<size_t> found;
            for (size_t i = 0; i != ins.size() && !found; ++i) {
                if (fresh_[vs[i]]) continue;
                const auto& dims = spec.vals[vs[i]].dims;
                for (size_t j = 0; j != dims.size() && !found; ++j)
                    if (ins[i].rows[j].dim() == d && spec.ext[dims[j]] == bounds[d]
                        && std::ranges::find(axes, dims[j]) == axes.end())
                        found = dims[j];
            }
            axes.push_back(found ? *found : axis(bounds[d]));
        }
        ir::Val val;
        val.input = false;
        for (auto d : outs)
            val.dims.push_back(axes[d]);
        for (size_t d = 0; d != bounds.size(); ++d)
            if (std::ranges::find(outs, d) == outs.end()) val.red.push_back(axes[d]);
        val.comb = comb;
        val.fn   = op(f, ins.size());
        for (size_t i = 0; i != ins.size(); ++i) {
            const auto& in = ins[i];
            if (fresh_[vs[i]]) {
                auto& dims = spec.vals[vs[i]].dims;
                for (size_t j = 0; j != in.shape.size(); ++j) {
                    auto d = in.rows[j].dim();
                    bool take
                        = d && spec.ext[axes[*d]] == in.shape[j] && std::ranges::find(dims, axes[*d]) == dims.end();
                    dims.push_back(take ? axes[*d] : axis(in.shape[j]));
                }
                fresh_[vs[i]] = false;
            }
            ir::Access a{vs[i], {}, {}, !in.pad.empty()};
            for (const auto& row : in.rows) {
                ir::Cut cut;
                if (row.k < 0) throw Violation{"an access map has a negative offset; use a padded read"};
                cut.shift = u64(row.k);
                for (auto [d, c] : row.c) {
                    if (c < 0) throw Violation{"an access map has a negative coefficient"};
                    if (c != 0) cut.terms.push_back({axes[d], u64(c)});
                }
                a.idx.push_back(std::move(cut));
                a.off.push_back(in.pad.empty() ? 0 : in.pad[a.off.size()]);
            }
            val.reads.push_back(std::move(a));
        }
        spec.vals.push_back(std::move(val));
        fresh_.push_back(false);
        return spec.vals.size() - 1;
    }

    size_t map(const App* is) {
        auto maps  = is->callee()->as<App>();
        auto out   = maps->callee()->as<App>();
        auto fold  = out->callee()->as<App>();
        auto meta  = fold->callee()->as<App>();
        auto shape = meta->callee()->as<App>();
        auto types = shape->callee()->as<App>();
        auto count = types->callee()->as<App>();
        auto nis   = lit(count->arg()->proj(2, 0));
        if (lit(count->arg()->proj(2, 1)) != 0)
            throw Violation{"a `map_reduce_post` with epilogue inputs is not bridged yet"};
        auto ro = lit(types->arg()->proj(5, 2)), rn = lit(types->arg()->proj(5, 3));
        auto f    = fold->arg()->proj(3, 0)->isa<App>();
        auto axm  = f ? std::get<0>(Axm::get(f)) : nullptr;
        u64 comb  = 0;
        auto each = f ? f->arg() : nullptr;
        if (axm && axm->base() == Annex::base<tensor::fold_of>()) {
            auto [by, h] = f->args<2>();
            auto op      = std::get<0>(Axm::get(by));
            auto is      = [op](auto id) { return op && op->flags() == flags_t(id); };
            if (is(math::extrema::fmax) || is(math::extrema::ieee754max))
                comb = 1;
            else if (!is(math::arith::add))
                throw Violation{std::format("a reduction by `{}` is not bridged; only sums and maxima", by)};
            neutral(fold->arg()->proj(3, 1), comb);
            each = h;
        } else if (!axm || axm->base() != Annex::base<tensor::map_of>() || ro != rn) {
            throw Violation{std::format("the fold `{}` of a `map_reduce_post` is neither `map_of` nor `fold_of`",
                                        fold->arg()->proj(3, 0))};
        }
        if (auto post = std::get<0>(Axm::get(fold->arg()->proj(3, 2)));
            !post || post->base() != Annex::base<tensor::id>())
            throw Violation{"a `map_reduce_post` with an epilogue is not bridged yet"};
        std::vector<size_t> outs;
        for (const auto& row : rows(out->arg(), ro)) {
            if (!row.dim()) throw Violation{"the result of a `map_reduce_post` is not indexed by plain loops"};
            outs.push_back(*row.dim());
        }
        auto bounds = nats(shape->arg()->proj(3, 1), rn);
        auto ranks  = nats(meta->arg()->proj(6, 1), nis);
        auto shapes = projs(meta->arg()->proj(6, 2), nis);
        auto affs   = projs(maps->arg()->proj(2, 0), nis);
        auto ts     = projs(is->arg()->proj(2, 0), nis);
        std::vector<In> ins;
        for (size_t i = 0; i != nis; ++i)
            ins.push_back({ts[i], nats(shapes[i], ranks[i]), rows(affs[i], ranks[i])});
        return node(bounds, outs, ins, each, comb);
    }

    size_t pointwise(const App* is, size_t n) {
        auto shape  = is->callee()->as<App>();
        auto f      = shape->callee()->as<App>()->arg();
        auto r      = lit(shape->arg()->proj(2, 0));
        auto bounds = nats(shape->arg()->proj(2, 1), r);
        std::vector<Lin> idn;
        for (size_t d = 0; d != r; ++d)
            idn.push_back(Lin{{{d, 1}}, 0});
        std::vector<In> ins;
        for (auto t : projs(is->arg(), n))
            ins.push_back({t, bounds, idn});
        return node(bounds, r, std::move(ins), f, 0);
    }

    /// `sched`'s sums start at 0 and its maxima at -∞.
    static void neutral(const Def* init, u64 comb) {
        auto bits = Lit::isa(init);
        bool ok   = bits && (comb == 0 ? (*bits & 0x7fffffffu) == 0 : *bits == 0xff800000u);
        if (!ok) throw Violation{std::format("a reduction that starts at `{}` is not bridged", init)};
    }

    /// The multiplication of a ring whose addition is the sum `sched` contracts with.
    static const Def* times(const Def* ring) {
        auto [_, zero, add, mul] = ring->projs<4>();
        auto op                  = std::get<0>(Axm::get(add));
        if (!op || op->flags() != flags_t(math::arith::add))
            throw Violation{std::format("a contraction over a ring with the addition `{}` is not bridged", add)};
        neutral(zero, 0);
        return mul;
    }

    size_t conv(const App* xw, bool grouped) {
        auto window = xw->callee()->as<App>();
        auto sizes  = window->callee()->as<App>();
        auto ring   = sizes->callee()->as<App>()->arg();
        auto sz     = nats(sizes->arg(), grouped ? 8 : 7);
        auto n = sz[0], cin = sz[1], cout = sz[2], h = sz[3], w = sz[4], ci = grouped ? sz[5] : cin;
        auto kh = sz[grouped ? 6 : 5], kw = sz[grouped ? 7 : 6];
        auto params = projs(window->arg(), grouped ? 4 : 3);
        auto groups = grouped ? lit(params[0]) : 1;
        auto stride = nats(params[grouped ? 1 : 0], 2), dil = nats(params[grouped ? 2 : 1], 2),
             pad       = nats(params[grouped ? 3 : 2], 2);
        bool depthwise = groups == cin && cin == cout && ci == 1;
        if (groups != 1 && !depthwise) throw Violation{"a grouped convolution is bridged only when it is depthwise"};
        auto oh      = (h + 2 * pad[0] - (dil[0] * (kh - 1) + 1)) / stride[0] + 1;
        auto ow      = (w + 2 * pad[1] - (dil[1] * (kw - 1) + 1)) / stride[1] + 1;
        auto [x, wt] = xw->arg()->projs<2>();
        Lin b{{{0, 1}}, 0}, co{{{1, 1}}, 0}, c{{{4, 1}}, 0}, r{{{5, 1}}, 0}, q{{{6, 1}}, 0};
        Lin ih{{{2, Int(stride[0])}, {5, Int(dil[0])}}, 0}, iw{{{3, Int(stride[1])}, {6, Int(dil[1])}}, 0};
        In in{x, {n, cin, h, w}, {b, depthwise ? co : c, ih, iw}, {}};
        if (pad[0] || pad[1]) {
            // A value of its own, so that a schedule can keep the padded rows and the window reads them without a test.
            Lin i0{{{0, 1}}, 0}, i1{{{1, 1}}, 0}, i2{{{2, 1}}, 0}, i3{{{3, 1}}, 0};
            auto ph = h + 2 * pad[0], pw = w + 2 * pad[1];
            auto v = node({n, cin, ph, pw}, 4, {In{x, {n, cin, h, w}, {i0, i1, i2, i3}, {0, 0, pad[0], pad[1]}}},
                          nullptr, 0);
            in     = In{nullptr, {n, cin, ph, pw}, {b, depthwise ? co : c, ih, iw}, {}, v};
        }
        return node({n, cout, oh, ow, ci, kh, kw}, 4, {in, In{wt, {cout, ci, kh, kw}, {co, c, r, q}, {}}}, times(ring),
                    0);
    }

    size_t product(const App* ab) {
        auto dims      = ab->callee()->as<App>();
        auto ring      = dims->callee()->as<App>()->arg();
        auto [m, k, l] = dims->arg()->projs<3>([](const Def* d) { return lit(d); });
        auto [a, b]    = ab->arg()->projs<2>();
        Lin i{{{0, 1}}, 0}, j{{{1, 1}}, 0}, r{{{2, 1}}, 0};
        return node({m, l, k}, 2, {In{a, {m, k}, {i, r}}, In{b, {k, l}, {r, j}}}, times(ring), 0);
    }

    size_t dot(const App* ab) {
        auto shapes   = ab->callee()->as<App>();
        auto axes     = shapes->callee()->as<App>();
        auto counts   = axes->callee()->as<App>();
        auto ranks    = counts->callee()->as<App>();
        auto ring     = ranks->callee()->as<App>()->arg();
        auto [r1, r2] = ranks->arg()->projs<2>([](const Def* d) { return lit(d); });
        auto [nc, nb] = counts->arg()->projs<2>([](const Def* d) { return lit(d); });
        if (nc != 1 || nb != 0)
            throw Violation{"only a `dot_product` that contracts one axis and batches none is bridged yet"};
        auto c1 = lit(axes->arg()->proj(4, 0)), c2 = lit(axes->arg()->proj(4, 1));
        auto s1 = nats(shapes->arg()->proj(2, 0), r1), s2 = nats(shapes->arg()->proj(2, 1), r2);
        auto [a, b] = ab->arg()->projs<2>();
        std::vector<u64> bounds;
        In ia{a, s1, {}}, ib{b, s2, {}};
        size_t red = r1 + r2 - 2;
        for (size_t p = 0; p != r1; ++p) {
            ia.rows.push_back(Lin{{{p == c1 ? red : bounds.size(), 1}}, 0});
            if (p != c1) bounds.push_back(s1[p]);
        }
        for (size_t p = 0; p != r2; ++p) {
            ib.rows.push_back(Lin{{{p == c2 ? red : bounds.size(), 1}}, 0});
            if (p != c2) bounds.push_back(s2[p]);
        }
        bounds.push_back(s1[c1]);
        return node(bounds, red, {ia, ib}, times(ring), 0);
    }

    World& w_;
    Lam* fn_;
    DefMap<size_t> memo_;
    std::vector<bool> fresh_;
};

std::string describe(const ir::Spec& spec) {
    auto list = [](const std::vector<size_t>& xs) {
        std::string s;
        for (auto x : xs)
            s += std::format("{}x{}", s.empty() ? "" : ", ", x);
        return s;
    };
    std::string s = std::format("{} values over {} axes with the extents (", spec.vals.size(), spec.ext.size());
    for (size_t i = 0; i != spec.ext.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", spec.ext[i]);
    s += ")";
    for (size_t v = 0; v != spec.vals.size(); ++v) {
        const auto& val = spec.vals[v];
        s += std::format("; v{}[{}]", v, list(val.dims));
        if (val.input) continue;
        s += " reads";
        for (const auto& a : val.reads)
            s += std::format(" v{}", a.v);
        if (!val.red.empty()) s += std::format(" over {}", list(val.red));
    }
    return s;
}

class Encode {
public:
    Encode(World& w, size_t V, size_t X)
        : w_(w)
        , vx_(w.tuple({w.lit_nat(V), w.lit_nat(X)}))
        , x_(w.lit_nat(X))
        , v_(V)
        , xn_(X) {}

    const Def* spec(const ir::Spec& s) {
        DefVec ext, vals, outs;
        for (auto e : s.ext)
            ext.push_back(w_.lit_nat(e));
        for (const auto& v : s.vals)
            vals.push_back(val(v));
        for (auto o : s.outs)
            outs.push_back(w_.lit_idx(v_, o));
        auto f = w_.app(w_.app(w_.annex<sched::spec>(), vx_), w_.lit_nat(outs.size()));
        return w_.app(f, {list(w_.type_nat(), ext), list(w_.app(w_.annex<sched::Val>(), vx_), vals),
                          list(w_.type_idx(v_), outs)});
    }

private:
    const Def* list(const Def* type, const DefVec& xs) {
        auto f = w_.app(w_.app(w_.annex<sched::list>(), w_.lit_nat(xs.size())), type);
        return w_.app(f, xs.size() == 1 ? xs[0] : w_.tuple(xs));
    }

    const Def* axes(const std::vector<size_t>& ds) {
        DefVec xs;
        for (auto d : ds)
            xs.push_back(w_.lit_idx(xn_, d));
        return list(w_.type_idx(xn_), xs);
    }

    const Def* access(const ir::Access& a) {
        DefVec cuts;
        for (const auto& c : a.idx) {
            DefVec terms;
            for (auto t : c.terms)
                terms.push_back(w_.app(w_.app(w_.annex<sched::term>(), x_), {w_.lit_idx(xn_, t.d), w_.lit_nat(t.c)}));
            auto f = w_.app(w_.app(w_.annex<sched::cut>(), x_), w_.lit_nat(terms.size()));
            cuts.push_back(
                w_.app(f, {list(w_.app(w_.annex<sched::Term>(), x_), terms), w_.lit_nat(c.shift), w_.lit_nat(c.den)}));
        }
        auto idx = list(w_.app(w_.annex<sched::Cut>(), x_), cuts);
        if (a.pad) {
            DefVec off;
            for (auto o : a.off)
                off.push_back(w_.lit_nat(o));
            auto f = w_.app(w_.app(w_.annex<sched::padded>(), vx_), w_.lit_nat(cuts.size()));
            return w_.app(f, {w_.lit_idx(v_, a.v), idx, list(w_.type_nat(), off)});
        }
        auto f = w_.app(w_.app(w_.annex<sched::access>(), vx_), w_.lit_nat(cuts.size()));
        return w_.app(f, {w_.lit_idx(v_, a.v), idx});
    }

    const Def* val(const ir::Val& v) {
        if (v.input)
            return w_.app(w_.app(w_.app(w_.annex<sched::input>(), vx_), w_.lit_nat(v.dims.size())), axes(v.dims));
        DefVec reads;
        for (const auto& a : v.reads)
            reads.push_back(access(a));
        auto sizes = w_.tuple({w_.lit_nat(v.dims.size()), w_.lit_nat(reads.size()), w_.lit_nat(v.red.size())});
        auto f     = w_.app(w_.app(w_.annex<sched::call>(), vx_), sizes);
        return w_.app(f, {axes(v.dims), v.fn, list(w_.app(w_.annex<sched::Access>(), vx_), reads), axes(v.red),
                          w_.lit_nat(v.comb)});
    }

    World& w_;
    const Def* vx_;
    const Def* x_;
    size_t v_, xn_;
};

} // namespace

const Def* bridge(World& w, const Def* fn, size_t V, size_t X) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) throw Violation{"`sched.spec_of` takes a function from tensors to a tensor"};
    Bridge b(w, lam);
    auto out = b.value(lam->body());
    if (b.spec.vals[out].input) throw Violation{"the function returns one of its parameters"};
    b.spec.outs = {out};
    b.all_read();
    if (b.spec.vals.size() != V || b.spec.ext.size() != X)
        throw Violation{std::format("the tensor program has {}, not {} values over {} axes", describe(b.spec), V, X)};
    return Encode(w, V, X).spec(b.spec);
}

} // namespace mim::plug::sched
