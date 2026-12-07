#include "mim/plug/gpu/phase/lower_map_reduce.h"

#include <charconv>
#include <cmath>

#include <algorithm>
#include <map>
#include <numeric>

#include <fe/log.h>
#include <fe/vector.h>

#include <mim/check.h>
#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/plugin.h>
#include <mim/rewrite.h>

#include <mim/plug/affine/affine.h>
#include <mim/plug/btensor/btensor.h>
#include <mim/plug/buffer/buffer.h>
#include <mim/plug/core/core.h>
#include <mim/plug/cps/cps.h>
#include <mim/plug/math/math.h>
#include <mim/plug/mem/mem.h>
#include <mim/plug/tensor/tensor.h>

#include "mim/plug/gpu/gpu.h"

namespace mim::plug::gpu::phase {

namespace {

using fe::Vector;

/// Whether an explicit, user-written `gpu.init` is reachable from `def`.
bool contains_gpu_init(const Def* def, DefSet& seen) {
    if (auto [_, ins] = seen.emplace(def); !ins) return false;
    if (Axm::isa<gpu::init>(def)) return true;
    for (auto d : def->deps())
        if (contains_gpu_init(d, seen)) return true;
    return false;
}

/// Substitutes the var of @p old_lam (mapping it to @p var_repl) and moves every memory in its Nest to `gpu.GlobalM`.
class GlobalMem : public Rewriter {
public:
    GlobalMem(Lam* old_lam, const Def* var_repl)
        : Rewriter(old_lam->world())
        , old_lam_(old_lam) {
        auto& w = world();
        map(old_lam->var(), var_repl);
        map(w.call<mem::M>(0), w.annex<gpu::GlobalM>());
    }

    const Def* rewrite(const Def* old_def) final {
        // A function the body calls is moved as well if it takes the memory, which `mem.add_mem` may have added.
        if (auto mut = old_def->isa_mut(); mut && !old_lam_->nests(mut) && !takes_mem(mut)) return mut;
        return Rewriter::rewrite(old_def);
    }

private:
    static bool takes_mem(const Def* mut) {
        auto pi = Pi::isa_cn(mut->type());
        return pi && std::ranges::any_of(pi->doms(), [](const Def* dom) { return mem::has_mem_ty(dom); });
    }

    Lam* old_lam_;
};

/// Rebuilds `comb`/`post` as a canonical 2-var `Fn [GlobalM, Tin, extra] → [GlobalM, Tout]` even if scalarize flattened
/// it.
Lam* rebuild_lam_global_mem(Lam* lam, const Def* Tout, Sym name) {
    auto& w        = lam->world();
    auto global_ty = w.annex<gpu::GlobalM>();

    auto nv = lam->num_vars();
    const Def* Tin;
    const Def* extra_ty;
    if (nv == 2) {
        auto [_, t, e] = lam->var(nv, 0)->type()->projs<3>();
        Tin            = t;
        extra_ty       = e;
    } else {
        Tin      = lam->var(nv, 1)->type();
        extra_ty = lam->var(nv, 2)->type();
    }
    auto new_lam    = w.mut_con(Defs{w.sigma({global_ty, Tin, extra_ty}), w.cn({global_ty, Tout})})->set(name);
    const Def* repl = new_lam->var();
    if (nv != 2) {
        auto [m, t, e] = new_lam->var(2, 0)->projs<3>();
        repl           = w.tuple({m, t, e, new_lam->var(2, 1)});
    }
    auto body = GlobalMem(lam, repl).rewrite(lam->body());
    // The plans below match the body, which may still call the functions that `tensor.lower_to_mem` wrapped and
    // `tensor.fuse_tensor` chained.
    for (int fuel = 16; fuel != 0; --fuel) {
        auto app    = body->isa<App>();
        auto callee = app ? app->callee()->isa_mut<Lam>() : nullptr;
        if (!callee || !callee->is_set()) break;
        body = callee->reduce_body(app->arg());
    }
    new_lam->set(true, body);
    return new_lam;
}

/// The row-major coordinates of @p flat - an `I64`, i.e. an `Idx 0` - via `affine.delinearize`.
std::pair<const Def*, DefVec> unflatten_index(World& w, const Def* flat, const Vector<nat_t>& dims, const Def* mem) {
    auto m = dims.size();
    if (m == 0) return {mem, {}};

    auto s_out = w.tuple(DefVec(m, [&](size_t d) { return w.lit_nat(dims[d]); }));
    auto index = w.annex<affine::Index>();
    auto f     = w.mut_lam(index, w.arr(m, index))->set("unflatten");
    f->set(true, w.app(w.app(w.annex<affine::delinearize>(), w.lit_nat(m)), {f->var(), s_out}));

    auto [mem2, coords]
        = btensor::op_affine_map(f, w.lit_nat(m), w.lit_nat_1(), w.lit_nat_0(), s_out, flat, mem)->projs<2>();
    return {mem2, coords->projs(m)};
}

struct InputDesc {
    DefVec rs, ss, ts, maps;
};

InputDesc extract_input_desc(nat_t n, const Def* Rs, const Def* Ss, const Def* Ts, const Def* maps) {
    InputDesc desc{DefVec(n), DefVec(n), DefVec(n), DefVec(n)};
    for (nat_t i = 0; i != n; ++i) {
        desc.rs[i]   = Rs->proj(n, i);
        desc.ss[i]   = Ss->proj(n, i);
        desc.ts[i]   = Ts->proj(n, i);
        desc.maps[i] = maps->proj(n, i);
    }
    return desc;
}

struct Grid {
    nat_t n_groups, n_items, total;
};

Grid grid_layout(const Vector<nat_t>& out_dims, nat_t items = 1024) {
    nat_t total = 1;
    for (auto d : out_dims)
        total *= d;
    nat_t n_items  = std::min<nat_t>(total, items);
    nat_t n_groups = (total + n_items - 1) / n_items;
    return {n_groups, n_items, total};
}

/// Per-input state for `build_kernel`: `InputDesc`'s shapes/access-functions plus `alloc_copy_inputs`'s pointers.
struct Mapped {
    DefVec rs, ss, dptrs, maps;
    nat_t n() const { return dptrs.size(); }
};

/// Builds the kernel: one thread per output point, reducing sequentially over the `rr` reduction dims.
Lam* build_kernel(World& w,
                  const Def* Ro,
                  nat_t rr,
                  const Vector<nat_t>& out_dims,
                  const Def* Sr,
                  const Def* So,
                  const Mapped& ins,
                  const Def* To,
                  const Def* map_out,
                  const Def* init,
                  Lam* global_comb,
                  const Mapped& post_ins,
                  Lam* global_post,
                  const Def* Tp,
                  const Def* out_dptr,
                  const Grid& grid) {
    auto nis        = ins.n();
    auto nps        = post_ins.n();
    auto ro         = out_dims.size();
    auto nloops_nat = ro + rr;
    auto n          = w.lit_nat(nloops_nat);

    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = ins.dptrs[i]->type();
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("mapReduceKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    DefVec k_dptrs(nis);
    for (size_t i = 0; i != nis; ++i)
        k_dptrs[i] = k_args->proj(nis + nps + 1, i);
    DefVec k_post_dptrs(nps);
    for (size_t j = 0; j != nps; ++j)
        k_post_dptrs[j] = k_args->proj(nis + nps + 1, nis + j);
    auto k_out_dptr = k_args->proj(nis + nps + 1, nis + nps);

    auto group_i64 = grid.n_groups == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), group_id);
    auto item_i64  = grid.n_items == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), item_id);
    auto flat
        = w.call(core::wrap::add, core::Mode::none,
                 Defs{w.call(core::wrap::mul, core::Mode::none, Defs{group_i64, w.lit_i64(grid.n_items)}), item_i64});

    auto in_range     = w.call(core::icmp::ul, Defs{flat, w.lit_i64(grid.total)});
    auto early_return = w.mut_con(w.sigma(Defs{}))->set("outOfRange");
    early_return->app(true, k_ret, Defs{k_global, k_shared, k_const, k_local});
    auto body = w.mut_con(w.sigma(Defs{}))->set("inRange");
    kernel->branch(true, in_range, body, early_return);

    auto write_back           = w.mut_con(Defs{global_ty, To})->set("writeBack");
    auto [wb_mem, acc_final]  = write_back->vars<2>();
    auto [wb_mem2, wb_coords] = unflatten_index(w, flat, out_dims, wb_mem);
    DefVec wb_idx             = wb_coords;
    for (size_t j = 0; j != rr; ++j)
        wb_idx.push_back(w.call(core::conv::u, Sr->proj(nloops_nat, ro + j), w.lit_i64(0)));
    auto [wc_mem, write_coords] = btensor::op_affine_map(map_out, Ro, n, Sr, So, w.tuple(wb_idx), wb_mem2)->projs<2>();

    auto pcur = wc_mem;
    DefVec post_elems(nps);
    for (size_t j = 0; j != nps; ++j) {
        auto [pc_mem, pcoords]
            = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], write_coords, pcur)
                  ->projs<2>();
        pcur = pc_mem;
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pcur, mem::op_lea_tuple(k_post_dptrs[j], *Shape(pcoords).fold(post_ins.ss[j]))})
                  ->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }

    auto after_post            = w.mut_con(Defs{global_ty, Tp})->set("afterPost");
    auto [post_mem, elem_post] = after_post->vars<2>();
    auto final_mem
        = w.call<mem::store>(Defs{post_mem, mem::op_lea_tuple(k_out_dptr, *Shape(write_coords).fold(So)), elem_post});
    after_post->app(true, k_ret, Defs{final_mem, k_shared, k_const, k_local});
    btensor::app_cps(write_back, global_post, {pcur, acc_final, w.tuple(post_elems)}, after_post);

    const Def* acc           = w.tuple({k_global, init});
    const Def* cont          = write_back;
    Lam* current_mut         = body;
    auto sr                  = Sr->projs(nloops_nat);
    auto raw                 = affine::counting_nest(current_mut, cont, acc, Defs(sr).subspan(ro, rr), "forRed");
    auto red_iters           = btensor::to_idxs(w, Defs(sr).subspan(ro, rr), raw);
    auto [red_mem, elem_acc] = acc->projs<2>();

    auto [body_mem, body_coords] = unflatten_index(w, flat, out_dims, red_mem);
    DefVec iters_v               = body_coords;
    iters_v.insert(iters_v.end(), red_iters.begin(), red_iters.end());
    auto iters = w.tuple(iters_v);

    auto cur = body_mem;
    DefVec input_elems(nis);
    for (size_t i = 0; i != nis; ++i) {
        auto [mc_mem, coords]
            = btensor::op_affine_map(ins.maps[i], ins.rs[i], n, Sr, ins.ss[i], iters, cur)->projs<2>();
        cur = mc_mem;
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{cur, mem::op_lea_tuple(k_dptrs[i], *Shape(coords).fold(ins.ss[i]))})->projs<2>();
        cur            = rd_mem;
        input_elems[i] = rd_val;
    }

    btensor::app_cps(current_mut, global_comb, {cur, elem_acc, w.tuple(input_elems)}, cont);

    return kernel;
}

/// `affine.Index` terms over loops `i ∈ [0, ext#i)` as `c + Σ k · atom`, where an atom is a loop or `⌊num / div⌋`.
/// Every rewrite holds at each point of the loops, so a property of a sum holds for the whole loop nest.
class AffLin {
public:
    struct Sum {
        s64 c = 0;
        std::map<size_t, s64> terms;

        void add(size_t a, s64 k) {
            if (k != 0 && (terms[a] += k) == 0) terms.erase(a);
        }
        s64 coef(size_t a) const {
            auto it = terms.find(a);
            return it == terms.end() ? 0 : it->second;
        }
    };
    struct Atom {
        Sum num;
        s64 div; ///< 0 for a loop.
        s64 lo, hi;
    };

    AffLin(const DefVec& vars, const Vector<nat_t>& exts)
        : vars_(vars) {
        for (auto e : exts)
            atoms_.emplace_back(Atom{{}, 0, 0, s64(e) - 1});
    }

    const Atom& atom(size_t a) const { return atoms_[a]; }

    /// The sum of @p e and the bounds of its value, which the operations' semantics may narrow below the sum's range.
    struct Val {
        Sum s;
        s64 lo, hi;
    };

    std::optional<Val> val(const Def* e) {
        auto v = term(e);
        if (!v) return {};
        auto [lo, hi] = range(v->s);
        v->lo         = std::max(v->lo, lo);
        v->hi         = std::min(v->hi, hi);
        return v;
    }

    std::pair<s64, s64> range(const Sum& s) const {
        s64 lo = s.c, hi = s.c;
        for (auto [a, k] : s.terms) {
            lo += k * (k > 0 ? atoms_[a].lo : atoms_[a].hi);
            hi += k * (k > 0 ? atoms_[a].hi : atoms_[a].lo);
        }
        return {lo, hi};
    }

    /// Whether atom @p a is or reads loop @p v.
    bool mentions(size_t a, size_t v) const {
        if (a == v) return true;
        return atoms_[a].div != 0
            && std::ranges::any_of(atoms_[a].num.terms, [&](auto t) { return mentions(t.first, v); });
    }

    /// The row-major offset of @p coords in @p shape, if every coordinate stays in it.
    std::optional<Sum> flat(const Def* coords, nat_t r, const Def* shape) {
        Sum off;
        for (nat_t d = 0; d != r; ++d) {
            auto v = val(coords->proj(r, d));
            auto s = Lit::isa<s64>(shape->proj(r, d));
            if (!v || !s || v->lo < 0 || v->hi >= *s) return {};
            off = plus(scale(off, *s), v->s);
        }
        return off;
    }

private:
    std::optional<Val> term(const Def* e) {
        for (size_t i = 0; i != vars_.size(); ++i)
            if (e == vars_[i]) return Val{Sum{0, {{i, 1}}}, 0, atoms_[i].hi};
        if (auto l = Axm::isa<affine::lit>(e)) {
            if (auto v = Lit::isa<s64>(l->arg())) return Val{Sum{*v, {}}, *v, *v};
            return {};
        }
        if (auto o = Axm::isa<affine::op>(e)) {
            if (o.id() == affine::op::neg) {
                if (auto a = val(o->arg())) return Val{scale(a->s, -1), -a->hi, -a->lo};
                return {};
            }
            auto [x, y] = o->args<2>();
            auto a = val(x), b = val(y);
            if (!a || !b) return {};
            if (o.id() == affine::op::sub) return Val{plus(a->s, scale(b->s, -1)), a->lo - b->hi, a->hi - b->lo};
            return Val{plus(a->s, b->s), a->lo + b->lo, a->hi + b->hi};
        }
        if (auto o = Axm::isa<affine::semiop>(e)) {
            auto [x, c] = o->args<2>();
            auto a      = val(x);
            auto b      = Lit::isa<s64>(c);
            if (!a || !b || *b <= 0) return {};
            switch (o.id()) {
                case affine::semiop::mul: return Val{scale(a->s, *b), a->lo * *b, a->hi * *b};
                case affine::semiop::floordiv: return Val{floor(a->s, *b), fdiv(a->lo, *b), fdiv(a->hi, *b)};
                case affine::semiop::ceildiv:
                    return Val{floor(plus(a->s, Sum{*b - 1, {}}), *b), fdiv(a->lo + *b - 1, *b),
                               fdiv(a->hi + *b - 1, *b)};
                case affine::semiop::rem: {
                    bool one = fdiv(a->lo, *b) == fdiv(a->hi, *b);
                    return Val{plus(a->s, scale(floor(a->s, *b), -*b)), one ? fmod(a->lo, *b) : 0,
                               one ? fmod(a->hi, *b) : *b - 1};
                }
            }
        }
        return {};
    }

    static s64 fdiv(s64 a, s64 b) { return a / b - (a % b < 0); }
    static s64 fmod(s64 a, s64 b) { return a - fdiv(a, b) * b; }

    static Sum scale(Sum s, s64 k) {
        if (k == 0) return {};
        s.c *= k;
        for (auto& [_, v] : s.terms)
            v *= k;
        return s;
    }
    static Sum scale_down(Sum s, s64 g) {
        s.c /= g;
        for (auto& [_, v] : s.terms)
            v /= g;
        return s;
    }
    static Sum plus(Sum a, const Sum& b) {
        a.c += b.c;
        for (auto [t, k] : b.terms)
            a.add(t, k);
        return a;
    }

    Sum floor(const Sum& s, s64 c) {
        Sum q, r;
        q.c = fdiv(s.c, c), r.c = fmod(s.c, c);
        for (auto [a, k] : s.terms)
            q.add(a, fdiv(k, c)), r.add(a, fmod(k, c));
        auto [lo, hi] = range(r);
        if (fdiv(lo, c) == fdiv(hi, c)) {
            q.c += fdiv(lo, c);
            return q;
        }
        // ⌊(⌊n / d⌋ + rest) / c⌋ = ⌊(n + d · rest) / (d · c)⌋
        for (auto [a, k] : r.terms) {
            if (auto at = atoms_[a]; k == 1 && at.div != 0 && at.div <= (s64(1) << 31) / c) {
                auto rest = r;
                rest.terms.erase(a);
                return plus(q, floor(plus(at.num, scale(rest, at.div)), at.div * c));
            }
        }
        if (auto f = carry_free(r, c, atoms_.size())) return plus(q, *f);
        // `m · (num - d · ⌊num / d⌋)` in r is m times a remainder in [0, d).
        for (auto [a, k] : r.terms) {
            auto at = atoms_[a];
            if (at.div == 0 || at.num.terms.empty()) continue;
            auto [b0, k0] = *at.num.terms.begin();
            auto m        = r.coef(b0) / k0;
            if (m == 0 || std::ranges::any_of(at.num.terms, [&](auto t) { return r.coef(t.first) != m * t.second; }))
                continue;
            auto r2 = plus(r, scale(at.num, -m));
            r2.add(a, m * at.div);
            auto rem = atoms_.size();
            atoms_.emplace_back(Atom{{}, 0, 0, at.div - 1});
            r2.add(rem, m);
            if (auto f = carry_free(r2, c, rem)) return plus(q, *f);
        }
        auto g = std::gcd(c, r.c);
        for (auto [_, k] : r.terms)
            g = std::gcd(g, k);
        q.add(atom(scale_down(r, g), c / g), 1);
        return q;
    }

    /// `⌊r / c⌋` as `⌊u / c'⌋` if `r = g · u + v` with `c = g · c'` and `0 ≤ v < g`.
    /// u reads no atom from @p fresh on.
    std::optional<Sum> carry_free(const Sum& r, s64 c, size_t fresh) {
        s64 best = 1;
        Sum u;
        for (auto [_, k] : r.terms) {
            auto g = std::gcd(c, k);
            if (g <= best) continue;
            Sum hi, lo;
            hi.c = fdiv(r.c, g), lo.c = fmod(r.c, g);
            for (auto [b, kb] : r.terms)
                kb % g == 0 ? hi.add(b, kb / g) : lo.add(b, kb);
            auto [vl, vh] = range(lo);
            if (vl >= 0 && vh < g && std::ranges::none_of(hi.terms, [&](auto t) { return t.first >= fresh; }))
                best = g, u = hi;
        }
        if (best == 1) return {};
        return floor(u, c / best);
    }

    size_t atom(const Sum& num, s64 div) {
        for (size_t a = vars_.size(); a != atoms_.size(); ++a)
            if (atoms_[a].div == div && atoms_[a].num.c == num.c && atoms_[a].num.terms == num.terms) return a;
        auto [lo, hi] = range(num);
        atoms_.emplace_back(Atom{num, div, fdiv(lo, div), fdiv(hi, div)});
        return atoms_.size() - 1;
    }

    const DefVec& vars_;
    Vector<Atom> atoms_;
};

/// Whether atom @p a of @p lin keeps its value while loop @p ax runs through an aligned run of @p run.
bool quad_const(const AffLin& lin, size_t a, size_t ax, s64 run = 4) {
    auto& at = lin.atom(a);
    if (at.div == 0) return a != ax;
    auto alpha = at.num.coef(ax);
    for (auto [b, k] : at.num.terms)
        if (b != ax && (!quad_const(lin, b, ax, run) || (alpha != 0 && k % (run * alpha) != 0))) return false;
    return alpha == 0 || (alpha > 0 && at.div % (run * alpha) == 0 && at.num.c % (run * alpha) == 0);
}

/// Whether input @p slot of @p mr reads aligned runs of @p run consecutive elements along loop @p ax, as a reshape
/// keeps a convolution's weights, at every point of the loops.
bool steps_flat(World& w, const btensor::MapRedPost& mr, size_t slot, size_t ax, nat_t ext, nat_t run = 4) {
    auto rn = Lit::as<nat_t>(mr.Rn);
    auto r  = Lit::isa(mr.Ris->proj(2, slot));
    if (ext % run != 0 || !r) return false;
    Vector<nat_t> ext_d(rn);
    for (nat_t d = 0; d != rn; ++d)
        if (auto e = Lit::isa<nat_t>(mr.Sr->proj(rn, d)); e && *e != 0)
            ext_d[d] = *e;
        else
            return false;
    auto domain = w.arr(mr.Rn, w.annex<affine::Index>());
    auto vars   = w.mut_lam(domain, domain)->var()->projs(rn);
    auto lin    = AffLin(vars, ext_d);
    auto args   = DefVec(rn, [&](size_t d) { return ext_d[d] > 1 ? vars[d] : w.call<affine::lit>(w.lit_nat_0()); });
    auto off    = lin.flat(w.app(mr.maps->proj(2, slot), w.tuple(args)), *r, mr.Sis->proj(2, slot));
    if (!off || off->coef(ax) != 1) return false;
    s64 fixed = off->c;
    for (auto [a, k] : off->terms) {
        if (a == ax) continue;
        auto& at = lin.atom(a);
        if (!quad_const(lin, a, ax, run)) return false;
        if (at.lo == at.hi)
            fixed += k * at.lo;
        else if (k % s64(run) != 0)
            return false;
    }
    return fixed % s64(run) == 0;
}

/// Whether input @p slot of @p mr sits at the row-major offset `Σ want#d · loop d`, as a matrix whose rows are laid out
/// one after the other.
bool reads_flat(World& w, const btensor::MapRedPost& mr, size_t slot, const Vector<s64>& want) {
    auto rn = Lit::as<nat_t>(mr.Rn);
    auto r  = Lit::isa(mr.Ris->proj(2, slot));
    if (!r || want.size() != rn) return false;
    Vector<nat_t> ext(rn);
    for (nat_t d = 0; d != rn; ++d)
        if (auto e = Lit::isa<nat_t>(mr.Sr->proj(rn, d)); e && *e != 0)
            ext[d] = *e;
        else
            return false;
    auto domain = w.arr(mr.Rn, w.annex<affine::Index>());
    auto vars   = w.mut_lam(domain, domain)->var()->projs(rn);
    auto lin    = AffLin(vars, ext);
    auto args   = DefVec(rn, [&](size_t d) { return ext[d] > 1 ? vars[d] : w.call<affine::lit>(w.lit_nat_0()); });
    auto off    = lin.flat(w.app(mr.maps->proj(2, slot), w.tuple(args)), *r, mr.Sis->proj(2, slot));
    if (!off || off->c != 0) return false;
    for (auto [a, k] : off->terms)
        if (a >= rn || k != want[a]) return false;
    for (nat_t d = 0; d != rn; ++d)
        if (ext[d] > 1 && off->coef(d) != want[d]) return false;
    return true;
}

/// What the affine index @p e depends on: bit 0 a loop other than @p k, bit 1 loop @p k, bit 2 a nonzero constant.
/// Fails unless @p e splits into a part without loop @p k and a part that grows from 0 with it, as a convolution's
/// input coordinates do.
std::optional<int> k_deps(const Def* e, const DefVec& vars, nat_t k) {
    for (nat_t i = 0; i != vars.size(); ++i)
        if (e == vars[i]) return i == k ? 2 : 1;
    if (auto l = Axm::isa<affine::lit>(e)) {
        if (auto v = Lit::isa<nat_t>(l->arg())) return *v == 0 ? 0 : 4;
        return {};
    }
    if (auto o = Axm::isa<affine::op>(e)) {
        if (o.id() == affine::op::neg) {
            auto a = k_deps(o->arg(), vars, k);
            if (!a || *a & 2) return {};
            return a;
        }
        auto [x, y] = o->args<2>();
        auto a = k_deps(x, vars, k), b = k_deps(y, vars, k);
        if (!a || !b || (o.id() == affine::op::sub && *b & 2)) return {};
        return *a | *b;
    }
    if (auto o = Axm::isa<affine::semiop>(e)) {
        auto [x, c] = o->args<2>();
        auto a      = k_deps(x, vars, k);
        auto cv     = Lit::isa<nat_t>(c);
        if (!a || !cv || *cv == 0) return {};
        if (o.id() != affine::semiop::mul && *a & 2 && *a != 2) return {};
        return a;
    }
    return {};
}

/// The part of @p e that grows with loop @p k, as an `I32` of @p kv; `k_deps` accepts @p e, and the part fits 31 bits.
const Def* k_part(World& w, const Def* e, const DefVec& vars, nat_t k, const Def* kv, const Def*& mem) {
    auto i32 = w.type_i32();
    if (e == vars[k]) return kv;
    if (!(*k_deps(e, vars, k) & 2)) return w.lit(i32, 0);
    if (auto o = Axm::isa<affine::op>(e)) {
        auto [x, y] = o->args<2>();
        auto a      = k_part(w, x, vars, k, kv, mem);
        if (o.id() != affine::op::add) return a;
        return w.call(core::wrap::add, core::Mode::none, Defs{a, k_part(w, y, vars, k, kv, mem)});
    }
    auto o      = Axm::as<affine::semiop>(e);
    auto [x, c] = o->args<2>();
    auto a      = k_part(w, x, vars, k, kv, mem);
    auto cv     = Lit::as<nat_t>(c);
    auto div    = [&](core::div op, const Def* x) {
        auto [m, v] = w.call(op, Defs{mem, w.tuple({x, w.lit(i32, cv)})})->projs<2>();
        mem         = m;
        return v;
    };
    switch (o.id()) {
        case affine::semiop::mul: return w.call(core::wrap::mul, core::Mode::none, Defs{a, w.lit(i32, cv)});
        case affine::semiop::floordiv: return div(core::div::udiv, a);
        case affine::semiop::rem: return div(core::div::urem, a);
        case affine::semiop::ceildiv:
            return div(core::div::udiv, w.call(core::wrap::add, core::Mode::none, Defs{a, w.lit(i32, cv - 1)}));
    }
    std::unreachable();
}

struct TcPlan {
    nat_t B, M, N, K;
    nat_t BM, BN, BK, WY, WX, Stages, Split;
    bool is_bf16, is_tf32, b_k_major, b_gather, b_split;
    Vector<nat_t> batch_dims;
    bool tree   = false; ///< Run as a `gpu.Tree` through `gpu.aam_run`.
    bool atomic = false; ///< The parts of a split add into the output in arrival order.
    nat_t order = 0;     ///< What the combiner permits, as `reduce_order` says.

    const char* dtype() const { return is_tf32 ? "tf32" : is_bf16 ? "bf16" : "f16"; }

    Grid grid() const {
        nat_t gm = (M + BM - 1) / BM;
        nat_t gn = (N + BN - 1) / BN;
        return {Split * B * gm * gn, WY * WX * 32, B * M * N};
    }
};

/// A split of the reduction loop `k` into `n` parts as an output loop `part` of extent `n` before the batch.
/// Batch `part · B + b` of the kernel reads batch `b` at `k = part · Kp + k'` and writes cell `(part, b, …)`.
struct Parts {
    World& w;
    nat_t n, B, Kp;

    /// `(part, b)` of the kernel's batch, `part` `nullptr` without a split.
    std::pair<const Def*, const Def*> of(const Def* batch) const {
        if (n == 1) return {nullptr, batch};
        return {w.call(core::nat::div, Defs{batch, w.lit_nat(B)}), w.call(core::nat::rem, Defs{batch, w.lit_nat(B)})};
    }
    const Def* k(const Def* part, const Def* k) const {
        return part ? w.call(core::nat::add, Defs{w.call(core::nat::mul, Defs{part, w.lit_nat(Kp)}), k}) : k;
    }
    DefVec dst(const Def* part, DefVec coords) const {
        if (part)
            coords.insert(coords.begin(),
                          w.call(core::conv::u, w.lit_nat(n), w.call<core::bitcast>(w.type_i64(), part)));
        return coords;
    }
    /// The shape the kernel writes, the output's @p So behind the parts.
    const Def* shape(const Def* So, nat_t ro) const {
        if (n == 1) return So;
        auto s = DefVec{w.lit_nat(n)};
        for (nat_t d = 0; d != ro; ++d)
            s.emplace_back(So->proj(ro, d));
        return w.tuple(s);
    }
};

/// The mode literal of an `op mode {…} (a, b)`.
std::optional<nat_t> op_mode(const App* op_app) {
    return Lit::isa(op_app->callee()->as<App>()->callee()->as<App>()->arg());
}

/// Whether a Tensor Core may run the multiply-add `add (acc, mul (…))`: it fuses them and reassociates within a step.
bool tc_permits(const App* add, const App* mul) {
    auto has = [](const App* op, math::Mode flag) {
        auto mode = op_mode(op);
        return mode && fe::has_flag(math::Mode(*mode), flag);
    };
    return has(add, math::Mode::contract) && has(add, math::Mode::reassoc) && has(mul, math::Mode::contract);
}

/// Whether `global_comb` is a canonical multiply-accumulate `return (m, acc + up(a) * up(b))` with zero `init` that a
/// Tensor Core may run.
bool is_canonical_f32_mac(Lam* global_comb, const Def* init) {
    auto init_bits = Lit::isa<u64>(init);
    if (!init_bits || (*init_bits != 0 && *init_bits != 0x80000000ULL)) return false;

    auto body = global_comb->body()->isa<App>();
    if (!body || body->callee() != global_comb->var(2, 1)) return false;
    auto [m_var, acc_var, ins_var] = global_comb->var(2, 0)->projs<3>();
    auto [res_m, res_val]          = body->arg()->projs<2>();
    if (res_m != m_var) return false;

    auto add = Axm::isa<math::arith>(res_val);
    if (!add || add.id() != math::arith::add) return false;
    auto [a0, a1]   = add->args<2>();
    const Def* prod = nullptr;
    if (a0 == acc_var)
        prod = a1;
    else if (a1 == acc_var)
        prod = a0;
    else
        return false;

    auto mul = Axm::isa<math::arith>(prod);
    if (!mul || mul.id() != math::arith::mul || !tc_permits(res_val->as<App>(), prod->as<App>())) return false;
    auto peel = [](const Def* d) -> const Def* {
        if (auto cv = Axm::isa<math::conv>(d); cv && cv.id() == math::conv::f2f) return cv->arg();
        return d;
    };
    auto [p0, p1] = mul->args<2>();
    auto u0       = peel(p0);
    auto u1       = peel(p1);
    auto in0      = ins_var->proj(2, 0);
    auto in1      = ins_var->proj(2, 1);
    return (u0 == in0 && u1 == in1) || (u0 == in1 && u1 == in0);
}

bool reads_other(const Def* def, const Def* var, DefSet& seen) {
    if (def == var || !seen.emplace(def).second) return false;
    if (def->isa<Bot>() || def->isa_mut()) return true;
    for (auto op : def->ops())
        if (reads_other(op, var, seen)) return true;
    return false;
}

/// The `g` of a combiner `acc + f2f (g a) · f2f b` that a Tensor Core may run and that reads its first input `a` only
/// through `g`, if any, as a lam that maps `0` to `0`; `nullptr` for a plain multiply-add, and `std::nullopt` else.
std::optional<const Def*> mac_prologue_a(World& w, Lam* global_comb, const Def* init, const Def* Ta) {
    if (is_canonical_f32_mac(global_comb, init)) return nullptr;
    auto init_bits = Lit::isa<u64>(init);
    if (!init_bits || (*init_bits != 0 && *init_bits != 0x80000000ULL)) return std::nullopt;
    auto body = global_comb->body()->isa<App>();
    if (!body || body->callee() != global_comb->var(2, 1)) return std::nullopt;
    auto [m_var, acc_var, ins_var] = global_comb->var(2, 0)->projs<3>();
    auto [res_m, res_val]          = body->arg()->projs<2>();
    if (res_m != m_var) return std::nullopt;
    auto add = Axm::isa<math::arith>(res_val);
    if (!add || add.id() != math::arith::add) return std::nullopt;
    auto [a0, a1] = add->args<2>();
    auto prod     = a0 == acc_var ? a1 : a1 == acc_var ? a0 : nullptr;
    if (!prod) return std::nullopt;
    auto mul = Axm::isa<math::arith>(prod);
    if (!mul || mul.id() != math::arith::mul || !tc_permits(res_val->as<App>(), prod->as<App>())) return std::nullopt;
    auto peel = [](const Def* d) -> const Def* {
        if (auto cv = Axm::isa<math::conv>(d); cv && cv.id() == math::conv::f2f) return cv->arg();
        return d;
    };
    auto [p0, p1] = mul->args<2>();
    auto in1      = ins_var->proj(2, 1);
    auto ga       = peel(p1) == in1 ? peel(p0) : peel(p0) == in1 ? peel(p1) : nullptr;
    if (!ga) return std::nullopt;

    auto g            = w.mut_lam(Ta, Ta)->set("prologueA");
    auto var          = global_comb->var();
    auto [ms, r]      = var->type()->projs<2>();
    auto [mt, at, it] = ms->projs<3>();
    auto sub  = w.tuple({w.tuple({w.bot(mt), w.bot(at), w.tuple({g->var(), w.bot(it->proj(2, 1))})}), w.bot(r)});
    auto gb   = VarRewriter(var->as<Var>(), sub).rewrite(ga);
    auto seen = DefSet();
    if (reads_other(gb, g->var(), seen)) return std::nullopt;
    g->set(true, gb);
    auto zero = Lit::isa<u64>(VarRewriter(g->var()->as<Var>(), w.lit(Ta, 0)).rewrite(gb));
    if (!zero || (*zero != 0 && *zero != 0x8000)) return std::nullopt;
    return g;
}

/// Whether the device `-X nvptx:sm=<cc>` names, e.g. `86` or `90a`, has compute capability @p cc; any device does if
/// none is named.
bool target_has(World& w, nat_t cc) {
    std::string_view sm = arg_value(w.driver().args("nvptx"), "sm").value_or("");
    if (sm.starts_with("sm_")) sm.remove_prefix(3);
    nat_t have   = 0;
    auto [_, ec] = std::from_chars(sm.data(), sm.data() + sm.size(), have);
    return ec != std::errc() || have >= cc;
}

std::optional<TcPlan> plan_tc_contraction(World& w,
                                          const btensor::MapRedPost& mr,
                                          nat_t nis,
                                          nat_t ro,
                                          nat_t rr,
                                          const Vector<nat_t>& out_dims,
                                          Lam* global_comb,
                                          bool may_split) {
    auto reject = [&](const char* why) -> std::optional<TcPlan> {
        w.log().d("gpu.pe-tc skip {}: {}", mr.Sr, why);
        return std::nullopt;
    };
    if (!w.driver().arg_nat("gpu", "pe-tc").value_or(1)) return reject("disabled");
    // `mma.sync … m16n8k16` and `cp.async`.
    if (!target_has(w, 80)) return reject("target");
    if (nis != 2 || ro < 2 || rr != 1) return reject("ranks");
    auto [Ta, Tb] = mr.Tis->projs<2>();
    bool is_f16   = math::isa_f(Ta) == 16 && math::isa_f(Tb) == 16;
    bool is_bf16  = math::isa_bf16(Ta) && math::isa_bf16(Tb);
    bool is_tf32  = math::isa_f(Ta) == 32 && math::isa_f(Tb) == 32 && w.driver().arg_nat("gpu", "tf32").value_or(0);
    if (!is_f16 && !is_bf16 && !is_tf32) return reject("input_dtype");
    if (math::isa_f(mr.To) != 32) return reject("acc_dtype");
    if (!is_canonical_f32_mac(global_comb, mr.init)) return reject("not_mac");

    // A 16-byte chunk holds `E` elements, and an MMA step takes `2 E` of k.
    nat_t elem_bytes = is_tf32 ? 4 : 2;
    nat_t E          = 16 / elem_bytes;
    auto rn          = ro + rr;
    auto k_lit       = Lit::isa<nat_t>(mr.Sr->proj(rn, ro));
    if (!k_lit || *k_lit == 0 || *k_lit % E != 0) return reject("k_lit");
    for (nat_t d = 0; d != ro; ++d) {
        auto so_d = Lit::isa<nat_t>(mr.So->proj(ro, d));
        if (!so_d || *so_d != out_dims[d]) return reject("so_mismatch");
    }

    auto domain = w.arr(mr.Rn, w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);
    if (w.app(mr.map_out, probe->var()) != w.tuple(Defs(vars.data(), ro))) return reject("map_out");

    auto maps  = mr.maps->projs<2>();
    auto reads = [&](size_t slot, size_t ax) {
        auto base = w.app(maps[slot], probe->var());
        auto sub  = vars;
        sub[ax]   = w.call<affine::lit>(w.lit_nat_0());
        return !Check::test_alpha(base, w.app(maps[slot], w.tuple(sub)));
    };
    auto m_ax = ro - 2;
    auto n_ax = ro - 1;
    if (reads(0, n_ax) || reads(1, m_ax)) return reject("dep");

    Vector<nat_t> batch_dims(out_dims.begin(), out_dims.begin() + m_ax);
    nat_t B = 1;
    for (auto d : batch_dims)
        B *= d;
    nat_t M = out_dims[m_ax];
    nat_t N = out_dims[n_ax];
    nat_t K = *k_lit;
    if (M < 16 || N < 16 || K < 16) return reject("too_small");

    auto is_inner_contig8 = [&](size_t slot, size_t ax, nat_t ext) -> bool {
        if (ext % E != 0) return false;
        auto r_lit = Lit::isa<nat_t>(mr.Ris->proj(2, slot));
        if (!r_lit || *r_lit == 0) return false;
        auto r     = *r_lit;
        auto s_in  = mr.Sis->proj(2, slot);
        auto inner = Lit::isa<nat_t>(s_in->proj(r, r - 1));
        if (!inner || *inner != ext) return false;
        auto mapped = w.app(maps[slot], probe->var());
        if (mapped->proj(r, r - 1) != vars[ax]) return false;
        auto sub = vars;
        sub[ax]  = w.call<affine::lit>(w.lit_nat_0());
        auto m0  = w.app(maps[slot], w.tuple(sub));
        for (nat_t d = 0; d + 1 < r; ++d)
            if (!Check::test_alpha(mapped->proj(r, d), m0->proj(r, d))) return false;
        return true;
    };

    // A 16-byte chunk is whole wherever a slot reads aligned runs of `E` elements, as within a wider row.
    auto contig = [&](size_t slot, size_t ax, nat_t ext) {
        return is_inner_contig8(slot, ax, ext) || steps_flat(w, mr, slot, ax, ext, E);
    };
    if (!contig(0, ro, K)) return reject("a_not_k_contig8");
    bool b_n_contig = contig(1, n_ax, N);
    bool b_k_contig = !b_n_contig && contig(1, ro, K);
    // `cp.async` copies 32-bit elements one at a time, as from a convolution's input along its window.
    bool b_gather = !b_n_contig && !b_k_contig && is_tf32 && w.driver().arg_nat("gpu", "tc-gather").value_or(1);
    if (!b_n_contig && !b_k_contig && !b_gather) return reject("b_not_contig8");
    bool b_split = false;
    if (b_gather) {
        auto r = Lit::isa<nat_t>(mr.Ris->proj(2, 1));
        if (!r) return reject("gather_rank");
        auto coords = w.app(maps[1], probe->var());
        nat_t total = 1;
        b_split     = true;
        for (nat_t d = 0; d != *r && b_split; ++d) {
            auto s  = Lit::isa<nat_t>(mr.Sis->proj(2, 1)->proj(*r, d));
            b_split = s && k_deps(coords->proj(*r, d), vars, ro);
            if (s) total *= *s;
        }
        b_split = b_split && total < nat_t(1) << 31;
    }

    nat_t bm = w.driver().arg_nat("gpu", "bm").value_or(0);
    nat_t bn = w.driver().arg_nat("gpu", "bn").value_or(0);
    nat_t bk = w.driver().arg_nat("gpu", "bk").value_or(0);
    nat_t st = w.driver().arg_nat("gpu", "tc-stages").value_or(0);

    nat_t wy, wx, split = 1;
    if (bm == 0 && bn == 0 && is_tf32) {
        // As `plan_simt_contraction` does: a smaller tile or a split of K fills the SMs that a few big tiles leave
        // idle.
        struct Tile {
            nat_t bm, bn, wy, wx;
            double eff; // relative speed of a full grid of this tile (H200, ResNet18 and VGG16 convolutions)
        };
        static constexpr Tile tiles[]
            = {{128, 128, 2, 4, 1.0}, {64, 128, 2, 4, 0.8}, {64, 64, 2, 2, 0.85}, {32, 32, 1, 2, 0.3}};
        nat_t sms   = std::max<nat_t>(w.driver().arg_nat("gpu", "sms").value_or(132), 1);
        double best = -1;
        for (auto t : tiles) {
            if (K < 32 && t.bm != 32) continue;
            nat_t gm = (M + t.bm - 1) / t.bm, gn = (N + t.bn - 1) / t.bn, blocks = B * gm * gn;
            nat_t tbk = (t.bm >= 64 && t.bn >= 64 && K >= 32 ? 64 : 32) / elem_bytes, tiles_k = K / tbk, sp = 1;
            // Partial sums add into C, so a split needs whole K tiles and no epilogue.
            if (may_split && K % tbk == 0)
                while (blocks * sp * 2 <= 2 * sms && sp < 16 && tiles_k % (2 * sp) == 0 && tiles_k / (2 * sp) >= 4)
                    sp *= 2;
            nat_t slots  = (blocks * sp + sms - 1) / sms * sms;
            double score = t.eff * double(blocks * sp) / double(slots) * (sp > 1 ? 0.85 : 1.0);
            score *= std::sqrt(double(M * N) / double(gm * t.bm * gn * t.bn));
            if (score > best) best = score, bm = t.bm, bn = t.bn, wy = t.wy, wx = t.wx, split = sp;
        }
    } else if (bm == 0 && bn == 0) {
        if (M >= 128 && N >= 128 && K >= 32 && B * (M / 128) * (N / 128) >= 128) {
            bm = 128;
            bn = 128;
            wy = 2;
            wx = 4;
        } else if (M >= 64 && N >= 128 && K >= 32) {
            bm = 64;
            bn = 128;
            wy = 2;
            wx = 4;
        } else if (M >= 64 && N >= 64 && K >= 32) {
            bm = 64;
            bn = 64;
            wy = 2;
            wx = 2;
        } else {
            bm = 32;
            bn = 32;
            wy = 1;
            wx = 2;
        }
    } else {
        if (bm == 0) bm = M >= 128 ? 128 : (M >= 64 ? 64 : 32);
        if (bn == 0) bn = N >= 128 ? 128 : (N >= 64 ? 64 : 32);
        wy = (bm >= 64) ? 2 : 1;
        wx = (bn >= 128) ? 4 : 2;
    }
    if (bk == 0) bk = (bm >= 64 && bn >= 64 && K >= 32 ? 64 : 32) / elem_bytes;

    nat_t nt = wy * wx * 32;
    if (bm % (wy * 16) != 0 || bn % (wx * 16) != 0 || bk % (2 * E) != 0) return reject("tile_div");
    if ((bm * (bk / E)) % nt != 0 || (bn * (bk / E)) % nt != 0) return reject("copy_div");
    if (b_gather && (nt % bn != 0 || bk % (nt / bn) != 0)) return reject("gather_div");

    nat_t bytes_per_stage = (bm * bk + bk * bn) * elem_bytes;
    nat_t max_stages      = std::max<nat_t>(1, 49152 / bytes_per_stage);
    nat_t k_tiles         = (K + bk - 1) / bk;
    // `gpu.ring_fold` needs two slots even for a single K tile.
    if (st == 0) st = std::min<nat_t>(max_stages, std::max<nat_t>(2, std::min<nat_t>(k_tiles, 4)));
    if (st < 2 || st * bytes_per_stage > 49152) return reject("smem_limit");
    if (auto sp = w.driver().arg_nat("gpu", "tc-split")) split = *sp;
    if (split == 0 || !may_split || K % (bk * split) != 0) split = 1;

    // A gathered B lands K-major, so that `ldmatrix` reads it.
    return TcPlan{B,
                  M,
                  N,
                  K,
                  bm,
                  bn,
                  bk,
                  wy,
                  wx,
                  st,
                  split,
                  is_bf16,
                  is_tf32,
                  b_k_contig || b_gather,
                  b_gather,
                  b_split,
                  std::move(batch_dims),
                  w.driver().arg_nat("gpu", "aam").value_or(0) != 0};
}

/// Runs @p tree through `gpu.tree_run`, which picks the interpreter by the tree's nodes; @p run is the interpreter of
/// class @p cls (0 `gpu.simt_run`, 1 `gpu.tc_run`, 2 `gpu.aam_run`) applied to the kernel's operator.
const Def* run_tree(World& w, const Def* n, const Def* rn, const Def* run, size_t cls, const Def* tree) {
    auto none = w.app(w.annex<gpu::tree_none>(), {n, rn});
    auto runs = DefVec{none, none, none};
    runs[cls] = run;
    return w.app(w.app(w.app(w.annex<gpu::tree_run>(), {n, rn}), runs), tree);
}

/// The slots of a `gpu.aam_run` over @p n input slots and @p rn loops that produces none.
const Def* aam_inputs(World& w, nat_t n, nat_t rn, const Def* mapped) {
    return w.app(w.app(w.annex<gpu::aam_inputs>(), {w.lit_nat(n), w.lit_nat(rn)}), mapped);
}

/// The `slots`, `post` and `red` of a `gpu.aam_run` over @p rn loops that sums the products of its input @p slots.
const Def* aam_sum(World& w, nat_t rn, const Def* slots) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto f32       = w.annex<math::F32>();
    return w.tuple({slots, w.bot(w.pi(Defs{global_ty, w.arr(rn, w.type_nat()), f32}, w.sigma({global_ty, f32}))),
                    w.app(w.annex<gpu::aam_red_sum>(), w.tuple())});
}

/// The element type that the epilogue @p post returns.
const Def* post_out_type(Lam* post) { return post->type()->ret_dom()->proj(2, 1); }

/// Cells of @p Tp per aligned 16-byte store along a last output extent @p n; 0 unless that is 4 or 8 dividing @p n.
nat_t sector_cells(const Def* Tp, nat_t n) {
    auto size = Lit::isa(core::op(core::trait::size, Tp)).value_or(0);
    if (size == 2 || size == 4)
        if (auto e = 16 / size; n % e == 0) return e;
    return 0;
}

/// The `n`-element vector store into global memory.
const Def* vstore_n(World& w, nat_t n, const Def* T) {
    auto st = n == 4 ? w.annex<gpu::vstore4>() : w.annex<gpu::vstore8>();
    return w.app(st, {T, w.annex<gpu::addr_space_global>()});
}

/// A `write4`/`write8` of a `gpu.aam_run` over @p ro output loops that never stores @p n cells at once.
const Def* aam_no_write(World& w, nat_t ro, nat_t n) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto lam       = w.mut_lam(Defs{global_ty, w.arr(ro, w.type_nat()), w.arr(n, w.annex<math::F32>())}, global_ty);
    return lam->set("noWrite")->set(true, lam->var(3, 0));
}

/// Builds a multi-stage async Tensor Core contraction kernel via `gpu.tc_tiled_kernel_m16n8k16`.
Lam* build_tc_kernel(World& w,
                     const TcPlan& plan,
                     const Def* Ro,
                     const Def* Sr,
                     const Def* So,
                     const Mapped& ins,
                     const Def* Tis,
                     const Def* To,
                     const Mapped& post_ins,
                     Lam* global_post,
                     const Def* out_dptr,
                     const Grid& grid) {
    auto nis        = ins.n();
    auto nps        = post_ins.n();
    auto ro         = plan.batch_dims.size() + 2;
    auto nloops_nat = ro + 1;
    auto n          = w.lit_nat(nloops_nat);

    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();
    auto global_as = w.annex<gpu::addr_space_global>();
    auto Ta        = Tis->proj(2, 0);
    auto parts     = Parts{w, plan.atomic ? 1 : plan.Split, plan.B, plan.K / plan.Split};
    auto So_w      = parts.shape(So, ro);

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = ins.dptrs[i]->type();
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set(plan.tree ? "mapReduceAamKernel" : "mapReduceTcKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    DefVec k_dptrs(nis);
    for (size_t i = 0; i != nis; ++i)
        k_dptrs[i] = k_args->proj(nis + nps + 1, i);
    DefVec k_post_dptrs(nps);
    for (size_t j = 0; j != nps; ++j)
        k_post_dptrs[j] = k_args->proj(nis + nps + 1, nis + j);
    auto k_out_dptr = k_args->proj(nis + nps + 1, nis + nps);

    auto m_lit  = w.lit_nat(plan.M);
    auto n_lit  = w.lit_nat(plan.N);
    auto k_lit  = w.lit_nat(plan.K);
    auto to_idx = [&](const Def* size, const Def* nat_val) {
        return w.call(core::conv::u, size, w.call<core::bitcast>(i64_ty, nat_val));
    };

    auto gptr_ty  = w.app(w.annex<gpu::GlobalPtr>(), Ta);
    auto make_ptr = [&](size_t slot, bool is_a, const char* name) -> Lam* {
        auto lam = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty}, w.sigma({global_ty, gptr_ty}))->set(name);
        auto [rm, rbatch, r0, r1] = lam->vars<4>();
        auto [part, rb]           = parts.of(rbatch);
        auto [bm, bcoords]        = unflatten_index(w, w.call<core::bitcast>(i64_ty, rb), plan.batch_dims, rm);
        DefVec iters_v            = bcoords;
        if (is_a) {
            iters_v.push_back(to_idx(m_lit, r0));
            iters_v.push_back(w.lit_idx(plan.N, 0));
            iters_v.push_back(to_idx(k_lit, parts.k(part, r1)));
        } else if (plan.b_k_major) {
            iters_v.push_back(w.lit_idx(plan.M, 0));
            iters_v.push_back(to_idx(n_lit, r0));
            iters_v.push_back(to_idx(k_lit, parts.k(part, r1)));
        } else {
            iters_v.push_back(w.lit_idx(plan.M, 0));
            iters_v.push_back(to_idx(n_lit, r1));
            iters_v.push_back(to_idx(k_lit, parts.k(part, r0)));
        }
        auto [mc_mem, coords]
            = btensor::op_affine_map(ins.maps[slot], ins.rs[slot], n, Sr, ins.ss[slot], w.tuple(iters_v), bm)
                  ->projs<2>();
        auto ptr = mem::op_lea_tuple(k_dptrs[slot], *Shape(coords).fold(ins.ss[slot]));
        lam->set(true, w.tuple({mc_mem, ptr}));
        return lam;
    };

    auto ptr_a = make_ptr(0, true, "ptrA");
    auto ptr_b = make_ptr(1, false, "ptrB");

    // A thread gathers B along one column n: `off_bn` is what it computes once of it, `ptr_g` the pointer at k.
    // When the input's offset splits into a part of (batch, n) and one of k, the first is hoisted.
    auto off_bn = w.mut_lam(Defs{global_ty, nat_ty, nat_ty}, w.sigma({global_ty, nat_ty}))->set("offBn");
    auto ptr_g  = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty}, w.sigma({global_ty, gptr_ty}))->set("ptrBg");
    if (plan.b_split) {
        auto r     = Lit::as<nat_t>(ins.rs[1]);
        auto shape = Vector<nat_t>(r, [&](size_t d) { return Lit::as<nat_t>(ins.ss[1]->proj(r, d)); });

        auto [nm, nbatch, nn] = off_bn->vars<3>();
        auto [bm_mem, bcoords]
            = unflatten_index(w, w.call<core::bitcast>(i64_ty, parts.of(nbatch).second), plan.batch_dims, nm);
        DefVec iters_v = bcoords;
        iters_v.push_back(w.lit_idx(plan.M, 0));
        iters_v.push_back(to_idx(n_lit, nn));
        iters_v.push_back(w.lit_idx(plan.K, 0));
        auto [mc_mem, coords]
            = btensor::op_affine_map(ins.maps[1], ins.rs[1], n, Sr, ins.ss[1], w.tuple(iters_v), bm_mem)->projs<2>();
        const Def* on = w.lit_nat_0();
        for (nat_t d = 0; d != r; ++d)
            on = w.call(core::nat::add, Defs{w.call(core::nat::mul, Defs{on, w.lit_nat(shape[d])}),
                                             w.call<core::idx2nat>(coords->proj(r, d))});
        off_bn->set(true, w.tuple({mc_mem, on}));

        auto domain = w.arr(n, w.annex<affine::Index>());
        auto probe  = w.mut_lam(domain, domain);
        auto vars   = probe->var()->projs(nloops_nat);
        probe->set(true, probe->var());
        auto sym              = w.app(ins.maps[1], probe->var());
        auto [pm, pb, pc, pk] = ptr_g->vars<4>();
        const Def* mem        = pm;
        auto i32              = w.type_i32();
        auto k32              = to_idx(w.lit_nat(nat_t(1) << 32), parts.k(parts.of(pb).first, pk));
        const Def* off        = w.lit(i32, 0);
        for (nat_t d = 0; d != r; ++d) {
            auto part = k_part(w, sym->proj(r, d), vars, nloops_nat - 1, k32, mem);
            off       = w.call(core::wrap::add, core::Mode::none,
                               Defs{w.call(core::wrap::mul, core::Mode::none, Defs{off, w.lit(i32, shape[d])}), part});
        }
        off = w.call(core::wrap::add, core::Mode::none, Defs{off, to_idx(w.lit_nat(nat_t(1) << 32), pc)});

        // An `Idx 2^32` offset truncates, whereas one of the input's own size would wrap with a remainder.
        auto flat_ty   = w.call<mem::Ptr>(Defs{w.arr(w.lit_nat(nat_t(1) << 32), Ta), global_as});
        auto flat_dptr = w.call<core::bitcast>(flat_ty, k_dptrs[1]);
        ptr_g->set(true, w.tuple({mem, mem::op_lea(flat_dptr, off)}));
    } else {
        off_bn->set(true, w.tuple({off_bn->var(3, 0), off_bn->var(3, 2)}));
        ptr_g->set(true, w.app(ptr_b, ptr_g->var()));
    }

    bool post_is_id = false;
    if (nps == 0) {
        if (auto pbody = global_post->body()->isa<App>(); pbody && pbody->callee() == global_post->var(2, 1)) {
            auto [pm, pacc, _] = global_post->var(2, 0)->projs<3>();
            auto [rm, rv]      = pbody->arg()->projs<2>();
            post_is_id         = (rm == pm && rv == pacc);
        }
    }

    auto Tp    = post_out_type(global_post);
    auto gpout = w.app(w.annex<gpu::GlobalPtr>(), Tp);
    auto cell_c
        = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, To}, w.sigma({global_ty, gpout, Tp}))->set("cellCTc");
    {
        auto [wm, wbatch, wm_nat, wn_nat, wacc] = cell_c->vars<5>();
        auto [wpart, wb]                        = parts.of(wbatch);
        auto [wbm, wbcoords] = unflatten_index(w, w.call<core::bitcast>(i64_ty, wb), plan.batch_dims, wm);
        DefVec wcoords_v     = wbcoords;
        wcoords_v.push_back(to_idx(m_lit, wm_nat));
        wcoords_v.push_back(to_idx(n_lit, wn_nat));
        auto write_coords = w.tuple(wcoords_v);
        auto pcur         = wbm;
        DefVec post_elems(nps);
        for (size_t j = 0; j != nps; ++j) {
            auto [pc_mem, pcoords]
                = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], write_coords, pcur)
                      ->projs<2>();
            auto [rd_mem, rd_val]
                = w.call<mem::load>(
                       Defs{pc_mem, mem::op_lea_tuple(k_post_dptrs[j], *Shape(pcoords).fold(post_ins.ss[j]))})
                      ->projs<2>();
            pcur          = rd_mem;
            post_elems[j] = rd_val;
        }
        auto [post_mem, elem_post]
            = w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wacc, w.tuple(post_elems)}))->projs<2>();
        auto out_ptr = mem::op_lea_tuple(k_out_dptr, *Shape(w.tuple(parts.dst(wpart, wcoords_v))).fold(So_w));
        cell_c->set(true, w.tuple({post_mem, out_ptr, elem_post}));
    }
    auto write_c = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, To}, global_ty)->set("writeCTc");
    {
        auto [cm, cp, ce] = w.app(cell_c, write_c->var())->projs<3>();
        if (plan.atomic)
            write_c->set(true, w.app(w.app(w.annex<gpu::atomic_add>(), {To, global_as}), {cm, cp, ce}));
        else
            write_c->set(true, w.call<mem::store>(Defs{cm, cp, ce}));
    }

    auto arr2_o   = w.arr(2, To);
    auto write_c2 = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, arr2_o}, global_ty)->set("writeC2Tc");
    auto [wm2, wb2, wr2, wc0, wv2] = write_c2->vars<5>();
    if (post_is_id && plan.N % 2 == 0 && !plan.atomic) {
        auto [wpart2, wbb2]    = parts.of(wb2);
        auto [wbm2, wbcoords2] = unflatten_index(w, w.call<core::bitcast>(i64_ty, wbb2), plan.batch_dims, wm2);
        DefVec wcoords2        = wbcoords2;
        wcoords2.push_back(to_idx(m_lit, wr2));
        wcoords2.push_back(to_idx(n_lit, wc0));
        auto base_ptr = mem::op_lea_tuple(k_out_dptr, *Shape(w.tuple(parts.dst(wpart2, wcoords2))).fold(So_w));
        auto vst      = w.app(w.app(w.annex<gpu::vstore2>(), {To, global_as}), {wbm2, base_ptr, wv2});
        write_c2->set(true, vst);
    } else if (plan.N % 2 == 0 && !plan.atomic) {
        auto [m0, p0, e0] = w.app(cell_c, {wm2, wb2, wr2, wc0, wv2->proj(2, 0)})->projs<3>();
        auto c1           = w.call(core::nat::add, Defs{wc0, w.lit_nat_1()});
        auto [m1, _, e1]  = w.app(cell_c, {m0, wb2, wr2, c1, wv2->proj(2, 1)})->projs<3>();
        write_c2->set(true, w.app(w.app(w.annex<gpu::vstore2>(), {Tp, global_as}), {m1, p0, w.tuple({e0, e1})}));
    } else {
        auto cm  = w.app(write_c, Defs{wm2, wb2, wr2, wc0, wv2->proj(2, 0)});
        auto c1  = w.call(core::nat::add, Defs{wc0, w.lit_nat_1()});
        auto ok1 = w.call(core::ncmp::l, Defs{c1, n_lit});
        if (plan.N % 2 == 0) {
            cm = w.app(write_c, Defs{cm, wb2, wr2, c1, wv2->proj(2, 1)});
        } else {
            // Past the last column, the first cell is written again instead, since a device kernel cannot branch here.
            auto again = plan.atomic ? w.lit(To, 0) : wv2->proj(2, 0);
            cm = w.app(write_c, Defs{cm, wb2, wr2, w.select(ok1, c1, wc0), w.select(ok1, wv2->proj(2, 1), again)});
        }
        write_c2->set(true, cm);
    }

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);

    const Def* mma_op = plan.is_tf32 ? w.annex<gpu::mma_m16n8k8_tf32>()
                      : plan.is_bf16 ? w.annex<gpu::mma_m16n8k16_bf16>()
                                     : w.annex<gpu::mma_m16n8k16_f16>();
    const Def* tc     = nullptr;
    if (plan.tree) {
        // The loops are `(b, m, n | k)` with the batch as one loop.
        auto two    = w.lit_nat(2);
        auto three  = w.lit_nat(3);
        auto four   = w.lit_nat(4);
        auto Sr4    = w.tuple({w.lit_nat(parts.n * plan.B), m_lit, n_lit, w.lit_nat(plan.K / parts.n)});
        auto at_ty  = w.arr(4, nat_ty);
        auto ptr_at = [&](Lam* ptr, nat_t r, nat_t c, const char* name) {
            auto lam = w.mut_lam(Defs{global_ty, at_ty}, w.sigma({global_ty, gptr_ty}))->set(name);
            auto at  = lam->var(2, 1);
            return lam->set(true, w.app(ptr, {lam->var(2, 0), at->proj(4, 0), at->proj(4, r), at->proj(4, c)}));
        };
        auto pre_at = w.mut_lam(Defs{global_ty, at_ty}, w.sigma({global_ty, nat_ty}))->set("packPre");
        pre_at->set(true,
                    w.app(off_bn, {pre_at->var(2, 0), pre_at->var(2, 1)->proj(4, 0), pre_at->var(2, 1)->proj(4, 2)}));
        auto elem_at = w.mut_lam(Defs{global_ty, nat_ty, at_ty}, w.sigma({global_ty, gptr_ty}))->set("packPtr");
        elem_at->set(true, w.app(ptr_g, {elem_at->var(3, 0), elem_at->var(3, 2)->proj(4, 0), elem_at->var(3, 1),
                                         elem_at->var(3, 2)->proj(4, 3)}));
        auto write_at = w.mut_lam(Defs{global_ty, w.arr(3, nat_ty), arr2_o}, global_ty)->set("writeAt");
        auto out_at   = write_at->var(3, 1);
        write_at->set(true, w.app(write_c2, {write_at->var(3, 0), out_at->proj(3, 0), out_at->proj(3, 1),
                                             out_at->proj(3, 2), write_at->var(3, 2)}));
        auto wide    = plan.atomic ? 0 : sector_cells(Tp, plan.N);
        auto write_n = [&](nat_t n) -> const Def* {
            if (n != wide) return aam_no_write(w, 3, n);
            auto lam        = w.mut_lam(Defs{global_ty, w.arr(3, nat_ty), w.arr(n, To)}, global_ty)->set("writeVAt");
            auto [m, at, v] = lam->vars<3>();
            auto [b, r, c]  = at->projs<3>();
            const Def* cm   = m;
            const Def* p0   = nullptr;
            DefVec es(n);
            for (nat_t l = 0; l != n; ++l) {
                auto col          = l == 0 ? c : w.call(core::nat::add, Defs{c, w.lit_nat(l)});
                auto [nm, pl, el] = w.app(cell_c, {cm, b, r, col, v->proj(n, l)})->projs<3>();
                cm = nm, es[l] = el, p0 = l == 0 ? pl : p0;
            }
            return lam->set(true, w.app(vstore_n(w, n, Tp), {cm, p0, w.tuple(es)}));
        };
        auto pack  = w.tuple({pre_at, elem_at});
        auto outer = w.tuple({w.lit_nat_1(), w.lit_nat(plan.b_k_major ? 2 : 3)});
        auto inner = w.tuple({three, w.lit_nat(plan.b_k_major ? 3 : 2)});
        auto merge = w.lit_bool(plan.atomic);
        auto order = w.lit_nat(plan.order);
        auto tree
            = w.app(w.annex<gpu::aam_mma_tree>(),
                    {w.lit_nat(plan.BM), w.lit_nat(plan.BN), w.lit_nat(plan.BK), w.lit_nat(plan.WY), w.lit_nat(plan.WX),
                     w.lit_nat(plan.Stages), w.lit_nat(plan.K / plan.Split), w.lit_bool(plan.b_gather), merge});
        auto slots = aam_inputs(w, 2, 4, w.tuple({w.lit_ff(), w.lit_ff()}));
        auto cert
            = w.app(w.app(w.app(w.app(w.annex<gpu::aam_cert>(), {two, four}),
                                {Sr4, outer, inner, core::op(core::trait::size, Ta), merge, order, w.lit_nat_0()}),
                          slots),
                    tree);
        auto mask = w.app(w.app(w.app(w.annex<gpu::aam_check>(), {two, four}), three), cert);
        w.log().i("gpu.aam certificate of the contraction over {}: {}, rules broken: {}", Sr4, cert, mask);
        if (auto broken = Lit::isa<nat_t>(mask); broken && *broken != 0)
            Sr->blame("gpu.aam_check rejects the certificate of the contraction over {}: rules {}", Sr4, *broken)
                .bail();
        const Def* wgmma_op = plan.is_tf32 ? w.annex<gpu::wgmma_tf32>()
                            : plan.is_bf16 ? w.annex<gpu::wgmma_bf16>()
                                           : w.annex<gpu::wgmma_f16>();
        auto id             = w.mut_lam(Ta, Ta)->set("prologueId");
        id->set(true, id->var());
        tc = w.app(w.annex<gpu::aam_run>(), {two, Ta, three, four});
        tc = w.app(tc, {Sr4, w.lit_nat(8), w.lit_nat_0(), merge, order});
        tc = w.app(tc, {wgmma_op, mma_op});
        tc = w.app(tc, {w.bot(w.arr(2, w.call<mem::Ptr>(Defs{w.arr(16, i64_ty), global_as}))),
                        w.tuple({ptr_at(ptr_a, 1, 3, "ptrAAt"),
                                 ptr_at(ptr_b, plan.b_k_major ? 2 : 3, plan.b_k_major ? 3 : 2, "ptrBAt")}),
                        w.tuple({w.bot(pack->type()), pack}), outer, inner, id, write_at, w.lit_nat(wide), write_n(4),
                        write_n(8)});
        tc = w.app(tc, aam_sum(w, 4, slots));
        tc = run_tree(w, two, four, tc, 2, tree);
    } else {
        tc = w.annex<gpu::tc_tiled_kernel_m16n8k16>();
        tc = w.app(tc, Ta);
        tc = w.app(tc, {w.lit_nat(parts.n * plan.B), m_lit, n_lit, w.lit_nat(plan.K / parts.n), w.lit_nat(plan.BM),
                        w.lit_nat(plan.BN), w.lit_nat(plan.BK), w.lit_nat(plan.WY), w.lit_nat(plan.WX),
                        w.lit_nat(plan.Stages), w.lit_nat(parts.n > 1 ? 1 : plan.Split)});
        tc = w.app(tc, {w.lit_bool(plan.b_k_major), w.lit_bool(plan.b_gather)});
        tc = w.app(tc, mma_op);
        tc = w.app(tc, {ptr_a, ptr_b, write_c2});
        tc = w.app(tc, {off_bn, ptr_g});
    }
    auto [fin_global, fin_shared] = w.app(tc, {k_global, k_shared, group_nat, item_nat})->projs<2>();

    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

struct WgmmaPlan {
    nat_t M, N, K;
    nat_t BM, BN, Stages;
    bool is_bf16, is_tf32, b_k_major;
    const Def* pro_a; ///< Applied to each landed A tile, or `nullptr`.
    bool ws;          ///< A producer warp issues the copies.
    nat_t regs;       ///< The cap on registers per work-item, or `0`.
    nat_t up, down;   ///< What the consumers raise and the producer lowers their registers to, or `0`.
    nat_t ctas;       ///< The work-groups of a persistent kernel, or `0`.
    nat_t group;      ///< The tile rows the tiles are numbered down.
    bool tree;        ///< Run as a `gpu.Tree` through `gpu.aam_run` where it has the nodes for the kernel.
    bool ws_tree;     ///< Run a warp-specialized plan through `gpu.aam_run` too.
    bool capped;      ///< `-X gpu:maxnreg` set `regs`, which a tree derives itself.
    nat_t order = 0;  ///< What the combiner permits, as `reduce_order` says.

    Vector<nat_t> rows; ///< The output loops that make up `M`, row-major, if more than one.

    Grid grid() const {
        nat_t gm = (M + BM - 1) / BM;
        nat_t gn = (N + BN - 1) / BN;
        return {ctas ? ctas : gm * gn, (BM / 64 + (ws ? 1 : 0)) * 128, M * N};
    }

    /// The elements of `k` in a tile's row of 128 bytes.
    nat_t BK() const { return is_tf32 ? 32 : 64; }
    const char* dtype() const { return is_tf32 ? "tf32" : is_bf16 ? "bf16" : "f16"; }
    bool aam() const { return tree && (ws ? ws_tree && !capped : !regs); }
};

std::optional<WgmmaPlan> plan_wgmma_contraction(World& w,
                                                const btensor::MapRedPost& mr,
                                                nat_t nis,
                                                nat_t ro,
                                                nat_t rr,
                                                const Vector<nat_t>& out_dims,
                                                Lam* global_comb) {
    auto reject = [&](const char* why) -> std::optional<WgmmaPlan> {
        w.log().d("gpu.pe-wgmma skip {}: {}", mr.Sr, why);
        return std::nullopt;
    };
    if (!w.driver().arg_nat("gpu", "pe-wgmma").value_or(1)) return reject("disabled");
    // `wgmma` and TMA.
    if (!target_has(w, 90)) return reject("target");
    if (nis != 2 || ro < 2 || rr != 1) return reject("ranks");

    auto [Ta, Tb] = mr.Tis->projs<2>();
    bool is_f16   = math::isa_f(Ta) == 16 && math::isa_f(Tb) == 16;
    bool is_bf16  = math::isa_bf16(Ta) && math::isa_bf16(Tb);
    bool is_tf32  = math::isa_f(Ta) == 32 && math::isa_f(Tb) == 32 && w.driver().arg_nat("gpu", "tf32").value_or(0)
                 && w.driver().arg_nat("gpu", "tf32-wgmma").value_or(1);
    if (!is_f16 && !is_bf16 && !is_tf32) return reject("input_dtype");
    if (math::isa_f(mr.To) != 32) return reject("acc_dtype");
    // A TF32 tile lands in shared memory as is, so it takes no prologue.
    auto pro_a = !is_tf32                                   ? mac_prologue_a(w, global_comb, mr.init, Ta)
               : is_canonical_f32_mac(global_comb, mr.init) ? std::optional<const Def*>(nullptr)
                                                            : std::nullopt;
    if (!pro_a) return reject("not_mac");
    if (*pro_a && !w.driver().arg_nat("gpu", "prologue").value_or(1)) return reject("prologue disabled");

    // A tile's row holds 128 bytes of `k`, and TMA steps through rows 16 bytes at a time.
    nat_t bk   = is_tf32 ? 32 : 64;
    auto k_lit = Lit::isa<nat_t>(mr.Sr->proj(ro + 1, ro));
    if (!k_lit || *k_lit < bk || *k_lit % 8 != 0) return reject("k_lit");
    for (nat_t d = 0; d != ro; ++d) {
        auto so_d = Lit::isa<nat_t>(mr.So->proj(ro, d));
        if (!so_d || *so_d != out_dims[d]) return reject("so_mismatch");
    }

    auto domain = w.arr(mr.Rn, w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(ro + 1);
    if (w.app(mr.map_out, probe->var()) != w.tuple(Defs(vars.data(), ro))) return reject("map_out");

    // The output loops up to `m` are the rows of a matrix A as laid out one after the other, which B does not read.
    auto lead = ro - 2;
    nat_t M = 1, N = out_dims[lead + 1], K = *k_lit;
    for (nat_t d = 0; d <= lead; ++d)
        M *= out_dims[d];
    if (M < 128 || N < 128) return reject("too_small");
    if (M >= nat_t(1) << 31) return reject("rows");
    auto at = [&](std::initializer_list<std::pair<nat_t, s64>> ks) {
        auto v = Vector<s64>(ro + 1, 0);
        for (auto [d, c] : ks)
            v[d] = c;
        return v;
    };
    auto a_at = at({{ro, 1}});
    for (nat_t d = lead + 1, row = K; d-- != 0; row *= out_dims[d])
        a_at[d] = s64(row);
    if (!reads_flat(w, mr, 0, a_at)) return reject("a_map");
    bool b_nn = N % 8 == 0 && reads_flat(w, mr, 1, at({{ro, s64(N)}, {lead + 1, 1}}));
    bool b_nt = !b_nn && reads_flat(w, mr, 1, at({{lead + 1, s64(K)}, {ro, 1}}));
    if (!b_nn && !b_nt) return reject("b_map_or_shape");
    if (is_tf32 && !b_nt) return reject("tf32_b_not_k_major");

    nat_t bm        = w.driver().arg_nat("gpu", "bm").value_or(0);
    nat_t bn        = w.driver().arg_nat("gpu", "bn").value_or(0);
    nat_t st        = w.driver().arg_nat("gpu", "wgmma-stages").value_or(0);
    bool persistent = w.driver().arg_nat("gpu", "persistent").value_or(0) != 0;
    bool ws         = persistent || w.driver().arg_nat("gpu", "ws").value_or(0) != 0;
    // A producer warp frees the two consumer warpgroups' registers for 64×256 accumulators each.
    if (ws && bm == 0 && bn == 0) {
        bm = M >= 128 ? 128 : 64;
        bn = N >= 256 ? 256 : N >= 128 ? 128 : 64;
    }
    if (bm == 0 && bn == 0) {
        if (M >= 128 && N >= 256 && ((M + 127) / 128) * ((N + 255) / 256) >= 256) {
            bm = 128;
            bn = 256;
        } else if (M >= 128 && N >= 128 && ((M + 127) / 128) * ((N + 127) / 128) >= 128) {
            bm = 128;
            bn = 128;
        } else if (N >= 128) {
            bm = 64;
            bn = 128;
        } else {
            bm = 64;
            bn = 64;
        }
    } else {
        if (bm == 0) bm = M >= 128 ? 128 : 64;
        if (bn == 0) bn = N >= 128 ? 128 : 64;
    }
    if (bm < 64 || bm % 64 != 0 || (bm / 64) * 128 > 1024) return reject("bm");
    if (bn < 64 || bn > 256 || bn % 64 != 0) return reject("bn");

    nat_t bytes_per_stage = (bm + bn) * 128 + 16;
    nat_t max_stages      = std::max<nat_t>(1, (224 * 1024) / bytes_per_stage);
    nat_t k_tiles         = (K + bk - 1) / bk;
    // Keep 2-3 CTAs/SM resident in H200's 228 KiB SMEM for <= 128x128 tiles; use 4 stages on 1-CTA/SM tiles.
    nat_t pref_stages = (bm + bn <= 256) ? 3 : 4;
    // `gpu.ring_fold` needs two slots even for a single K tile.
    if (st == 0) st = std::min<nat_t>(max_stages, std::max<nat_t>(2, std::min(k_tiles, pref_stages)));
    // A persistent ring runs on across tiles, so its slots stay literal only if a tile's blocks fill whole turns.
    if (persistent && !w.driver().arg_nat("gpu", "wgmma-stages"))
        for (nat_t s = st; s >= 2; --s)
            if (k_tiles % s == 0) {
                st = s;
                break;
            }
    if (st < 2 || st * bytes_per_stage > 224 * 1024) return reject("smem_limit");

    if (ws && (bm / 64 + 1) * 128 > 1024) return reject("ws_threads");
    // A sub-partition's register file holds 16384 registers for the warps of each warpgroup that land on it, one each:
    // launched at what all of them fit, the producer lowers its registers to 40 and the consumers take the rest.
    nat_t groups = bm / 64 + (ws ? 1 : 0);
    nat_t regs = 0, up = 0, down = 0;
    if (ws) {
        regs = std::min<nat_t>(255, 16384 / (32 * groups) / 8 * 8);
        down = 40;
        up   = std::min<nat_t>(240, (16384 / 32 - down) / (groups - 1) / 8 * 8);
    }
    auto cap = w.driver().arg_nat("gpu", "maxnreg");
    if (cap) regs = *cap;
    nat_t tiles = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    nat_t ctas  = persistent ? std::min<nat_t>(tiles, w.driver().arg_nat("gpu", "sms").value_or(132)) : 0;
    // The tiles a persistent kernel's work-groups run at the same time share panels in L2 best when they make one group
    // of rows (measured on an H200).
    nat_t group = 8;
    if (ctas) {
        group = 1;
        while (group * 2 <= std::min<nat_t>(16, ctas / ((N + bn - 1) / bn)))
            group *= 2;
    }
    if (auto g = w.driver().arg_nat("gpu", "swizzle")) group = *g;
    bool aam    = w.driver().arg_nat("gpu", "aam").value_or(0) != 0;
    bool aam_ws = w.driver().arg_nat("gpu", "aam-ws").value_or(0) != 0;
    auto rows   = lead == 0 ? Vector<nat_t>() : Vector<nat_t>(out_dims.begin(), out_dims.begin() + lead + 1);
    return WgmmaPlan{M,    N,  K,    bm,   bn,    st,  is_bf16, is_tf32,         b_nt, *pro_a,         ws,
                     regs, up, down, ctas, group, aam, aam_ws,  cap.has_value(), 0,    std::move(rows)};
}

/// Builds a multi-stage Hopper `TMA + mbarrier + wgmma` contraction kernel via `gpu.tc_wgmma_kernel`.
Lam* build_wgmma_kernel(World& w,
                        const WgmmaPlan& plan,
                        const Def* Ro,
                        const Def* So,
                        const Def* map_a_ty,
                        const Def* map_b_ty,
                        const Def* Ta,
                        const Def* To,
                        const Mapped& post_ins,
                        Lam* global_post,
                        const Def* out_dptr,
                        const Grid& grid) {
    auto nps       = post_ins.n();
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();
    auto global_as = w.annex<gpu::addr_space_global>();

    DefVec arg_tys(2 + nps + 1);
    arg_tys[0] = map_a_ty;
    arg_tys[1] = map_b_ty;
    for (size_t j = 0; j != nps; ++j)
        arg_tys[2 + j] = post_ins.dptrs[j]->type();
    arg_tys[2 + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set(plan.aam() ? "mapReduceAamWgmmaKernel" : "mapReduceWgmmaKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    auto k_map_a = k_args->proj(2 + nps + 1, 0);
    auto k_map_b = k_args->proj(2 + nps + 1, 1);
    DefVec k_post_dptrs(nps);
    for (size_t j = 0; j != nps; ++j)
        k_post_dptrs[j] = k_args->proj(2 + nps + 1, 2 + j);
    auto k_out_dptr = k_args->proj(2 + nps + 1, 2 + nps);

    auto m_lit  = w.lit_nat(plan.M);
    auto n_lit  = w.lit_nat(plan.N);
    auto k_lit  = w.lit_nat(plan.K);
    auto to_idx = [&](const Def* size, const Def* nat_val) {
        return w.call(core::conv::u, size, w.call<core::bitcast>(i64_ty, nat_val));
    };

    bool post_is_id = false;
    if (nps == 0) {
        if (auto pbody = global_post->body()->isa<App>(); pbody && pbody->callee() == global_post->var(2, 1)) {
            auto [pm, pacc, _] = global_post->var(2, 0)->projs<3>();
            auto [rm, rv]      = pbody->arg()->projs<2>();
            post_is_id         = (rm == pm && rv == pacc);
        }
    }

    auto Tp     = post_out_type(global_post);
    auto cell_c = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, To}, w.sigma({global_ty, Tp}))->set("cellCWgmma");
    {
        auto [wm, wm_nat, wn_nat, wacc] = cell_c->vars<4>();
        auto [pcur, rows]               = plan.rows.empty()
                                            ? std::pair{wm, DefVec{to_idx(m_lit, wm_nat)}}
                                            : unflatten_index(w, w.call<core::bitcast>(i64_ty, wm_nat), plan.rows, wm);
        rows.emplace_back(to_idx(n_lit, wn_nat));
        auto write_coords = w.tuple(rows);
        DefVec post_elems(nps);
        for (size_t j = 0; j != nps; ++j) {
            auto [pc_mem, pcoords]
                = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], write_coords, pcur)
                      ->projs<2>();
            auto [rd_mem, rd_val]
                = w.call<mem::load>(
                       Defs{pc_mem, mem::op_lea_tuple(k_post_dptrs[j], *Shape(pcoords).fold(post_ins.ss[j]))})
                      ->projs<2>();
            pcur          = rd_mem;
            post_elems[j] = rd_val;
        }
        cell_c->set(true, w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wacc, w.tuple(post_elems)})));
    }
    // The output is row-major over the loops of `m` and then `n`.
    auto So2    = plan.rows.empty() ? So : w.tuple({m_lit, n_lit});
    auto out_as = Axm::as<mem::Ptr>(k_out_dptr->type())->arg(2, 1);
    auto out_2d = plan.rows.empty() ? k_out_dptr
                                    : w.call<core::bitcast>(w.call<mem::Ptr>(Defs{w.arr(So2, Tp), out_as}), k_out_dptr);
    auto out_ptr = [&](const Def* r, const Def* c) {
        return mem::op_lea_tuple(out_2d, *Shape(w.tuple({to_idx(m_lit, r), to_idx(n_lit, c)})).fold(So2));
    };
    auto write_c = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, To}, global_ty)->set("writeCWgmma");
    {
        auto [wm, r, c, acc] = write_c->vars<4>();
        auto [pm, elem]      = w.app(cell_c, {wm, r, c, acc})->projs<2>();
        write_c->set(true, w.call<mem::store>(Defs{pm, out_ptr(r, c), elem}));
    }

    auto arr2_o               = w.arr(2, To);
    auto write_c2             = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, arr2_o}, global_ty)->set("writeC2Wgmma");
    auto [wm2, wr2, wc0, wv2] = write_c2->vars<4>();
    if (post_is_id && plan.N % 2 == 0) {
        auto vst = w.app(w.app(w.annex<gpu::vstore2>(), {To, global_as}), {wm2, out_ptr(wr2, wc0), wv2});
        write_c2->set(true, vst);
    } else if (plan.N % 2 == 0) {
        auto [m0, e0] = w.app(cell_c, {wm2, wr2, wc0, wv2->proj(2, 0)})->projs<2>();
        auto c1       = w.call(core::nat::add, Defs{wc0, w.lit_nat_1()});
        auto [m1, e1] = w.app(cell_c, {m0, wr2, c1, wv2->proj(2, 1)})->projs<2>();
        auto vst = w.app(w.app(w.annex<gpu::vstore2>(), {Tp, global_as}), {m1, out_ptr(wr2, wc0), w.tuple({e0, e1})});
        write_c2->set(true, vst);
    } else {
        auto cm  = w.app(write_c, Defs{wm2, wr2, wc0, wv2->proj(2, 0)});
        auto c1  = w.call(core::nat::add, Defs{wc0, w.lit_nat_1()});
        auto ok1 = w.call(core::ncmp::l, Defs{c1, n_lit});
        if (plan.N % 2 == 0) {
            cm = w.app(write_c, Defs{cm, wr2, c1, wv2->proj(2, 1)});
        } else {
            auto guard_f = w.mut_lam(global_ty, global_ty)->set("writeC2WgmmaOdd");
            guard_f->set(true, w.app(write_c, Defs{guard_f->var(), wr2, c1, wv2->proj(2, 1)}));
            auto skip_f = w.mut_lam(global_ty, global_ty)->set("writeC2WgmmaSkip");
            skip_f->set(true, skip_f->var());
            cm = w.app(w.extract(w.tuple({skip_f, guard_f}), ok1), cm);
        }
        write_c2->set(true, cm);
    }

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);

    const Def* wgmma_op = plan.is_tf32 ? w.annex<gpu::wgmma_tf32>()
                        : plan.is_bf16 ? w.annex<gpu::wgmma_bf16>()
                                       : w.annex<gpu::wgmma_f16>();
    auto pro            = plan.pro_a;
    if (plan.is_tf32) {
        // `wgmma` truncates its TF32 inputs, so each landed tile is rounded first as `cvt.rna.tf32.f32` does.
        auto i32   = w.type_i32();
        auto round = w.mut_lam(Ta, Ta)->set("roundTf32");
        auto bits  = w.call(core::wrap::add, core::Mode::none,
                            Defs{w.call<core::bitcast>(i32, round->var()), w.lit(i32, 0x1000)});
        bits = w.call(core::bit2::and_, w.lit_nat(nat_t(1) << 32), Defs{bits, w.lit(i32, ~u64(0x1fff) & 0xffffffff)});
        pro  = round->set(true, w.call<core::bitcast>(Ta, bits));
    } else if (!pro) {
        auto id = w.mut_lam(Ta, Ta)->set("prologueId");
        pro     = id->set(true, id->var());
    }
    auto map_a    = w.lit_bool(plan.pro_a != nullptr || plan.is_tf32);
    auto map_b    = w.lit_bool(plan.is_tf32);
    const Def* wg = nullptr;
    if (plan.aam()) {
        auto two   = w.lit_nat(2);
        auto three = w.lit_nat(3);
        auto Sr    = w.tuple({m_lit, n_lit, k_lit});
        auto outer = w.tuple({w.lit_nat_0(), w.lit_nat(plan.b_k_major ? 1 : 2)});
        auto inner = w.tuple({two, w.lit_nat(plan.b_k_major ? 2 : 1)});
        auto build = plan.ws ? w.annex<gpu::aam_wgmma_ws_tree>() : w.annex<gpu::aam_wgmma_tree>();
        auto tree
            = w.app(build, {w.lit_nat(plan.BM), w.lit_nat(plan.BN), w.lit_nat(plan.BK()), w.lit_nat(plan.Stages)});
        auto slots = aam_inputs(w, 2, 3, w.tuple({map_a, map_b}));
        auto cert  = w.app(w.app(w.app(w.app(w.annex<gpu::aam_cert>(), {two, three}),
                                       {Sr, outer, inner, core::op(core::trait::size, Ta), w.lit_ff(),
                                        w.lit_nat(plan.order), w.lit_nat(plan.ctas)}),
                                 slots),
                           tree);
        auto mask  = w.app(w.app(w.app(w.annex<gpu::aam_check>(), {two, three}), two), cert);
        w.log().i("gpu.aam certificate of the contraction over {}: {}, rules broken: {}", Sr, cert, mask);
        if (auto broken = Lit::isa<nat_t>(mask); broken && *broken != 0)
            Sr->blame("gpu.aam_check rejects the certificate of the contraction over {}: rules {}", Sr, *broken).bail();
        const Def* mma_op = plan.is_tf32 ? w.annex<gpu::mma_m16n8k8_tf32>()
                          : plan.is_bf16 ? w.annex<gpu::mma_m16n8k16_bf16>()
                                         : w.annex<gpu::mma_m16n8k16_f16>();
        auto at_ty        = w.arr(3, nat_ty);
        auto gptr_ty      = w.app(w.annex<gpu::GlobalPtr>(), Ta);
        auto ptr_ty       = w.pi(Defs{global_ty, at_ty}, w.sigma({global_ty, gptr_ty}));
        auto pack_ty      = w.sigma({w.pi(Defs{global_ty, at_ty}, w.sigma({global_ty, nat_ty})),
                                     w.pi(Defs{global_ty, nat_ty, at_ty}, w.sigma({global_ty, gptr_ty}))});
        auto write_at     = w.mut_lam(Defs{global_ty, w.arr(2, nat_ty), arr2_o}, global_ty)->set("writeAt");
        auto out_at       = write_at->var(3, 1);
        write_at->set(
            true, w.app(write_c2, {write_at->var(3, 0), out_at->proj(2, 0), out_at->proj(2, 1), write_at->var(3, 2)}));
        auto wide    = sector_cells(Tp, plan.N);
        auto write_n = [&](nat_t n) -> const Def* {
            if (n != wide) return aam_no_write(w, 2, n);
            auto lam        = w.mut_lam(Defs{global_ty, w.arr(2, nat_ty), w.arr(n, To)}, global_ty)->set("writeVAt");
            auto [m, at, v] = lam->vars<3>();
            auto [r, c]     = at->projs<2>();
            const Def* cm   = m;
            DefVec es(n);
            for (nat_t l = 0; l != n; ++l) {
                auto col      = l == 0 ? c : w.call(core::nat::add, Defs{c, w.lit_nat(l)});
                auto [nm, el] = w.app(cell_c, {cm, r, col, v->proj(n, l)})->projs<2>();
                cm = nm, es[l] = el;
            }
            return lam->set(true, w.app(vstore_n(w, n, Tp), {cm, out_ptr(r, c), w.tuple(es)}));
        };
        wg = w.app(w.annex<gpu::aam_run>(), {two, Ta, two, three});
        wg = w.app(wg, {Sr, w.lit_nat(plan.group), w.lit_nat(plan.ctas), w.lit_ff(), w.lit_nat(plan.order)});
        wg = w.app(wg, {wgmma_op, mma_op});
        wg = w.app(wg, {w.tuple({k_map_a, k_map_b}), w.bot(w.arr(2, ptr_ty)), w.bot(w.arr(2, pack_ty)), outer, inner,
                        pro, write_at, w.lit_nat(wide), write_n(4), write_n(8)});
        wg = w.app(wg, aam_sum(w, 3, slots));
        wg = run_tree(w, two, three, wg, 2, tree);
    } else {
        wg = w.app(w.annex<gpu::tc_wgmma_kernel>(), Ta);
        wg = w.app(wg, {m_lit, n_lit, k_lit, w.lit_nat(plan.BM), w.lit_nat(plan.BN), w.lit_nat(plan.Stages)});
        wg = w.app(wg, w.lit_bool(plan.b_k_major));
        wg = w.app(wg, w.tuple({map_a, map_b, pro}));
        wg = w.app(wg, {w.lit_bool(plan.ws), w.lit_nat(plan.regs), w.lit_nat(plan.up), w.lit_nat(plan.down),
                        w.lit_nat(plan.ctas), w.lit_nat(plan.group)});
        wg = w.app(wg, wgmma_op);
        wg = w.app(wg, {k_map_a, k_map_b, write_c2});
    }
    auto [fin_global, fin_shared] = w.app(wg, {k_global, k_shared, group_nat, item_nat})->projs<2>();

    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

/// The loop each output coordinate of @p mr is, if they are distinct ones of the first @p ro.
std::optional<Vector<nat_t>> out_loops(World& w, const btensor::MapRedPost& mr, nat_t ro, nat_t rn) {
    auto domain = w.arr(w.lit_nat(rn), w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);
    auto out    = w.app(mr.map_out, probe->var());
    auto loops  = Vector<nat_t>(ro);
    auto seen   = Vector<bool>(ro, false);
    for (nat_t j = 0; j != ro; ++j) {
        auto it = std::ranges::find(vars, out->proj(ro, j));
        if (it == vars.end() || nat_t(it - vars.begin()) >= ro || seen[it - vars.begin()]) return {};
        loops[j] = it - vars.begin(), seen[loops[j]] = true;
    }
    return loops;
}

struct SimtPlan {
    nat_t B, M, N, K;
    nat_t BM, BN, BK, TM, TN, Pad, Dbuf, Split;
    bool vec4, a_v4, b_v4, b_k4;
    Vector<nat_t> batch_dims;
    Vector<nat_t> out_loops; ///< The loop each output coordinate is.
    bool atomic = false;     ///< The parts of a split add into the output in arrival order.

    bool permuted() const {
        for (nat_t j = 0; j != out_loops.size(); ++j)
            if (out_loops[j] != j) return true;
        return false;
    }

    Grid grid() const {
        nat_t gm = (M + BM - 1) / BM;
        nat_t gn = (N + BN - 1) / BN;
        return {Split * B * gm * gn, (BM / TM) * (BN / TN), B * M * N};
    }
};

/// Whether @p post is `return (m, acc)` without epilogue inputs.
bool is_identity_post(Lam* post, nat_t nps) {
    if (nps != 0) return false;
    if (auto body = post->body()->isa<App>(); body && body->callee() == post->var(2, 1)) {
        auto [pm, pacc, _] = post->var(2, 0)->projs<3>();
        auto [rm, rv]      = body->arg()->projs<2>();
        return rm == pm && rv == pacc;
    }
    return false;
}

std::optional<SimtPlan> plan_simt_contraction(World& w,
                                              const btensor::MapRedPost& mr,
                                              nat_t nis,
                                              nat_t ro,
                                              nat_t rr,
                                              const Vector<nat_t>& out_dims,
                                              bool may_split,
                                              bool window = false,
                                              bool tree   = false) {
    auto reject = [&](const char* why) -> std::optional<SimtPlan> {
        w.log().d("gpu.pe-simt skip {}: {}", mr.Sr, why);
        return std::nullopt;
    };
    if (!w.driver().arg_nat("gpu", "pe-simt").value_or(1)) return reject("disabled");
    if (nis != 2 || ro < 2 || (window ? rr < 2 : rr != 1)) return reject("ranks");
    if (mr.To == w.type_nat()) return reject("nat");

    auto rn    = ro + rr;
    auto k_lit = Lit::isa<nat_t>(mr.Sr->proj(rn, ro));
    if (!k_lit || *k_lit == 0) return reject("k_lit");
    auto loops = out_loops(w, mr, ro, rn);
    if (!loops) return reject("map_out");
    for (nat_t d = 0; d != ro; ++d) {
        auto so_d = Lit::isa<nat_t>(mr.So->proj(ro, d));
        if (!so_d || *so_d != out_dims[(*loops)[d]]) return reject("so_mismatch");
    }

    auto bytes_lit = Lit::isa<nat_t>(w.app(w.annex(core::trait::size), mr.To));
    if (!bytes_lit || *bytes_lit == 0) return reject("bytes");
    auto bytes = *bytes_lit;

    auto domain = w.arr(mr.Rn, w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);

    auto maps  = mr.maps->projs<2>();
    auto reads = [&](size_t slot, size_t ax) {
        auto base = w.app(maps[slot], probe->var());
        auto sub  = vars;
        sub[ax]   = w.call<affine::lit>(w.lit_nat_0());
        return !Check::test_alpha(base, w.app(maps[slot], w.tuple(sub)));
    };
    auto m_ax = ro - 2;
    auto n_ax = ro - 1;
    if (reads(0, n_ax) || reads(1, m_ax)) return reject("dep");

    Vector<nat_t> batch_dims(out_dims.begin(), out_dims.begin() + m_ax);
    nat_t B = 1;
    for (auto d : batch_dims)
        B *= d;
    nat_t M = out_dims[m_ax];
    nat_t N = out_dims[n_ax];
    nat_t K = *k_lit;
    // Long GEMVs (M == 1 or N == 1 with K >= 32) are better served by parallel warp reduction.
    if (N == 1 && K >= 32) return reject("gemv_to_reduce");
    if (auto rb = Lit::isa(mr.Ris->proj(2, 1));
        M == 1 && K >= 32 && rb && *rb != 0 && w.app(maps[1], probe->var())->proj(*rb, *rb - 1) == vars[ro])
        return reject("gemv_to_reduce");

    auto pick_b = [&](nat_t ext, nat_t cap) -> nat_t {
        if (ext >= 128 && cap >= 128) return 128;
        if (ext >= 64 && cap >= 64) return 64;
        if (ext >= 32) return 32;
        return 16;
    };
    auto pick_t = [&](nat_t b) -> nat_t {
        nat_t want = (b >= 128 && bytes <= 4) ? 8 : (b >= 32 ? 4 : 2);
        for (nat_t t = want; t >= 1; --t)
            if (b % t == 0) return t;
        return 1;
    };

    // Use 128×128 (TM=8, TN=8: 16 FMAs per LDS.128) when the grid has enough blocks to saturate SMs;
    // otherwise 64×128 (TM=4, TN=8) doubles block parallelism for medium matrices such as 1024×1024.
    nat_t bm_cap = (bytes == 4 && M >= 128 && N >= 128 && B * (M / 128) * (N / 128) >= 256) ? 128 : 64;
    nat_t bn_cap = bytes > 4 ? 64 : 128;
    nat_t bm     = w.driver().arg_nat("gpu", "bm").value_or(0);
    nat_t bn     = w.driver().arg_nat("gpu", "bn").value_or(0);
    nat_t bk     = w.driver().arg_nat("gpu", "bk").value_or(0);
    nat_t tm     = w.driver().arg_nat("gpu", "tm").value_or(0);
    nat_t tn     = w.driver().arg_nat("gpu", "tn").value_or(0);
    nat_t pad    = w.driver().arg_nat("gpu", "pad").value_or(1);
    nat_t dbuf   = w.driver().arg_nat("gpu", "dbuf").value_or(1);
    bool want_v4 = w.driver().arg_nat("gpu", "vec4").value_or(1) != 0;
    // Split-K adds partial sums into C, so it needs a float sum and no epilogue.
    bool split_ok = want_v4 && bytes == 4 && may_split && math::isa_f(mr.To) && K % 16 == 0;
    nat_t sms     = std::max<nat_t>(w.driver().arg_nat("gpu", "sms").value_or(132), 1);
    nat_t split   = 1;
    // Under half a wave of output tiles, or for a handful of rows whose tiles do little work each, equal runs of at
    // least 16 K tiles go to up to 16 work-groups each, staying within two (a handful of rows: four) per SM.
    auto pick_split = [&](nat_t blocks) -> nat_t {
        nat_t s = 1, tiles = K / 16, target = (M > 16 ? 2 : 4) * sms;
        if (!split_ok || (2 * blocks > sms && M > 16)) return 1;
        while (blocks * 2 * s <= target && s < 16 && tiles % (2 * s) == 0 && tiles / (2 * s) >= 16)
            s *= 2;
        return s;
    };
    if (bm == 0 && bn == 0 && tm == 0 && tn == 0) {
        // A bigger tile computes faster per block but leaves SMs idle in a partial last wave.
        struct Tile {
            nat_t bm, bn, tm, tn;
            double eff; // fraction of cuBLAS a full grid of this tile reaches (H200, 4096³)
        };
        static constexpr Tile tiles[] = {
            {128, 128, 8, 8, 0.86}, {64, 128, 4, 8, 0.76}, {64, 64, 4, 4, 0.64},
            {32, 64, 4, 4, 0.62},   {32, 32, 4, 4, 0.55},
        };
        Vector<Tile> cands(std::begin(tiles), std::end(tiles));
        // Only `gpu.simt_run` takes the 128 × 128 tile with 128 work-items of 8 × 16 cells.
        if (tree && w.driver().arg_nat("gpu", "wide-tile").value_or(1)) cands[0] = {128, 128, 8, 16, 0.89};
        double best = -1;
        for (auto t : cands) {
            if (bytes > 4 && t.bn > 64) continue;
            nat_t gm = (M + t.bm - 1) / t.bm, gn = (N + t.bn - 1) / t.bn, blocks = B * gm * gn;
            nat_t s     = pick_split(blocks);
            nat_t slots = (blocks * s + sms - 1) / sms * sms;
            // Zeroing C and adding partial sums atomically cost about a sixth (H200, 1024³).
            double score = t.eff * double(blocks * s) / double(slots) * (s > 1 ? 0.85 : 1.0);
            // Rows and columns past M and N still load and multiply, which costs less than full tiles (M = 1, 8).
            score *= std::sqrt(double(M * N) / double(gm * t.bm * gn * t.bn));
            if (score > best) best = score, bm = t.bm, bn = t.bn, tm = t.tm, tn = t.tn, split = s;
        }
    }
    if (bm == 0) bm = pick_b(M, bm_cap);
    if (bn == 0) bn = pick_b(N, bn_cap);
    if (bk == 0) bk = K >= 16 ? 16 : 8;
    if (tm == 0) tm = pick_t(bm);
    if (tn == 0) tn = pick_t(bn);

    auto [Ta, Tb] = mr.Tis->projs<2>();
    auto ba       = Lit::isa<nat_t>(w.app(w.annex(core::trait::size), Ta));
    auto bb       = Lit::isa<nat_t>(w.app(w.annex(core::trait::size), Tb));
    nat_t nt      = (bm / tm) * (bn / tn);
    bool vec4     = want_v4 && bytes == 4 && ba == 4 && bb == 4 && (bm % 4 == 0) && (bn % 4 == 0) && (bk % 4 == 0)
                 && (tm % 4 == 0) && (tn % 4 == 0) && (nt > 0) && ((bm * (bk / 4)) % nt == 0)
                 && ((bk * (bn / 4)) % nt == 0);

    auto is_inner_contig = [&](size_t slot, size_t ax, nat_t ext) -> bool {
        if (ext % 4 != 0) return false;
        auto r_lit = Lit::isa<nat_t>(mr.Ris->proj(2, slot));
        if (!r_lit || *r_lit == 0) return false;
        auto r     = *r_lit;
        auto s_in  = mr.Sis->proj(2, slot);
        auto inner = Lit::isa<nat_t>(s_in->proj(r, r - 1));
        if (!inner || *inner != ext) return false;
        auto mapped = w.app(maps[slot], probe->var());
        if (mapped->proj(r, r - 1) != vars[ax]) return false;
        auto sub = vars;
        sub[ax]  = w.call<affine::lit>(w.lit_nat_0());
        auto m0  = w.app(maps[slot], w.tuple(sub));
        for (nat_t d = 0; d + 1 < r; ++d)
            if (!Check::test_alpha(mapped->proj(r, d), m0->proj(r, d))) return false;
        return true;
    };

    bool a_v4 = vec4 && (is_inner_contig(0, ro, K) || steps_flat(w, mr, 0, ro, K));
    bool b_v4 = vec4 && is_inner_contig(1, n_ax, N);
    bool b_k4 = vec4 && !b_v4 && is_inner_contig(1, ro, K);

    if (auto s = w.driver().arg_nat("gpu", "split-k")) split = *s;
    if (!vec4 || !split_ok || split == 0 || K % (bk * split) != 0) split = 1;

    auto plan = SimtPlan{B,
                         M,
                         N,
                         K,
                         bm,
                         bn,
                         bk,
                         tm,
                         tn,
                         pad,
                         dbuf,
                         split,
                         vec4,
                         a_v4,
                         b_v4,
                         b_k4,
                         std::move(batch_dims),
                         std::move(*loops)};
    // Partial sums of a split reduction add into the output at its loops.
    if (plan.permuted()) plan.Split = 1;
    return plan;
}

/// The levels `gpu.simt_block_tree` puts above the work-items: a `WM × WN` warp tile (0 for none) and bands of `GM`
/// work-group tiles along `m`.
struct SimtLevels {
    nat_t WM, WN, GM;
};

SimtLevels simt_levels(World& w, const SimtPlan& p) {
    auto& d  = w.driver();
    nat_t ty = p.BM / p.TM, tx = p.BN / p.TN;
    nat_t gm = (p.M + p.BM - 1) / p.BM, gn = (p.N + p.BN - 1) / p.BN;
    nat_t gr = d.arg_nat("gpu", "band").value_or(8);
    // Measured on H200: warp tiles cost 1.3 % at 1024³ with 4 × 8 cells and gain nothing with 8 × 8 or 8 × 16.
    bool warp = d.arg_nat("gpu", "warp-tile").value_or(0) && ty % 4 == 0 && tx % 8 == 0;
    // A band of whole tiles only, since every work-group tile of a `Grid` is whole.
    bool band = gr > 1 && gm > gr && gn > gr && gm % gr == 0;
    return {warp ? 4 * p.TM : 0, warp ? 8 * p.TN : 0, band ? gr : 1};
}

/// Builds a shared-memory + register-tiled SIMT contraction kernel via `gpu.simt_tiled_kernel`.
Lam* build_simt_kernel(World& w,
                       const SimtPlan& plan,
                       const Def* Ro,
                       const Def* Sr,
                       const Def* So,
                       const Mapped& ins,
                       const Def* Tis,
                       const Def* To,
                       const Def* init,
                       Lam* global_comb,
                       const Mapped& post_ins,
                       Lam* global_post,
                       const Def* out_dptr,
                       const Grid& grid) {
    auto nis        = ins.n();
    auto nps        = post_ins.n();
    auto ro         = plan.batch_dims.size() + 2;
    auto nloops_nat = ro + 1;
    auto n          = w.lit_nat(nloops_nat);

    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();
    auto [Ta, Tb]  = Tis->projs<2>();
    auto parts     = Parts{w, plan.atomic ? 1 : plan.Split, plan.B, plan.K / plan.Split};
    auto So_w      = parts.shape(So, ro);

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = ins.dptrs[i]->type();
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("mapReduceSimtKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    DefVec k_dptrs(nis);
    for (size_t i = 0; i != nis; ++i)
        k_dptrs[i] = k_args->proj(nis + nps + 1, i);
    DefVec k_post_dptrs(nps);
    for (size_t j = 0; j != nps; ++j)
        k_post_dptrs[j] = k_args->proj(nis + nps + 1, nis + j);
    auto k_out_dptr = k_args->proj(nis + nps + 1, nis + nps);

    auto m_lit = w.lit_nat(plan.M);
    auto n_lit = w.lit_nat(plan.N);
    auto k_lit = w.lit_nat(plan.K);

    auto to_idx = [&](const Def* size, const Def* nat_val) {
        return w.call(core::conv::u, size, w.call<core::bitcast>(i64_ty, nat_val));
    };

    auto make_reader = [&](size_t slot, const Def* elem_ty, bool is_a, const char* name) -> Lam* {
        auto lam = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty}, w.sigma({global_ty, elem_ty}))->set(name);
        auto [rm, rbatch, r0, r1] = lam->vars<4>();
        auto [part, rb]           = parts.of(rbatch);
        auto [bm, bcoords]        = unflatten_index(w, w.call<core::bitcast>(i64_ty, rb), plan.batch_dims, rm);
        DefVec iters_v            = bcoords;
        if (is_a) {
            iters_v.push_back(to_idx(m_lit, r0));
            iters_v.push_back(w.lit_idx(plan.N, 0));
            iters_v.push_back(to_idx(k_lit, parts.k(part, r1)));
        } else {
            iters_v.push_back(w.lit_idx(plan.M, 0));
            iters_v.push_back(to_idx(n_lit, r1));
            iters_v.push_back(to_idx(k_lit, parts.k(part, r0)));
        }
        auto [mc_mem, coords]
            = btensor::op_affine_map(ins.maps[slot], ins.rs[slot], n, Sr, ins.ss[slot], w.tuple(iters_v), bm)
                  ->projs<2>();
        auto ld = w.call<mem::load>(Defs{mc_mem, mem::op_lea_tuple(k_dptrs[slot], *Shape(coords).fold(ins.ss[slot]))});
        lam->set(true, ld);
        return lam;
    };

    auto read_a = make_reader(0, Ta, true, "readA");
    auto read_b = make_reader(1, Tb, false, "readB");

    auto write_c = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, To}, global_ty)->set("writeC");
    auto [wm, wbatch, wm_nat, wn_nat, wacc] = write_c->vars<5>();
    auto [wpart, wb]                        = parts.of(wbatch);
    auto [wbm, wbcoords] = unflatten_index(w, w.call<core::bitcast>(i64_ty, wb), plan.batch_dims, wm);
    DefVec wcoords_v     = wbcoords;
    wcoords_v.push_back(to_idx(m_lit, wm_nat));
    wcoords_v.push_back(to_idx(n_lit, wn_nat));
    auto write_coords = w.tuple(wcoords_v);

    auto pcur = wbm;
    DefVec post_elems(nps);
    for (size_t j = 0; j != nps; ++j) {
        auto [pc_mem, pcoords]
            = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], write_coords, pcur)
                  ->projs<2>();
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pc_mem, mem::op_lea_tuple(k_post_dptrs[j], *Shape(pcoords).fold(post_ins.ss[j]))})
                  ->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }
    auto [post_mem, elem_post]
        = w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wacc, w.tuple(post_elems)}))->projs<2>();
    auto out_ptr = mem::op_lea_tuple(k_out_dptr, *Shape(w.tuple(parts.dst(wpart, wcoords_v))).fold(So_w));
    if (plan.atomic)
        write_c->set(true, w.app(w.app(w.annex<gpu::atomic_add>(), {To, w.annex<gpu::addr_space_global>()}),
                                 {post_mem, out_ptr, elem_post}));
    else
        write_c->set(true, w.call<mem::store>(Defs{post_mem, out_ptr, elem_post}));

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);

    const Def* fin_pair;
    if (plan.vec4) {
        auto global_as = w.annex<gpu::addr_space_global>();
        auto make_reader4
            = [&](size_t slot, const Def* elem_ty, bool is_a, bool contig, Lam* scalar_rd, const char* name) -> Lam* {
            auto arr4 = w.arr(4, elem_ty);
            auto lam  = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty}, w.sigma({global_ty, arr4}))->set(name);
            auto [rm, rbatch, r0, r1] = lam->vars<4>();
            if (contig) {
                auto [part, rb]    = parts.of(rbatch);
                auto [bm, bcoords] = unflatten_index(w, w.call<core::bitcast>(i64_ty, rb), plan.batch_dims, rm);
                DefVec iters_v     = bcoords;
                if (is_a) {
                    iters_v.push_back(to_idx(m_lit, r0));
                    iters_v.push_back(w.lit_idx(plan.N, 0));
                    iters_v.push_back(to_idx(k_lit, parts.k(part, r1)));
                } else {
                    iters_v.push_back(w.lit_idx(plan.M, 0));
                    iters_v.push_back(to_idx(n_lit, r1));
                    iters_v.push_back(to_idx(k_lit, parts.k(part, r0)));
                }
                auto [mc_mem, coords]
                    = btensor::op_affine_map(ins.maps[slot], ins.rs[slot], n, Sr, ins.ss[slot], w.tuple(iters_v), bm)
                          ->projs<2>();
                auto base_ptr = mem::op_lea_tuple(k_dptrs[slot], *Shape(coords).fold(ins.ss[slot]));
                auto vld      = w.app(w.app(w.annex<gpu::vload4>(), {elem_ty, global_as}), {mc_mem, base_ptr});
                lam->set(true, vld);
            } else {
                const Def* cm = rm;
                DefVec vals(4);
                for (nat_t l = 0; l != 4; ++l) {
                    auto c1        = l == 0 ? r1 : w.call(core::nat::add, Defs{r1, w.lit_nat(l)});
                    auto [nm, val] = w.app(scalar_rd, Defs{cm, rbatch, r0, c1})->projs<2>();
                    cm             = nm;
                    vals[l]        = val;
                }
                lam->set(true, w.tuple({cm, w.tuple(vals)}));
            }
            return lam;
        };

        auto read_a4 = make_reader4(0, Ta, true, plan.a_v4, read_a, "readA4");
        auto read_b4 = make_reader4(1, Tb, false, plan.b_v4, read_b, "readB4");

        // Check whether global_post is the identity `return (m, acc)` so we can emit direct `vstore4`.
        bool post_is_id = is_identity_post(global_post, nps);

        auto arr4_o   = w.arr(4, To);
        auto write_c4 = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, arr4_o}, global_ty)->set("writeC4");
        auto [wm4, wb4, wr4, wc0, wv4] = write_c4->vars<5>();
        if (plan.atomic) {
            auto [wbm4, wbcoords4] = unflatten_index(w, w.call<core::bitcast>(i64_ty, wb4), plan.batch_dims, wm4);
            const Def* cm          = wbm4;
            for (nat_t l = 0; l != 4; ++l) {
                DefVec coords = wbcoords4;
                coords.push_back(to_idx(m_lit, wr4));
                coords.push_back(to_idx(n_lit, l == 0 ? wc0 : w.call(core::nat::add, Defs{wc0, w.lit_nat(l)})));
                auto ptr = mem::op_lea_tuple(k_out_dptr, *Shape(w.tuple(coords)).fold(So));
                cm       = w.app(w.app(w.annex<gpu::atomic_add>(), {To, global_as}), {cm, ptr, wv4->proj(4, l)});
            }
            write_c4->set(true, cm);
        } else if (post_is_id) {
            auto [wpart4, wbb4]    = parts.of(wb4);
            auto [wbm4, wbcoords4] = unflatten_index(w, w.call<core::bitcast>(i64_ty, wbb4), plan.batch_dims, wm4);
            DefVec wcoords4        = wbcoords4;
            wcoords4.push_back(to_idx(m_lit, wr4));
            wcoords4.push_back(to_idx(n_lit, wc0));
            auto base_ptr = mem::op_lea_tuple(k_out_dptr, *Shape(w.tuple(parts.dst(wpart4, wcoords4))).fold(So_w));
            auto vst      = w.app(w.app(w.annex<gpu::vstore4>(), {To, global_as}), {wbm4, base_ptr, wv4});
            write_c4->set(true, vst);
        } else {
            const Def* cm = wm4;
            for (nat_t l = 0; l != 4; ++l) {
                auto col = l == 0 ? wc0 : w.call(core::nat::add, Defs{wc0, w.lit_nat(l)});
                cm       = w.app(write_c, Defs{cm, wb4, wr4, col, wv4->proj(4, l)});
            }
            write_c4->set(true, cm);
        }

        const Def* simt = w.annex<gpu::simt_tiled_kernel_v4>();
        simt            = w.app(simt, {Ta, Tb, To});
        simt = w.app(simt, {w.lit_nat(parts.n * plan.B), m_lit, n_lit, w.lit_nat(plan.K / parts.n), w.lit_nat(plan.BM),
                            w.lit_nat(plan.BN), w.lit_nat(plan.BK), w.lit_nat(plan.TM), w.lit_nat(plan.TN),
                            w.lit_nat(plan.Pad), w.lit_nat(plan.Dbuf), w.lit_nat(parts.n > 1 ? 1 : plan.Split)});
        simt = w.app(simt, {init, global_comb});
        simt = w.app(simt, {read_a4, read_b4, read_a, read_b, write_c4, write_c});
        fin_pair = w.app(simt, {k_global, k_shared, group_nat, item_nat});
    } else {
        const Def* simt = w.annex<gpu::simt_tiled_kernel>();
        simt            = w.app(simt, {Ta, Tb, To});
        simt     = w.app(simt, {w.lit_nat(plan.B), m_lit, n_lit, k_lit, w.lit_nat(plan.BM), w.lit_nat(plan.BN),
                                w.lit_nat(plan.BK), w.lit_nat(plan.TM), w.lit_nat(plan.TN), w.lit_nat(plan.Pad)});
        simt     = w.app(simt, {init, global_comb});
        simt     = w.app(simt, {read_a, read_b, write_c});
        fin_pair = w.app(simt, {k_global, k_shared, group_nat, item_nat});
    }
    auto [fin_global, fin_shared] = fin_pair->projs<2>();

    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

bool mentions_def(const Def* root, const Def* target, DefSet& seen) {
    if (root == target) return true;
    if (auto [_, ins] = seen.emplace(root); !ins) return false;
    for (auto d : root->deps())
        if (mentions_def(d, target, seen)) return true;
    return false;
}

/// The `op (acc, x)` of a pure combiner `comb(m, acc, ins) = return (m, op(acc, x))` whose `x` does not read `acc`.
const App* comb_op(Lam* global_comb) {
    auto body = global_comb->body()->isa<App>();
    if (!body || body->callee() != global_comb->var(2, 1)) return nullptr;
    auto [m_var, acc_var, _] = global_comb->var(2, 0)->projs<3>();
    auto [res_m, res_val]    = body->arg()->projs<2>();
    if (res_m != m_var) return nullptr;

    auto op_app = res_val->isa<App>();
    if (!op_app || op_app->arg()->num_projs() != 2) return nullptr;
    auto [lhs, rhs]  = op_app->arg()->projs<2>();
    const Def* other = lhs == acc_var ? rhs : rhs == acc_var ? lhs : nullptr;
    DefSet seen;
    return other && !mentions_def(other, acc_var, seen) ? op_app : nullptr;
}

/// Whether @p op_app may reassociate with `init` a valid neutral/idempotent seed, as `tensor.monoid_of` permits.
/// `tensor.monoid_of` does not know `core.extrema` and `core.bit2`, so they keep their own rules here.
bool merge_op(World& w, const App* op_app, const Def* To, const Def* init) {
    if (Axm::isa<core::extrema>(op_app)) return true;
    if (auto b2 = Axm::isa<core::bit2>(op_app))
        return b2.id() == core::bit2::and_ || b2.id() == core::bit2::or_
            || (b2.id() == core::bit2::xor_ && Lit::isa(init) == 0);
    return w.app(w.app(w.annex<tensor::monoid_of>(), To), {op_app->callee(), init}) == w.lit_tt();
}

/// What a reduction by @p global_comb permits: 0 its own fold order, 1 a fixed reassociation, 2 also arrival order.
/// `-X gpu:split-atomic=1` grants arrival order to every float sum that may reassociate.
nat_t reduce_order(World& w, Lam* global_comb, const Def* To, const Def* init) {
    auto op = comb_op(global_comb);
    if (!op || !merge_op(w, op, To, init)) return 0;
    if (!Axm::isa(math::arith::add, op)) return 1;
    bool asked = fe::has_flag(math::Mode(*op_mode(op)), math::Mode::unordered);
    return asked || w.driver().arg_nat("gpu", "split-atomic").value_or(0) ? 2 : 1;
}

/// Extracts an associative binary `merge: Fn [GlobalM, To, To] → [GlobalM, To]` from a pure combiner
/// `comb(m, acc, ins) = return (m, op(acc, rhs))` whenever `init` is a valid neutral/idempotent seed.
Lam* extract_merge_fn(World& w, Lam* global_comb, const Def* To, const Def* init) {
    auto op_app = comb_op(global_comb);
    if (!op_app || !merge_op(w, op_app, To, init)) return nullptr;

    auto global_ty    = w.annex<gpu::GlobalM>();
    auto merge        = w.mut_con(Defs{w.sigma({global_ty, To, To}), w.cn({global_ty, To})})->set("mergeGlobal");
    auto [mm, ma, mb] = merge->var(2, 0)->projs<3>();
    merge->app(true, merge->var(2, 1), Defs{mm, w.app(op_app->callee(), Defs{ma, mb})});
    return merge;
}

struct SimtReducePlan {
    nat_t OutN, RedK, NT;
    Vector<nat_t> red_dims;
    Lam* merge;

    Grid grid() const { return {OutN, NT, OutN}; }
};

/// Whether every input that depends on the last reduction loop reads the next element when it steps, and one does.
bool reads_rows(World& w, const btensor::MapRedPost& mr, nat_t rn) {
    auto nis = Lit::isa(mr.nis);
    if (!nis || *nis == 0) return false;
    Vector<nat_t> ext(rn);
    for (nat_t d = 0; d != rn; ++d) {
        auto e = Lit::isa(mr.Sr->proj(rn, d));
        if (!e || *e == 0 || (d + 1 == rn && *e < 2)) return false;
        ext[d] = *e;
    }
    auto domain = w.arr(w.lit_nat(rn), w.annex<affine::Index>());
    auto vars   = w.mut_lam(domain, domain)->var()->projs(rn);
    auto lin    = AffLin(vars, ext);
    auto args   = DefVec(rn, [&](size_t d) { return ext[d] > 1 ? vars[d] : w.call<affine::lit>(w.lit_nat_0()); });
    auto last   = rn - 1;
    bool any    = false;
    for (nat_t k = 0; k != *nis; ++k) {
        auto r = Lit::isa(mr.Ris->proj(*nis, k));
        if (!r || *r == 0) return false;
        auto off = lin.flat(w.app(mr.maps->proj(*nis, k), w.tuple(args)), *r, mr.Sis->proj(*nis, k));
        if (!off) return false;
        for (auto [a, _] : off->terms)
            if (a != last && lin.mentions(a, last)) return false;
        auto step = off->coef(last);
        if (step != 0 && step != 1) return false;
        any |= step == 1;
    }
    return any;
}

std::optional<SimtReducePlan> plan_simt_reduction(World& w,
                                                  const btensor::MapRedPost& mr,
                                                  nat_t ro,
                                                  nat_t rr,
                                                  const Vector<nat_t>& out_dims,
                                                  Lam* global_comb) {
    if (!w.driver().arg_nat("gpu", "pe-simt").value_or(1)) return std::nullopt;
    if (rr == 0) return std::nullopt;
    if (mr.To == w.type_nat() || mr.To->isa<Sigma>() || mr.To->isa<Arr>()) return std::nullopt;

    auto bytes_lit = Lit::isa<nat_t>(w.app(w.annex(core::trait::size), mr.To));
    if (!bytes_lit || (*bytes_lit != 1 && *bytes_lit != 2 && *bytes_lit != 4 && *bytes_lit != 8)) return std::nullopt;

    auto rn = ro + rr;
    Vector<nat_t> red_dims(rr);
    nat_t RedK = 1;
    for (nat_t j = 0; j != rr; ++j) {
        auto l = Lit::isa<nat_t>(mr.Sr->proj(rn, ro + j));
        if (!l || *l == 0) return std::nullopt;
        red_dims[j] = *l;
        RedK *= *l;
    }

    nat_t nt_override = w.driver().arg_nat("gpu", "reduce-nt").value_or(0);
    if (nt_override == 0 && RedK < 32) return std::nullopt;

    auto merge = extract_merge_fn(w, global_comb, mr.To, mr.init);
    if (!merge) return std::nullopt;

    nat_t OutN = 1;
    for (auto d : out_dims)
        OutN *= d;
    // Enough cells fill the device with one thread each, and a block per cell only adds its overhead.
    // A thread that reads a long row of its own does not coalesce, though, so then a warp per cell does.
    // Against a thread per cell on H200, rows of 128 take 0.6x the time, of 512 0.3x, of 4096 0.03x, and of 40 4.5x.
    bool many = OutN >= w.driver().arg_nat("gpu", "reduce-cells").value_or(8192);
    if (nt_override == 0 && many && (RedK < 128 || !reads_rows(w, mr, rn))) return std::nullopt;

    nat_t NT = nt_override;
    if (NT == 0 && many) NT = 32;
    if (NT == 0) {
        nat_t max_nt = OutN <= 16 ? 512 : 256;
        NT           = 32;
        while (NT * 2 <= max_nt && NT * 2 <= RedK)
            NT *= 2;
    }

    return SimtReducePlan{OutN, RedK, NT, std::move(red_dims), merge};
}

/// Builds a warp-shuffled parallel reduction kernel via `gpu.simt_reduce_kernel`.
Lam* build_simt_reduce_kernel(World& w,
                              const SimtReducePlan& plan,
                              const Def* Ro,
                              const Vector<nat_t>& out_dims,
                              const Def* Sr,
                              const Def* So,
                              const Mapped& ins,
                              const Def* To,
                              const Def* map_out,
                              const Def* init,
                              Lam* global_comb,
                              const Mapped& post_ins,
                              Lam* global_post,
                              const Def* out_dptr,
                              const Grid& grid) {
    auto nis        = ins.n();
    auto nps        = post_ins.n();
    auto ro         = out_dims.size();
    auto rr         = plan.red_dims.size();
    auto nloops_nat = ro + rr;
    auto n          = w.lit_nat(nloops_nat);

    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = ins.dptrs[i]->type();
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("mapReduceSimtReduceKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    DefVec k_dptrs(nis);
    for (size_t i = 0; i != nis; ++i)
        k_dptrs[i] = k_args->proj(nis + nps + 1, i);
    DefVec k_post_dptrs(nps);
    for (size_t j = 0; j != nps; ++j)
        k_post_dptrs[j] = k_args->proj(nis + nps + 1, nis + j);
    auto k_out_dptr = k_args->proj(nis + nps + 1, nis + nps);

    auto step_elem = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, To}, w.sigma({global_ty, To}))->set("stepElem");
    auto [sm, sout_nat, sred_nat, sacc] = step_elem->vars<4>();
    auto [om, ocoords]                  = unflatten_index(w, w.call<core::bitcast>(i64_ty, sout_nat), out_dims, sm);
    auto [rm, rcoords] = unflatten_index(w, w.call<core::bitcast>(i64_ty, sred_nat), plan.red_dims, om);
    DefVec iters_v     = ocoords;
    iters_v.insert(iters_v.end(), rcoords.begin(), rcoords.end());
    auto iters = w.tuple(iters_v);

    auto cur = rm;
    DefVec input_elems(nis);
    for (size_t i = 0; i != nis; ++i) {
        auto [mc_mem, coords]
            = btensor::op_affine_map(ins.maps[i], ins.rs[i], n, Sr, ins.ss[i], iters, cur)->projs<2>();
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{mc_mem, mem::op_lea_tuple(k_dptrs[i], *Shape(coords).fold(ins.ss[i]))})
                  ->projs<2>();
        cur            = rd_mem;
        input_elems[i] = rd_val;
    }
    auto comb_res = w.app(cps::op_cps2ds_dep(global_comb), w.tuple({cur, sacc, w.tuple(input_elems)}));
    step_elem->set(true, comb_res);

    auto write_out            = w.mut_lam(Defs{global_ty, nat_ty, To}, global_ty)->set("writeOut");
    auto [wm, wout_nat, wval] = write_out->vars<3>();
    auto [wom, wocoords]      = unflatten_index(w, w.call<core::bitcast>(i64_ty, wout_nat), out_dims, wm);
    DefVec wb_idx             = wocoords;
    for (size_t j = 0; j != rr; ++j)
        wb_idx.push_back(w.call(core::conv::u, Sr->proj(nloops_nat, ro + j), w.lit_i64(0)));
    auto [wc_mem, write_coords] = btensor::op_affine_map(map_out, Ro, n, Sr, So, w.tuple(wb_idx), wom)->projs<2>();

    auto pcur = wc_mem;
    DefVec post_elems(nps);
    for (size_t j = 0; j != nps; ++j) {
        auto [pc_mem, pcoords]
            = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], write_coords, pcur)
                  ->projs<2>();
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pc_mem, mem::op_lea_tuple(k_post_dptrs[j], *Shape(pcoords).fold(post_ins.ss[j]))})
                  ->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }
    auto [post_mem, elem_post]
        = w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wval, w.tuple(post_elems)}))->projs<2>();
    auto stored
        = w.call<mem::store>(Defs{post_mem, mem::op_lea_tuple(k_out_dptr, *Shape(write_coords).fold(So)), elem_post});
    write_out->set(true, stored);

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);

    const Def* red                = w.annex<gpu::simt_reduce_kernel>();
    red                           = w.app(red, To);
    red                           = w.app(red, {w.lit_nat(plan.OutN), w.lit_nat(plan.RedK), w.lit_nat(plan.NT)});
    red                           = w.app(red, {init, plan.merge});
    red                           = w.app(red, {step_elem, write_out});
    auto [fin_global, fin_shared] = w.app(red, {k_global, k_shared, group_nat, item_nat})->projs<2>();

    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

/// Whether input @p i of @p reader reads, at each point of its loops @p ext, the cell that @p row writes for that
/// point's row.
/// The first loops of both are the row's, and @p row may lack the last loop or reduce it.
bool reads_at_row(World& w,
                  const btensor::MapRedPost& reader,
                  nat_t i,
                  const btensor::MapRedPost& row,
                  const Vector<nat_t>& ext) {
    auto nis = Lit::as<nat_t>(reader.nis);
    auto r   = Lit::isa(reader.Ris->proj(nis, i));
    auto n   = Lit::as<nat_t>(reader.Rn);
    auto np  = Lit::as<nat_t>(row.Rn);
    if (!r || std::ranges::contains(ext, nat_t(0))) return false;
    auto domain = w.arr(w.lit_nat(n), w.annex<affine::Index>());
    auto vars   = w.mut_lam(domain, domain)->var()->projs(n);
    auto lin    = AffLin(vars, ext);
    auto zero   = w.call<affine::lit>(w.lit_nat_0());
    auto arg    = [&](size_t d) { return d < n && ext[d] > 1 ? vars[d] : zero; };
    auto at     = lin.flat(w.app(reader.maps->proj(nis, i), w.tuple(DefVec(n, arg))), *r, reader.Sis->proj(nis, i));
    auto cell   = lin.flat(w.app(row.map_out, w.tuple(DefVec(np, arg))), Lit::as<nat_t>(row.Ro), row.So);
    return at && cell && at->c == cell->c && at->terms == cell->terms;
}

/// Where an input of a row kernel's map-reduce comes from: a kernel argument or the value of an earlier reduction.
struct RowSrc {
    bool folded;
    size_t idx;
};

/// One map-reduce of a row kernel with its combiner, merge and epilogue in `gpu.GlobalM`.
struct RowStage {
    btensor::MapRedPost mr;
    Vector<RowSrc> srcs;
    Vector<size_t> post_srcs;
    Lam* comb;
    Lam* merge;
    Lam* post;
};

/// The elements of a row that a work-item reads from kernel argument `slot` through `map`, loaded once.
struct RowCache {
    size_t slot;
    const Def* map;
    const Def* vals;
};

/// The row kernel's view of the loops and memory while it builds a stage.
struct RowCtx {
    World& w;
    const Def* args;
    nat_t nargs;
    nat_t full;
    DefVec rcoords;
    nat_t Cols;
    Vector<RowCache> caches;

    /// The loop indices of cell @p k of the row.
    std::pair<const Def*, const Def*> at(const Def* k, const Def* mem) const {
        auto [m, kc] = unflatten_index(w, w.call<core::bitcast>(w.type_i64(), k), {Cols}, mem);
        auto iters   = rcoords;
        iters.emplace_back(kc[0]);
        return {m, w.tuple(iters)};
    }

    const RowCache* cache(size_t slot, const Def* map) const {
        for (const auto& c : caches)
            if (c.slot == slot && (c.map == map || Check::test_alpha(c.map, map))) return &c;
        return nullptr;
    }

    /// Input @p i of @p st at @p iters.
    std::pair<const Def*, const Def*> load(const RowStage& st, size_t i, const Def* iters, const Def* mem) const {
        auto nis = st.srcs.size();
        auto ri = st.mr.Ris->proj(nis, i), si = st.mr.Sis->proj(nis, i);
        auto [mc_mem, coords]
            = btensor::op_affine_map(st.mr.maps->proj(nis, i), ri, st.mr.Rn, st.mr.Sr, si, iters, mem)->projs<2>();
        auto ptr = args->proj(nargs, st.srcs[i].idx);
        auto ld  = w.call<mem::load>(Defs{mc_mem, mem::op_lea_tuple(ptr, *Shape(coords).fold(si))});
        return {ld->proj(2, 0), ld->proj(2, 1)};
    }

    /// The inputs of @p st at cell @p k of step @p s: a reduced value of @p vals, a cached element, or a load.
    std::pair<const Def*, DefVec>
    inputs(const RowStage& st, Defs vals, const Def* k, const Def* s, const Def* mem) const {
        auto nis        = st.srcs.size();
        auto [m, iters] = at(k, mem);
        DefVec elems(nis);
        for (size_t i = 0; i != nis; ++i) {
            if (st.srcs[i].folded) {
                elems[i] = vals[st.srcs[i].idx];
            } else if (auto c = cache(st.srcs[i].idx, st.mr.maps->proj(nis, i))) {
                elems[i] = w.extract(c->vals, w.call<core::idx>(core::Mode::nuw, w.lit_nat(full), s));
            } else {
                auto [lm, v] = load(st, i, iters, m);
                m            = lm;
                elems[i]     = v;
            }
        }
        return {m, elems};
    }
};

/// Builds a kernel in which @p NT work-items own a row: they compute the row reductions and maps @p reds in turn, each
/// work-item keeping every result, and then the cells of @p cells, which read those results instead of their buffers.
/// A row whose inputs fit into registers is loaded once.
/// The last kernel argument is the output.
Lam* build_row_kernel(World& w,
                      const Vector<RowStage>& reds,
                      const RowStage& cells,
                      const Vector<nat_t>& row_dims,
                      nat_t Cols,
                      nat_t NT,
                      nat_t RPG,
                      Defs arg_tys,
                      const Grid& grid) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("mapReduceRowKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();

    nat_t Rows = 1;
    for (auto d : row_dims)
        Rows *= d;

    auto row_fn = w.mut_lam(Defs{global_ty, shared_ty, nat_ty, nat_ty}, w.sigma({global_ty, shared_ty}))->set("row");
    auto [rm, rs, row, lane] = row_fn->vars<4>();
    auto [gm, rcoords]       = unflatten_index(w, w.call<core::bitcast>(w.type_i64(), row), row_dims, rm);
    auto ctx                 = RowCtx{w, k_args, arg_tys.size(), Cols / NT, rcoords, Cols, {}};

    nat_t budget = Cols % NT == 0 && ctx.full <= 32 ? w.driver().arg_nat("gpu", "row-regs").value_or(64) : 0;
    auto stages  = Vector<const RowStage*>();
    for (const auto& red : reds)
        stages.emplace_back(&red);
    stages.emplace_back(&cells);
    for (auto st : stages) {
        auto nis = st->srcs.size();
        for (size_t i = 0; i != nis; ++i) {
            auto map = st->mr.maps->proj(nis, i);
            if (st->srcs[i].folded || ctx.cache(st->srcs[i].idx, map) || budget < ctx.full) continue;
            budget -= ctx.full;
            auto T           = st->mr.Tis->proj(nis, i);
            auto load        = w.mut_lam(Defs{global_ty, nat_ty}, w.sigma({global_ty, T}))->set("rowLoad");
            auto [lm, k]     = load->vars<2>();
            auto [im, iters] = ctx.at(k, lm);
            auto [ldm, v]    = ctx.load(*st, i, iters, im);
            load->set(true, w.tuple({ldm, v}));
            auto rl = w.app(w.app(w.app(w.annex<gpu::simt_row_load>(), T), {w.lit_nat(ctx.full), w.lit_nat(NT)}), load);
            auto [g, vals] = w.app(rl, {gm, lane})->projs<2>();
            gm             = g;
            ctx.caches.emplace_back(RowCache{st->srcs[i].idx, map, vals});
        }
    }

    const Def* sm = rs;
    DefVec vals;
    for (const auto& st : reds) {
        if (!st.merge) {
            auto elems     = DefVec(st.srcs.size(), [&](size_t i) { return vals[st.srcs[i].idx]; });
            auto [am, acc] = w.app(cps::op_cps2ds_dep(st.comb), w.tuple({gm, st.mr.init, w.tuple(elems)}))->projs<2>();
            auto [pm, pv]  = w.app(cps::op_cps2ds_dep(st.post), w.tuple({am, acc, w.tuple(Defs{})}))->projs<2>();
            gm             = pm;
            vals.emplace_back(pv);
            continue;
        }
        auto To   = st.mr.To;
        auto step = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, To}, w.sigma({global_ty, To}))->set("rowStep");
        auto [sm0, k, s, acc] = step->vars<4>();
        auto [lm, elems]      = ctx.inputs(st, vals, k, s, sm0);
        step->set(true, w.app(cps::op_cps2ds_dep(st.comb), w.tuple({lm, acc, w.tuple(elems)})));
        const Def* red   = w.app(w.annex<gpu::simt_row_reduce>(), To);
        red              = w.app(red, {w.lit_nat(Cols), w.lit_nat(NT)});
        red              = w.app(red, {st.mr.init, st.merge});
        red              = w.app(red, step);
        auto [g2, s2, v] = w.app(red, {gm, sm, lane})->projs<3>();
        auto [g3, pv]    = w.app(cps::op_cps2ds_dep(st.post), w.tuple({g2, v, w.tuple(Defs{})}))->projs<2>();
        gm               = g3;
        sm               = s2;
        vals.emplace_back(pv);
    }

    const auto& mr     = cells.mr;
    auto nps           = Lit::as<nat_t>(mr.nps);
    auto cell          = w.mut_lam(Defs{global_ty, nat_ty, nat_ty}, global_ty)->set("rowCell");
    auto [cm, k, s]    = cell->vars<3>();
    auto [lm, elems]   = ctx.inputs(cells, vals, k, s, cm);
    auto iters         = ctx.at(k, lm).second;
    auto [am, acc]     = w.app(cps::op_cps2ds_dep(cells.comb), w.tuple({lm, mr.init, w.tuple(elems)}))->projs<2>();
    auto [wm, wcoords] = btensor::op_affine_map(mr.map_out, mr.Ro, mr.Rn, mr.Sr, mr.So, iters, am)->projs<2>();
    auto pcur          = wm;
    DefVec post_elems(nps);
    for (nat_t j = 0; j != nps; ++j) {
        auto rp = mr.Rps->proj(nps, j), sp = mr.Sps->proj(nps, j);
        auto [pc_mem, pcoords]
            = btensor::op_affine_map(mr.post_maps->proj(nps, j), rp, mr.Ro, mr.So, sp, wcoords, pcur)->projs<2>();
        auto ptr = k_args->proj(ctx.nargs, cells.post_srcs[j]);
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pc_mem, mem::op_lea_tuple(ptr, *Shape(pcoords).fold(sp))})->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }
    auto [pm, out] = w.app(cps::op_cps2ds_dep(cells.post), w.tuple({pcur, acc, w.tuple(post_elems)}))->projs<2>();
    auto out_ptr   = k_args->proj(ctx.nargs, ctx.nargs - 1);
    cell->set(true, w.call<mem::store>(Defs{pm, mem::op_lea_tuple(out_ptr, *Shape(wcoords).fold(mr.So)), out}));

    auto map      = w.app(w.app(w.annex<gpu::simt_row_cells>(), {w.lit_nat(Cols), w.lit_nat(NT)}), cell);
    auto [g4, s4] = w.app(map, {gm, sm, lane})->projs<2>();
    row_fn->set(true, w.tuple({g4, s4}));

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);
    auto rows      = w.app(w.app(w.annex<gpu::simt_rows>(), {w.lit_nat(Rows), w.lit_nat(NT), w.lit_nat(RPG)}), row_fn);
    auto [fg, fs]  = w.app(rows, {k_global, k_shared, group_nat, item_nat})->projs<2>();
    kernel->app(true, k_ret, Defs{fg, fs, k_const, k_local});
    return kernel;
}

/// Whether @p map of rank @p r over the loops @p ext gives the loops @p tail as its last coordinates and its other
/// coordinates independently of the loops @p free.
bool map_shape(World& w,
               const Def* map,
               nat_t r,
               const Vector<nat_t>& ext,
               const Vector<nat_t>& tail,
               const Vector<nat_t>& free) {
    auto n = ext.size();
    if (tail.size() > r || std::ranges::contains(ext, nat_t(0))) return false;
    auto lead   = r - tail.size();
    auto domain = w.arr(w.lit_nat(n), w.annex<affine::Index>());
    auto vars   = w.mut_lam(domain, domain)->var()->projs(n);
    auto lin    = AffLin(vars, ext);
    auto args   = DefVec(n, [&](size_t d) { return ext[d] > 1 ? vars[d] : w.call<affine::lit>(w.lit_nat_0()); });
    auto c      = w.app(map, w.tuple(args));
    for (nat_t d = 0; d != r; ++d) {
        auto v = lin.val(c->proj(r, d));
        if (!v) return false;
        if (d >= lead) {
            auto want = lin.val(args[tail[d - lead]]);
            if (v->s.c != want->s.c || v->s.terms != want->s.terms) return false;
        } else {
            for (auto [a, _] : v->s.terms)
                for (auto f : free)
                    if (lin.mentions(a, f)) return false;
        }
    }
    return true;
}

/// The value @p comb returns, if it returns its memory unchanged.
const Def* comb_value(Lam* comb) {
    auto body = comb->body()->isa<App>();
    if (!body || body->callee() != comb->var(2, 1)) return nullptr;
    auto [m, acc, ins] = comb->var(2, 0)->projs<3>();
    auto [rm, rv]      = body->arg()->projs<2>();
    return rm == m ? rv : nullptr;
}

/// A buffer that the row operations of a softmax read through a map.
struct RowIn {
    const Def* buf;
    const Def* map;
};

/// A stage of a softmax over the scores `g`: `max (acc, g)`, `acc + exp (g - m)`, or `exp (g - m) / l`.
enum class SoftmaxStage { Max, Sum, Cells };

/// The score `g` that the stage @p stage computes in @p comb over the canonical inputs that @p gl binds, where input
/// `i` of @p comb is canonical input `idx[i]`, the maxima if `-1` or the sums if `-2`; also the exponential's callee.
const Def* softmax_score(Lam* comb, SoftmaxStage stage, const Vector<int>& idx, Lam* gl, nat_t ncanon, const Def*& ex) {
    auto& w = comb->world();
    auto v  = comb_value(comb);
    if (!v) return nullptr;
    auto acc   = comb->var(2, 0)->proj(3, 1);
    auto ins   = comb->var(2, 0)->proj(3, 2);
    auto nis   = idx.size();
    auto input = [&](int role) -> const Def* {
        for (size_t i = 0; i != nis; ++i)
            if (idx[i] == role) return ins->proj(nis, i);
        return nullptr;
    };
    // `exp (g - m)` ↦ `g`.
    auto shifted = [&](const Def* e) -> const Def* {
        auto ax = Axm::isa<math::exp>(e);
        if (!ax || ax.id() != math::exp::exp) return nullptr;
        auto sub = Axm::isa<math::arith>(ax->arg());
        if (!sub || sub.id() != math::arith::sub) return nullptr;
        auto [g, m] = sub->args<2>();
        if (m != input(-1)) return nullptr;
        ex = ax->callee();
        return g;
    };

    const Def* g = nullptr;
    if (stage == SoftmaxStage::Max) {
        auto mx = Axm::isa<math::extrema>(v);
        if (!mx || (mx.id() != math::extrema::fmax && mx.id() != math::extrema::ieee754max)) return nullptr;
        auto [a, b] = mx->args<2>();
        g           = a == acc ? b : b == acc ? a : nullptr;
    } else if (stage == SoftmaxStage::Sum) {
        auto add = Axm::isa<math::arith>(v);
        if (!add || add.id() != math::arith::add) return nullptr;
        auto [a, b] = add->args<2>();
        g           = a == acc ? shifted(b) : b == acc ? shifted(a) : nullptr;
    } else {
        auto div = Axm::isa<math::arith>(v);
        if (!div || div.id() != math::arith::div) return nullptr;
        auto [e, l] = div->args<2>();
        g           = l == input(-2) ? shifted(e) : nullptr;
    }
    if (!g) return nullptr;

    auto var          = comb->var();
    auto [ms, r]      = var->type()->projs<2>();
    auto [mt, at, it] = ms->projs<3>();
    DefVec canon(nis, [&](size_t i) { return idx[i] < 0 ? w.bot(it->proj(nis, i)) : gl->var(ncanon, idx[i]); });
    auto sub  = w.tuple({w.tuple({w.bot(mt), w.bot(at), nis == 1 ? canon[0] : w.tuple(canon)}), w.bot(r)});
    auto gc   = VarRewriter(var->as<Var>(), sub).rewrite(g);
    auto seen = DefSet();
    if (reads_other(gc, gl->var(), seen)) return nullptr;
    return gc;
}

/// The pieces of a softmax attention, in the world of its operations.
struct AttnParts {
    btensor::MapRedPost qk, max, sum, cells, pv;
    Vector<RowIn> canon;     ///< The inputs of the row operations except their own results, each once.
    Vector<Vector<int>> idx; ///< Per row operation (max, sum, cells), the canonical input of each of its inputs.
    size_t s_at;             ///< The canonical input that is `Q · Kᵀ`.
};

/// The pieces of @p qk, @p max, @p sum, @p cells and @p pv, with the inputs of the row operations except their own
/// results each once, if they read `qk`'s result through one map.
std::optional<AttnParts> attn_parts(const App* qk, const App* max, const App* sum, const App* cells, const App* pv) {
    auto of    = [](const App* op) { return btensor::MapRedPost::of_btensor(op->callee()->as<App>()); };
    auto parts = AttnParts{of(qk), of(max), of(sum), of(cells), of(pv), {}, {}, 0};
    auto s     = qk->proj(2, 1);
    bool has_s = false;
    for (auto [op, mr] : {std::pair{max, &parts.max}, {sum, &parts.sum}, {cells, &parts.cells}}) {
        auto nis = Lit::as<nat_t>(mr->nis);
        auto& ix = parts.idx.emplace_back();
        for (nat_t i = 0; i != nis; ++i) {
            auto buf = op->arg(4, 2)->proj(nis, i);
            auto map = mr->maps->proj(nis, i);
            if (buf == max->proj(2, 1) || buf == sum->proj(2, 1)) {
                ix.emplace_back(buf == max->proj(2, 1) ? -1 : -2);
                continue;
            }
            auto at = std::ranges::find_if(parts.canon, [&](const RowIn& c) {
                return c.buf == buf && (c.map == map || Check::test_alpha(c.map, map));
            });
            auto c  = size_t(at - parts.canon.begin());
            if (buf == s && at == parts.canon.end() && has_s) return {};
            if (buf == s) has_s = true, parts.s_at = c;
            ix.emplace_back(int(c));
            if (at == parts.canon.end()) parts.canon.emplace_back(RowIn{buf, map});
        }
    }
    if (!has_s) return {};
    return parts;
}

/// The score function of the softmax @p parts over its canonical inputs, built in the world of @p combs (the rebuilt
/// combiners of max, sum and cells), and the exponential's callee, if all three stages compute the same score.
std::optional<std::pair<Lam*, const Def*>> softmax_fn(World& w, const AttnParts& parts, std::array<Lam*, 3> combs) {
    auto n     = parts.canon.size();
    auto f32   = parts.cells.To;
    auto nis   = Lit::as<nat_t>(parts.cells.nis);
    auto types = DefVec(n);
    for (size_t i = 0; i != nis; ++i)
        if (auto c = parts.idx[2][i]; c >= 0) types[c] = parts.cells.Tis->proj(nis, i);
    for (auto [k, mr] : {std::pair{0, &parts.max}, {1, &parts.sum}}) {
        auto onis = Lit::as<nat_t>(mr->nis);
        for (size_t i = 0; i != onis; ++i)
            if (auto c = parts.idx[k][i]; c >= 0 && !types[c]) types[c] = mr->Tis->proj(onis, i);
    }
    auto gl       = w.mut_lam(w.sigma(types), f32)->set("score");
    const Def* ex = nullptr;
    const Def* g  = nullptr;
    auto stages   = std::array{SoftmaxStage::Max, SoftmaxStage::Sum, SoftmaxStage::Cells};
    for (size_t k = 0; k != 3; ++k) {
        auto gk = softmax_score(combs[k], stages[k], parts.idx[k], gl, n, ex);
        if (!gk || (g && gk != g)) return {};
        g = gk;
    }
    if (!ex) return {};
    gl->set(true, g);
    return std::pair{gl, ex};
}

/// An operand of an attention kernel, addressed at `(batch, x, y)`: `Q` at (i, d), `K` at (j, d), `V` at (j, n), an
/// input of the scores at (i, j), and the output and its post's inputs at (i, n).
struct AttnOpnd {
    enum Kind { Q, K, V, Canon, QkPost, Out, PvPost } kind;
    size_t idx = 0;
};

/// A map from the loops of an operation to the coordinates of one of its buffers.
struct AttnMap {
    const Def *map, *r, *n, *s_in, *s_out;
};

/// Where the operands of an attention kernel sit: each is read through a chain of maps from the loops of `P · V`.
struct AttnMaps {
    const AttnParts& p;
    Vector<nat_t> batch_dims;
    nat_t Lq, Lk, D, Dv;

    nat_t ro1() const { return Lit::as<nat_t>(p.qk.Ro); }

    static AttnMap in(const btensor::MapRedPost& mr, nat_t slot) {
        auto nis = Lit::as<nat_t>(mr.nis);
        return {mr.maps->proj(nis, slot), mr.Ris->proj(nis, slot), mr.Rn, mr.Sr, mr.Sis->proj(nis, slot)};
    }
    static AttnMap post(const btensor::MapRedPost& mr, nat_t j) {
        auto nps = Lit::as<nat_t>(mr.nps);
        return {mr.post_maps->proj(nps, j), mr.Rps->proj(nps, j), mr.Ro, mr.So, mr.Sps->proj(nps, j)};
    }

    /// The map through which the softmax's operations read canonical input @p c.
    AttnMap canon(size_t c) const {
        for (auto [k, op] : {std::pair{0, &p.max}, {1, &p.sum}, {2, &p.cells}})
            if (auto it = std::ranges::find(p.idx[k], int(c)); it != p.idx[k].end())
                return in(*op, nat_t(it - p.idx[k].begin()));
        std::unreachable();
    }

    /// The maps that lead from `P · V`'s loops at `(batch, i, n, k)` to @p o; the second element tells which loops of
    /// the first map x and y are, and whether `Q · Kᵀ`'s reduction loop `d` is appended before the last map.
    struct Chain {
        Vector<AttnMap> maps;
        int x, y; ///< 0 = i, 1 = n, 2 = k, 3 = d
    };
    Chain chain(AttnOpnd o) const {
        auto row    = in(p.pv, 0);
        auto scores = canon(p.s_at);
        switch (o.kind) {
            case AttnOpnd::Q: return {{row, scores, in(p.qk, 0)}, 0, 3};
            case AttnOpnd::K: return {{row, scores, in(p.qk, 1)}, 2, 3};
            case AttnOpnd::V: return {{in(p.pv, 1)}, 2, 1};
            case AttnOpnd::Canon: return {{row, canon(o.idx)}, 0, 2};
            case AttnOpnd::QkPost: return {{row, scores, post(p.qk, o.idx)}, 0, 2};
            case AttnOpnd::Out: return {{}, 0, 1};
            case AttnOpnd::PvPost: return {{post(p.pv, o.idx)}, 0, 1};
        }
        std::unreachable();
    }

    std::pair<nat_t, const Def*> shape(AttnOpnd o) const {
        auto c = chain(o);
        if (c.maps.empty()) return {batch_dims.size() + 2, p.pv.So};
        return {Lit::as<nat_t>(c.maps.back().r), c.maps.back().s_out};
    }

    nat_t extent(int loop) const { return loop == 0 ? Lq : loop == 1 ? Dv : loop == 2 ? Lk : D; }

    /// The strides of @p o along x and y, if its offset is `base (batch) + x · sx + y · sy` and below `2^31`.
    std::optional<std::pair<s64, s64>> strides(World& w, AttnOpnd o) const {
        auto c   = chain(o);
        auto nb  = batch_dims.size();
        nat_t ex = extent(c.x), ey = extent(c.y);
        auto exts = batch_dims;
        exts.insert(exts.end(), {ex, ey});
        auto domain      = w.arr(w.lit_nat(nb + 2), w.annex<affine::Index>());
        auto vars        = w.mut_lam(domain, domain)->var()->projs(nb + 2);
        auto lin         = AffLin(vars, exts);
        auto zero        = w.call<affine::lit>(w.lit_nat_0());
        auto arg         = [&](size_t i) { return exts[i] > 1 ? vars[i] : zero; };
        const Def* lp[4] = {zero, zero, zero, zero};
        lp[c.x]          = arg(nb);
        lp[c.y]          = arg(nb + 1);
        auto coord       = DefVec(nb, arg);
        coord.insert(coord.end(), {lp[0], lp[1]});
        if (o.kind != AttnOpnd::Out && o.kind != AttnOpnd::PvPost) coord.emplace_back(lp[2]);
        for (size_t m = 0; m != c.maps.size(); ++m) {
            // `Q · Kᵀ` reads its inputs at the scores' coordinates and `d`.
            if (m == 2 && (o.kind == AttnOpnd::Q || o.kind == AttnOpnd::K)) coord.emplace_back(lp[3]);
            auto r  = Lit::as<nat_t>(c.maps[m].r);
            auto at = w.app(c.maps[m].map, w.tuple(coord));
            coord   = DefVec(r, [&](size_t d) { return at->proj(r, d); });
        }
        auto [r, shape] = this->shape(o);
        auto off        = lin.flat(w.tuple(coord), r, shape);
        if (!off) return {};
        for (auto [a, _] : off->terms)
            if (a >= nb + 2 && (lin.mentions(a, nb) || lin.mentions(a, nb + 1))) return {};
        s64 sx = ex > 1 ? off->coef(nb) : 0, sy = ey > 1 ? off->coef(nb + 1) : 0;
        if (sx < 0 || sy < 0 || lin.range(*off).second >= (s64(1) << 31)) return {};
        return std::pair{sx, sy};
    }

    /// The flat offset of @p o at `(batch, 0, 0)` in the kernel, as a `Nat`.
    std::pair<const Def*, const Def*> base(World& w, AttnOpnd o, const Def* mem, const Def* batch) const {
        auto i64_ty  = w.type_i64();
        auto [m, bc] = unflatten_index(w, w.call<core::bitcast>(i64_ty, batch), batch_dims, mem);
        auto c       = chain(o);
        auto coords  = bc;
        bool out     = o.kind == AttnOpnd::Out || o.kind == AttnOpnd::PvPost;
        coords.emplace_back(w.lit_idx(Lq, 0));
        coords.emplace_back(w.lit_idx(Dv, 0));
        if (!out) coords.emplace_back(w.lit_idx(Lk, 0));
        const Def* tuple = w.tuple(coords);
        for (size_t k = 0; k != c.maps.size(); ++k) {
            if (k == 2 && (o.kind == AttnOpnd::Q || o.kind == AttnOpnd::K)) {
                auto r  = ro1();
                auto it = DefVec(tuple->projs(r));
                it.emplace_back(w.lit_idx(D, 0));
                tuple = w.tuple(it);
            }
            auto& mp      = c.maps[k];
            auto [m2, at] = btensor::op_affine_map(mp.map, mp.r, mp.n, mp.s_in, mp.s_out, tuple, m)->projs<2>();
            m             = m2;
            tuple         = at;
        }
        auto [r, shape] = this->shape(o);
        const Def* off  = w.lit_nat_0();
        for (nat_t d = 0; d != r; ++d)
            off = w.call(core::nat::add, Defs{w.call(core::nat::mul, Defs{off, shape->proj(r, d)}),
                                              w.call<core::idx2nat>(tuple->proj(r, d))});
        return {m, off};
    }
};

/// The value that fills @p buf, if a `buffer.lit` made it.
const Def* buffer_lit(const Def* buf) {
    auto ex  = buf->isa<Extract>();
    auto lit = ex ? Axm::isa<buffer::lit>(ex->tuple()) : nullptr;
    return lit ? lit->arg(2, 1) : nullptr;
}

/// The operands of the attention @p p that its kernel reads or writes.
Vector<AttnOpnd> attn_opnds(const AttnParts& p) {
    auto opnds = Vector<AttnOpnd>{{AttnOpnd::Q}, {AttnOpnd::K}, {AttnOpnd::V}, {AttnOpnd::Out}};
    for (size_t c = 0; c != p.canon.size(); ++c)
        if (c != p.s_at) opnds.emplace_back(AttnOpnd{AttnOpnd::Canon, c});
    for (nat_t k = 0, n = Lit::as<nat_t>(p.qk.nps); k != n; ++k)
        opnds.emplace_back(AttnOpnd{AttnOpnd::QkPost, k});
    for (nat_t k = 0, n = Lit::as<nat_t>(p.pv.nps); k != n; ++k)
        opnds.emplace_back(AttnOpnd{AttnOpnd::PvPost, k});
    return opnds;
}

AttnMaps attn_maps(const AttnParts& p) {
    auto ext
        = [](const btensor::MapRedPost& mr, nat_t d) { return Lit::as<nat_t>(mr.Sr->proj(Lit::as<nat_t>(mr.Rn), d)); };
    auto ro2 = Lit::as<nat_t>(p.pv.Ro);
    return AttnMaps{p,
                    Vector<nat_t>(ro2 - 2, [&](size_t d) { return ext(p.pv, d); }),
                    ext(p.pv, ro2 - 2),
                    ext(p.pv, ro2),
                    ext(p.qk, Lit::as<nat_t>(p.qk.Ro)),
                    ext(p.pv, ro2 - 1)};
}

/// Builds the kernel of a softmax attention over `tc_attn_kernel`, whose operand @p o is kernel argument `slot (o)` at
/// the strides `strides (o)`, or the constant `value (o)` if not null; the last kernel argument is the output.
/// @p order is what both contractions permit, as `reduce_order` says.
Lam* build_attn_kernel(World& w,
                       const AttnMaps& am,
                       const std::function<size_t(AttnOpnd)>& slot,
                       const std::function<std::pair<s64, s64>(AttnOpnd)>& strides,
                       const std::function<const Def*(AttnOpnd)>& value,
                       Lam* qk_post,
                       Lam* pv_post,
                       Lam* score_fn,
                       const Def* ex,
                       nat_t BM,
                       nat_t BN,
                       nat_t Stages,
                       nat_t order,
                       Defs arg_tys,
                       const Grid& grid) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();
    auto i32_ty    = w.type_i32();
    auto global_as = w.annex<gpu::addr_space_global>();
    auto& p        = am.p;
    auto f32       = p.cells.To;
    auto gptr_ty   = w.app(w.annex<gpu::GlobalPtr>(), f32);
    auto nargs     = arg_tys.size();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set(w.driver().arg_nat("gpu", "aam").value_or(0) != 0 ? "attnAamKernel" : "attnTcKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();
    auto i32 = [&](const Def* nat_val) {
        return w.call(core::conv::u, w.lit_nat(nat_t(1) << 32), w.call<core::bitcast>(i64_ty, nat_val));
    };
    auto mul32
        = [&](const Def* a, s64 s) { return w.call(core::wrap::mul, core::Mode::nsuw, Defs{a, w.lit(i32_ty, s)}); };
    auto add32 = [&](const Def* a, const Def* b) { return w.call(core::wrap::add, core::Mode::nsuw, Defs{a, b}); };

    // The pointer to operand @p o at (batch, x, y); its base does not depend on the kernel's loops, so it is hoisted.
    auto ptr = [&](AttnOpnd o, const Def* mem, const Def* batch, const Def* x, const Def* y) {
        auto [m, base] = am.base(w, o, mem, batch);
        auto [sx, sy]  = strides(o);
        auto T         = Axm::as<mem::Ptr>(arg_tys[slot(o)])->args<2>()[0];
        while (auto arr = T->isa<Arr>())
            T = arr->body();
        auto flat_ty = w.call<mem::Ptr>(Defs{w.arr(w.lit_nat(nat_t(1) << 32), T), global_as});
        auto flat    = w.call<core::bitcast>(flat_ty, k_args->proj(nargs, slot(o)));
        auto off     = add32(i32(base), add32(mul32(i32(x), sx), mul32(i32(y), sy)));
        return std::pair{m, mem::op_lea(flat, off)};
    };
    auto load = [&](AttnOpnd o, const Def* mem, const Def* batch, const Def* x, const Def* y) {
        if (auto v = value(o)) return std::pair{mem, v};
        auto [m, pt] = ptr(o, mem, batch, x, y);
        auto [lm, v] = w.call<mem::load>(Defs{m, pt})->projs<2>();
        return std::pair{lm, v};
    };
    auto ptr_lam = [&](AttnOpnd::Kind kind, const char* name) {
        auto lam = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty}, w.sigma({global_ty, gptr_ty}))->set(name);
        auto [m, batch, x, y] = lam->vars<4>();
        auto [m2, pt]         = ptr(AttnOpnd{kind}, m, batch, x, y);
        lam->set(true, w.tuple({m2, pt}));
        return lam;
    };
    auto ptr_q = ptr_lam(AttnOpnd::Q, "ptrQ");
    auto ptr_k = ptr_lam(AttnOpnd::K, "ptrK");
    auto ptr_v = ptr_lam(AttnOpnd::V, "ptrV");

    auto score = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, f32}, w.sigma({global_ty, f32}))->set("score");
    {
        auto [m, batch, i, j, acc] = score->vars<5>();
        const Def* mem             = m;
        auto nps                   = Lit::as<nat_t>(p.qk.nps);
        DefVec pe(nps);
        for (nat_t k = 0; k != nps; ++k)
            std::tie(mem, pe[k]) = load(AttnOpnd{AttnOpnd::QkPost, k}, mem, batch, i, j);
        auto [sm, s] = w.app(cps::op_cps2ds_dep(qk_post), w.tuple({mem, acc, w.tuple(pe)}))->projs<2>();
        mem          = sm;
        DefVec vals(p.canon.size());
        for (size_t c = 0; c != p.canon.size(); ++c)
            if (c == p.s_at)
                vals[c] = s;
            else
                std::tie(mem, vals[c]) = load(AttnOpnd{AttnOpnd::Canon, c}, mem, batch, i, j);
        score->set(true, w.tuple({mem, w.app(score_fn, w.tuple(vals))}));
    }

    auto exl = w.mut_lam(f32, f32)->set("ex");
    exl->set(true, w.app(ex, exl->var()));

    auto write = w.mut_lam(Defs{global_ty, nat_ty, nat_ty, nat_ty, w.arr(2, f32)}, global_ty)->set("writeO2");
    {
        auto [m, batch, i, n, v2] = write->vars<5>();
        auto nps                  = Lit::as<nat_t>(p.pv.nps);
        if (nps == 0 && is_identity_post(pv_post, 0)) {
            auto [pm, pt] = ptr(AttnOpnd{AttnOpnd::Out}, m, batch, i, n);
            write->set(true, w.app(w.app(w.annex<gpu::vstore2>(), {f32, global_as}), {pm, pt, v2}));
        } else {
            const Def* mem = m;
            DefVec os(2);
            for (nat_t e = 0; e != 2; ++e) {
                auto ne = e == 0 ? n : w.call(core::nat::add, Defs{n, w.lit_nat_1()});
                DefVec pe(nps);
                for (nat_t k = 0; k != nps; ++k)
                    std::tie(mem, pe[k]) = load(AttnOpnd{AttnOpnd::PvPost, k}, mem, batch, i, ne);
                auto [om, o]
                    = w.app(cps::op_cps2ds_dep(pv_post), w.tuple({mem, v2->proj(2, e), w.tuple(pe)}))->projs<2>();
                mem = om, os[e] = o;
            }
            auto [pm, pt] = ptr(AttnOpnd{AttnOpnd::Out}, mem, batch, i, n);
            write->set(true, w.app(w.app(w.annex<gpu::vstore2>(), {post_out_type(pv_post), global_as}),
                                   {pm, pt, w.tuple(os)}));
        }
    }

    nat_t B = 1;
    for (auto d : am.batch_dims)
        B *= d;
    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);
    const Def* tc  = nullptr;
    if (w.driver().arg_nat("gpu", "aam").value_or(0) != 0) {
        // The loops are `(b, q, v | t, d)`: the batch as one loop, queries, value columns, keys and the query-key
        // dimension.
        // Slot 3 is the scores, which the tree produces from the queries and keys.
        auto three  = w.lit_nat(3);
        auto four   = w.lit_nat(4);
        auto five   = w.lit_nat(5);
        auto Sr5    = w.tuple({w.lit_nat(B), w.lit_nat(am.Lq), w.lit_nat(am.Dv), w.lit_nat(am.Lk), w.lit_nat(am.D)});
        auto at_ty  = w.arr(5, nat_ty);
        auto ptr_at = [&](Lam* ptr, nat_t r, nat_t c, const char* name) {
            auto lam = w.mut_lam(Defs{global_ty, at_ty}, w.sigma({global_ty, gptr_ty}))->set(name);
            auto at  = lam->var(2, 1);
            return lam->set(true, w.app(ptr, {lam->var(2, 0), at->proj(5, 0), at->proj(5, r), at->proj(5, c)}));
        };
        auto score_at = w.mut_lam(Defs{global_ty, at_ty, f32}, w.sigma({global_ty, f32}))->set("scoreAt");
        auto s_at     = score_at->var(3, 1);
        score_at->set(true, w.app(score, {score_at->var(3, 0), s_at->proj(5, 0), s_at->proj(5, 1), s_at->proj(5, 3),
                                          score_at->var(3, 2)}));
        auto write_at = w.mut_lam(Defs{global_ty, w.arr(3, nat_ty), w.arr(2, f32)}, global_ty)->set("writeAt");
        auto o_at     = write_at->var(3, 1);
        write_at->set(true, w.app(write, {write_at->var(3, 0), o_at->proj(3, 0), o_at->proj(3, 1), o_at->proj(3, 2),
                                          write_at->var(3, 2)}));
        auto pack_ty = w.sigma({w.pi(Defs{global_ty, at_ty}, w.sigma({global_ty, nat_ty})),
                                w.pi(Defs{global_ty, nat_ty, at_ty}, w.sigma({global_ty, gptr_ty}))});
        auto ptr_ty  = w.pi(Defs{global_ty, at_ty}, w.sigma({global_ty, gptr_ty}));
        auto outer   = w.tuple({w.lit_nat(1), three, three, w.lit_nat(1)});
        auto inner   = w.tuple({four, four, w.lit_nat(2), three});
        auto tree    = w.app(w.annex<gpu::aam_attn_tree>(), {w.lit_nat(BM), w.lit_nat(BN), w.lit_nat(Stages)});
        auto slots   = w.app(w.annex<gpu::aam_attn_slots>(), w.lit_tt());
        auto cert    = w.app(w.app(w.app(w.app(w.annex<gpu::aam_cert>(), {four, five}),
                                         {Sr5, outer, inner, core::op(core::trait::size, f32), w.lit_ff(),
                                          w.lit_nat(order), w.lit_nat_0()}),
                                   slots),
                             tree);
        auto mask    = w.app(w.app(w.app(w.annex<gpu::aam_check>(), {four, five}), three), cert);
        w.log().i("gpu.aam certificate of the attention over {}: {}, rules broken: {}", Sr5, cert, mask);
        if (auto broken = Lit::isa<nat_t>(mask); broken && *broken != 0)
            cert->blame("gpu.aam_check rejects the certificate of the attention over {}: rules {}", Sr5, *broken)
                .bail();
        auto round = w.mut_lam(f32, f32)->set("roundTf32");
        round->set(true, w.app(w.annex<gpu::round_tf32>(), round->var()));
        auto red = w.driver().arg_nat("gpu", "aam-test-red").value_or(0) != 0
                     ? w.app(w.annex<gpu::aam_red_argmax>(), w.tuple())
                     : w.app(w.annex<gpu::aam_red_softmax>(), exl);
        tc       = w.app(w.annex<gpu::aam_run>(), {four, f32, three, five});
        tc       = w.app(tc, {Sr5, w.lit_nat(1), w.lit_nat_0(), w.lit_ff(), w.lit_nat(order)});
        tc       = w.app(tc, {w.annex<gpu::wgmma_tf32>(), w.annex<gpu::mma_m16n8k8_tf32>()});
        tc = w.app(tc, {w.bot(w.arr(4, w.call<mem::Ptr>(Defs{w.arr(16, i64_ty), global_as}))),
                        w.tuple({ptr_at(ptr_q, 1, 4, "ptrQAt"), ptr_at(ptr_k, 3, 4, "ptrKAt"),
                                 ptr_at(ptr_v, 3, 2, "ptrVAt"), w.bot(ptr_ty)}),
                        w.bot(w.arr(4, pack_ty)), outer, inner, round, write_at, w.lit_nat_0(), aam_no_write(w, 3, 4),
                        aam_no_write(w, 3, 8)});
        tc = w.app(tc, {slots, score_at, red});
        tc = run_tree(w, four, five, tc, 2, tree);
    } else {
        tc = w.annex<gpu::tc_attn_kernel>();
        tc = w.app(tc, {w.lit_nat(B), w.lit_nat(am.Lq), w.lit_nat(am.Lk), w.lit_nat(am.D), w.lit_nat(am.Dv),
                        w.lit_nat(BM), w.lit_nat(BN), w.lit_nat(Stages)});
        tc = w.app(tc, {ptr_q, ptr_k, ptr_v, score, exl, write});
    }
    auto [fg, fs] = w.app(tc, {k_global, k_shared, group_nat, item_nat})->projs<2>();
    kernel->app(true, k_ret, Defs{fg, fs, k_const, k_local});
    return kernel;
}

/// The continuation of a launch: copies @p out_dptr to @p host_buf if @p download, frees @p frees and returns.
Lam* build_teardown(World& w,
                    const Def* rsT,
                    Defs frees,
                    const Def* out_dptr,
                    bool download,
                    const Def* host_buf,
                    const Def* cont) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto mem_ty    = w.call<mem::M>(0);

    auto after_launch              = w.mut_con(Defs{mem_ty, global_ty, const_ty})->set("afterLaunch");
    auto [mem, global, post_const] = after_launch->vars<3>();

    if (download) {
        auto copy_back = w.app(w.app(w.annex<gpu::buf_copy_to_host>(), rsT), {mem, global, out_dptr, host_buf});
        mem            = copy_back->proj(2, 0);
        global         = copy_back->proj(2, 1);
    }
    for (auto dptr : frees)
        global = w.call(gpu::free::block, Defs{global, dptr});

    auto final_mem = w.app(w.annex<gpu::auto_deinit>(), Defs{mem, global, post_const});
    after_launch->app(true, cont, Defs{final_mem, host_buf});
    return after_launch;
}

/// One work-item per cell of the output: the cell of the input it maps to, or @p value outside of it.
Lam* build_pad_kernel(World& w,
                      const Vector<nat_t>& out_dims,
                      const Def* s_in,
                      const Def* s_out,
                      const Def* lo,
                      bool replicate,
                      const Def* value,
                      const Def* in_ty,
                      const Def* out_ty,
                      const Grid& grid) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma({in_ty, out_ty}), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("padKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, _, k_args, k_ret] = kernel->vars<9>();
    auto [k_in, k_out]                                                               = k_args->projs<2>();

    auto group_i64 = grid.n_groups == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), group_id);
    auto item_i64  = grid.n_items == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), item_id);
    auto flat
        = w.call(core::wrap::add, core::Mode::none,
                 Defs{w.call(core::wrap::mul, core::Mode::none, Defs{group_i64, w.lit_i64(grid.n_items)}), item_i64});

    auto in_range     = w.call(core::icmp::ul, Defs{flat, w.lit_i64(grid.total)});
    auto early_return = w.mut_con(w.sigma(Defs{}))->set("outOfRange");
    early_return->app(true, k_ret, Defs{k_global, k_shared, k_const, k_local});
    auto body = w.mut_con(w.sigma(Defs{}))->set("inRange");
    kernel->branch(true, in_range, body, early_return);

    auto [mem, cell]     = unflatten_index(w, flat, out_dims, k_global);
    auto iters           = DefVec(cell.size(), [&](size_t d) { return w.call(core::conv::u, w.lit_nat_0(), cell[d]); });
    auto [coords, valid] = btensor::pad_coords(iters, lo, s_in, replicate);
    auto [rd_mem, elem]
        = w.call<mem::load>(Defs{mem, mem::op_lea_tuple(k_in, *Shape(w, coords).fold(s_in))})->projs<2>();
    if (valid) elem = w.select(valid, elem, value);
    auto wr_mem = w.call<mem::store>(Defs{rd_mem, mem::op_lea_tuple(k_out, *Shape(w, cell).fold(s_out)), elem});
    body->app(true, k_ret, Defs{wr_mem, k_shared, k_const, k_local});
    return kernel;
}

/// One work-item per cell of the output: the cell of the input that owns it along @p ax.
Lam* build_concat_kernel(World& w,
                         const Vector<nat_t>& out_dims,
                         const Def* Sis,
                         const Def* s_out,
                         const fe::Vector<u64>& exts,
                         nat_t ax,
                         Defs dptr_tys,
                         const Grid& grid) {
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nis       = exts.size();
    auto rank      = out_dims.size();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(dptr_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("concatKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, _, k_args, k_ret] = kernel->vars<9>();
    auto dptrs                                                                       = k_args->projs(nis + 1);

    auto group_i64 = grid.n_groups == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), group_id);
    auto item_i64  = grid.n_items == 1 ? w.lit_i64(0) : w.call(core::conv::u, w.lit_nat_0(), item_id);
    auto flat
        = w.call(core::wrap::add, core::Mode::none,
                 Defs{w.call(core::wrap::mul, core::Mode::none, Defs{group_i64, w.lit_i64(grid.n_items)}), item_i64});

    auto in_range     = w.call(core::icmp::ul, Defs{flat, w.lit_i64(grid.total)});
    auto early_return = w.mut_con(w.sigma(Defs{}))->set("outOfRange");
    early_return->app(true, k_ret, Defs{k_global, k_shared, k_const, k_local});
    auto body = w.mut_con(w.sigma(Defs{}))->set("inRange");
    kernel->branch(true, in_range, body, early_return);

    auto [mem, cell] = unflatten_index(w, flat, out_dims, k_global);
    auto iters       = DefVec(cell.size(), [&](size_t d) { return w.call(core::conv::u, w.lit_nat_0(), cell[d]); });
    auto read        = [&](u64 i, const Def* ax_idx) {
        auto s_in   = Sis->proj(nis, i);
        auto coords = DefVec(
            rank, [&](size_t d) { return w.call(core::conv::u, s_in->proj(rank, d), d == ax ? ax_idx : iters[d]); });
        auto [rd_mem, elem]
            = w.call<mem::load>(Defs{mem, mem::op_lea_tuple(dptrs[i], *Shape(w, coords).fold(s_in))})->projs<2>();
        mem = rd_mem;
        return elem;
    };
    auto elem   = btensor::concat_select(iters[ax], exts, read);
    auto wr_mem = w.call<mem::store>(Defs{mem, mem::op_lea_tuple(dptrs[nis], *Shape(w, cell).fold(s_out)), elem});
    body->app(true, k_ret, Defs{wr_mem, k_shared, k_const, k_local});
    return kernel;
}

/// The work-group tiles of a work-item per cell: the innermost loops whole as long as @p items work-items take them.
struct CellTiles {
    Vector<nat_t> tiles;
    Grid grid;
};

CellTiles cell_tiles(const Vector<nat_t>& out_dims, nat_t items) {
    auto ro = out_dims.size();
    CellTiles res{Vector<nat_t>(ro), Grid{1, 1, 1}};
    for (size_t d = ro; d-- != 0;) {
        auto t       = std::max<nat_t>(std::min(out_dims[d], items / res.grid.n_items), 1);
        res.tiles[d] = t;
        res.grid.n_items *= t;
        res.grid.n_groups *= (out_dims[d] + t - 1) / t;
        res.grid.total *= out_dims[d];
    }
    return res;
}

/// The coordinates of cell @p flat of a row-major space of shape @p dims.
DefVec unflatten(World& w, const Vector<nat_t>& dims, const Def* flat) {
    auto res     = DefVec(dims.size());
    nat_t stride = 1;
    for (size_t d = dims.size(); d-- != 0; stride *= dims[d]) {
        auto q = stride == 1 ? flat : w.call(core::nat::div, Defs{flat, w.lit_nat(stride)});
        res[d] = d == 0 ? q : w.call(core::nat::rem, Defs{q, w.lit_nat(dims[d])});
    }
    return res;
}

/// Builds a SIMT kernel that runs `gpu.simt_cell_tree` through `gpu.simt_run` over the one loop of the cells of an
/// output of shape @p s_out, the last of its arguments @p arg_tys: @p read yields a cell's element from the memory,
/// the arguments and the cell's coordinates as `I64`.
Lam* build_cell_kernel(World& w,
                       const char* name,
                       const Vector<nat_t>& out_dims,
                       const Grid& grid,
                       const Def* s_out,
                       const Def* T,
                       Defs arg_tys,
                       auto read) {
    auto ro        = out_dims.size();
    auto n         = w.lit_nat_1();
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto i64_ty    = w.type_i64();
    auto coords_ty = w.type_nat();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set(name);
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, _, k_args, k_ret] = kernel->vars<9>();
    auto args                                                                        = k_args->projs(arg_tys.size());

    auto rd       = w.mut_lam(Defs{global_ty, coords_ty}, w.sigma({global_ty, T}))->set("readAt");
    auto [rm, rx] = rd->vars<2>();
    auto rc       = unflatten(w, out_dims, rx);
    auto iters    = DefVec(ro, [&](size_t d) { return w.call<core::bitcast>(i64_ty, rc[d]); });
    auto [m, e]   = read(rm, args, iters);
    rd->set(true, w.tuple({m, e}));

    auto wr           = w.mut_lam(Defs{global_ty, coords_ty, T}, global_ty)->set("writeAt");
    auto [wm, wo, wv] = wr->vars<3>();
    auto wc           = unflatten(w, out_dims, wo);
    auto cell         = DefVec(
        ro, [&](size_t d) { return w.call(core::conv::u, s_out->proj(ro, d), w.call<core::bitcast>(i64_ty, wc[d])); });
    wr->set(true, w.call<mem::store>(Defs{wm, mem::op_lea_tuple(args.back(), *Shape(w, cell).fold(s_out)), wv}));

    auto arr4 = w.arr(4, T);
    auto take = w.app(w.annex<gpu::simt_take>(), T);
    auto tree = w.app(w.app(w.app(w.annex<gpu::simt_cell_tree>(), w.lit_nat_1()), {n, n}),
                      {w.lit_nat(grid.n_items), w.lit_nat_1()});

    const Def* run = w.annex<gpu::simt_run>();
    run            = w.app(run, {w.lit_nat_1(), T, n, n, T});
    run = w.app(run, {w.lit_nat(grid.total), w.lit_nat(w.driver().arg_nat("gpu", "pad").value_or(1)), w.lit_nat_1(),
                      w.lit_ff()});
    run = w.app(run, {take, w.bot(T), take});
    run = w.app(run, {rd, w.bot(w.pi(Defs{global_ty, coords_ty}, w.sigma({global_ty, arr4}))), w.lit_ff(), w.lit_tt(),
                      w.lit_nat_0(), wr, wr, w.bot(w.pi(Defs{global_ty, coords_ty, arr4}, global_ty)), w.lit_ff(),
                      w.lit_ff(), w.lit_nat_0()});
    run = w.app(run, tree);
    auto group_nat                = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat                 = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);
    auto [fin_global, fin_shared] = w.app(run, {k_global, k_shared, group_nat, item_nat})->projs<2>();
    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

/// `gpu.launch` of @p kernel with @p args on a grid of @p n_groups by @p n_items.
const Def* launch_kernel(World& w, Lam* kernel, Defs args, nat_t n_groups, nat_t n_items) {
    DefVec arg_tys(args.size(), [&](size_t i) { return args[i]->type(); });
    auto launch = w.app(w.annex<gpu::launch>(), Defs{w.lit_nat(args.size()), w.tuple(arg_tys)});
    launch      = w.app(
        launch, Defs{w.lit_nat(n_groups), w.lit_nat(n_items), w.annex<gpu::default_stream>(), w.lit_ff(), w.tuple()});
    launch = w.app(launch, kernel);
    return w.app(launch, args);
}

} // namespace

/// The destination buffer of a map-reduce, a pad or a concat.
static const Def* kernel_dst(const App* app) { return app->arg(Axm::isa<btensor::concat>(app) ? 3 : 4, 1); }

void LowerMapReduce::start() {
    if (auto names = arg_value(old_world().driver().args("gpu"), "resident"))
        for (auto prefix : std::views::split(*names, ','))
            if (!prefix.empty()) resident_.emplace_back(std::string_view(prefix));
    DefSet seen;
    auto has_gpu_init
        = std::ranges::any_of(old_world().externals().muts(), [&](auto def) { return contains_gpu_init(def, seen); });
    if (has_gpu_init) {
        log().w("not lowering any map-reduce operations to GPU: the program already contains an explicit `gpu.init`");
        return;
    }
    Super::start();
}

std::string_view LowerMapReduce::keeps_on_host(const App* app) {
    auto shape_known = [](const Def* shape, nat_t rank, nat_t n) {
        nat_t total = 1;
        for (nat_t d = 0; d != n; ++d) {
            auto l = Lit::isa<nat_t>(shape->proj(rank, d));
            if (!l) return "doesn't have a lowering-time known output (grid) shape";
            total *= *l;
        }
        return total == 0 ? "has a zero-sized output, skipping GPU lowering" : "";
    };
    // A kernel runs on the device with nothing but its arguments, so it cannot read a variable of the host loops
    // around it.
    auto captures = "depends on values of the host that a GPU kernel cannot capture";

    if (Axm::isa<btensor::pad>(app)) {
        auto [Tr, s_in, params, s_out] = app->callee()->as<App>()->uncurry_args<4>();
        auto rank                      = Lit::isa<nat_t>(Tr->proj(2, 1));
        if (!rank || !Lit::isa(params->proj(3, 0))) return "doesn't have a lowering-time known rank or mode";
        if (auto why = std::string_view(shape_known(s_out, *rank, *rank)); !why.empty()) return why;
        return app->callee()->is_closed() && app->arg(4, 3)->is_closed() ? "" : captures;
    }

    if (Axm::isa<btensor::concat>(app)) {
        auto [TnisR, ax, Sis, s_out] = app->callee()->as<App>()->uncurry_args<4>();
        auto nis = Lit::isa<nat_t>(TnisR->proj(3, 1)), rank = Lit::isa<nat_t>(TnisR->proj(3, 2));
        auto axis = Lit::isa<nat_t>(ax);
        if (!nis || !rank || !axis || !btensor::concat_extents(Sis, *nis, *rank, *axis))
            return "doesn't have a lowering-time known rank, axis or extent along it";
        if (auto why = std::string_view(shape_known(s_out, *rank, *rank)); !why.empty()) return why;
        return app->callee()->is_closed() ? "" : captures;
    }

    auto mr    = btensor::MapRedPost::of_btensor(app->callee()->as<App>());
    auto ranks = mr.ranks();
    if (!ranks) return "doesn't have lowering-time known rank counts (nis/nps/Ro/Rn)";
    if (!Check::test_alpha(mr.init_type, mr.To))
        return "seeds its cells from memory, which the GPU lowering does not support";
    if (auto why = std::string_view(shape_known(mr.Sr, ranks->nloops(), ranks->ro)); !why.empty()) return why;
    if (!mr.comb->isa_mut<Lam>() || !mr.post->isa_mut<Lam>())
        return "doesn't have a lowering-time known combiner/epilogue";
    return app->callee()->is_closed() ? "" : captures;
}

static bool holds_buf(const Def* type) {
    if (Axm::isa<buffer::Buf>(type)) return true;
    if (auto sigma = type->isa<Sigma>()) return std::ranges::any_of(sigma->ops(), holds_buf);
    if (auto arr = type->isa<Arr>()) return holds_buf(arr->body());
    return false;
}

void LowerMapReduce::escape(const Def* def) {
    auto type = def->type();
    if (!type) return;
    if (Axm::isa<buffer::Buf>(type))
        uses_[def].opaque = true;
    else if (def->isa<Tuple>() || def->isa<Pack>())
        for (auto op : def->ops())
            escape(op);
    else if (auto n = Lit::isa(def->arity()); n && *n > 1 && holds_buf(type))
        for (nat_t i = 0; i != *n; ++i)
            escape(def->proj(*n, i));
}

LowerMapReduce::Pos LowerMapReduce::position(const App* op) {
    auto path = fe::Vector<const App*>();
    auto base = Pos{op, 0};
    for (auto cur = op; cur;) {
        if (auto i = pos_.find(cur); i != pos_.end()) {
            base = i->second;
            break;
        }
        auto mem = mem::mem_def(cur->arg());
        if (!mem) {
            base = pos_[cur] = Pos{cur, 0};
            break;
        }
        path.emplace_back(cur);
        // Two operations on one memory are no chain: neither is known to run before the other.
        if (auto [i, ins] = next_.emplace(mem, cur); !ins && i->second != cur) forked_.emplace(mem);
        auto ex = mem->isa<Extract>();
        cur     = ex ? ex->tuple()->isa<App>() : mem->isa<App>();
        if (!cur) base = Pos{mem, 0};
    }
    for (auto p : path | std::views::reverse)
        pos_[p] = base = Pos{base.root, base.depth + 1};
    return base;
}

bool LowerMapReduce::analyze() {
    auto defs = DefVec();
    auto seen = DefSet();
    auto todo = DefVec();
    for (auto mut : old_world().externals().muts())
        todo.emplace_back(mut);
    while (!todo.empty()) {
        auto def = todo.back();
        todo.pop_back();
        if (!seen.emplace(def).second) continue;
        defs.emplace_back(def);
        for (auto dep : def->deps())
            todo.emplace_back(dep);
    }

    // The operand tuples of the operations below, which use their buffers in a known way.
    auto known = DefSet();
    for (auto def : defs) {
        auto app = def->isa<App>();
        if (!app) continue;
        auto ins = DefVec();
        if (Axm::isa<btensor::map_reduce_post>(app)) {
            auto ranks = btensor::MapRedPost::of_btensor(app->callee()->as<App>()).ranks();
            if (!ranks) continue;
            auto [_, dst, is, ps] = app->args<4>();
            for (auto tuple : {is, ps})
                if (tuple->isa<Tuple>() || tuple->isa<Pack>()) known.emplace(tuple);
            for (auto in : is->projs(ranks->nis))
                ins.emplace_back(in);
            for (auto in : ps->projs(ranks->nps))
                ins.emplace_back(in);
        } else if (Axm::isa<btensor::pad>(app)) {
            ins.emplace_back(app->arg(4, 2));
        } else if (Axm::isa<btensor::concat>(app)) {
            auto nis = Lit::isa<nat_t>(app->callee()->as<App>()->uncurry_args<4>()[0]->proj(3, 1));
            if (!nis) continue;
            auto is = app->arg(3, 2);
            if (is->isa<Tuple>() || is->isa<Pack>()) known.emplace(is);
            for (auto in : is->projs(*nis))
                ins.emplace_back(in);
        } else {
            continue;
        }
        known.emplace(app);
        known.emplace(app->arg());
        uses_[kernel_dst(app)].writers.emplace_back(app);
        bool device = keeps_on_host(app).empty();
        if (device) kernels_.emplace(app);
        for (auto in : ins)
            if (device)
                uses_[in].kernels.emplace_back(app);
            else
                uses_[in].host = true;
    }

    for (auto def : defs) {
        if (known.contains(def) || def->isa<Var>()) continue;
        // Projecting a buffer out of a value does not use the buffer.
        if (auto ex = def->isa<Extract>(); ex && !ex->tuple()->isa<Tuple>() && !ex->tuple()->isa<Pack>()) continue;
        for (auto op : def->ops())
            if (op) escape(op);
    }

    for (auto kernel : kernels_)
        position(kernel->as<App>());
    auto forked = DefSet();
    for (auto mem : forked_)
        forked.emplace(pos_.at(next_.at(mem)).root);

    // A kernel's destination that nothing else mentions cannot be read or written behind the kernel's back.
    auto fresh = [&](const App* kernel) -> const App* {
        auto dst   = kernel_dst(kernel)->isa<Extract>();
        auto alloc = dst ? Axm::isa<buffer::alloc>(dst->tuple()) : nullptr;
        auto uses  = alloc ? fe::lookup(uses_, dst) : nullptr;
        bool sole  = uses && uses->writers.size() == 1 && uses->kernels.empty() && !uses->host && !uses->opaque;
        return sole ? dst->tuple()->as<App>() : nullptr;
    };

    for (const auto& [buf, uses] : uses_) {
        if (uses.kernels.empty() || uses.opaque || !uses.writers.empty()) continue;
        auto ex = buf->isa<Extract>();
        auto producer
            = ex && Lit::isa(ex->index()) == 1 && kernels_.contains(ex->tuple()) ? ex->tuple()->as<App>() : nullptr;
        // A parameter of a closed function has no other name within it.
        auto var = Var::isa_tproj(buf).first;
        if (producer ? !fresh(producer) : !var || !var->binder()->is_closed()) continue;

        auto last  = uses.kernels.front();
        auto where = position(last);
        auto chain = !forked.contains(where.root) && (!producer || position(producer).root == where.root);
        for (auto kernel : uses.kernels) {
            auto pos = position(kernel);
            chain &= pos.root == where.root;
            if (pos.depth > where.depth) last = kernel, where = pos;
        }
        if (chain) last_[buf] = last;
    }

    for (auto def : kernels_) {
        auto kernel = def->as<App>();
        auto res    = kernel->proj(2, 1);
        auto alloc  = fresh(kernel);
        auto uses   = fe::lookup(uses_, res);
        bool host   = uses
                   && (uses->host || uses->opaque || !uses->writers.empty()
                       || (!uses->kernels.empty() && !last_.contains(res)));
        if (alloc && !host)
            unallocated_.emplace(alloc);
        else
            download_.emplace(kernel);
    }
    log().i("{} kernels: {} copy their result to the host, {} buffers stay on the device", kernels_.size(),
            download_.size(), last_.size());
    fold_rows();
    fold_attn();
    return false;
}

void LowerMapReduce::fold_rows() {
    auto& w = old_world();
    if (!w.driver().arg_nat("gpu", "rows").value_or(1)) return;
    auto map_reduce = [](const Def* def) {
        auto app = def->isa<App>();
        return app && Axm::isa<btensor::map_reduce_post>(app) ? app : nullptr;
    };

    for (auto def : kernels_) {
        auto cells = map_reduce(def);
        if (!cells) continue;
        auto mr = btensor::MapRedPost::of_btensor(cells->callee()->as<App>());
        auto rk = *mr.ranks();
        if (rk.rr != 0 || rk.ro == 0) continue;
        auto ext = Vector<nat_t>(rk.ro, [&](size_t d) { return Lit::as<nat_t>(mr.Sr->proj(rk.ro, d)); });
        if (ext.back() < 32) continue;
        auto where = position(cells);
        auto bufs  = DefSet();
        for (auto in : cells->arg(4, 2)->projs(rk.nis))
            bufs.emplace(in);
        for (auto in : cells->arg(4, 3)->projs(rk.nps))
            bufs.emplace(in);

        // A reduction over the last loop of the same loops, or a map over the rows alone.
        auto per_row = [&](const App* red) {
            auto rm = btensor::MapRedPost::of_btensor(red->callee()->as<App>());
            auto rr = rm.ranks();
            if (!rr || rr->rr > 1 || rr->ro + 1 != rk.ro || rr->nps != 0) return false;
            for (nat_t d = 0, n = rr->nloops(); d != n; ++d)
                if (Lit::isa<nat_t>(rm.Sr->proj(n, d)) != ext[d]) return false;
            if (rm.To == w.type_nat() || rm.To->isa<Sigma>() || rm.To->isa<Arr>()) return false;
            auto bytes = Lit::isa<nat_t>(w.app(w.annex(core::trait::size), rm.To));
            if (!bytes || (*bytes != 1 && *bytes != 2 && *bytes != 4 && *bytes != 8)) return false;
            auto comb = rebuild_lam_global_mem(rm.comb->as_mut<Lam>(), rm.To, w.sym("combGlobal"));
            if (rr->rr == 1 && !extract_merge_fn(w, comb, rm.To, rm.init)) return false;
            auto dst = kernel_dst(red)->isa<Extract>();
            if (!dst || !unallocated_.contains(dst->tuple()) || download_.contains(red)) return false;
            auto pos = position(red);
            if (pos.root != where.root || pos.depth >= where.depth) return false;
            return std::ranges::none_of(red->arg(4, 2)->projs(rr->nis), [&](const Def* in) {
                auto uses = fe::lookup(uses_, in);
                return uses && !uses->writers.empty();
            });
        };

        auto group = DefSet();
        auto todo  = DefVec(cells->arg(4, 2)->projs(rk.nis));
        while (!todo.empty()) {
            auto buf = todo.back();
            todo.pop_back();
            auto ex  = buf->isa<Extract>();
            auto red = ex && Lit::isa(ex->index()) == 1 && kernels_.contains(ex->tuple()) ? map_reduce(ex->tuple())
                                                                                          : nullptr;
            if (!red || group.contains(red) || !per_row(red)) continue;
            group.emplace(red);
            auto nis = Lit::as<nat_t>(btensor::MapRedPost::of_btensor(red->callee()->as<App>()).nis);
            for (auto in : red->arg(4, 2)->projs(nis))
                todo.emplace_back(in);
        }

        // Drop a member that a kernel outside the group reads, or that a member reads elsewhere than at its row, until
        // none is left to drop; an input from outside the group must be the cells' own, and a map reads none.
        for (bool changed = true; changed;) {
            changed = false;
            for (auto red : DefVec(group.begin(), group.end())) {
                auto res  = red->as<App>()->proj(2, 1);
                auto uses = fe::lookup(uses_, res);
                auto rm   = btensor::MapRedPost::of_btensor(red->as<App>()->callee()->as<App>());
                bool ok   = uses && !uses->host && !uses->opaque && uses->writers.empty();
                for (auto reader : ok ? uses->kernels : fe::Vector<const App*>()) {
                    if (reader != cells && !group.contains(reader)) ok = false;
                    if (!ok) break;
                    auto km  = btensor::MapRedPost::of_btensor(reader->callee()->as<App>());
                    auto kr  = *km.ranks();
                    auto ins = reader->arg(4, 2)->projs(kr.nis);
                    for (nat_t i = 0; i != kr.nis && ok; ++i)
                        if (ins[i] == res) ok = reads_at_row(w, km, i, rm, ext);
                    for (auto in : reader->arg(4, 3)->projs(kr.nps))
                        ok &= in != res;
                }
                auto nis = Lit::as<nat_t>(rm.nis);
                bool map = rm.Ro == rm.Rn;
                for (auto in : red->as<App>()->arg(4, 2)->projs(nis)) {
                    auto ex    = in->isa<Extract>();
                    bool inner = ex && Lit::isa(ex->index()) == 1 && group.contains(ex->tuple());
                    ok &= inner || (!map && bufs.contains(in));
                }
                if (!ok) group.erase(red), changed = true;
            }
        }
        if (group.empty()) continue;

        auto reds = fe::Vector<const App*>();
        for (auto red : group)
            reds.emplace_back(red->as<App>());
        std::ranges::sort(reds, [&](const App* a, const App* b) { return position(a).depth < position(b).depth; });
        for (auto red : reds)
            folded_.emplace(red);
        rows_[cells] = std::move(reds);
    }
}

bool LowerMapReduce::resident(const Def* buf) const {
    auto var = Var::isa_tproj(buf).first;
    if (!var || !var->binder()->is_external()) return false;
    // A short Sym holds its characters itself.
    auto sym = buf->sym();
    return std::ranges::any_of(resident_, [&](const std::string& prefix) { return sym.view().starts_with(prefix); });
}

LowerMapReduce::Site LowerMapReduce::enter(const App* app, const Def* mem, Defs bufs, const Def* out_ty) {
    auto& w        = new_world();
    auto site      = Site{};
    auto [m, g, c] = w.app(w.annex<gpu::auto_init>(), mem)->projs<3>();
    auto global_as = w.annex<gpu::addr_space_global>();
    auto freed     = DefSet();
    for (auto buf : bufs) {
        auto host      = rewrite(buf);
        auto [r, s, T] = Axm::as<buffer::Buf>(host->type())->args<3>();
        auto last      = last_.find(buf);
        auto mirror    = last == last_.end() ? mirrors_.end() : mirrors_.find(buf);
        auto dptr      = mirror == mirrors_.end() ? nullptr : mirror->second;
        bool kept      = resident(buf);
        if (kept) {
            auto copy = w.app(w.app(w.annex<gpu::buf_resident>(), {r, s, T}), {m, g, host});
            m         = copy->proj(3, 0);
            g         = copy->proj(3, 1);
            dptr      = copy->proj(3, 2);
        } else if (!dptr) {
            auto copy = w.app(w.app(w.annex<gpu::buf_alloc_copy>(), {r, s, T}), {m, g, host});
            m         = copy->proj(3, 0);
            g         = copy->proj(3, 1);
            dptr      = copy->proj(3, 2);
            if (last != last_.end()) mirrors_[buf] = dptr;
        }
        auto ptr_ty = w.call<mem::Ptr>(Defs{w.arr(s, T), global_as});
        site.dptrs.emplace_back(dptr->type() == ptr_ty ? dptr : w.call<core::bitcast>(ptr_ty, dptr));
        site.owns.emplace_back(!kept && (last == last_.end() || (last->second == app && freed.emplace(buf).second)));
    }

    auto [g2, out] = w.app(w.app(w.annex<gpu::alloc>(gpu::alloc::block), out_ty), g)->projs<2>();
    auto res       = app->proj(2, 1);
    auto stays     = last_.contains(res);
    if (stays) mirrors_[res] = out;
    site.dptrs.emplace_back(out);
    site.owns.emplace_back(!stays);
    site.mem      = w.app(w.annex<gpu::auto_deinit>(), Defs{m, g2, c});
    site.download = download_.contains(app);
    return site;
}

const Def* LowerMapReduce::rewrite_imm_App(const App* app) {
    if (folded_.contains(app)) {
        auto& w = new_world();
        return w.tuple({rewrite(app->arg(4, 0)), w.bot(rewrite(app->type())->proj(2, 1))});
    }
    if (rows_.contains(app)) return lower_rows(app);
    if (attn_.contains(app)) return lower_attn(app);
    if (Axm::isa<btensor::map_reduce_post>(app) || Axm::isa<btensor::pad>(app) || Axm::isa<btensor::concat>(app)) {
        if (kernels_.contains(app))
            return Axm::isa<btensor::pad>(app)    ? lower_pad(app)
                 : Axm::isa<btensor::concat>(app) ? lower_concat(app)
                                                  : lower_map_reduce_post(app);
        log().w("{} {}", app, keeps_on_host(app));
    } else if (unallocated_.contains(app)) {
        auto& w = new_world();
        return w.tuple({rewrite(app->arg()), w.bot(rewrite(app->type())->proj(2, 1))});
    }
    return Super::rewrite_imm_App(app);
}

const Def* LowerMapReduce::lower_pad(const App* app) {
    auto& w                        = new_world();
    auto [Tr, s_in, params, s_out] = rewrite(app->callee())->as<App>()->uncurry_args<4>();
    auto [T, r]                    = Tr->projs<2>();
    auto [mode, lo, hi]            = params->projs<3>();
    auto rank                      = Lit::as<nat_t>(r);
    auto out_dims = Vector<nat_t>(rank, [&](size_t d) { return Lit::as<nat_t>(s_out->proj(rank, d)); });
    auto grid     = grid_layout(out_dims);

    auto [old_mem, old_dst, old_in, old_value] = app->args<4>();
    auto site                                  = enter(app, rewrite(old_mem), Defs{old_in}, w.arr(s_out, T));
    auto arg                                   = w.tuple({site.mem, rewrite(old_dst), w.tuple(site.dptrs)});
    auto [fun, call]                           = btensor::ds_splice(arg, rewrite(app->type()), "padGpu");
    auto [fun_mem, host_buf, dptrs]            = fun->var(2, 0)->projs<3>();
    auto [in_dptr, out_dptr]                   = dptrs->projs<2>();

    bool replicate = Lit::as(mode) != 0;
    auto value     = rewrite(old_value);
    Lam* kernel;
    if (rank != 0 && w.driver().arg_nat("gpu", "cell-tree").value_or(1)) {
        grid = grid_layout(out_dims);
        log().i("pad to {} on GPU with gpu.simt_run (a work-item per cell, {} a work-group)", s_out, grid.n_items);
        kernel = build_cell_kernel(
            w, "padTreeKernel", out_dims, grid, s_out, T, Defs{in_dptr->type(), out_dptr->type()},
            [&](const Def* m, Defs args, Defs iters) {
                auto [coords, valid] = btensor::pad_coords(iters, lo, s_in, replicate);
                auto [rd_mem, elem]
                    = w.call<mem::load>(Defs{m, mem::op_lea_tuple(args[0], *Shape(w, coords).fold(s_in))})->projs<2>();
                return std::pair{rd_mem, valid ? w.select(valid, elem, value) : elem};
            });
    } else {
        kernel
            = build_pad_kernel(w, out_dims, s_in, s_out, lo, replicate, value, in_dptr->type(), out_dptr->type(), grid);
    }
    if (!kernel->is_closed()) app->blame("its GPU kernel captures values of the host").bail();

    auto frees = DefVec();
    if (site.owns[0]) frees.emplace_back(in_dptr);
    if (site.owns[1]) frees.emplace_back(out_dptr);
    auto after = build_teardown(w, w.tuple({r, s_out, T}), frees, out_dptr, site.download, host_buf, fun->var(2, 1));
    auto mems  = w.app(w.annex<gpu::auto_init>(), fun_mem);
    fun->set(true,
             w.app(launch_kernel(w, kernel, Defs{in_dptr, out_dptr}, grid.n_groups, grid.n_items), Defs{mems, after}));
    return call;
}

const Def* LowerMapReduce::lower_concat(const App* app) {
    auto& w                      = new_world();
    auto [TnisR, ax, Sis, s_out] = rewrite(app->callee())->as<App>()->uncurry_args<4>();
    auto [T, nis_def, r]         = TnisR->projs<3>();
    auto nis = Lit::as<nat_t>(nis_def), rank = Lit::as<nat_t>(r), axis = Lit::as<nat_t>(ax);
    auto exts     = *btensor::concat_extents(Sis, nis, rank, axis);
    auto out_dims = Vector<nat_t>(rank, [&](size_t d) { return Lit::as<nat_t>(s_out->proj(rank, d)); });
    auto grid     = grid_layout(out_dims);

    auto [old_mem, old_dst, old_is] = app->args<3>();
    auto site                       = enter(app, rewrite(old_mem), old_is->projs(nis), w.arr(s_out, T));
    auto arg                        = w.tuple({site.mem, rewrite(old_dst), w.tuple(site.dptrs)});
    auto [fun, call]                = btensor::ds_splice(arg, rewrite(app->type()), "concatGpu");
    auto [fun_mem, host_buf, all]   = fun->var(2, 0)->projs<3>();
    auto dptrs                      = all->projs(nis + 1);
    auto dptr_tys                   = DefVec(nis + 1, [&](size_t i) { return dptrs[i]->type(); });

    Lam* kernel;
    if (rank != 0 && w.driver().arg_nat("gpu", "cell-tree").value_or(1)) {
        grid = grid_layout(out_dims);
        log().i("concatenate to {} on GPU with gpu.simt_run (a work-item per cell, {} a work-group)", s_out,
                grid.n_items);
        kernel = build_cell_kernel(
            w, "concatTreeKernel", out_dims, grid, s_out, T, dptr_tys, [&](const Def* m, Defs args, Defs iters) {
                auto read = [&](u64 i, const Def* ax_idx) {
                    auto s_in   = Sis->proj(nis, i);
                    auto coords = DefVec(rank, [&](size_t d) {
                        return w.call(core::conv::u, s_in->proj(rank, d), d == axis ? ax_idx : iters[d]);
                    });
                    auto [rd_mem, elem]
                        = w.call<mem::load>(Defs{m, mem::op_lea_tuple(args[i], *Shape(w, coords).fold(s_in))})
                              ->projs<2>();
                    m = rd_mem;
                    return elem;
                };
                auto elem = btensor::concat_select(iters[axis], exts, read);
                return std::pair{m, elem};
            });
    } else {
        kernel = build_concat_kernel(w, out_dims, Sis, s_out, exts, axis, dptr_tys, grid);
    }
    if (!kernel->is_closed()) app->blame("its GPU kernel captures values of the host").bail();

    auto frees = DefVec();
    for (size_t i = 0; i != nis + 1; ++i)
        if (site.owns[i]) frees.emplace_back(dptrs[i]);
    auto after = build_teardown(w, w.tuple({r, s_out, T}), frees, dptrs[nis], site.download, host_buf, fun->var(2, 1));
    auto mems  = w.app(w.annex<gpu::auto_init>(), fun_mem);
    fun->set(true, w.app(launch_kernel(w, kernel, dptrs, grid.n_groups, grid.n_items), Defs{mems, after}));
    return call;
}

static bool writes_at_loops(World& w, const btensor::MapRedPost& mr, nat_t ro, nat_t rn) {
    auto domain = w.arr(w.lit_nat(rn), w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);
    return w.app(mr.map_out, probe->var()) == w.tuple(Defs(vars.data(), ro));
}

/// Builds a SIMT kernel that runs @p tree through `gpu.simt_run`: each input is read at loop coordinates, and the
/// output written at its coordinates through the epilogue.
Lam* build_tree_kernel(World& w,
                       const Def* tree,
                       const Grid& grid,
                       nat_t rn,
                       const Def* Ro,
                       const Def* Sr,
                       const Def* So,
                       const Mapped& ins,
                       const Def* Tis,
                       const Def* To,
                       const Def* init,
                       Lam* global_comb,
                       const Def* merge,
                       const Mapped& post_ins,
                       Lam* global_post,
                       const Def* out_dptr,
                       bool accum_ok,
                       nat_t vw,
                       const Vector<nat_t>& loops,
                       const char* name          = "mapReduceTreeKernel",
                       bool flat                 = false,
                       const Vector<bool>& runs4 = {},
                       nat_t n_parts             = 1) {
    auto nis       = ins.n();
    auto nps       = post_ins.n();
    auto ro        = *Lit::isa<nat_t>(Ro);
    bool split     = n_parts > 1;
    auto ln        = flat ? rn - ro + 1 : rn + split;
    auto lro       = flat ? 1 : ro + split;
    auto n         = w.lit_nat(ln);
    auto rn_lit    = w.lit_nat(rn);
    auto LRo       = w.lit_nat(lro);
    auto parts     = Parts{w, n_parts, 1, split ? Lit::as<nat_t>(Sr->proj(rn, ro)) / n_parts : 0};
    auto So_w      = parts.shape(So, ro);
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = ins.dptrs[i]->type();
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set(name);
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();
    auto arg = [&](size_t i) { return k_args->proj(nis + nps + 1, i); };

    auto to_idx
        = [&](const Def* size, const Def* x) { return w.call(core::conv::u, size, w.call<core::bitcast>(i64_ty, x)); };
    auto coords_ty = w.arr(n, nat_ty);

    // The loops of a flat kernel are the output's cells as one loop, then the reduction's.
    auto out_dims = Vector<nat_t>(ro, [&](size_t d) { return flat ? Lit::as<nat_t>(So->proj(ro, d)) : 0; });
    auto out_at   = [&](const Def* o, bool permuted) {
        if (flat) return unflatten(w, out_dims, o);
        return DefVec(lro, [&](size_t d) { return o->proj(lro, permuted && !split ? loops[d] : d); });
    };
    // A split's loops are `(part, out… | k', …)`, and `k = part · Kp + k'`.
    auto iters_at = [&](const Def* x) {
        if (split)
            return DefVec(rn, [&](size_t d) {
                return d == ro ? parts.k(x->proj(ln, 0), x->proj(ln, ro + 1)) : x->proj(ln, d + 1);
            });
        if (!flat) return DefVec(rn, [&](size_t d) { return x->proj(rn, d); });
        auto cell = unflatten(w, out_dims, x->proj(ln, 0));
        auto res  = DefVec(rn, [&](size_t d) { return d < ro ? nullptr : x->proj(ln, d - ro + 1); });
        for (size_t j = 0; j != ro; ++j)
            res[loops[j]] = cell[j];
        return res;
    };
    auto LSr = Sr;
    if (split) {
        auto sizes = DefVec{w.lit_nat(n_parts)};
        for (size_t d = 0; d != rn; ++d)
            sizes.emplace_back(d == ro ? w.lit_nat(parts.Kp) : Sr->proj(rn, d));
        LSr = w.tuple(sizes);
    } else if (flat) {
        nat_t total = 1;
        for (auto d : out_dims)
            total *= d;
        auto sizes = DefVec{w.lit_nat(total)};
        for (size_t d = ro; d != rn; ++d)
            sizes.emplace_back(Sr->proj(rn, d));
        LSr = w.tuple(sizes);
    }
    auto global_as = w.annex<gpu::addr_space_global>();
    DefVec reads(nis), reads4(nis), v4(nis), deps(nis), inner(nis);
    auto domain = w.arr(rn_lit, w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);
    for (size_t i = 0; i != nis; ++i) {
        auto Ti      = Tis->proj(nis, i);
        auto lam     = w.mut_lam(Defs{global_ty, coords_ty}, w.sigma({global_ty, Ti}))->set("readAt");
        auto [m, x]  = lam->vars<2>();
        auto xs      = iters_at(x);
        auto iters   = w.tuple(DefVec(rn, [&](size_t d) { return to_idx(Sr->proj(rn, d), xs[d]); }));
        auto [mm, c] = btensor::op_affine_map(ins.maps[i], ins.rs[i], rn_lit, Sr, ins.ss[i], iters, m)->projs<2>();
        lam->set(true, w.call<mem::load>(Defs{mm, mem::op_lea_tuple(arg(i), *Shape(c).fold(ins.ss[i]))}));
        reads[i] = lam;

        auto base = w.app(ins.maps[i], probe->var());
        auto dep  = [&](size_t d) {
            auto sub = vars;
            sub[d]   = w.call<affine::lit>(w.lit_nat_0());
            return !Check::test_alpha(base, w.app(ins.maps[i], w.tuple(sub)));
        };
        deps[i] = w.tuple(DefVec(ln, [&](size_t l) {
            if (split) return w.lit_bool(dep(l == 0 ? ro : l - 1));
            if (!flat) return w.lit_bool(dep(l));
            if (l != 0) return w.lit_bool(dep(ro + l - 1));
            return w.lit_bool(std::ranges::any_of(std::views::iota(size_t(0), size_t(ro)), dep));
        }));
        // The loop that reaches the input's last coordinate is the one consecutive elements run along.
        auto r    = *Lit::isa<nat_t>(ins.rs[i]);
        auto last = r == 0 ? nullptr : base->proj(r, r - 1);
        auto it   = std::ranges::find(vars, last);
        auto inn  = it == vars.end() ? rn - 1 : nat_t(it - vars.begin());
        // Without consecutive elements in memory, a run follows a staged tile's rows.
        if (bool run4 = i < runs4.size() && runs4[i]; it == vars.end() && !run4 && !runs4.empty())
            for (size_t d = ro; d-- != 0;)
                if (dep(d)) {
                    inn = d;
                    break;
                }
        auto linn = !flat ? inn + split : inn < ro ? 0 : inn - ro + 1;
        inner[i]  = w.lit_nat(linn);

        // 4 elements along `inner` are one aligned access if that loop is the input's last coordinate alone and the
        // rows hold whole runs of 4.
        bool contig
            = !flat && vw == 4 && it != vars.end() && Lit::isa<nat_t>(ins.ss[i]->proj(r, r - 1)).value_or(1) % 4 == 0;
        if (contig) {
            auto sub = vars;
            sub[inn] = w.call<affine::lit>(w.lit_nat_0());
            auto m0  = w.app(ins.maps[i], w.tuple(sub));
            for (nat_t d = 0; d + 1 < r; ++d)
                contig &= Check::test_alpha(base->proj(r, d), m0->proj(r, d));
        }
        // A reshaped input has no last coordinate that is a loop, yet may read aligned runs of 4 along the last loop.
        contig |= !flat && vw == 4 && it == vars.end() && i < runs4.size() && runs4[i];
        auto arr4     = w.arr(4, Ti);
        auto lam4     = w.mut_lam(Defs{global_ty, coords_ty}, w.sigma({global_ty, arr4}))->set("read4At");
        auto [m4, x4] = lam4->vars<2>();
        if (contig) {
            auto xs4       = iters_at(x4);
            auto it4       = w.tuple(DefVec(rn, [&](size_t d) { return to_idx(Sr->proj(rn, d), xs4[d]); }));
            auto [mm4, c4] = btensor::op_affine_map(ins.maps[i], ins.rs[i], rn_lit, Sr, ins.ss[i], it4, m4)->projs<2>();
            lam4->set(true, w.app(w.app(w.annex<gpu::vload4>(), {Ti, global_as}),
                                  {mm4, mem::op_lea_tuple(arg(i), *Shape(c4).fold(ins.ss[i]))}));
        } else {
            const Def* cm = m4;
            DefVec vals(4);
            for (nat_t l = 0; l != 4; ++l) {
                auto xl        = w.tuple(DefVec(ln, [&](size_t d) {
                    auto xd = x4->proj(ln, d);
                    return d == linn && l != 0 ? w.call(core::nat::add, Defs{xd, w.lit_nat(l)}) : xd;
                }));
                auto [nm, val] = w.app(lam, Defs{cm, xl})->projs<2>();
                cm             = nm;
                vals[l]        = val;
            }
            lam4->set(true, w.tuple({cm, w.tuple(vals)}));
        }
        reads4[i] = lam4;
        v4[i]     = w.lit_bool(contig);
    }

    auto out_ty       = w.arr(LRo, nat_ty);
    auto write        = w.mut_lam(Defs{global_ty, out_ty, To}, global_ty)->set("writeAt");
    auto [wm, wo, wv] = write->vars<3>();
    auto wos          = out_at(wo, true);
    auto wdst         = DefVec(ro + split, [&](size_t d) { return to_idx(So_w->proj(ro + split, d), wos[d]); });
    auto wcoords      = w.tuple(DefVec(wdst.begin() + split, wdst.end()));
    auto pcur         = wm;
    DefVec post_elems(nps);
    for (size_t j = 0; j != nps; ++j) {
        auto [pc_mem, pc]
            = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], wcoords, pcur)
                  ->projs<2>();
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pc_mem, mem::op_lea_tuple(arg(nis + j), *Shape(pc).fold(post_ins.ss[j]))})
                  ->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }
    auto [post_mem, elem]
        = w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wv, w.tuple(post_elems)}))->projs<2>();
    write->set(true, w.call<mem::store>(
                         Defs{post_mem, mem::op_lea_tuple(arg(nis + nps), *Shape(w.tuple(wdst)).fold(So_w)), elem}));

    // Without an epilogue, 4 cells along the last output loop are one aligned store; `w4ok` keeps a run within a row.
    auto So_last         = Lit::isa<nat_t>(So->proj(ro, ro - 1)).value_or(1);
    bool w4ok            = !flat && vw == 4 && So_last % 4 == 0 && loops[ro - 1] == ro - 1;
    auto arr4o           = w.arr(4, To);
    auto write4          = w.mut_lam(Defs{global_ty, out_ty, arr4o}, global_ty)->set("write4At");
    auto [w4m, w4o, w4v] = write4->vars<3>();
    if (nps == 0 && is_identity_post(global_post, nps)) {
        auto w4s = out_at(w4o, true);
        auto c4  = w.tuple(DefVec(ro + split, [&](size_t d) { return to_idx(So_w->proj(ro + split, d), w4s[d]); }));
        write4->set(true, w.app(w.app(w.annex<gpu::vstore4>(), {To, global_as}),
                                {w4m, mem::op_lea_tuple(arg(nis + nps), *Shape(c4).fold(So_w)), w4v}));
    } else {
        const Def* cm = w4m;
        for (nat_t l = 0; l != 4; ++l) {
            auto ol = w.tuple(DefVec(lro, [&](size_t d) {
                auto od = w4o->proj(lro, d);
                return d == lro - 1 && l != 0 ? w.call(core::nat::add, Defs{od, w.lit_nat(l)}) : od;
            }));
            cm      = w.app(write, Defs{cm, ol, w4v->proj(4, l)});
        }
        write4->set(true, cm);
    }

    // Partial sums add into the output atomically, which only a float sum without epilogue allows.
    auto accum        = w.mut_lam(Defs{global_ty, out_ty, To}, global_ty)->set("accumAt");
    auto [am, ao, av] = accum->vars<3>();
    auto aos          = out_at(ao, false);
    auto acoords = w.tuple(DefVec(ro + split, [&](size_t d) { return to_idx(So_w->proj(ro + split, d), aos[d]); }));
    // An epilogue may change the output's type, so only an accumulating kernel adds `To`s into it.
    accum->set(true, accum_ok ? w.app(w.app(w.annex<gpu::atomic_add>(), {To, global_as}),
                                      {am, mem::op_lea_tuple(arg(nis + nps), *Shape(acoords).fold(So_w)), av})
                              : w.bot(global_ty));

    auto group_nat = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat  = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);
    if (!merge) merge = w.app(w.annex<gpu::simt_take>(), To);

    const Def* run = w.annex<gpu::simt_run>();
    run            = w.app(run, {w.lit_nat(nis), To, LRo, n, Tis});
    // Measured on H200: loading the next fragments early costs 2–18 % at 1024³ and 512 × 2048 × 8192.
    run = w.app(run, {LSr, w.lit_nat(w.driver().arg_nat("gpu", "pad").value_or(1)), w.lit_nat(vw),
                      w.lit_bool(w.driver().arg_nat("gpu", "frag-pipe").value_or(0) != 0)});
    run = w.app(run, {global_comb, init, merge});
    run = w.app(run, {w.tuple(reads), w.tuple(reads4), w.tuple(v4), w.tuple(deps), w.tuple(inner), write, accum, write4,
                      w.lit_bool(accum_ok), w.lit_bool(w4ok), w.lit_nat(reduce_order(w, global_comb, To, init))});
    run = run_tree(w, w.lit_nat(nis), n, run, 0, tree);
    auto [fin_global, fin_shared] = w.app(run, {k_global, k_shared, group_nat, item_nat})->projs<2>();
    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

/// A work-item per cell of the output that folds the @p n_parts partial results in @p partial in their order by the
/// combiner's operation @p op and applies the epilogue: a cell tree over the loops `(cell | part)`.
Lam* build_part_sum_kernel(World& w,
                           nat_t n_parts,
                           const App* op,
                           const Def* Ro,
                           const Def* So,
                           const Def* To,
                           const Def* init,
                           const Def* partial,
                           const Mapped& post_ins,
                           Lam* global_post,
                           const Def* out_dptr,
                           Grid& grid) {
    auto ro        = Lit::as<nat_t>(Ro);
    auto out_dims  = Vector<nat_t>(ro, [&](size_t d) { return Lit::as<nat_t>(So->proj(ro, d)); });
    auto global_ty = w.annex<gpu::GlobalM>();

    auto comb        = w.mut_con(Defs{w.sigma({global_ty, To, To}), w.cn({global_ty, To})})->set("partSum");
    auto [m, acc, x] = comb->var(2, 0)->projs<3>();
    comb->app(true, comb->var(2, 1), Defs{m, w.app(op->callee(), Defs{acc, x})});

    auto index = w.annex<affine::Index>();
    auto at    = w.mut_lam(w.arr(ro + 1, index), w.arr(ro + 1, index))->set("partAt");
    at->set(true, w.tuple(DefVec(ro + 1, [&](size_t d) { return at->var(ro + 1, d == 0 ? ro : d - 1); })));
    auto Sr  = w.tuple(DefVec(ro + 1, [&](size_t d) { return d < ro ? So->proj(ro, d) : w.lit_nat(n_parts); }));
    auto ins = Mapped{{w.lit_nat(ro + 1)}, {Parts{w, n_parts, 1, 0}.shape(So, ro)}, {partial}, {at}};

    grid      = grid_layout(out_dims, w.driver().arg_nat("gpu", "cell-items").value_or(256));
    auto tree = w.app(w.app(w.app(w.annex<gpu::simt_cell_tree>(), w.lit_nat_1()), {w.lit_nat(2), w.lit_nat_1()}),
                      {w.tuple({w.lit_nat(grid.n_items), w.lit_nat_1()}), w.lit_nat_1()});
    return build_tree_kernel(w, tree, grid, ro + 1, Ro, Sr, So, ins, To, To, init, comb, nullptr, post_ins, global_post,
                             out_dptr, false, 1, Vector<nat_t>(ro, [](size_t d) { return d; }),
                             "mapReducePartSumKernel", true);
}

/// The tiling of an `mma.sync` tree fed by `cp.async` copies.
struct TcTree {
    nat_t BM, BN, BK, WY, WX, Stages, N, swizzle;
    bool is_bf16;
};

/// Builds a Tensor Core kernel that runs the tree of @p t through `gpu.tc_run` over the kernel arguments @p in_tys:
/// each input is pointed at by loop coordinates, and two output cells are written at a time through the epilogue.
Lam* build_tc_tree_kernel(World& w,
                          const TcTree& t,
                          Defs in_tys,
                          const Def* Ro,
                          const Def* Sr,
                          const Def* So,
                          const Mapped& ins,
                          const Def* Tis,
                          const Def* To,
                          const Mapped& post_ins,
                          Lam* global_post,
                          const Def* out_dptr,
                          const Grid& grid) {
    auto nis       = ins.n();
    auto nps       = post_ins.n();
    auto ro        = *Lit::isa<nat_t>(Ro);
    auto rn        = ro + 1;
    auto n         = w.lit_nat(rn);
    auto global_ty = w.annex<gpu::GlobalM>();
    auto shared_ty = w.annex<gpu::SharedM>();
    auto const_ty  = w.annex<gpu::ConstM>();
    auto local_ty  = w.annex<gpu::LocalM>();
    auto nat_ty    = w.type_nat();
    auto i64_ty    = w.type_i64();
    auto global_as = w.annex<gpu::addr_space_global>();
    auto Ta        = Tis->proj(2, 0);

    DefVec arg_tys(nis + nps + 1);
    for (size_t i = 0; i != nis; ++i)
        arg_tys[i] = in_tys[i];
    for (size_t j = 0; j != nps; ++j)
        arg_tys[nis + j] = post_ins.dptrs[j]->type();
    arg_tys[nis + nps] = out_dptr->type();

    auto kernel
        = w.mut_con(Defs{global_ty, shared_ty, const_ty, local_ty, w.type_idx(grid.n_groups), w.type_idx(grid.n_items),
                         w.sigma(Defs{}), w.sigma(arg_tys), w.cn({global_ty, shared_ty, const_ty, local_ty})})
              ->set("mapReduceTcTreeKernel");
    auto [k_global, k_shared, k_const, k_local, group_id, item_id, k_shared_ptrs, k_args, k_ret] = kernel->vars<9>();
    auto arg = [&](size_t i) { return k_args->proj(nis + nps + 1, i); };

    auto to_idx
        = [&](const Def* size, const Def* x) { return w.call(core::conv::u, size, w.call<core::bitcast>(i64_ty, x)); };
    auto coords_ty = w.arr(n, nat_ty);
    auto gptr_ty   = w.app(w.annex<gpu::GlobalPtr>(), Ta);

    auto map_ty = w.app(w.annex<gpu::GlobalPtr>(), w.arr(16, i64_ty));
    DefVec ptrs(nis), maps(nis), deps(nis), inner(nis);
    auto domain = w.arr(n, w.annex<affine::Index>());
    auto probe  = w.mut_lam(domain, domain);
    auto vars   = probe->var()->projs(rn);
    for (size_t i = 0; i != nis; ++i) {
        auto lam     = w.mut_lam(Defs{global_ty, coords_ty}, w.sigma({global_ty, gptr_ty}))->set("ptrAt");
        auto [m, x]  = lam->vars<2>();
        auto iters   = w.tuple(DefVec(rn, [&](size_t d) { return to_idx(Sr->proj(rn, d), x->proj(rn, d)); }));
        auto [mm, c] = btensor::op_affine_map(ins.maps[i], ins.rs[i], n, Sr, ins.ss[i], iters, m)->projs<2>();
        lam->set(true, w.tuple({mm, mem::op_lea_tuple(arg(i), *Shape(c).fold(ins.ss[i]))}));
        ptrs[i] = lam;
        maps[i] = w.bot(map_ty);

        auto base = w.app(ins.maps[i], probe->var());
        deps[i]   = w.tuple(DefVec(rn, [&](size_t d) {
            auto sub = vars;
            sub[d]   = w.call<affine::lit>(w.lit_nat_0());
            return w.lit_bool(!Check::test_alpha(base, w.app(ins.maps[i], w.tuple(sub))));
        }));
        auto r    = *Lit::isa<nat_t>(ins.rs[i]);
        auto it   = std::ranges::find(vars, base->proj(r, r - 1));
        inner[i]  = w.lit_nat(it == vars.end() ? rn - 1 : nat_t(it - vars.begin()));
    }

    auto out_ty       = w.arr(Ro, nat_ty);
    auto Tp           = post_out_type(global_post);
    auto cell         = w.mut_lam(Defs{global_ty, out_ty, To}, w.sigma({global_ty, Tp}))->set("cellAt");
    auto [wm, wo, wv] = cell->vars<3>();
    auto wcoords      = w.tuple(DefVec(ro, [&](size_t d) { return to_idx(So->proj(ro, d), wo->proj(ro, d)); }));
    auto pcur         = wm;
    DefVec post_elems(nps);
    for (size_t j = 0; j != nps; ++j) {
        auto [pc_mem, pc]
            = btensor::op_affine_map(post_ins.maps[j], post_ins.rs[j], Ro, So, post_ins.ss[j], wcoords, pcur)
                  ->projs<2>();
        auto [rd_mem, rd_val]
            = w.call<mem::load>(Defs{pc_mem, mem::op_lea_tuple(arg(nis + j), *Shape(pc).fold(post_ins.ss[j]))})
                  ->projs<2>();
        pcur          = rd_mem;
        post_elems[j] = rd_val;
    }
    cell->set(true, w.app(cps::op_cps2ds_dep(global_post), w.tuple({pcur, wv, w.tuple(post_elems)})));
    auto out_at = [&](const Def* o) {
        auto c = w.tuple(DefVec(ro, [&](size_t d) { return to_idx(So->proj(ro, d), o->proj(ro, d)); }));
        return mem::op_lea_tuple(arg(nis + nps), *Shape(c).fold(So));
    };
    auto write = w.mut_lam(Defs{global_ty, out_ty, To}, global_ty)->set("writeAt");
    {
        auto [cm, elem] = w.app(cell, write->var())->projs<2>();
        write->set(true, w.call<mem::store>(Defs{cm, out_at(write->var(3, 1)), elem}));
    }

    // Two cells along an even last output loop are one aligned store of the epilogue's results.
    auto arr2o           = w.arr(2, To);
    auto write2          = w.mut_lam(Defs{global_ty, out_ty, arr2o}, global_ty)->set("write2At");
    auto [w2m, w2o, w2v] = write2->vars<3>();
    auto c1              = w.tuple(DefVec(ro, [&](size_t d) {
        auto od = w2o->proj(ro, d);
        return d == ro - 1 ? w.call(core::nat::add, Defs{od, w.lit_nat_1()}) : od;
    }));
    if (nps == 0 && is_identity_post(global_post, nps) && t.N % 2 == 0) {
        write2->set(true, w.app(w.app(w.annex<gpu::vstore2>(), {To, global_as}), {w2m, out_at(w2o), w2v}));
    } else if (t.N % 2 == 0) {
        auto [m0, e0] = w.app(cell, Defs{w2m, w2o, w2v->proj(2, 0)})->projs<2>();
        auto [m1, e1] = w.app(cell, Defs{m0, c1, w2v->proj(2, 1)})->projs<2>();
        write2->set(true, w.app(w.app(w.annex<gpu::vstore2>(), {Tp, global_as}), {m1, out_at(w2o), w.tuple({e0, e1})}));
    } else {
        auto cm   = w.app(write, Defs{w2m, w2o, w2v->proj(2, 0)});
        auto more = w.mut_lam(global_ty, global_ty)->set("write2More");
        more->set(true, w.app(write, Defs{more->var(), c1, w2v->proj(2, 1)}));
        auto skip = w.mut_lam(global_ty, global_ty)->set("write2Skip");
        skip->set(true, skip->var());
        auto ok = w.call(core::ncmp::l, Defs{c1->proj(ro, ro - 1), w.lit_nat(t.N)});
        write2->set(true, w.app(w.extract(w.tuple({skip, more}), ok), cm));
    }

    auto tree        = w.app(w.app(w.annex<gpu::tc_gemm_tree>(), n),
                             {w.lit_nat(t.BM), w.lit_nat(t.BN), w.lit_nat(t.BK), w.lit_nat(t.WY), w.lit_nat(t.WX),
                              w.lit_nat(t.Stages), w.lit_bool(false)});
    auto group_nat   = grid.n_groups == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(group_id);
    auto item_nat    = grid.n_items == 1 ? w.lit_nat_0() : w.call<core::idx2nat>(item_id);
    const Def* mma   = t.is_bf16 ? w.annex<gpu::mma_m16n8k16_bf16>() : w.annex<gpu::mma_m16n8k16_f16>();
    const Def* wgmma = t.is_bf16 ? w.annex<gpu::wgmma_bf16>() : w.annex<gpu::wgmma_f16>();

    const Def* run                = w.annex<gpu::tc_run>();
    run                           = w.app(run, {w.lit_nat(nis), Ta, Ro, n});
    run                           = w.app(run, {Sr, w.lit_nat(t.swizzle)});
    run                           = w.app(run, {mma, wgmma});
    run                           = w.app(run, {w.tuple(ptrs), w.tuple(maps), w.tuple(deps), w.tuple(inner), write2});
    run                           = run_tree(w, w.lit_nat(nis), n, run, 1, tree);
    auto [fin_global, fin_shared] = w.app(run, {k_global, k_shared, group_nat, item_nat})->projs<2>();
    kernel->app(true, k_ret, Defs{fin_global, fin_shared, k_const, k_local});
    return kernel;
}

const Def* LowerMapReduce::lower_map_reduce_post(const App* app) {
    auto& w                     = new_world();
    auto mr                     = btensor::MapRedPost::of_btensor(rewrite(app->callee())->as<App>());
    auto Sr                     = mr.Sr;
    auto [nis_n, nps_n, ro, rr] = *mr.ranks();
    auto out_dims               = Vector<nat_t>(ro, [&](size_t d) { return Lit::as<nat_t>(Sr->proj(ro + rr, d)); });
    auto comb_lam               = mr.comb->as_mut<Lam>();
    auto post_lam               = mr.post->as_mut<Lam>();

    auto [old_mem, old_dst, old_is, old_ps] = app->args<4>();
    auto bufs                               = DefVec(old_is->projs(nis_n));
    for (auto buf : old_ps->projs(nps_n))
        bufs.emplace_back(buf);
    auto site = enter(app, rewrite(old_mem), bufs, w.arr(mr.So, mr.Tp));

    auto arg                        = w.tuple({site.mem, rewrite(old_dst), w.tuple(site.dptrs)});
    auto [fun, call]                = btensor::ds_splice(arg, rewrite(app->type()), "mapReduceAffGpu");
    auto [fun_mem, host_buf, ptrs]  = fun->var(2, 0)->projs<3>();
    auto cont                       = fun->var(2, 1);
    auto dptrs                      = ptrs->projs(nis_n + nps_n + 1);
    auto [h_mem, h_global, h_const] = w.app(w.annex<gpu::auto_init>(), fun_mem)->projs<3>();
    auto out_global                 = h_global;
    auto out_dptr                   = dptrs.back();

    auto in_dptrs   = DefVec(dptrs.begin(), dptrs.begin() + nis_n);
    auto post_dptrs = DefVec(dptrs.begin() + nis_n, dptrs.end() - 1);
    auto in_desc    = extract_input_desc(nis_n, mr.Ris, mr.Sis, mr.Tis, mr.maps);
    auto post_desc  = extract_input_desc(nps_n, mr.Rps, mr.Sps, mr.Tps, mr.post_maps);

    auto global_comb = rebuild_lam_global_mem(comb_lam, mr.To, w.sym("combGlobal"));
    auto global_post = rebuild_lam_global_mem(post_lam, mr.Tp, w.sym("postGlobal"));

    Grid grid;
    Lam* kernel           = nullptr;
    DefVec kernel_in_args = in_dptrs;
    DefVec free_dptrs;
    for (size_t i = 0, e = dptrs.size(); i != e; ++i)
        if (site.owns[i]) free_dptrs.emplace_back(dptrs[i]);
    auto pe_tree  = w.driver().arg_nat("gpu", "pe-tree");
    bool tree     = pe_tree.value_or(0) != 0;
    auto in_map   = Mapped{in_desc.rs, in_desc.ss, in_dptrs, in_desc.maps};
    auto post_map = Mapped{post_desc.rs, post_desc.ss, post_dptrs, post_desc.maps};
    auto rn       = ro + rr;
    // The parts of a split reduction add into the output in arrival order only where the combiner asks for it;
    // otherwise each part writes its own partial result and a second kernel folds them in order.
    auto order         = reduce_order(w, global_comb, mr.To, mr.init);
    auto may_split     = is_identity_post(global_post, nps_n) && order != 0;
    const Def* partial = nullptr;
    nat_t n_parts      = 1;
    auto split_dst     = [&](nat_t split, bool atomic) {
        if (split > 1 && atomic) {
            log().i("add the {} parts of the contraction over {} in arrival order", split, Sr);
            out_global = w.app(w.app(w.annex<gpu::memset0>(), w.arr(mr.So, mr.Tp)), {out_global, out_dptr});
        } else if (split > 1) {
            auto ty     = w.arr(Parts{w, split, 1, 0}.shape(mr.So, ro), mr.To);
            auto [g, p] = w.app(w.app(w.annex<gpu::alloc>(gpu::alloc::block), ty), out_global)->projs<2>();
            out_global  = g;
            partial     = p;
            n_parts     = split;
            log().i("sum the {} parts of the contraction over {} in order", split, Sr);
            free_dptrs.push_back(p);
            return p;
        }
        return out_dptr;
    };
    auto wg_plan = plan_wgmma_contraction(w, mr, nis_n, ro, rr, out_dims, global_comb);
    // A wgmma tree cannot split K, so a grid that leaves most SMs idle over a K loop of many rings goes to a tree that
    // splits it.
    if (wg_plan && !wg_plan->ctas && 2 * wg_plan->grid().n_groups < w.driver().arg_nat("gpu", "sms").value_or(132)
        && wg_plan->K >= 4 * wg_plan->Stages * wg_plan->BK())
        if (auto tc = plan_tc_contraction(w, mr, nis_n, ro, rr, out_dims, global_comb, may_split);
            tc && tc->Split > 1 && !(tree && !tc->is_tf32))
            wg_plan.reset();
    if (wg_plan) {
        if (tree && !wg_plan->pro_a && !wg_plan->ws && !wg_plan->ctas && !wg_plan->is_tf32) wg_plan->tree = true;
        wg_plan->order = order;
        log().i(
            "tile the {} contraction over {} on GPU with gpu.{} (BM={}, BN={}, BK={}, Stages={}, b_k_major={}{}{}{})",
            wg_plan->dtype(), Sr, wg_plan->aam() ? "aam_run" : "tc_wgmma_kernel", wg_plan->BM, wg_plan->BN,
            wg_plan->BK(), wg_plan->Stages, wg_plan->b_k_major ? 1 : 0, wg_plan->pro_a ? ", prologue on A" : "",
            wg_plan->ws ? ", warp-specialized" : "",
            wg_plan->ctas ? std::format(", persistent over {} CTAs", wg_plan->ctas) : std::string());
        auto Ta          = mr.Tis->proj(2, 0);
        auto a_point     = Axm::expect<mem::Ptr>(in_dptrs[0]->type(), "a `mem.Ptr`")->arg(2, 0);
        auto b_point     = Axm::expect<mem::Ptr>(in_dptrs[1]->type(), "a `mem.Ptr`")->arg(2, 0);
        auto [g1, map_a] = w.app(w.app(w.app(w.annex<gpu::device_tensor_map>(), Ta), a_point),
                                 {out_global, in_dptrs[0], w.lit_nat(wg_plan->M), w.lit_nat(wg_plan->K),
                                  w.lit_nat(wg_plan->BM), w.lit_nat(wg_plan->BK())})
                               ->projs<2>();
        nat_t b_rows     = wg_plan->b_k_major ? wg_plan->N : wg_plan->K;
        nat_t b_cols     = wg_plan->b_k_major ? wg_plan->K : wg_plan->N;
        nat_t b_box_rows = wg_plan->b_k_major ? wg_plan->BN : 64;
        auto [g2, map_b] = w.app(w.app(w.app(w.annex<gpu::device_tensor_map>(), Ta), b_point),
                                 {g1, in_dptrs[1], w.lit_nat(b_rows), w.lit_nat(b_cols), w.lit_nat(b_box_rows),
                                  w.lit_nat(wg_plan->BK())})
                               ->projs<2>();
        out_global       = g2;
        kernel_in_args   = {map_a, map_b};
        free_dptrs.push_back(map_a);
        free_dptrs.push_back(map_b);
        grid   = wg_plan->grid();
        kernel = build_wgmma_kernel(w, *wg_plan, mr.Ro, mr.So, map_a->type(), map_b->type(), Ta, mr.To, post_map,
                                    global_post, out_dptr, grid);
    } else if (auto tc_plan = plan_tc_contraction(w, mr, nis_n, ro, rr, out_dims, global_comb, may_split)) {
        // `gpu.tc_run` multiplies 16-bit elements only, and over the whole reduction.
        tree = tree && !tc_plan->is_tf32;
        if (tree) tc_plan->Split = 1;
        log().i("tile the {} contraction over {} on GPU with gpu.{} (BM={}, BN={}, BK={}, WY={}, WX={}, Stages={}, "
                "b_k_major={}){}{}",
                tc_plan->dtype(), Sr,
                tree            ? "tc_run"
                : tc_plan->tree ? "aam_run"
                                : "tc_tiled_kernel_m16n8k16",
                tc_plan->BM, tc_plan->BN, tc_plan->BK, tc_plan->WY, tc_plan->WX, tc_plan->Stages,
                tc_plan->b_k_major ? 1 : 0,
                !tc_plan->b_gather ? ""
                : tc_plan->b_split ? ", gathering B"
                                   : ", gathering B by element",
                tc_plan->Split > 1 ? std::format(", split={}", tc_plan->Split) : std::string());
        tc_plan->atomic = tc_plan->Split > 1 && order == 2;
        tc_plan->order  = order;
        auto dst        = split_dst(tc_plan->Split, tc_plan->atomic);
        grid            = tc_plan->grid();
        auto tt         = TcTree{tc_plan->BM,     tc_plan->BN, tc_plan->BK, tc_plan->WY,     tc_plan->WX,
                                 tc_plan->Stages, tc_plan->N,  8,           tc_plan->is_bf16};
        DefVec in_tys(in_dptrs.size(), [&](size_t i) { return in_dptrs[i]->type(); });
        kernel = tree ? build_tc_tree_kernel(w, tt, in_tys, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, post_map,
                                             global_post, dst, grid)
                      : build_tc_kernel(w, *tc_plan, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, post_map, global_post,
                                        dst, grid);
    } else if (auto plan = plan_simt_contraction(w, mr, nis_n, ro, rr, out_dims, may_split);
               // Measured: the tree loads a second input that is contiguous along the reduction twice as fast as the
               // kernel.
               // Measured: a tile of a single row (a depthwise convolution) is slower than a thread per cell.
               plan
               && (pe_tree == 2 || (tree && (!plan->permuted() || plan->M >= 16))
                   || (!pe_tree && ((plan->permuted() && plan->M >= 16) || plan->b_k4)))) {
        {
            auto p  = *plan_simt_contraction(w, mr, nis_n, ro, rr, out_dims, may_split, false, true);
            auto lv = simt_levels(w, p);
            log().i("tile the contraction over {} on GPU with gpu.simt_run (BM={}, BN={}, BK={}, TM={}, TN={}, "
                    "WM={}, WN={}, GM={}, split={})",
                    Sr, p.BM, p.BN, p.BK, p.TM, p.TN, lv.WM, lv.WN, lv.GM, p.Split);
            p.atomic   = p.Split > 1 && order == 2;
            auto dst   = split_dst(p.Split, p.atomic);
            auto np    = p.atomic ? 1 : p.Split;
            auto t     = w.app(w.app(w.annex<gpu::simt_gemm_tree>(), w.lit_nat(rn + (np > 1))),
                               {w.lit_nat(p.BM), w.lit_nat(p.BN), w.lit_nat(p.BK), w.lit_nat(p.TM), w.lit_nat(p.TN),
                                w.lit_nat(lv.WM), w.lit_nat(lv.WN), w.lit_nat(lv.GM), w.lit_nat(p.Split / np),
                                w.lit_nat(p.K / np), w.lit_bool(p.Dbuf != 0 && p.vec4)});
            grid       = p.grid();
            auto runs4 = Vector<bool>(
                nis_n, [&](size_t i) { return p.vec4 && nis_n == 2 && rr == 1 && steps_flat(w, mr, i, rn - 1, p.K); });
            kernel = build_tree_kernel(w, t, grid, rn, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, mr.init, global_comb,
                                       nullptr, post_map, global_post, dst, p.atomic, p.vec4 ? 4 : 1, p.out_loops,
                                       "mapReduceTreeKernel", false, runs4, np);
        }
    } else if (auto plan = pe_tree == 0 || !w.driver().arg_nat("gpu", "pe-window").value_or(0)
                             ? std::nullopt
                             : plan_simt_contraction(w, mr, nis_n, ro, rr, out_dims, false, true)) {
        // A window: the reduction loops after the first one stay whole below the steps.
        auto p     = *plan;
        nat_t taps = 1;
        for (nat_t j = 1; j != rr; ++j)
            taps *= Lit::as<nat_t>(Sr->proj(rn, ro + j));
        nat_t bc = w.driver().arg_nat("gpu", "bc").value_or(2);
        while (bc > 1 && p.K % bc != 0)
            --bc;
        auto lv = simt_levels(w, p);
        log().i("tile the contraction over {} on GPU with gpu.simt_run (BM={}, BN={}, BC={}, TM={}, TN={}, WM={}, "
                "WN={}, GM={}, window={})",
                Sr, p.BM, p.BN, bc, p.TM, p.TN, lv.WM, lv.WN, lv.GM, taps);
        auto t = w.app(w.app(w.annex<gpu::simt_conv_tree>(), {w.lit_nat(rn), mr.Ro}),
                       {w.lit_nat(p.BM), w.lit_nat(p.BN), w.lit_nat(bc), w.lit_nat(p.TM), w.lit_nat(p.TN),
                        w.lit_nat(lv.WM), w.lit_nat(lv.WN), w.lit_nat(lv.GM), w.lit_bool(p.Dbuf != 0 && p.vec4)});
        grid   = p.grid();
        kernel = build_tree_kernel(w, t, grid, rn, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, mr.init, global_comb,
                                   nullptr, post_map, global_post, out_dptr, false, p.vec4 ? 4 : 1, p.out_loops);
    } else if (tree) {
        if (auto rplan = plan_simt_reduction(w, mr, ro, rr, out_dims, global_comb);
            rplan && ro != 0 && rr == 1 && writes_at_loops(w, mr, ro, rn)) {
            // `simt_reduce_tree` reduces the last loop only, and `build_tree_kernel` writes a cell at its loops.
            log().i("reduce {} on GPU with gpu.simt_run (NT={})", Sr, rplan->NT);
            auto t = w.app(w.app(w.app(w.annex<gpu::simt_reduce_tree>(), mr.nis), w.lit_nat(rn)), w.lit_nat(rplan->NT));
            grid   = rplan->grid();
            kernel = build_tree_kernel(w, t, grid, rn, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, mr.init, global_comb,
                                       rplan->merge, post_map, global_post, out_dptr, false, 1,
                                       Vector<nat_t>(ro, [](size_t d) { return d; }));
        }
    }
    if (kernel) {
    } else if (auto plan = plan_simt_contraction(w, mr, nis_n, ro, rr, out_dims, may_split);
               plan && !plan->permuted()) {
        log().i("tile the contraction over {} on GPU with gpu.simt_tiled_kernel{} (BM={}, BN={}, BK={}, TM={}, TN={}, "
                "dbuf={}, split={})",
                Sr, plan->vec4 ? "_v4" : "", plan->BM, plan->BN, plan->BK, plan->TM, plan->TN, plan->Dbuf, plan->Split);
        plan->atomic = plan->Split > 1 && order == 2;
        auto dst     = split_dst(plan->Split, plan->atomic);
        grid         = plan->grid();
        kernel       = build_simt_kernel(
            w, *plan, mr.Ro, Sr, mr.So, Mapped{in_desc.rs, in_desc.ss, in_dptrs, in_desc.maps}, mr.Tis, mr.To, mr.init,
            global_comb, Mapped{post_desc.rs, post_desc.ss, post_dptrs, post_desc.maps}, global_post, dst, grid);
    } else if (auto rplan = plan_simt_reduction(w, mr, ro, rr, out_dims, global_comb);
               auto loops = ro != 0 && w.driver().arg_nat("gpu", "cell-tree").value_or(1)
                              ? out_loops(w, mr, ro, rn)
                              : std::optional<Vector<nat_t>>()) {
        nat_t nt  = rplan ? rplan->NT : 1;
        auto dims = Vector<nat_t>(ro, [&](size_t d) { return Lit::as<nat_t>(Sr->proj(rn, d)); });
        // The output's cells are one loop, so that a work-group takes any run of them.
        bool flat = nt == 1;
        auto ct   = cell_tiles(dims, nt > 1 ? 1 : w.driver().arg_nat("gpu", "cell-items").value_or(256));
        if (flat) ct.grid = grid_layout(dims, w.driver().arg_nat("gpu", "cell-items").value_or(256));
        log().i("run {} on GPU with gpu.simt_run (a work-item per cell, {} a work-group, NT={})", Sr, ct.grid.n_items,
                nt);
        auto ln = flat ? rr + 1 : rn;
        auto t  = w.app(
            w.app(w.app(w.annex<gpu::simt_cell_tree>(), mr.nis), {w.lit_nat(ln), flat ? w.lit_nat_1() : mr.Ro}),
            {w.tuple(DefVec(ln,
                            [&](size_t d) {
                                return w.lit_nat(flat ? (d == 0 ? ct.grid.n_items : 1) : d < ro ? ct.tiles[d] : 1);
                            })),
             w.lit_nat(nt)});
        grid   = Grid{ct.grid.n_groups, ct.grid.n_items * nt, ct.grid.total};
        kernel = build_tree_kernel(w, t, grid, rn, mr.Ro, Sr, mr.So, in_map, mr.Tis, mr.To, mr.init, global_comb,
                                   nt > 1 ? rplan->merge : nullptr, post_map, global_post, out_dptr, false, 1, *loops,
                                   "mapReduceCellTreeKernel", flat);
    } else if (rplan) {
        log().i("reduce {} on GPU with gpu.simt_reduce_kernel (OutN={}, RedK={}, NT={})", Sr, rplan->OutN, rplan->RedK,
                rplan->NT);
        grid   = rplan->grid();
        kernel = build_simt_reduce_kernel(
            w, *rplan, mr.Ro, out_dims, Sr, mr.So, Mapped{in_desc.rs, in_desc.ss, in_dptrs, in_desc.maps}, mr.To,
            mr.map_out, mr.init, global_comb, Mapped{post_desc.rs, post_desc.ss, post_dptrs, post_desc.maps},
            global_post, out_dptr, grid);
    } else {
        grid   = grid_layout(out_dims, w.driver().arg_nat("gpu", "cell-items").value_or(256));
        kernel = build_kernel(w, mr.Ro, rr, out_dims, Sr, mr.So, Mapped{in_desc.rs, in_desc.ss, in_dptrs, in_desc.maps},
                              mr.To, mr.map_out, mr.init, global_comb,
                              Mapped{post_desc.rs, post_desc.ss, post_dptrs, post_desc.maps}, global_post, mr.Tp,
                              out_dptr, grid);
    }

    if (!kernel->is_closed()) app->blame("its GPU kernel captures values of the host").bail();

    DefVec kernel_args = kernel_in_args;
    kernel_args.insert(kernel_args.end(), post_dptrs.begin(), post_dptrs.end());
    kernel_args.push_back(partial ? partial : out_dptr);

    auto after = build_teardown(w, w.tuple({mr.Ro, mr.So, mr.Tp}), free_dptrs, out_dptr, site.download, host_buf, cont);
    const Def* after_split = after;
    if (partial) {
        Grid sum_grid;
        auto sum      = build_part_sum_kernel(w, n_parts, comb_op(global_comb), mr.Ro, mr.So, mr.To, mr.init, partial,
                                              post_map, global_post, out_dptr, sum_grid);
        auto sum_args = DefVec{partial};
        sum_args.insert(sum_args.end(), post_dptrs.begin(), post_dptrs.end());
        sum_args.push_back(out_dptr);
        auto mid = w.mut_con(Defs{w.call<mem::M>(0), w.annex<gpu::GlobalM>(), w.annex<gpu::ConstM>()})->set("sumParts");
        mid->app(true, launch_kernel(w, sum, sum_args, sum_grid.n_groups, sum_grid.n_items), Defs{mid->var(), after});
        after_split = mid;
    }
    fun->set(true, w.app(launch_kernel(w, kernel, kernel_args, grid.n_groups, grid.n_items),
                         Defs{w.tuple({h_mem, out_global, h_const}), after_split}));
    return call;
}

const Def* LowerMapReduce::lower_rows(const App* app) {
    auto& w    = new_world();
    auto& reds = rows_[app];

    auto bufs   = DefVec();
    auto slots  = DefMap<size_t>();
    auto values = DefMap<size_t>();
    for (size_t j = 0; j != reds.size(); ++j)
        values[reds[j]->proj(2, 1)] = j;
    auto slot = [&](const Def* buf) {
        auto [i, ins] = slots.emplace(buf, bufs.size());
        if (ins) bufs.emplace_back(buf);
        return i->second;
    };
    auto stage = [&](const App* op, bool red) {
        auto mr  = btensor::MapRedPost::of_btensor(rewrite(op->callee())->as<App>());
        auto rk  = *mr.ranks();
        auto st  = RowStage{mr, {}, {}, nullptr, nullptr, nullptr};
        st.comb  = rebuild_lam_global_mem(mr.comb->as_mut<Lam>(), mr.To, w.sym("combGlobal"));
        st.post  = rebuild_lam_global_mem(mr.post->as_mut<Lam>(), mr.Tp, w.sym("postGlobal"));
        st.merge = red && rk.ro != rk.nloops() ? extract_merge_fn(w, st.comb, mr.To, mr.init) : nullptr;
        for (auto in : op->arg(4, 2)->projs(rk.nis))
            if (auto j = values.find(in); j != values.end())
                st.srcs.emplace_back(RowSrc{true, j->second});
            else
                st.srcs.emplace_back(RowSrc{false, slot(in)});
        for (auto in : op->arg(4, 3)->projs(rk.nps))
            st.post_srcs.emplace_back(slot(in));
        return st;
    };
    auto stages = Vector<RowStage>();
    for (auto red : reds)
        stages.emplace_back(stage(red, true));
    auto cells = stage(app, false);
    auto& mr   = cells.mr;

    auto site                       = enter(app, rewrite(app->arg(4, 0)), bufs, w.arr(mr.So, mr.Tp));
    auto arg                        = w.tuple({site.mem, rewrite(app->arg(4, 1)), w.tuple(site.dptrs)});
    auto [fun, call]                = btensor::ds_splice(arg, rewrite(app->type()), "mapReduceRowsGpu");
    auto [fun_mem, host_buf, ptrs]  = fun->var(2, 0)->projs<3>();
    auto dptrs                      = ptrs->projs(bufs.size() + 1);
    auto [h_mem, h_global, h_const] = w.app(w.annex<gpu::auto_init>(), fun_mem)->projs<3>();
    DefVec free_dptrs;
    for (size_t i = 0, e = dptrs.size(); i != e; ++i)
        if (site.owns[i]) free_dptrs.emplace_back(dptrs[i]);

    auto ro       = Lit::as<nat_t>(mr.Ro);
    auto row_dims = Vector<nat_t>(ro - 1, [&](size_t d) { return Lit::as<nat_t>(mr.Sr->proj(ro, d)); });
    auto Cols     = Lit::as<nat_t>(mr.Sr->proj(ro, ro - 1));
    nat_t Rows    = 1;
    for (auto d : row_dims)
        Rows *= d;
    // A warp per row unless a few rows are too long for one, then a work-group per row.
    bool warp = Cols <= 1024 || Rows >= w.driver().arg_nat("gpu", "reduce-cells").value_or(8192);
    nat_t NT  = 32;
    while (!warp && NT * 2 <= 256 && NT * 2 <= Cols)
        NT *= 2;
    nat_t RPG = warp ? w.driver().arg_nat("gpu", "row-warps").value_or(4) : 1;
    auto grid = Grid{(Rows + RPG - 1) / RPG, NT * RPG, Rows};
    auto maps = std::ranges::count_if(stages, [](const RowStage& st) { return !st.merge; });
    log().i("compute the {} rows of {} cells of {} with {} row reductions and {} row maps on GPU with gpu.simt_rows "
            "(NT={}, RPG={})",
            Rows, Cols, mr.Sr, reds.size() - maps, maps, NT, RPG);

    auto arg_tys = DefVec(dptrs.size(), [&](size_t i) { return dptrs[i]->type(); });
    auto kernel  = build_row_kernel(w, stages, cells, row_dims, Cols, NT, RPG, arg_tys, grid);
    if (!kernel->is_closed()) app->blame("its GPU kernel captures values of the host").bail();

    auto after = build_teardown(w, w.tuple({mr.Ro, mr.So, mr.Tp}), free_dptrs, dptrs.back(), site.download, host_buf,
                                fun->var(2, 1));
    fun->set(true, w.app(launch_kernel(w, kernel, dptrs, grid.n_groups, grid.n_items),
                         Defs{w.tuple({h_mem, h_global, h_const}), after}));
    return call;
}

void LowerMapReduce::fold_attn() {
    auto& w = old_world();
    if (!w.driver().arg_nat("gpu", "attn").value_or(1) || !w.driver().arg_nat("gpu", "tf32").value_or(0)
        || !target_has(w, 80))
        return;
    auto map_reduce = [&](const Def* def) -> const App* {
        auto app = def ? def->isa<App>() : nullptr;
        return app && kernels_.contains(app) && Axm::isa<btensor::map_reduce_post>(app) ? app : nullptr;
    };
    auto producer = [&](const Def* buf) -> const App* {
        auto ex = buf->isa<Extract>();
        return ex && Lit::isa(ex->index()) == 1 ? map_reduce(ex->tuple()) : nullptr;
    };
    auto extents = [](const btensor::MapRedPost& mr) {
        auto rn = Lit::as<nat_t>(mr.Rn);
        return Vector<nat_t>(rn, [&](size_t d) { return Lit::isa<nat_t>(mr.Sr->proj(rn, d)).value_or(0); });
    };
    auto f32    = [](const Def* T) { return math::isa_f(T) == 32; };
    auto global = [&](const Def* fn, const Def* T, const char* name) {
        return rebuild_lam_global_mem(fn->as_mut<Lam>(), T, w.sym(name));
    };
    auto all = [](nat_t n) { return Vector<nat_t>(n, [](size_t d) { return d; }); };
    // A contraction `Σ a · b` of two F32 inputs over one reduction loop that writes its loops in order.
    auto contraction = [&](const btensor::MapRedPost& mr) {
        auto rk = mr.ranks();
        if (!rk || rk->nis != 2 || rk->rr != 1 || rk->ro < 2) return false;
        if (!f32(mr.Tis->proj(2, 0)) || !f32(mr.Tis->proj(2, 1)) || !f32(mr.To) || !f32(mr.Tp)) return false;
        auto ext = extents(mr);
        if (std::ranges::contains(ext, nat_t(0)) || !map_shape(w, mr.map_out, rk->ro, ext, all(rk->ro), {}))
            return false;
        return is_canonical_f32_mac(global(mr.comb, mr.To, "combGlobal"), mr.init);
    };
    // The result of @p op that only the kernels @p readers read and that never reaches the host.
    auto internal = [&](const App* op, std::initializer_list<const App*> readers) {
        auto uses = fe::lookup(uses_, op->proj(2, 1));
        auto dst  = kernel_dst(op)->isa<Extract>();
        if (!uses || uses->host || uses->opaque || !uses->writers.empty() || download_.contains(op)) return false;
        if (!dst || !unallocated_.contains(dst->tuple())) return false;
        return std::ranges::all_of(uses->kernels, [&](const App* k) { return std::ranges::contains(readers, k); });
    };

    for (auto def : DefVec(kernels_.begin(), kernels_.end())) {
        auto pv = map_reduce(def);
        if (!pv || folded_.contains(pv) || rows_.contains(pv)) continue;
        auto mr2 = btensor::MapRedPost::of_btensor(pv->callee()->as<App>());
        if (!contraction(mr2)) continue;
        auto cells = producer(pv->arg(4, 2)->proj(2, 0));
        auto rows  = cells ? rows_.find(cells) : rows_.end();
        if (rows == rows_.end() || rows->second.size() != 2) continue;
        auto skip = [&](const char* why) { log().d("gpu.attn skip {}: {}", mr2.Sr, why); };
        auto max  = rows->second[0];
        auto sum  = rows->second[1];

        const App* qk = nullptr;
        for (auto op : {max, sum, cells}) {
            auto mr  = btensor::MapRedPost::of_btensor(op->callee()->as<App>());
            auto nis = Lit::as<nat_t>(mr.nis);
            for (auto in : op->arg(4, 2)->projs(nis))
                if (auto p = producer(in); p && !folded_.contains(p) && !rows_.contains(p)
                                           && contraction(btensor::MapRedPost::of_btensor(p->callee()->as<App>()))) {
                    if (qk && qk != p) qk = cells;
                    if (!qk) qk = p;
                }
        }
        if (!qk || qk == cells) {
            skip("scores");
            continue;
        }
        auto parts = attn_parts(qk, max, sum, cells, pv);
        if (!parts) {
            skip("qk");
            continue;
        }
        auto& mr1 = parts->qk;
        auto& mrc = parts->cells;
        auto rk1  = *mr1.ranks();
        auto rk2  = *mr2.ranks();
        auto rkc  = mrc.ranks();
        auto ext1 = extents(mr1), ext2 = extents(mr2), extc = extents(mrc);
        if (!rkc || rkc->rr != 0 || std::ranges::contains(extc, nat_t(0))) {
            skip("cells");
            continue;
        }
        auto rc = rkc->ro;
        auto Lq = ext2[rk2.ro - 2], Dv = ext2[rk2.ro - 1], Lk = ext2[rk2.ro], D = ext1[rk1.ro];
        auto NT = w.driver().arg_nat("gpu", "attn-bm").value_or(64) / 16 * 32;
        if (Lq < 16 || Lk < 8 || D % 16 != 0 || Dv % 32 != 0 || D / 4 > NT || Dv / 4 > NT || extc[rc - 2] != Lq
            || extc[rc - 1] != Lk || ext1[rk1.ro - 2] != Lq || ext1[rk1.ro - 1] != Lk) {
            skip("shape");
            continue;
        }
        auto ok = map_shape(w, mrc.map_out, rc, extc, all(rc), {});
        for (auto [op, k] : {std::pair{&parts->max, 0}, {&parts->sum, 1}, {&parts->cells, 2}}) {
            auto r = op->ranks();
            ok &= r && r->rr == (k == 2 ? 0 : 1) && extents(*op) == extc;
            ok &= is_identity_post(global(op->post, op->Tp, "postGlobal"), r ? r->nps : 1);
        }
        ok &= Lit::isa<u64>(parts->max.init) == 0xff800000 && Lit::isa<u64>(parts->sum.init) == 0;
        if (!ok) {
            skip("rows");
            continue;
        }
        auto combs
            = std::array{global(parts->max.comb, parts->max.To, "combGlobal"),
                         global(parts->sum.comb, parts->sum.To, "combGlobal"), global(mrc.comb, mrc.To, "combGlobal")};
        if (!softmax_fn(w, *parts, combs)) {
            skip("softmax");
            continue;
        }
        // The kernel sums the rows and `P · V` a block of keys at a time, rescaling the partial sums.
        if (!reduce_order(w, combs[1], parts->sum.To, parts->sum.init)
            || !reduce_order(w, global(mr2.comb, mr2.To, "combGlobal"), mr2.To, mr2.init)) {
            skip("order");
            continue;
        }

        // `P · V` reads `P` at (i, k) of its row and `V` apart from i; the rows read the scores at their own (i, j).
        auto i2 = rk2.ro - 2, n2 = rk2.ro - 1, k2 = rk2.ro;
        auto i1 = rk1.ro - 2, j1 = rk1.ro - 1;
        auto s_map = parts->canon[parts->s_at].map;
        ok         = map_shape(w, mr2.maps->proj(2, 0), rc, ext2, {i2, k2}, {i2, n2, k2});
        ok &= map_shape(w, mr2.maps->proj(2, 1), Lit::as<nat_t>(mr2.Ris->proj(2, 1)), ext2, {}, {i2});
        ok &= map_shape(w, s_map, rk1.ro, extc, {rc - 2, rc - 1}, {rc - 2, rc - 1});
        ok &= map_shape(w, mr1.maps->proj(2, 0), Lit::as<nat_t>(mr1.Ris->proj(2, 0)), ext1, {}, {j1});
        ok &= map_shape(w, mr1.maps->proj(2, 1), Lit::as<nat_t>(mr1.Ris->proj(2, 1)), ext1, {}, {i1});
        if (!ok) {
            skip("maps");
            continue;
        }
        if (!steps_flat(w, mr1, 1, rk1.ro, D) || !steps_flat(w, mr2, 1, n2, Dv)) {
            skip("kv_not_16_bytes");
            continue;
        }
        auto am = attn_maps(*parts);
        if (std::ranges::any_of(attn_opnds(*parts), [&](AttnOpnd o) {
                auto st = am.strides(w, o);
                bool kv = o.kind == AttnOpnd::K || o.kind == AttnOpnd::V;
                if (o.kind == AttnOpnd::Canon && buffer_lit(parts->canon[o.idx].buf)) return false;
                return !st || (kv && (st->second != 1 || st->first % 4 != 0));
            })) {
            skip("not_affine");
            continue;
        }
        if (!internal(qk, {max, sum, cells}) || !internal(cells, {pv})) {
            skip("escapes");
            continue;
        }
        auto where = position(pv);
        if (std::ranges::any_of(std::array{qk, max, sum, cells}, [&](const App* op) {
                auto pos = position(op);
                return pos.root != where.root || pos.depth >= where.depth;
            })) {
            skip("chain");
            continue;
        }

        rows_.erase(cells);
        folded_.emplace(qk);
        folded_.emplace(cells);
        attn_[pv] = Attn{qk, max, sum, cells};
        for (auto& [buf, last] : last_)
            if (last == qk || last == max || last == sum || last == cells) last = pv;
        log().i("fuse attention {} into one kernel", mr2.Sr);
    }
}

const Def* LowerMapReduce::lower_attn(const App* app) {
    auto& w  = new_world();
    auto& at = attn_[app];
    auto old = *attn_parts(at.qk, at.max, at.sum, at.cells, app);

    auto rw   = [&](const App* op) { return btensor::MapRedPost::of_btensor(rewrite(op->callee())->as<App>()); };
    auto post = [&](const btensor::MapRedPost& mr) {
        return rebuild_lam_global_mem(mr.post->as_mut<Lam>(), mr.Tp, w.sym("postGlobal"));
    };
    auto comb = [&](const btensor::MapRedPost& mr) {
        return rebuild_lam_global_mem(mr.comb->as_mut<Lam>(), mr.To, w.sym("combGlobal"));
    };
    auto parts = AttnParts{rw(at.qk), rw(at.max), rw(at.sum), rw(at.cells), rw(app), {}, old.idx, old.s_at};
    for (auto c : old.canon)
        parts.canon.emplace_back(RowIn{nullptr, rewrite(c.map)});
    auto [score_fn, ex] = *softmax_fn(w, parts, {comb(parts.max), comb(parts.sum), comb(parts.cells)});
    auto am             = attn_maps(parts);

    // The old buffer of each operand.
    auto buf_of = [&](AttnOpnd o) -> const Def* {
        switch (o.kind) {
            case AttnOpnd::Q: return at.qk->arg(4, 2)->proj(2, 0);
            case AttnOpnd::K: return at.qk->arg(4, 2)->proj(2, 1);
            case AttnOpnd::V: return app->arg(4, 2)->proj(2, 1);
            case AttnOpnd::Canon: return old.canon[o.idx].buf;
            case AttnOpnd::QkPost: return at.qk->arg(4, 3)->proj(Lit::as<nat_t>(old.qk.nps), o.idx);
            case AttnOpnd::PvPost: return app->arg(4, 3)->proj(Lit::as<nat_t>(old.pv.nps), o.idx);
            case AttnOpnd::Out: return nullptr;
        }
        std::unreachable();
    };
    auto bufs  = DefVec();
    auto slots = DefMap<size_t>();
    auto opnds = attn_opnds(old);
    for (auto o : opnds)
        if (auto buf = buf_of(o); buf && !buffer_lit(buf) && slots.emplace(buf, bufs.size()).second)
            bufs.emplace_back(buf);
    auto slot  = [&](AttnOpnd o) { return o.kind == AttnOpnd::Out ? bufs.size() : slots.at(buf_of(o)); };
    auto value = [&](AttnOpnd o) -> const Def* {
        auto lit = o.kind == AttnOpnd::Out ? nullptr : buffer_lit(buf_of(o));
        return lit ? rewrite(lit) : nullptr;
    };
    auto strides = [&](AttnOpnd o) { return *am.strides(w, o); };

    auto& mr2                       = parts.pv;
    auto site                       = enter(app, rewrite(app->arg(4, 0)), bufs, w.arr(mr2.So, mr2.Tp));
    auto arg                        = w.tuple({site.mem, rewrite(app->arg(4, 1)), w.tuple(site.dptrs)});
    auto [fun, call]                = btensor::ds_splice(arg, rewrite(app->type()), "attnGpu");
    auto [fun_mem, host_buf, ptrs]  = fun->var(2, 0)->projs<3>();
    auto dptrs                      = ptrs->projs(bufs.size() + 1);
    auto [h_mem, h_global, h_const] = w.app(w.annex<gpu::auto_init>(), fun_mem)->projs<3>();
    DefVec free_dptrs;
    for (size_t i = 0, e = dptrs.size(); i != e; ++i)
        if (site.owns[i]) free_dptrs.emplace_back(dptrs[i]);

    nat_t B = 1;
    for (auto d : am.batch_dims)
        B *= d;
    auto& drv    = w.driver();
    nat_t BM     = drv.arg_nat("gpu", "attn-bm").value_or(64);
    nat_t BN     = drv.arg_nat("gpu", "attn-bn").value_or(64);
    nat_t Stages = drv.arg_nat("gpu", "attn-stages").value_or(2);
    auto grid    = Grid{B * ((am.Lq + BM - 1) / BM), BM / 16 * 32, B * am.Lq * am.Dv};
    log().i("compute the attention over {} with gpu.{} (BM={}, BN={}, Stages={})", mr2.Sr,
            w.driver().arg_nat("gpu", "aam").value_or(0) != 0 ? "aam_run" : "tc_attn_kernel", BM, BN, Stages);

    auto arg_tys = DefVec(dptrs.size(), [&](size_t i) { return dptrs[i]->type(); });
    auto order   = std::min(reduce_order(w, comb(parts.qk), parts.qk.To, parts.qk.init),
                            reduce_order(w, comb(mr2), mr2.To, mr2.init));
    auto kernel  = build_attn_kernel(w, am, slot, strides, value, post(parts.qk), post(mr2), score_fn, ex, BM, BN,
                                     Stages, order, arg_tys, grid);
    if (!kernel->is_closed()) app->blame("its GPU kernel captures values of the host").bail();

    auto after = build_teardown(w, w.tuple({mr2.Ro, mr2.So, mr2.Tp}), free_dptrs, dptrs.back(), site.download, host_buf,
                                fun->var(2, 1));
    fun->set(true, w.app(launch_kernel(w, kernel, dptrs, grid.n_groups, grid.n_items),
                         Defs{w.tuple({h_mem, h_global, h_const}), after}));
    return call;
}

} // namespace mim::plug::gpu::phase
