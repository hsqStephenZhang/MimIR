#include "mim/plug/sched/math_spec.h"

#include <charconv>
#include <cmath>

#include <bit>
#include <format>
#include <limits>
#include <string_view>
#include <utility>

#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/world.h>

#include <mim/plug/core/core.h>
#include <mim/plug/vec/vec.h>

#include "mim/plug/sched/elab.h"

namespace mim::plug::sched {

namespace {

thread_local MathSpec tls_math_spec = MathSpec::Torch;

constexpr u64 fast_arith_bits = std::to_underlying(math::Mode::contract) | std::to_underlying(math::Mode::arcp)
                              | std::to_underlying(math::Mode::nsz) | std::to_underlying(math::Mode::reassoc);

double ieee754_max(double a, double b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    if (a == 0.0 && b == 0.0) return (std::signbit(a) && std::signbit(b)) ? -0.0 : +0.0;
    return a > b ? a : b;
}

double ieee754_min(double a, double b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    if (a == 0.0 && b == 0.0) return (std::signbit(a) || std::signbit(b)) ? -0.0 : +0.0;
    return a < b ? a : b;
}

double fast_max(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0 && b == 0.0) return (std::signbit(a) && std::signbit(b)) ? -0.0 : +0.0;
    return a > b ? a : b;
}

double fast_min(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0 && b == 0.0) return (std::signbit(a) || std::signbit(b)) ? -0.0 : +0.0;
    return a < b ? a : b;
}

// PyTorch's CPU kernels propagate NaN and leave the order of -0 and +0 open, which is `nsz`.
double spec_max(double a, double b, MathSpec spec) { return propagates_nan(spec) ? ieee754_max(a, b) : fast_max(a, b); }

double spec_min(double a, double b, MathSpec spec) { return propagates_nan(spec) ? ieee754_min(a, b) : fast_min(a, b); }

enum class ExprK { Arg, Const, Add, Sub, Mul, Div, Max, Min, Exp, Tanh, Sqrt, Erf, Eq, Sel };

struct Expr {
    ExprK k;
    size_t idx = 0;
    float val  = 0.0f;
    int a      = -1;
    int b      = -1;
    int c      = -1;
};

struct OpTree {
    std::vector<Expr> nodes;

    int arg(size_t i) {
        nodes.push_back({ExprK::Arg, i, 0.0f, -1, -1, -1});
        return int(nodes.size()) - 1;
    }
    int lit(float v) {
        nodes.push_back({ExprK::Const, 0, v, -1, -1, -1});
        return int(nodes.size()) - 1;
    }
    int bin(ExprK k, int a, int b) {
        nodes.push_back({k, 0, 0.0f, a, b, -1});
        return int(nodes.size()) - 1;
    }
    int un(ExprK k, int a) {
        nodes.push_back({k, 0, 0.0f, a, -1, -1});
        return int(nodes.size()) - 1;
    }
    int add(int a, int b) { return bin(ExprK::Add, a, b); }
    int sub(int a, int b) { return bin(ExprK::Sub, a, b); }
    int mul(int a, int b) { return bin(ExprK::Mul, a, b); }
    int div(int a, int b) { return bin(ExprK::Div, a, b); }
    int max(int a, int b) { return bin(ExprK::Max, a, b); }
    int eq(int a, int b) { return bin(ExprK::Eq, a, b); }
    int sel(int cond, int t, int f) {
        nodes.push_back({ExprK::Sel, 0, 0.0f, cond, t, f});
        return int(nodes.size()) - 1;
    }
    int exp(int a) { return un(ExprK::Exp, a); }
    int tanh(int a) { return un(ExprK::Tanh, a); }
    int sqrt(int a) { return un(ExprK::Sqrt, a); }
    int erf(int a) { return un(ExprK::Erf, a); }
};

// Single definition of every numbered operator in `sched.ops`.
OpTree build_op(u64 op, MathSpec spec) {
    constexpr float kSqrt1_2   = 0.70710678118654752440f; // M_SQRT1_2
    constexpr float kGeluBeta  = 0.7978845608028654f;     // sqrt(2 / pi)
    constexpr float kGeluKappa = 0.044715f;
    constexpr float kEps       = 1e-5f;

    OpTree t;
    switch (op) {
        case 0: t.arg(0); break;                     // copy
        case 1: t.mul(t.arg(0), t.arg(1)); break;    // mul
        case 2: t.add(t.arg(0), t.arg(1)); break;    // add
        case 3: t.max(t.arg(0), t.lit(0.0f)); break; // relu
        case 4: {                                    // gelu_add: PyTorch default exact erf form
            int v = t.add(t.arg(0), t.arg(1));
            int e = t.erf(t.mul(v, t.lit(kSqrt1_2)));
            t.mul(t.mul(t.lit(0.5f), v), t.add(t.lit(1.0f), e));
            break;
        }
        case 5: { // exp_sub: (-inf, -inf) maps to +0.0 so fully masked online-softmax tiles do not produce NaN.
            int x  = t.arg(0);
            int y  = t.arg(1);
            int ni = t.lit(-std::numeric_limits<float>::infinity());
            if (spec == MathSpec::Fast) {
                // Replace `y == -inf` with a finite floor (`-1e30f`) invariant across each softmax row so LLVM hoists
                // the single guard out of the tile, while preserving `(-inf, -inf) -> +0.0`, NaN propagation, and
                // bit-exact `exp(x - y)` for all finite `y`.
                int ym = t.sel(t.eq(y, ni), t.lit(-1e30f), y);
                t.exp(t.sub(x, ym));
            } else {
                int e  = t.exp(t.sub(x, y));
                int in = t.sel(t.eq(y, ni), t.lit(0.0f), e);
                t.sel(t.eq(x, ni), in, e);
            }
            break;
        }
        case 6: t.div(t.arg(0), t.arg(1)); break;                                      // div
        case 7: t.max(t.add(t.mul(t.arg(0), t.arg(1)), t.arg(2)), t.lit(0.0f)); break; // relu_fma
        case 8: t.sub(t.arg(0), t.arg(1)); break;                                      // sub
        case 9: t.max(t.add(t.arg(0), t.arg(1)), t.lit(0.0f)); break;                  // relu_add
        case 10: t.add(t.mul(t.arg(0), t.arg(1)), t.arg(2)); break;                    // fma
        case 11: {                                                                     // sq_sub
            int d = t.sub(t.arg(0), t.arg(1));
            t.mul(d, d);
            break;
        }
        case 12: { // rsqrt_sq: legacy placeholder 1 / sqrt(r0^2 + 1e-5)
            int x = t.arg(0);
            t.div(t.lit(1.0f), t.sqrt(t.add(t.mul(x, x), t.lit(kEps))));
            break;
        }
        case 13: t.mul(t.sub(t.arg(0), t.arg(1)), t.arg(2)); break;               // sub_mul
        case 14: t.div(t.lit(1.0f), t.sqrt(t.add(t.arg(0), t.lit(kEps)))); break; // rsqrt_eps
        case 15: t.div(t.lit(1.0f), t.sqrt(t.add(t.arg(0), t.arg(1)))); break;    // rsqrt_add
        case 16: { // gelu_tanh_add: PyTorch approximate="tanh"
            int v    = t.add(t.arg(0), t.arg(1));
            int cube = t.mul(v, t.mul(v, v));
            int arg  = t.mul(t.lit(kGeluBeta), t.add(v, t.mul(t.lit(kGeluKappa), cube)));
            t.mul(t.mul(t.lit(0.5f), v), t.add(t.lit(1.0f), t.tanh(arg)));
            break;
        }
        case op_select_nz: // (r0 == 0) ? +0.0 : r1, used to guard Chan et al. merge on empty counts.
            t.sel(t.eq(t.arg(0), t.lit(0.0f)), t.lit(0.0f), t.arg(1));
            break;
        default: throw ir::Violation{std::format("unknown operator {}", op)};
    }
    return t;
}

double eval_scalar_impl(const Def* d, Lam* lam, const std::vector<double>& r, MathSpec spec);

bool eval_cond(const Def* d, Lam* lam, const std::vector<double>& r, MathSpec spec) {
    if (auto l = Lit::isa(d)) return *l != 0;
    if (auto c = Axm::isa<math::cmp>(d)) {
        auto [x, y] = c->args<2>([&](const Def* o) { return eval_scalar_impl(o, lam, r, spec); });
        auto bits   = fe::to_underlying(c.id());
        if (std::isnan(x) || std::isnan(y)) return (bits & 8) != 0;
        if (x > y) return (bits & 4) != 0;
        if (x < y) return (bits & 2) != 0;
        return (bits & 1) != 0;
    }
    throw ir::Violation{std::format("the reference interpreter cannot evaluate condition `{}`", d)};
}

double eval_scalar_impl(const Def* d, Lam* lam, const std::vector<double>& r, MathSpec spec) {
    bool f32 = spec == MathSpec::Strict && math::isa_f(d->type()) == 32;
    auto rnd = [&](double x) { return f32 ? double(float(x)) : x; };

    if (d == lam->var()) {
        if (r.size() == 1) return rnd(r[0]);
    } else if (auto l = d->isa<Lit>()) {
        auto w = math::isa_f(l->type());
        if (w == 32) return double(std::bit_cast<float>(u32(l->get<u64>())));
        if (w == 64) return std::bit_cast<double>(l->get<u64>());
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) {
        if (auto i = Lit::isa(ex->index()); i && *i < r.size()) return rnd(r[*i]);
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple()->isa<Tuple>()) {
        auto tup = ex->tuple()->as<Tuple>();
        if (auto i = Lit::isa(ex->index()); i && *i < tup->num_ops())
            return eval_scalar_impl(tup->op(*i), lam, r, spec);
        if (tup->num_ops() == 2) {
            bool cond = eval_cond(ex->index(), lam, r, spec);
            return eval_scalar_impl(tup->op(cond ? 1 : 0), lam, r, spec);
        }
    } else if (auto app = d->isa<App>();
               app && app->callee()->isa_mut<Lam>() && app->callee()->as_mut<Lam>()->is_set()) {
        auto f = app->callee()->as_mut<Lam>();
        std::vector<double> args;
        for (auto a : app->args())
            args.push_back(eval_scalar_impl(a, lam, r, spec));
        return eval_scalar_impl(f->body(), f, args, spec);
    } else if (auto a = Axm::isa<math::arith>(d)) {
        auto [x, y] = a->args<2>([&](const Def* o) { return eval_scalar_impl(o, lam, r, spec); });
        if (f32) {
            float fx = float(x), fy = float(y);
            switch (a.id()) {
                case math::arith::add: return double(fx + fy);
                case math::arith::sub: return double(fx - fy);
                case math::arith::mul: return double(fx * fy);
                case math::arith::div: return double(fx / fy);
                case math::arith::rem: return double(std::fmodf(fx, fy));
            }
        }
        switch (a.id()) {
            case math::arith::add: return x + y;
            case math::arith::sub: return x - y;
            case math::arith::mul: return x * y;
            case math::arith::div: return x / y;
            case math::arith::rem: return std::fmod(x, y);
        }
    } else if (auto e = Axm::isa<math::extrema>(d)) {
        auto [x, y] = e->args<2>([&](const Def* o) { return eval_scalar_impl(o, lam, r, spec); });
        bool is_min = e.id() == math::extrema::fmin || e.id() == math::extrema::ieee754min;
        return rnd(is_min ? spec_min(rnd(x), rnd(y), spec) : spec_max(rnd(x), rnd(y), spec));
    } else if (auto e = Axm::isa<math::exp>(d)) {
        auto x = eval_scalar_impl(e->arg(), lam, r, spec);
        switch (e.id()) {
            case math::exp::exp: return f32 ? double(std::expf(float(x))) : std::exp(x);
            case math::exp::exp2: return f32 ? double(std::exp2f(float(x))) : std::exp2(x);
            case math::exp::log: return f32 ? double(std::logf(float(x))) : std::log(x);
            case math::exp::log2: return f32 ? double(std::log2f(float(x))) : std::log2(x);
            default: break;
        }
    } else if (auto t = Axm::isa<math::tri>(d)) {
        auto x = eval_scalar_impl(t->arg(), lam, r, spec);
        switch (t.id()) {
            case math::tri::tanh: return f32 ? double(std::tanhf(float(x))) : std::tanh(x);
            case math::tri::sin: return f32 ? double(std::sinf(float(x))) : std::sin(x);
            case math::tri::cos: return f32 ? double(std::cosf(float(x))) : std::cos(x);
            default: break;
        }
    } else if (auto q = Axm::isa<math::rt>(d)) {
        auto x = eval_scalar_impl(q->arg(), lam, r, spec);
        if (q.id() == math::rt::sq) return f32 ? double(std::sqrtf(float(x))) : std::sqrt(x);
        return f32 ? double(std::cbrtf(float(x))) : std::cbrt(x);
    } else if (auto f = Axm::isa<math::er>(d)) {
        auto x = eval_scalar_impl(f->arg(), lam, r, spec);
        if (f.id() == math::er::f) return f32 ? double(std::erff(float(x))) : std::erf(x);
        return f32 ? double(std::erfcf(float(x))) : std::erfc(x);
    } else if (auto b = Axm::isa<math::abs>(d)) {
        auto x = eval_scalar_impl(b->arg(), lam, r, spec);
        return f32 ? double(std::fabsf(float(x))) : std::abs(x);
    }
    throw ir::Violation{std::format("the reference interpreter cannot evaluate `{}` in an operator", d)};
}

const Def* rewrite_expr(World& w, const Def* d, Lam* lam, const Def* cur_arg, MathSpec spec, DefMap<const Def*>& memo) {
    if (d == lam->var()) return cur_arg;
    if (auto it = memo.find(d); it != memo.end()) return it->second;

    const Def* res = d;
    auto rw        = [&](const Def* o) { return rewrite_expr(w, o, lam, cur_arg, spec, memo); };

    if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) {
        res = w.extract(cur_arg, ex->index());
    } else if (auto app = d->isa<App>();
               app && app->callee()->isa_mut<Lam>() && app->callee()->as_mut<Lam>()->is_set()) {
        auto f     = app->callee()->as_mut<Lam>();
        auto f_arg = rw(app->arg());
        DefMap<const Def*> inner;
        res = rewrite_expr(w, f->body(), f, f_arg, spec, inner);
    } else if (auto a = Axm::isa<math::arith>(d)) {
        auto [x, y] = a->args<2>(rw);
        res         = w.call(a.id(), math::mode(w, arith_mode(spec)), Defs{x, y});
    } else if (auto e = Axm::isa<math::extrema>(d)) {
        auto [x, y] = e->args<2>(rw);
        bool is_min = e.id() == math::extrema::fmin || e.id() == math::extrema::ieee754min;
        auto id     = propagates_nan(spec) ? (is_min ? math::extrema::ieee754min : math::extrema::ieee754max)
                                           : (is_min ? math::extrema::fmin : math::extrema::fmax);
        res         = w.call(id, math::mode(w, extrema_mode(spec)), Defs{x, y});
    } else if (auto c = Axm::isa<math::cmp>(d)) {
        auto [x, y] = c->args<2>(rw);
        res         = w.call(c.id(), math::mode(w, math::Mode::none), Defs{x, y});
    } else if (auto e = Axm::isa<math::exp>(d)) {
        res = w.call(e.id(), math::mode(w, trans_mode(spec)), rw(e->arg()));
    } else if (auto f = Axm::isa<math::er>(d)) {
        res = w.call(f.id(), math::mode(w, trans_mode(spec)), rw(f->arg()));
    } else if (auto t = Axm::isa<math::tri>(d)) {
        res = w.call(t.id(), math::mode(w, trans_mode(spec)), rw(t->arg()));
    } else if (auto q = Axm::isa<math::rt>(d)) {
        res = w.call(q.id(), math::mode(w, trans_mode(spec)), rw(q->arg()));
    } else if (auto b = Axm::isa<math::abs>(d)) {
        res = w.call<math::abs>(math::mode(w, math::Mode::none), rw(b->arg()));
    } else if (auto tup = d->isa<Tuple>()) {
        DefVec ops;
        ops.reserve(tup->num_ops());
        for (auto o : tup->ops())
            ops.push_back(rw(o));
        res = w.tuple(ops);
    } else if (auto ex = d->isa<Extract>()) {
        res = w.extract(rw(ex->tuple()), rw(ex->index()));
    } else if (auto app = d->isa<App>()) {
        res = w.app(rw(app->callee()), rw(app->arg()));
    }

    return memo[d] = res;
}

const Def* zip1(World& w, nat_t lanes, const Def* f, const Def* in_ty, const Def* out_ty, const Def* x) {
    return w.app(w.app(w.app(w.app(w.annex<vec::zip>(), {w.lit_nat(1), w.lit_nat(lanes)}), {in_ty, out_ty}), f), x);
}

const Def* zip2(World& w, nat_t lanes, const Def* f, const Def* in_ty, const Def* out_ty, const Def* x, const Def* y) {
    return w.app(
        w.app(w.app(w.app(w.annex<vec::zip>(), {w.lit_nat(2), w.lit_nat(lanes)}), {w.pack(2, in_ty), out_ty}), f),
        {x, y});
}

const Def* vec_select(World& w, nat_t lanes, const Def* elem_ty, const Def* c, const Def* t, const Def* f) {
    return w.app(w.app(w.app(w.annex<vec::select>(), w.lit_nat(lanes)), elem_ty), {c, t, f});
}

bool can_vec_expr(const Def* d, Lam* lam, DefMap<bool>& memo) {
    if (d == lam->var()) return true;
    if (auto it = memo.find(d); it != memo.end()) return it->second;

    bool ok = false;
    auto go = [&](const Def* o) { return can_vec_expr(o, lam, memo); };

    if (auto l = d->isa<Lit>()) {
        ok = math::isa_f(l->type()) == 32 || l->type()->isa<Idx>();
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) {
        ok = Lit::isa(ex->index()).has_value();
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple()->isa<Tuple>()) {
        auto tup = ex->tuple()->as<Tuple>();
        if (auto i = Lit::isa(ex->index()); i && *i < tup->num_ops())
            ok = go(tup->op(*i));
        else if (tup->num_ops() == 2 && math::isa_f(d->type()) == 32)
            ok = go(ex->index()) && go(tup->op(0)) && go(tup->op(1));
    } else if (auto app = d->isa<App>();
               app && app->callee()->isa_mut<Lam>() && app->callee()->as_mut<Lam>()->is_set()) {
        auto f = app->callee()->as_mut<Lam>();
        DefMap<bool> inner;
        ok = go(app->arg()) && can_vec_expr(f->body(), f, inner);
    } else if (auto a = Axm::isa<math::arith>(d)) {
        ok = math::isa_f(d->type()) == 32 && go(a->arg(2, 0)) && go(a->arg(2, 1));
    } else if (auto e = Axm::isa<math::extrema>(d)) {
        ok = math::isa_f(d->type()) == 32 && go(e->arg(2, 0)) && go(e->arg(2, 1));
    } else if (auto c = Axm::isa<math::cmp>(d)) {
        ok = math::isa_f(c->arg(2, 0)->type()) == 32 && go(c->arg(2, 0)) && go(c->arg(2, 1));
    } else if (auto q = Axm::isa<math::rt>(d)) {
        ok = q.id() == math::rt::sq && math::isa_f(d->type()) == 32 && go(q->arg());
    } else if (auto b = Axm::isa<math::abs>(d)) {
        ok = math::isa_f(d->type()) == 32 && go(b->arg());
    } else if (auto e = Axm::isa<math::exp>(d)) {
        ok = e.id() == math::exp::exp && math::isa_f(d->type()) == 32 && go(e->arg());
    } else if (auto f = Axm::isa<math::er>(d)) {
        ok = f.id() == math::er::f && math::isa_f(d->type()) == 32 && go(f->arg());
    } else if (auto t = Axm::isa<math::tri>(d)) {
        ok = t.id() == math::tri::tanh && math::isa_f(d->type()) == 32 && go(t->arg());
    } else if (auto tup = d->isa<Tuple>()) {
        ok = true;
        for (auto o : tup->ops())
            if (!go(o)) {
                ok = false;
                break;
            }
    }
    return memo[d] = ok;
}

const Def* rewrite_expr_reg(World& w,
                            const Def* d,
                            Lam* lam,
                            const Def* cur_arg,
                            MathSpec spec,
                            nat_t lanes,
                            DefMap<const Def*>& memo) {
    if (d == lam->var()) return cur_arg;
    if (auto it = memo.find(d); it != memo.end()) return it->second;

    auto f32       = w.annex<math::F32>();
    auto pe        = w.annex<math::f32>();
    auto am        = math::mode(w, arith_mode(spec));
    auto tm        = math::mode(w, trans_mode(spec));
    auto em        = math::mode(w, extrema_mode(spec));
    auto cm        = math::mode(w, math::Mode::none);
    auto rw        = [&](const Def* o) { return rewrite_expr_reg(w, o, lam, cur_arg, spec, lanes, memo); };
    const Def* res = nullptr;

    if (auto l = d->isa<Lit>()) {
        res = w.pack(lanes, l);
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) {
        res = w.extract(cur_arg, ex->index());
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple()->isa<Tuple>()) {
        auto tup = ex->tuple()->as<Tuple>();
        if (auto i = Lit::isa(ex->index()); i && *i < tup->num_ops()) {
            res = rw(tup->op(*i));
        } else {
            auto vc = rw(ex->index());
            auto vf = rw(tup->op(0));
            auto vt = rw(tup->op(1));
            res     = vec_select(w, lanes, f32, vc, vt, vf);
        }
    } else if (auto app = d->isa<App>();
               app && app->callee()->isa_mut<Lam>() && app->callee()->as_mut<Lam>()->is_set()) {
        auto f     = app->callee()->as_mut<Lam>();
        auto f_arg = rw(app->arg());
        DefMap<const Def*> inner;
        res = rewrite_expr_reg(w, f->body(), f, f_arg, spec, lanes, inner);
    } else if (auto a = Axm::isa<math::arith>(d)) {
        auto [x, y] = a->args<2>(rw);
        res         = zip2(w, lanes, w.app(w.app(w.annex(a.id()), am), pe), f32, f32, x, y);
    } else if (auto e = Axm::isa<math::extrema>(d)) {
        auto [x, y] = e->args<2>(rw);
        bool is_min = e.id() == math::extrema::fmin || e.id() == math::extrema::ieee754min;
        auto id     = propagates_nan(spec) ? (is_min ? math::extrema::ieee754min : math::extrema::ieee754max)
                                           : (is_min ? math::extrema::fmin : math::extrema::fmax);
        res         = zip2(w, lanes, w.app(w.app(w.annex(id), em), pe), f32, f32, x, y);
    } else if (auto c = Axm::isa<math::cmp>(d)) {
        auto [x, y] = c->args<2>(rw);
        res         = zip2(w, lanes, w.app(w.app(w.annex(c.id()), cm), pe), f32, w.type_bool(), x, y);
    } else if (auto q = Axm::isa<math::rt>(d)) {
        res = zip1(w, lanes, w.app(w.app(w.annex(q.id()), tm), pe), f32, f32, rw(q->arg()));
    } else if (auto b = Axm::isa<math::abs>(d)) {
        res = zip1(w, lanes, w.app(w.app(w.annex<math::abs>(), cm), pe), f32, f32, rw(b->arg()));
    } else if (auto e = Axm::isa<math::exp>(d)) {
        res = zip1(w, lanes, w.app(w.app(w.annex(e.id()), tm), pe), f32, f32, rw(e->arg()));
    } else if (auto f = Axm::isa<math::er>(d)) {
        res = zip1(w, lanes, w.app(w.app(w.annex(f.id()), tm), pe), f32, f32, rw(f->arg()));
    } else if (auto t = Axm::isa<math::tri>(d)) {
        res = zip1(w, lanes, w.app(w.app(w.annex(t.id()), tm), pe), f32, f32, rw(t->arg()));
    } else if (auto tup = d->isa<Tuple>()) {
        DefVec ops;
        ops.reserve(tup->num_ops());
        for (auto o : tup->ops())
            ops.push_back(rw(o));
        res = w.tuple(ops);
    }

    return memo[d] = res;
}

} // namespace

MathSpec math_spec(const Driver& driver) {
    MathSpec res = MathSpec::Torch;
    for (const auto& a : driver.args("sched")) {
        if (a.starts_with("math=")) {
            auto v = std::string_view(a).substr(5);
            if (v == "torch")
                res = MathSpec::Torch;
            else if (v == "strict")
                res = MathSpec::Strict;
            else if (v == "fast")
                res = MathSpec::Fast;
            else
                throw ir::Violation{
                    std::format("unknown math specification `{}`; expected `torch`, `strict`, or `fast`", v)};
        }
    }
    return res;
}

nat_t cpu_lanes(const Driver& driver) {
    nat_t lanes = 8;
    for (const auto& a : driver.args("sched")) {
        if (a.starts_with("lanes=")) {
            auto v       = std::string_view(a).substr(6);
            nat_t n      = 0;
            auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
            if (ec != std::errc{} || p != v.data() + v.size() || !std::has_single_bit(n) || n > 16)
                throw ir::Violation{
                    std::format("invalid `sched:lanes={}`; expected a power of two in {{1, 2, 4, 8, 16}}", v)};
            lanes = n;
        }
    }
    return lanes;
}

std::optional<MathSpec> math_spec_from_nat(nat_t n) {
    if (n <= std::to_underlying(MathSpec::Fast)) return static_cast<MathSpec>(n);
    return std::nullopt;
}

math::Mode arith_mode(MathSpec spec) {
    switch (spec) {
        case MathSpec::Torch: return math::Mode::contract;
        case MathSpec::Strict: return math::Mode::none;
        case MathSpec::Fast: return static_cast<math::Mode>(fast_arith_bits);
    }
    std::unreachable();
}

math::Mode trans_mode(MathSpec spec) {
    switch (spec) {
        case MathSpec::Torch: return math::Mode::none;
        case MathSpec::Strict: return math::Mode::libm;
        case MathSpec::Fast: return math::Mode::afn;
    }
    std::unreachable();
}

math::Mode extrema_mode(MathSpec spec) {
    switch (spec) {
        case MathSpec::Torch: return math::Mode::nsz;
        case MathSpec::Strict: return math::Mode::none;
        case MathSpec::Fast: return math::Mode::none;
    }
    std::unreachable();
}

bool propagates_nan(MathSpec spec) { return spec != MathSpec::Fast; }

MathSpec active_math_spec() { return tls_math_spec; }

ScopedMathSpec::ScopedMathSpec(MathSpec ms)
    : prev(tls_math_spec) {
    tls_math_spec = ms;
}

ScopedMathSpec::~ScopedMathSpec() { tls_math_spec = prev; }

bool math_spec_close(double got, double want, double tol, MathSpec spec) {
    if (std::isnan(want)) return std::isnan(got);
    if (std::isnan(got)) return false;
    if (std::isinf(want) || std::isinf(got))
        return std::isinf(want) && std::isinf(got) && std::signbit(got) == std::signbit(want);
    if (want == 0.0 && got == 0.0) return spec != MathSpec::Strict || std::signbit(got) == std::signbit(want);
    return std::abs(got - want) <= tol;
}

double eval_op(u64 op, const std::vector<double>& r, MathSpec spec) {
    auto tree = build_op(op, spec);
    bool f32  = spec == MathSpec::Strict;
    std::vector<double> vals(tree.nodes.size());
    for (size_t i = 0; i != tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        switch (n.k) {
            case ExprK::Arg:
                if (n.idx >= r.size())
                    throw ir::Violation{std::format("operator {} reads more operands than the value has", op)};
                vals[i] = f32 ? double(float(r[n.idx])) : r[n.idx];
                break;
            case ExprK::Const: vals[i] = double(n.val); break;
            case ExprK::Add: vals[i] = f32 ? double(float(vals[n.a]) + float(vals[n.b])) : vals[n.a] + vals[n.b]; break;
            case ExprK::Sub: vals[i] = f32 ? double(float(vals[n.a]) - float(vals[n.b])) : vals[n.a] - vals[n.b]; break;
            case ExprK::Mul: vals[i] = f32 ? double(float(vals[n.a]) * float(vals[n.b])) : vals[n.a] * vals[n.b]; break;
            case ExprK::Div: vals[i] = f32 ? double(float(vals[n.a]) / float(vals[n.b])) : vals[n.a] / vals[n.b]; break;
            case ExprK::Max: vals[i] = spec_max(vals[n.a], vals[n.b], spec); break;
            case ExprK::Min: vals[i] = spec_min(vals[n.a], vals[n.b], spec); break;
            case ExprK::Exp: vals[i] = f32 ? double(std::expf(float(vals[n.a]))) : std::exp(vals[n.a]); break;
            case ExprK::Tanh: vals[i] = f32 ? double(std::tanhf(float(vals[n.a]))) : std::tanh(vals[n.a]); break;
            case ExprK::Sqrt: vals[i] = f32 ? double(std::sqrtf(float(vals[n.a]))) : std::sqrt(vals[n.a]); break;
            case ExprK::Erf: vals[i] = f32 ? double(std::erff(float(vals[n.a]))) : std::erf(vals[n.a]); break;
            case ExprK::Eq: vals[i] = (vals[n.a] == vals[n.b]) ? 1.0 : 0.0; break;
            case ExprK::Sel: vals[i] = vals[n.a] != 0.0 ? vals[n.b] : vals[n.c]; break;
        }
    }
    return vals.back();
}

const Def* emit_op(World& w, u64 op, MathSpec spec) {
    auto tree   = build_op(op, spec);
    auto f32    = w.annex<math::F32>();
    auto lam    = w.mut_lam(w.arr(3, f32), f32);
    auto am     = math::mode(w, arith_mode(spec));
    auto tm     = math::mode(w, trans_mode(spec));
    auto em     = math::mode(w, extrema_mode(spec));
    auto cm     = math::mode(w, math::Mode::none);
    auto max_id = propagates_nan(spec) ? math::extrema::ieee754max : math::extrema::fmax;
    auto min_id = propagates_nan(spec) ? math::extrema::ieee754min : math::extrema::fmin;

    DefVec vals(tree.nodes.size());
    for (size_t i = 0; i != tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        switch (n.k) {
            case ExprK::Arg: vals[i] = lam->var(3, n.idx); break;
            case ExprK::Const: vals[i] = math::lit_f(w, n.val); break;
            case ExprK::Add: vals[i] = w.call(math::arith::add, am, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Sub: vals[i] = w.call(math::arith::sub, am, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Mul: vals[i] = w.call(math::arith::mul, am, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Div: vals[i] = w.call(math::arith::div, am, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Max: vals[i] = w.call(max_id, em, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Min: vals[i] = w.call(min_id, em, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Exp: vals[i] = w.call(math::exp::exp, tm, vals[n.a]); break;
            case ExprK::Tanh: vals[i] = w.call(math::tri::tanh, tm, vals[n.a]); break;
            case ExprK::Sqrt: vals[i] = w.call(math::rt::sq, tm, vals[n.a]); break;
            case ExprK::Erf: vals[i] = w.call(math::er::f, tm, vals[n.a]); break;
            case ExprK::Eq: vals[i] = w.call(math::cmp::e, cm, Defs{vals[n.a], vals[n.b]}); break;
            case ExprK::Sel: vals[i] = w.extract(w.tuple({vals[n.c], vals[n.b]}), vals[n.a]); break;
        }
    }
    lam->set(true, vals.back());
    return lam;
}

const Def* emit_horizontal(World& w, u64 comb, MathSpec spec, nat_t lanes) {
    auto f32     = w.annex<math::F32>();
    auto lam     = w.mut_lam(w.arr(lanes, f32), f32);
    auto mode    = math::mode(w, comb == 0 ? arith_mode(spec) : extrema_mode(spec));
    auto ax      = comb == 0 ? w.annex(math::arith::add) : w.annex(math::extrema::ieee754max);
    auto fn      = w.app(w.app(ax, mode), w.annex<math::f32>());
    const Def* x = lam->var();
    // Lane zero follows the same pairings as merge_halves at every distance.
    for (nat_t d = lanes / 2; d; d /= 2) {
        DefVec perm(lanes);
        for (nat_t i = 0; i < lanes; ++i)
            perm[i] = x->proj(lanes, i ^ d);
        x = zip2(w, lanes, fn, f32, f32, x, w.tuple(perm));
    }
    lam->set(true, x->proj(lanes, 0));
    return lam;
}

bool can_vectorize_op(u64 op) { return op < num_ops; }

const Def* emit_op_reg(World& w, u64 op, MathSpec spec, nat_t lanes) {
    auto tree   = build_op(op, spec);
    auto f32    = w.annex<math::F32>();
    auto pe     = w.annex<math::f32>();
    auto vty    = w.arr(lanes, f32);
    auto lam    = w.mut_lam(w.arr(3, vty), vty);
    auto am     = math::mode(w, arith_mode(spec));
    auto tm     = math::mode(w, trans_mode(spec));
    auto em     = math::mode(w, extrema_mode(spec));
    auto cm     = math::mode(w, math::Mode::none);
    auto max_id = propagates_nan(spec) ? math::extrema::ieee754max : math::extrema::fmax;
    auto min_id = propagates_nan(spec) ? math::extrema::ieee754min : math::extrema::fmin;

    auto z2 = [&](const Def* fn, const Def* out_ty, const Def* a, const Def* b) {
        return zip2(w, lanes, fn, f32, out_ty, a, b);
    };

    DefVec vals(tree.nodes.size());
    for (size_t i = 0; i != tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        switch (n.k) {
            case ExprK::Arg: vals[i] = lam->var(3, n.idx); break;
            case ExprK::Const: vals[i] = w.pack(lanes, math::lit_f(w, n.val)); break;
            case ExprK::Add:
                vals[i] = z2(w.app(w.app(w.annex(math::arith::add), am), pe), f32, vals[n.a], vals[n.b]);
                break;
            case ExprK::Sub:
                vals[i] = z2(w.app(w.app(w.annex(math::arith::sub), am), pe), f32, vals[n.a], vals[n.b]);
                break;
            case ExprK::Mul:
                vals[i] = z2(w.app(w.app(w.annex(math::arith::mul), am), pe), f32, vals[n.a], vals[n.b]);
                break;
            case ExprK::Div:
                vals[i] = z2(w.app(w.app(w.annex(math::arith::div), am), pe), f32, vals[n.a], vals[n.b]);
                break;
            case ExprK::Max: vals[i] = z2(w.app(w.app(w.annex(max_id), em), pe), f32, vals[n.a], vals[n.b]); break;
            case ExprK::Min: vals[i] = z2(w.app(w.app(w.annex(min_id), em), pe), f32, vals[n.a], vals[n.b]); break;
            case ExprK::Sqrt:
                vals[i] = zip1(w, lanes, w.app(w.app(w.annex(math::rt::sq), tm), pe), f32, f32, vals[n.a]);
                break;
            case ExprK::Eq:
                vals[i] = z2(w.app(w.app(w.annex(math::cmp::e), cm), pe), w.type_bool(), vals[n.a], vals[n.b]);
                break;
            case ExprK::Sel: vals[i] = vec_select(w, lanes, f32, vals[n.a], vals[n.b], vals[n.c]); break;
            case ExprK::Exp:
                vals[i] = zip1(w, lanes, w.app(w.app(w.annex(math::exp::exp), tm), pe), f32, f32, vals[n.a]);
                break;
            case ExprK::Tanh:
                vals[i] = zip1(w, lanes, w.app(w.app(w.annex(math::tri::tanh), tm), pe), f32, f32, vals[n.a]);
                break;
            case ExprK::Erf:
                vals[i] = zip1(w, lanes, w.app(w.app(w.annex(math::er::f), tm), pe), f32, f32, vals[n.a]);
                break;
        }
    }
    lam->set(true, vals.back());
    return lam;
}

double eval_identity(u64 comb) { return comb == 1 ? -std::numeric_limits<double>::infinity() : 0.0; }

double eval_comb(u64 comb, double a, double b, MathSpec spec) {
    if (spec == MathSpec::Strict) {
        float fa = float(a), fb = float(b);
        return comb == 1 ? double(ieee754_max(fa, fb)) : double(fa + fb);
    }
    return comb == 1 ? spec_max(a, b, spec) : a + b;
}

double eval_scalar(const Def* fn, const std::vector<double>& r, MathSpec spec) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) throw ir::Violation{std::format("the operator `{}` is not a function with a body", fn)};
    return eval_scalar_impl(lam->body(), lam, r, spec);
}

bool is_product(const Def* fn) {
    auto lam = fn ? fn->isa_mut<Lam>() : nullptr;
    if (!lam || !lam->is_set()) return false;
    auto mul = Axm::isa<math::arith>(lam->body());
    if (!mul || mul.id() != math::arith::mul) return false;
    auto operand = [&](const Def* d) -> std::optional<u64> {
        if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) return Lit::isa(ex->index());
        return std::nullopt;
    };
    auto [x, y] = mul->args<2>();
    auto i = operand(x), j = operand(y);
    return i && j && ((*i == 0 && *j == 1) || (*i == 1 && *j == 0));
}

const Def* rewrite_fn(World& w, const Def* fn, MathSpec spec) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) return fn;
    auto f32 = w.annex<math::F32>();
    auto out = w.mut_lam(w.arr(3, f32), f32);
    DefMap<const Def*> memo;
    out->set(true, rewrite_expr(w, lam->body(), lam, out->var(), spec, memo));
    return out;
}

bool can_vectorize_fn(const Def* fn) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) return false;
    DefMap<bool> memo;
    return can_vec_expr(lam->body(), lam, memo);
}

const Def* rewrite_fn_reg(World& w, const Def* fn, MathSpec spec, nat_t lanes) {
    auto lam = fn->as_mut<Lam>();
    auto f32 = w.annex<math::F32>();
    auto vty = w.arr(lanes, f32);
    auto out = w.mut_lam(w.arr(3, vty), vty);
    DefMap<const Def*> memo;
    out->set(true, rewrite_expr_reg(w, lam->body(), lam, out->var(), spec, lanes, memo));
    return out;
}

} // namespace mim::plug::sched
