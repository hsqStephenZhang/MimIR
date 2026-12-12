#include "mim/plug/sched/math_spec.h"

#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/world.h>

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
double spec_max(double a, double b, MathSpec spec) {
    return propagates_nan(spec) ? ieee754_max(a, b) : fast_max(a, b);
}

double spec_min(double a, double b, MathSpec spec) {
    return propagates_nan(spec) ? ieee754_min(a, b) : fast_min(a, b);
}

enum class ExprK { Arg, Const, Add, Sub, Mul, Div, Max, Min, Exp, Tanh, Sqrt, Erf };

struct Expr {
    ExprK k;
    size_t idx = 0;
    float val  = 0.0f;
    int a      = -1;
    int b      = -1;
};

struct OpTree {
    std::vector<Expr> nodes;

    int arg(size_t i) {
        nodes.push_back({ExprK::Arg, i, 0.0f, -1, -1});
        return int(nodes.size()) - 1;
    }
    int lit(float v) {
        nodes.push_back({ExprK::Const, 0, v, -1, -1});
        return int(nodes.size()) - 1;
    }
    int bin(ExprK k, int a, int b) {
        nodes.push_back({k, 0, 0.0f, a, b});
        return int(nodes.size()) - 1;
    }
    int un(ExprK k, int a) {
        nodes.push_back({k, 0, 0.0f, a, -1});
        return int(nodes.size()) - 1;
    }
    int add(int a, int b) { return bin(ExprK::Add, a, b); }
    int sub(int a, int b) { return bin(ExprK::Sub, a, b); }
    int mul(int a, int b) { return bin(ExprK::Mul, a, b); }
    int div(int a, int b) { return bin(ExprK::Div, a, b); }
    int max(int a, int b) { return bin(ExprK::Max, a, b); }
    int exp(int a) { return un(ExprK::Exp, a); }
    int tanh(int a) { return un(ExprK::Tanh, a); }
    int sqrt(int a) { return un(ExprK::Sqrt, a); }
    int erf(int a) { return un(ExprK::Erf, a); }
};

// Single definition of every numbered operator in `sched.ops`.
OpTree build_op(u64 op) {
    constexpr float kSqrt1_2   = 0.70710678118654752440f; // M_SQRT1_2
    constexpr float kGeluBeta  = 0.7978845608028654f;     // sqrt(2 / pi)
    constexpr float kGeluKappa = 0.044715f;
    constexpr float kEps       = 1e-5f;

    OpTree t;
    switch (op) {
        case 0: t.arg(0); break; // copy
        case 1: t.mul(t.arg(0), t.arg(1)); break; // mul
        case 2: t.add(t.arg(0), t.arg(1)); break; // add
        case 3: t.max(t.arg(0), t.lit(0.0f)); break; // relu
        case 4: { // gelu_add: PyTorch default exact erf form
            int v = t.add(t.arg(0), t.arg(1));
            int e = t.erf(t.mul(v, t.lit(kSqrt1_2)));
            t.mul(t.mul(t.lit(0.5f), v), t.add(t.lit(1.0f), e));
            break;
        }
        case 5: t.exp(t.sub(t.arg(0), t.arg(1))); break; // exp_sub
        case 6: t.div(t.arg(0), t.arg(1)); break; // div
        case 7: t.max(t.add(t.mul(t.arg(0), t.arg(1)), t.arg(2)), t.lit(0.0f)); break; // relu_fma
        case 8: t.sub(t.arg(0), t.arg(1)); break; // sub
        case 9: t.max(t.add(t.arg(0), t.arg(1)), t.lit(0.0f)); break; // relu_add
        case 10: t.add(t.mul(t.arg(0), t.arg(1)), t.arg(2)); break; // fma
        case 11: { // sq_sub
            int d = t.sub(t.arg(0), t.arg(1));
            t.mul(d, d);
            break;
        }
        case 12: { // rsqrt_sq: legacy placeholder 1 / sqrt(r0^2 + 1e-5)
            int x = t.arg(0);
            t.div(t.lit(1.0f), t.sqrt(t.add(t.mul(x, x), t.lit(kEps))));
            break;
        }
        case 13: t.mul(t.sub(t.arg(0), t.arg(1)), t.arg(2)); break; // sub_mul
        case 14: t.div(t.lit(1.0f), t.sqrt(t.add(t.arg(0), t.lit(kEps)))); break; // rsqrt_eps
        case 15: t.div(t.lit(1.0f), t.sqrt(t.add(t.arg(0), t.arg(1)))); break; // rsqrt_add
        case 16: { // gelu_tanh_add: PyTorch approximate="tanh"
            int v    = t.add(t.arg(0), t.arg(1));
            int cube = t.mul(v, t.mul(v, v));
            int arg  = t.mul(t.lit(kGeluBeta), t.add(v, t.mul(t.lit(kGeluKappa), cube)));
            t.mul(t.mul(t.lit(0.5f), v), t.add(t.lit(1.0f), t.tanh(arg)));
            break;
        }
        default: throw ir::Violation{std::format("unknown operator {}", op)};
    }
    return t;
}

double eval_scalar_impl(const Def* d, Lam* lam, const std::vector<double>& r, MathSpec spec) {
    if (d == lam->var()) {
        if (r.size() == 1) return r[0];
    } else if (auto l = d->isa<Lit>()) {
        auto w = math::isa_f(l->type());
        if (w == 32) return double(std::bit_cast<float>(u32(l->get<u64>())));
        if (w == 64) return std::bit_cast<double>(l->get<u64>());
    } else if (auto ex = d->isa<Extract>(); ex && ex->tuple() == lam->var()) {
        if (auto i = Lit::isa(ex->index()); i && *i < r.size()) return r[*i];
    } else if (auto app = d->isa<App>(); app && app->callee()->isa_mut<Lam>() && app->callee()->as_mut<Lam>()->is_set()) {
        auto f = app->callee()->as_mut<Lam>();
        std::vector<double> args;
        for (auto a : app->args())
            args.push_back(eval_scalar_impl(a, lam, r, spec));
        return eval_scalar_impl(f->body(), f, args, spec);
    } else if (auto a = Axm::isa<math::arith>(d)) {
        auto [x, y] = a->args<2>([&](const Def* o) { return eval_scalar_impl(o, lam, r, spec); });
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
        return is_min ? spec_min(x, y, spec) : spec_max(x, y, spec);
    } else if (auto e = Axm::isa<math::exp>(d)) {
        auto x = eval_scalar_impl(e->arg(), lam, r, spec);
        switch (e.id()) {
            case math::exp::exp: return std::exp(x);
            case math::exp::exp2: return std::exp2(x);
            case math::exp::log: return std::log(x);
            case math::exp::log2: return std::log2(x);
            default: break;
        }
    } else if (auto t = Axm::isa<math::tri>(d)) {
        auto x = eval_scalar_impl(t->arg(), lam, r, spec);
        switch (t.id()) {
            case math::tri::tanh: return std::tanh(x);
            case math::tri::sin: return std::sin(x);
            case math::tri::cos: return std::cos(x);
            default: break;
        }
    } else if (auto q = Axm::isa<math::rt>(d)) {
        auto x = eval_scalar_impl(q->arg(), lam, r, spec);
        return q.id() == math::rt::sq ? std::sqrt(x) : std::cbrt(x);
    } else if (auto f = Axm::isa<math::er>(d)) {
        auto x = eval_scalar_impl(f->arg(), lam, r, spec);
        return f.id() == math::er::f ? std::erf(x) : std::erfc(x);
    } else if (auto b = Axm::isa<math::abs>(d)) {
        return std::abs(eval_scalar_impl(b->arg(), lam, r, spec));
    }
    throw ir::Violation{std::format("the reference interpreter cannot evaluate `{}` in an operator", d)};
}

const Def* rewrite_expr(World& w,
                        const Def* d,
                        Lam* lam,
                        const Def* cur_arg,
                        MathSpec spec,
                        std::unordered_map<const Def*, const Def*>& memo) {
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
        std::unordered_map<const Def*, const Def*> inner;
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

double eval_op(u64 op, const std::vector<double>& r, MathSpec spec) {
    auto tree = build_op(op);
    std::vector<double> vals(tree.nodes.size());
    for (size_t i = 0; i != tree.nodes.size(); ++i) {
        const auto& n = tree.nodes[i];
        switch (n.k) {
            case ExprK::Arg:
                if (n.idx >= r.size())
                    throw ir::Violation{std::format("operator {} reads more operands than the value has", op)};
                vals[i] = r[n.idx];
                break;
            case ExprK::Const: vals[i] = double(n.val); break;
            case ExprK::Add: vals[i] = vals[n.a] + vals[n.b]; break;
            case ExprK::Sub: vals[i] = vals[n.a] - vals[n.b]; break;
            case ExprK::Mul: vals[i] = vals[n.a] * vals[n.b]; break;
            case ExprK::Div: vals[i] = vals[n.a] / vals[n.b]; break;
            case ExprK::Max: vals[i] = spec_max(vals[n.a], vals[n.b], spec); break;
            case ExprK::Min: vals[i] = spec_min(vals[n.a], vals[n.b], spec); break;
            case ExprK::Exp: vals[i] = std::exp(vals[n.a]); break;
            case ExprK::Tanh: vals[i] = std::tanh(vals[n.a]); break;
            case ExprK::Sqrt: vals[i] = std::sqrt(vals[n.a]); break;
            case ExprK::Erf: vals[i] = std::erf(vals[n.a]); break;
        }
    }
    return vals.back();
}

const Def* emit_op(World& w, u64 op, MathSpec spec) {
    auto tree = build_op(op);
    auto f32  = w.annex<math::F32>();
    auto lam  = w.mut_lam(w.arr(3, f32), f32);
    auto am   = math::mode(w, arith_mode(spec));
    auto tm   = math::mode(w, trans_mode(spec));
    auto em   = math::mode(w, extrema_mode(spec));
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
        }
    }
    lam->set(true, vals.back());
    return lam;
}

double eval_identity(u64 comb) { return comb == 1 ? -std::numeric_limits<double>::infinity() : 0.0; }

double eval_comb(u64 comb, double a, double b, MathSpec spec) { return comb == 1 ? spec_max(a, b, spec) : a + b; }

double eval_scalar(const Def* fn, const std::vector<double>& r, MathSpec spec) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) throw ir::Violation{std::format("the operator `{}` is not a function with a body", fn)};
    return eval_scalar_impl(lam->body(), lam, r, spec);
}

const Def* rewrite_fn(World& w, const Def* fn, MathSpec spec) {
    auto lam = fn->isa_mut<Lam>();
    if (!lam || !lam->is_set()) return fn;
    auto f32 = w.annex<math::F32>();
    auto out = w.mut_lam(w.arr(3, f32), f32);
    std::unordered_map<const Def*, const Def*> memo;
    out->set(true, rewrite_expr(w, lam->body(), lam, out->var(), spec, memo));
    return out;
}

} // namespace mim::plug::sched
