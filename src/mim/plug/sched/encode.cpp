#include <algorithm>
#include <bit>
#include <numeric>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <mim/driver.h>
#include <mim/world.h>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/sched.h"

namespace mim::plug::sched {

namespace {

using ir::ExK;
using ir::ExNode;
using ir::Int;
using ir::ScK;
using ir::ScNode;
using ir::span;
using ir::StK;
using ir::Stmt;
using ir::Violation;
using IEx = ir::Ex;
using ISc = ir::Sc;

IEx mk_const(Int c) {
    auto e = std::make_shared<ExNode>();
    e->k   = ExK::Const;
    e->c   = c;
    return e;
}

bool ex_eq(const IEx& a, const IEx& b);

IEx mk_bin(ExK k, IEx a, IEx b) {
    if (k == ExK::Sub) {
        if (ex_eq(a, b)) return mk_const(0);
        if (a && a->k == ExK::Add && ex_eq(a->a, b)) return a->b;
        if (a && a->k == ExK::Add && ex_eq(a->b, b)) return a->a;
    }
    auto e = std::make_shared<ExNode>();
    e->k   = k;
    e->a   = std::move(a);
    e->b   = std::move(b);
    return e;
}

IEx mk_mod(IEx a, Int c) {
    auto e = std::make_shared<ExNode>();
    e->k   = ExK::Mod;
    e->a   = std::move(a);
    e->c   = c;
    return e;
}

IEx mk_mul(IEx a, Int c) {
    auto e = std::make_shared<ExNode>();
    e->k   = ExK::Mul;
    e->a   = std::move(a);
    e->c   = c;
    return e;
}

bool ex_eq(const IEx& a, const IEx& b) {
    if (a == b) return true;
    if (!a || !b || a->k != b->k || a->c != b->c) return false;
    return ex_eq(a->a, b->a) && ex_eq(a->b, b->b);
}

bool has_gpu_stmts(const std::vector<Stmt>& ss) {
    for (const auto& s : ss) {
        if (s.k == StK::Atom) return true;
        if (s.k == StK::For && s.ahead >= 2) return true;
        if (has_gpu_stmts(s.body)) return true;
    }
    return false;
}

struct LoopInfo {
    IEx lo, hi;
    Int step = 1;
    std::optional<Int> len;
};

struct Aff {
    bool valid = false;
    Int stride = 0;
    IEx base; // expression evaluated at v = loop_lo
};

struct PairHash {
    size_t operator()(const std::pair<const Def*, u64>& p) const noexcept {
        return std::hash<const Def*>{}(p.first) ^ (std::hash<u64>{}(p.second) * 0x9e3779b97f4a7c15ULL);
    }
    size_t operator()(const std::pair<u64, u64>& p) const noexcept {
        return std::hash<u64>{}(p.first) ^ (std::hash<u64>{}(p.second) * 0x9e3779b97f4a7c15ULL);
    }
};

class Encode {
public:
    Encode(World& w, const ir::Prog& prog, MathSpec spec, u64 lanes)
        : w_(w)
        , prog_(prog)
        , spec_(spec)
        , lanes_(lanes > 1 && !has_gpu_stmts(prog.body) && !w.driver().is_loaded("sgpu") && !w.driver().is_loaded("samx") ? lanes : 1)
        , horizontal_(lanes_ > 1 && spec != MathSpec::Strict && w.driver().arg_nat("sched", "refine").value_or(0) >= 3)
        , vars_(prog.vars)
        , ex_(w.annex<sched::Ex>())
        , sc_(w.annex<sched::Sc>())
        , bufs_(w.annex<sched::Bufs>())
        , stmts_(w.annex<sched::Stmts>())
        , vsc_(w.annex<sched::VSc>())
        , vstmts_(w.annex<sched::VStmts>()) {}

    const Def* i64(Int c) { return w_.lit_idx(u64(c)); }

    const Def* ex(const ir::Ex& e) {
        auto bin = [&](nat_t k) { return w_.inj(ex_, k, w_.tuple({ex(e->a), ex(e->b)})); };
        switch (e->k) {
            case ExK::Const: return w_.inj(ex_, Ex_ctor::Const, i64(e->c));
            case ExK::Var: return w_.inj(ex_, Ex_ctor::Var, w_.lit_nat(nat_t(e->c)));
            case ExK::Add: return bin(Ex_ctor::Add);
            case ExK::Sub: return bin(Ex_ctor::Sub);
            case ExK::Min: return bin(Ex_ctor::Min);
            case ExK::Max: return bin(Ex_ctor::Max);
            case ExK::Xor: return bin(Ex_ctor::Xor);
            case ExK::Mul: return w_.inj(ex_, Ex_ctor::Mul, w_.tuple({ex(e->a), i64(e->c)}));
            case ExK::Mod: return w_.inj(ex_, Ex_ctor::Mod, w_.tuple({ex(e->a), w_.lit_nat(nat_t(e->c))}));
            case ExK::Div:
                if (e->c <= 0) throw Violation{std::format("an index divides by {}, which is not positive", e->c)};
                if (std::has_single_bit(u64(e->c)))
                    return w_.inj(ex_, Ex_ctor::Shr, w_.tuple({ex(e->a), i64(std::countr_zero(u64(e->c)))}));
                return w_.inj(ex_, Ex_ctor::Div, w_.tuple({ex(e->a), i64(e->c)}));
        }
        std::unreachable();
    }

    const Def* op_fn(u64 op) {
        auto& slot = op_cache_[op];
        if (!slot) slot = emit_op(w_, op, spec_);
        return slot;
    }

    const Def* op_reg_fn(u64 op, u64 W) {
        auto& slot = op_reg_cache_[{op, W}];
        if (!slot) slot = emit_op_reg(w_, op, spec_, W);
        return slot;
    }

    const Def* fn_reg_fn(const Def* fn, u64 W) {
        auto& slot = fn_reg_cache_[{fn, W}];
        if (!slot) slot = rewrite_fn_reg(w_, fn, spec_, W);
        return slot;
    }

    nat_t comb_tag(u64 comb) const { return comb + 2 * std::to_underlying(spec_); }

    static bool matches_halves(const ISc& s, u64 comb, size_t buf, size_t width, size_t i, size_t step) {
        if (step == width) return s->k == ScK::Load && s->buf == buf && s->idx->k == ExK::Const && s->idx->c == Int(i);
        return s->k == ScK::Comb && s->op == comb && matches_halves(s->args[0], comb, buf, width, i, step * 2)
            && matches_halves(s->args[1], comb, buf, width, i + step, step * 2);
    }

    const Def* horizontal(const ISc& s) {
        if (!horizontal_ || s->op > 1) return nullptr;
        auto left = s;
        while (left->k == ScK::Comb)
            left = left->args[0];
        if (left->k != ScK::Load) return nullptr;
        auto buf         = left->buf;
        const auto& info = prog_.bufs[buf];
        auto width       = u64(info.cells);
        if (info.own || width < 4 || width > 2 * lanes_ || !std::has_single_bit(width)
            || !matches_halves(s, s->op, buf, width, 0, 1))
            return nullptr;
        auto& fn = horizontal_cache_[{s->op, width}];
        if (!fn) fn = emit_horizontal(w_, s->op, spec_, width);
        return w_.inj(sc_, Sc_ctor::Horizontal, w_.tuple({w_.lit_nat(width), w_.lit_nat(buf), fn, scalar_comb(s)}));
    }

    const Def* scalar_comb(const ISc& s) {
        return w_.inj(sc_, Sc_ctor::Comb, w_.tuple({w_.lit_nat(comb_tag(s->op)), sc(s->args[0]), sc(s->args[1])}));
    }

    const Def* sc(const ir::Sc& s) {
        auto none = w_.inj(sc_, Sc_ctor::None, w_.tuple());
        switch (s->k) {
            case ScK::Load: return w_.inj(sc_, Sc_ctor::Load, w_.tuple({w_.lit_nat(s->buf), ex(s->idx)}));
            case ScK::Comb:
                if (auto h = horizontal(s)) return h;
                return scalar_comb(s);
            case ScK::Op: {
                if (s->args.size() > 3) throw Violation{"an operator with more than three operands"};
                DefVec ops{s->fn ? rewrite_fn(w_, s->fn, spec_) : op_fn(s->op)};
                for (size_t i = 0; i != 3; ++i)
                    ops.push_back(i < s->args.size() ? sc(s->args[i]) : none);
                return w_.inj(sc_, Sc_ctor::Call, w_.tuple(ops));
            }
            case ScK::Ident: return w_.inj(sc_, Sc_ctor::Unit, w_.lit_nat(s->op));
            case ScK::Count: return w_.inj(sc_, Sc_ctor::Count, ex(s->idx));
            case ScK::Guard:
                return w_.inj(sc_, Sc_ctor::Guard, w_.tuple({ex(s->idx), w_.lit_idx(u64(s->op)), sc(s->args[0])}));
        }
        std::unreachable();
    }

    const Def* bufs(const std::vector<size_t>& bs) {
        auto res = w_.inj(bufs_, Bufs_ctor::End, w_.tuple());
        for (auto b : bs | std::views::reverse) {
            const auto& info = prog_.bufs[b];
            auto leader      = info.smem_bytes > 0 || info.smem_off > 0 || info.smem_leader != 0 ? info.smem_leader : b;
            res              = w_.inj(bufs_, Bufs_ctor::Buf,
                                      w_.tuple({w_.lit_nat(b), w_.lit_nat(nat_t(info.cells)), w_.lit_nat(nat_t(info.own)),
                                                w_.lit_nat(leader), w_.lit_nat(nat_t(info.smem_off)),
                                                w_.lit_nat(nat_t(info.smem_bytes)), res}));
        }
        return res;
    }

    static bool innermost(const std::vector<Stmt>& ss) {
        return std::ranges::none_of(ss, [](const Stmt& s) { return s.k == StK::For || !innermost(s.body); });
    }

    // --- Sound index / affine analyzer for CPU vectorization ---

    bool non_neg(const IEx& e, int depth = 0) const {
        if (!e || depth > 16) return false;
        switch (e->k) {
            case ExK::Const: return e->c >= 0;
            case ExK::Var: {
                auto it = env_.find(size_t(e->c));
                return it != env_.end() && non_neg(it->second.lo, depth + 1);
            }
            case ExK::Add: return non_neg(e->a, depth + 1) && non_neg(e->b, depth + 1);
            case ExK::Sub:
                if (e->b && e->b->k == ExK::Mod && e->b->c > 0 && ex_eq(e->a, e->b->a)) return non_neg(e->a, depth + 1);
                return geq(e->a, e->b, depth + 1);
            case ExK::Mul: return e->c == 0 || (e->c > 0 && non_neg(e->a, depth + 1));
            case ExK::Div:
            case ExK::Mod: return e->c > 0 && non_neg(e->a, depth + 1);
            case ExK::Min: return non_neg(e->a, depth + 1) && non_neg(e->b, depth + 1);
            case ExK::Max: return non_neg(e->a, depth + 1) || non_neg(e->b, depth + 1);
            case ExK::Xor: return non_neg(e->a, depth + 1) && non_neg(e->b, depth + 1);
        }
        return false;
    }

    std::optional<Int> max_val(const IEx& e, int depth = 0) const {
        if (!e || depth > 16) return std::nullopt;
        switch (e->k) {
            case ExK::Const: return e->c;
            case ExK::Var: {
                auto it = env_.find(size_t(e->c));
                if (it == env_.end()) return std::nullopt;
                if (auto mh = max_val(it->second.hi, depth + 1)) return *mh - 1;
                return std::nullopt;
            }
            case ExK::Add: {
                auto ma = max_val(e->a, depth + 1), mb = max_val(e->b, depth + 1);
                return (ma && mb) ? std::optional<Int>(*ma + *mb) : std::nullopt;
            }
            case ExK::Sub: {
                if (auto ma = max_val(e->a, depth + 1); ma && non_neg(e->b, depth + 1)) return *ma;
                return std::nullopt;
            }
            case ExK::Mul: {
                if (e->c == 0) return Int(0);
                if (e->c > 0)
                    if (auto ma = max_val(e->a, depth + 1)) return *ma * e->c;
                return std::nullopt;
            }
            case ExK::Div: {
                if (e->c > 0 && non_neg(e->a, depth + 1))
                    if (auto ma = max_val(e->a, depth + 1)) return *ma / e->c;
                return std::nullopt;
            }
            case ExK::Mod: return (e->c > 0 && non_neg(e->a, depth + 1)) ? std::optional<Int>(e->c - 1) : std::nullopt;
            case ExK::Min: {
                auto ma = max_val(e->a, depth + 1), mb = max_val(e->b, depth + 1);
                if (ma && mb) return std::min(*ma, *mb);
                return ma ? ma : mb;
            }
            case ExK::Max: {
                auto ma = max_val(e->a, depth + 1), mb = max_val(e->b, depth + 1);
                return (ma && mb) ? std::optional<Int>(std::max(*ma, *mb)) : std::nullopt;
            }
            case ExK::Xor: return std::nullopt;
        }
        return std::nullopt;
    }

    bool geq(const IEx& a, const IEx& b, int depth = 0) const {
        if (!a || !b || depth > 16) return false;
        if (ex_eq(a, b)) return true;
        if (a->k == ExK::Const && b->k == ExK::Const) return a->c >= b->c;
        if (a->k == ExK::Const)
            if (auto mb = max_val(b, depth + 1); mb && a->c >= *mb) return true;
        if (b->k == ExK::Const && b->c == 0) return non_neg(a, depth + 1);
        if (a->k == ExK::Var) {
            auto it = env_.find(size_t(a->c));
            if (it != env_.end() && geq(it->second.lo, b, depth + 1)) return true;
        }
        if (b->k == ExK::Var) {
            auto it = env_.find(size_t(b->c));
            if (it != env_.end() && geq(a, it->second.hi, depth + 1)) return true;
        }
        if (a->k == ExK::Add) {
            if (geq(a->a, b, depth + 1) && non_neg(a->b, depth + 1)) return true;
            if (geq(a->b, b, depth + 1) && non_neg(a->a, depth + 1)) return true;
        }
        if (a->k == ExK::Min) return geq(a->a, b, depth + 1) && geq(a->b, b, depth + 1);
        if (a->k == ExK::Max) return geq(a->a, b, depth + 1) || geq(a->b, b, depth + 1);
        if (b->k == ExK::Min) return geq(a, b->a, depth + 1) || geq(a, b->b, depth + 1);
        if (b->k == ExK::Max) return geq(a, b->a, depth + 1) && geq(a, b->b, depth + 1);
        return false;
    }

    bool divisible_by(const IEx& e, Int d, int depth = 0) const {
        if (d <= 0 || !e || depth > 16) return false;
        if (d == 1) return true;
        switch (e->k) {
            case ExK::Const: return e->c % d == 0;
            case ExK::Var: {
                auto it = env_.find(size_t(e->c));
                return it != env_.end() && it->second.step > 0 && it->second.step % d == 0
                    && divisible_by(it->second.lo, d, depth + 1);
            }
            case ExK::Add: return divisible_by(e->a, d, depth + 1) && divisible_by(e->b, d, depth + 1);
            case ExK::Sub: {
                if (ex_eq(e->a, e->b)) return true;
                if (e->b && e->b->k == ExK::Mod && e->b->c > 0 && e->b->c % d == 0 && ex_eq(e->a, e->b->a)) return true;
                if (e->a->k == ExK::Var) {
                    auto it = env_.find(size_t(e->a->c));
                    if (it != env_.end() && it->second.step > 0 && it->second.step % d == 0
                        && ex_eq(it->second.lo, e->b))
                        return true;
                }
                return divisible_by(e->a, d, depth + 1) && divisible_by(e->b, d, depth + 1);
            }
            case ExK::Mul: {
                if (e->c % d == 0) return true;
                Int g = std::gcd(std::abs(e->c), d);
                return divisible_by(e->a, d / g, depth + 1);
            }
            case ExK::Min:
            case ExK::Max: return divisible_by(e->a, d, depth + 1) && divisible_by(e->b, d, depth + 1);
            case ExK::Mod: return e->c > 0 && e->c % d == 0 && divisible_by(e->a, d, depth + 1);
            case ExK::Div: return e->c > 0 && divisible_by(e->a, d * e->c, depth + 1);
            case ExK::Xor: return false;
        }
        return false;
    }

    std::optional<Int> upper_bound(const IEx& e, int depth = 0) const {
        if (!e || depth > 16) return std::nullopt;
        switch (e->k) {
            case ExK::Const: return e->c;
            case ExK::Min: {
                auto ua = upper_bound(e->a, depth + 1), ub = upper_bound(e->b, depth + 1);
                if (ua && ub) return std::min(*ua, *ub);
                return ua ? ua : ub;
            }
            case ExK::Max: {
                auto ua = upper_bound(e->a, depth + 1), ub = upper_bound(e->b, depth + 1);
                if (ua && ub) return std::max(*ua, *ub);
                return std::nullopt;
            }
            case ExK::Add: {
                auto ua = upper_bound(e->a, depth + 1), ub = upper_bound(e->b, depth + 1);
                if (ua && ub) return *ua + *ub;
                return std::nullopt;
            }
            case ExK::Sub: {
                auto ua = upper_bound(e->a, depth + 1);
                if (ua && non_neg(e->b, depth + 1)) return *ua;
                return std::nullopt;
            }
            default: return std::nullopt;
        }
    }

    // Analyze `e` as an affine function of `v` over `[v_lo, v_lo + v_max_len)` in chunks of width `W`.
    Aff analyze_aff(const IEx& e, size_t v, const IEx& v_lo, u64 W, std::optional<Int> v_max_len) const {
        if (!e) return {};
        switch (e->k) {
            case ExK::Const: return {true, 0, e};
            case ExK::Var:
                if (size_t(e->c) == v) return {true, 1, v_lo};
                return {true, 0, e};
            case ExK::Add: {
                auto a = analyze_aff(e->a, v, v_lo, W, v_max_len);
                auto b = analyze_aff(e->b, v, v_lo, W, v_max_len);
                if (!a.valid || !b.valid) return {};
                return {true, a.stride + b.stride, mk_bin(ExK::Add, a.base, b.base)};
            }
            case ExK::Sub: {
                auto a = analyze_aff(e->a, v, v_lo, W, v_max_len);
                auto b = analyze_aff(e->b, v, v_lo, W, v_max_len);
                if (!a.valid || !b.valid) return {};
                return {true, a.stride - b.stride, mk_bin(ExK::Sub, a.base, b.base)};
            }
            case ExK::Mul: {
                auto a = analyze_aff(e->a, v, v_lo, W, v_max_len);
                if (!a.valid) return {};
                if (a.stride == 0 || e->c == 0) return {true, 0, mk_mul(a.base, e->c)};
                if (std::abs(a.stride) > (1LL << 30) || std::abs(e->c) > (1LL << 30)) return {};
                return {true, a.stride * e->c, mk_mul(a.base, e->c)};
            }
            case ExK::Min:
            case ExK::Max:
            case ExK::Xor: {
                auto a = analyze_aff(e->a, v, v_lo, W, v_max_len);
                auto b = analyze_aff(e->b, v, v_lo, W, v_max_len);
                if (!a.valid || !b.valid || a.stride != 0 || b.stride != 0) return {};
                return {true, 0, e};
            }
            case ExK::Mod:
            case ExK::Div: {
                auto a = analyze_aff(e->a, v, v_lo, W, v_max_len);
                if (!a.valid || e->c <= 0) return {};
                if (a.stride == 0) return {true, 0, e};
                if (a.stride != 1) return {};
                // No lane group [v_start, v_start + W) may cross a multiple of e->c.
                bool no_wrap = non_neg(a.base)
                            && ((e->c % Int(W) == 0 && divisible_by(a.base, Int(W)))
                                || (v_max_len && *v_max_len <= e->c && divisible_by(a.base, e->c)));
                if (!no_wrap) return {};
                if (e->k == ExK::Mod) return {true, 1, mk_mod(a.base, e->c)};
                auto d = std::make_shared<ExNode>();
                d->k   = ExK::Div;
                d->a   = a.base;
                d->c   = e->c;
                return {true, 0, std::move(d)};
            }
        }
        return {};
    }

    bool sc_invariant(const ISc& s, size_t v, const IEx& v_lo, u64 W, std::optional<Int> v_max_len) const {
        switch (s->k) {
            case ScK::Ident: return true;
            case ScK::Load:
            case ScK::Count: {
                auto a = analyze_aff(s->idx, v, v_lo, W, v_max_len);
                return a.valid && a.stride == 0;
            }
            case ScK::Guard: {
                auto a = analyze_aff(s->idx, v, v_lo, W, v_max_len);
                return a.valid && a.stride == 0 && sc_invariant(s->args[0], v, v_lo, W, v_max_len);
            }
            case ScK::Comb:
            case ScK::Op:
                return std::ranges::all_of(s->args,
                                           [&](const ISc& arg) { return sc_invariant(arg, v, v_lo, W, v_max_len); });
        }
        return false;
    }

    bool can_vec_sc(const ISc& s,
                    size_t v,
                    const IEx& v_lo,
                    u64 W,
                    std::optional<Int> v_max_len,
                    const std::unordered_map<size_t, IEx>& written) const {
        switch (s->k) {
            case ScK::Ident: return true;
            case ScK::Load: {
                auto a = analyze_aff(s->idx, v, v_lo, W, v_max_len);
                if (!a.valid || (a.stride != 0 && a.stride != 1)) return false;
                if (auto it = written.find(s->buf); it != written.end() && !ex_eq(s->idx, it->second)) return false;
                return true;
            }
            case ScK::Count: {
                auto a = analyze_aff(s->idx, v, v_lo, W, v_max_len);
                return a.valid && a.stride == 0;
            }
            case ScK::Guard: {
                auto a = analyze_aff(s->idx, v, v_lo, W, v_max_len);
                return a.valid && a.stride == 0 && can_vec_sc(s->args[0], v, v_lo, W, v_max_len, written);
            }
            case ScK::Comb:
                return can_vec_sc(s->args[0], v, v_lo, W, v_max_len, written)
                    && can_vec_sc(s->args[1], v, v_lo, W, v_max_len, written);
            case ScK::Op: {
                if (s->args.size() > 3) return false;
                for (const auto& arg : s->args)
                    if (!can_vec_sc(arg, v, v_lo, W, v_max_len, written)) return false;
                if (sc_invariant(s, v, v_lo, W, v_max_len)) return true;
                return s->fn ? can_vectorize_fn(s->fn) : can_vectorize_op(s->op);
            }
        }
        return false;
    }

    bool can_vectorize_loop(const Stmt& s, u64 W, std::optional<Int> v_max_len) const {
        if (s.par || !s.allocs.empty() || s.step != 1 || s.at != 0 || s.at_n != 0 || s.body.empty()) return false;
        std::unordered_map<size_t, IEx> written;
        for (const auto& st : s.body) {
            if (st.k != StK::Store) return false;
            auto a = analyze_aff(st.idx, s.var, s.lo, W, v_max_len);
            if (!a.valid || a.stride != 1) return false;
            auto [it, inserted] = written.emplace(st.buf, st.idx);
            if (!inserted && !ex_eq(it->second, st.idx)) return false;
        }
        for (const auto& st : s.body)
            if (!can_vec_sc(st.val, s.var, s.lo, W, v_max_len, written)) return false;
        return true;
    }

    const Def* vsc(const ISc& s, size_t v, const IEx& v_lo, u64 W, std::optional<Int> v_max_len) {
        auto vt   = w_.app(vsc_, w_.lit_nat(W));
        auto none = w_.inj(vt, VSc_ctor::VNone, w_.tuple());
        if (s->k == ScK::Ident) return w_.inj(vt, VSc_ctor::VUnit, w_.lit_nat(s->op));
        if (sc_invariant(s, v, v_lo, W, v_max_len)) return w_.inj(vt, VSc_ctor::VSplat, sc(s));
        switch (s->k) {
            case ScK::Load: return w_.inj(vt, VSc_ctor::VLoad, w_.tuple({w_.lit_nat(s->buf), ex(s->idx)}));
            case ScK::Comb:
                return w_.inj(vt, VSc_ctor::VComb,
                              w_.tuple({w_.lit_nat(comb_tag(s->op)), vsc(s->args[0], v, v_lo, W, v_max_len),
                                        vsc(s->args[1], v, v_lo, W, v_max_len)}));
            case ScK::Guard:
                return w_.inj(vt, VSc_ctor::VGuard,
                              w_.tuple({ex(s->idx), w_.lit_idx(u64(s->op)), vsc(s->args[0], v, v_lo, W, v_max_len)}));
            case ScK::Op: {
                DefVec ops{s->fn ? fn_reg_fn(s->fn, W) : op_reg_fn(s->op, W)};
                for (size_t i = 0; i != 3; ++i)
                    ops.push_back(i < s->args.size() ? vsc(s->args[i], v, v_lo, W, v_max_len) : none);
                return w_.inj(vt, VSc_ctor::VCall, w_.tuple(ops));
            }
            case ScK::Ident:
            case ScK::Count: std::unreachable();
        }
        std::unreachable();
    }

    const Def* vstmts(const std::vector<Stmt>& ss, size_t v, const IEx& v_lo, u64 W, std::optional<Int> v_max_len) {
        auto vt  = w_.app(vstmts_, w_.lit_nat(W));
        auto res = w_.inj(vt, VStmts_ctor::VNil, w_.tuple());
        for (const auto& s : ss | std::views::reverse) {
            auto buf = w_.lit_nat(s.buf);
            auto val = vsc(s.val, v, v_lo, W, v_max_len);
            res      = s.acc ? w_.inj(vt, VStmts_ctor::VAccum,
                                      w_.tuple({buf, ex(s.idx), val, w_.lit_nat(comb_tag(s.comb)), res}))
                             : w_.inj(vt, VStmts_ctor::VStore, w_.tuple({buf, ex(s.idx), val, res}));
        }
        return res;
    }

    struct StmtsRes {
        const Def* def        = nullptr;
        bool all_unrolled_vec = true;
        size_t unrolled_ops   = 0;
    };

    std::optional<StmtsRes> try_vectorize(const Stmt& s, const Def* next, bool next_unrolled, size_t next_ops) {
        if (lanes_ <= 1 || s.par || !s.allocs.empty() || s.step != 1 || s.at != 0 || s.at_n != 0 || s.body.empty())
            return std::nullopt;
        for (const auto& st : s.body)
            if (st.k != StK::Store) return std::nullopt;

        auto sp        = span(s.lo, s.hi);
        auto v_max_len = upper_bound(sp);

        if (sp->k == ExK::Const) {
            Int len = sp->c;
            if (len < 2) return std::nullopt;
            struct Chunk {
                u64 W;
                Int off;
                Int clen;
                nat_t trips;
            };
            std::vector<Chunk> chunks;
            Int off = 0, rem = len;
            for (u64 W = lanes_; W >= 2; W >>= 1) {
                if (rem < Int(W)) continue;
                if (!can_vectorize_loop(s, W, len)) continue;
                Int count   = rem / Int(W);
                Int clen    = count * Int(W);
                nat_t trips = (count <= 16 && size_t(count) * s.body.size() <= 128) ? nat_t(count) : 0;
                chunks.push_back({W, off, clen, trips});
                off += clen;
                rem -= clen;
            }
            if (chunks.empty()) return std::nullopt;

            const Def* cur    = next;
            bool all_unrolled = next_unrolled;
            size_t ops        = next_ops;

            if (rem > 0) {
                auto tail_lo = off == 0 ? s.lo : mk_bin(ExK::Add, s.lo, mk_const(off));
                auto saved   = env_.find(s.var);
                auto had     = saved != env_.end();
                auto old     = had ? saved->second : LoopInfo{};
                env_[s.var]  = {tail_lo, s.hi, 1, rem};
                auto body_r  = stmts(s.body);
                if (had)
                    env_[s.var] = old;
                else
                    env_.erase(s.var);

                if (rem == 1) {
                    cur = w_.inj(stmts_, Stmts_ctor::Unroll,
                                 w_.tuple({w_.lit_nat(s.var), ex(tail_lo), w_.lit_nat(1), body_r.def, cur}));
                    ops += s.body.size();
                } else {
                    cur = w_.inj(stmts_, Stmts_ctor::For,
                                 w_.tuple({w_.lit_nat(s.var), ex(tail_lo), ex(mk_const(rem)), i64(1),
                                           w_.lit_bool(false), w_.lit_bool(false), w_.lit_nat(0), w_.lit_nat(0),
                                           w_.lit_nat(0), bufs({}), body_r.def, cur}));
                    all_unrolled = false;
                }
            }

            for (const auto& ch : chunks | std::views::reverse) {
                auto ch_lo = ch.off == 0 ? s.lo : mk_bin(ExK::Add, s.lo, mk_const(ch.off));
                auto vb    = vstmts(s.body, s.var, s.lo, ch.W, len);
                cur        = w_.inj(stmts_, Stmts_ctor::Vec,
                                    w_.tuple({w_.lit_nat(ch.W), w_.lit_nat(s.var), ex(ch_lo), ex(mk_const(ch.clen)),
                                              w_.lit_nat(ch.trips), vb, cur}));
                if (ch.trips == 0)
                    all_unrolled = false;
                else
                    ops += ch.trips * s.body.size();
            }
            return StmtsRes{cur, all_unrolled, ops};
        }

        // Dynamic trip count: vectorize at the largest valid power-of-2 width <= min(lanes_, v_max_len) + scalar tail.
        u64 best_W = 0;
        for (u64 W = lanes_; W >= 2; W >>= 1) {
            if (v_max_len && *v_max_len < Int(W)) continue;
            if (can_vectorize_loop(s, W, v_max_len)) {
                best_W = W;
                break;
            }
        }
        if (best_W == 0) return std::nullopt;

        auto clamped = mk_bin(ExK::Max, sp, mk_const(0));
        auto rem_ex  = mk_mod(clamped, Int(best_W));
        auto full_ex = mk_bin(ExK::Sub, clamped, rem_ex);
        auto tail_lo = mk_bin(ExK::Add, s.lo, full_ex);

        auto saved  = env_.find(s.var);
        auto had    = saved != env_.end();
        auto old    = had ? saved->second : LoopInfo{};
        env_[s.var] = {tail_lo, s.hi, 1, std::nullopt};
        auto body_r = stmts(s.body);
        if (had)
            env_[s.var] = old;
        else
            env_.erase(s.var);

        auto tail = w_.inj(
            stmts_, Stmts_ctor::For,
            w_.tuple({w_.lit_nat(s.var), ex(tail_lo), ex(rem_ex), i64(1), w_.lit_bool(false), w_.lit_bool(false),
                      w_.lit_nat(0), w_.lit_nat(0), w_.lit_nat(0), bufs({}), body_r.def, next}));
        auto vb = vstmts(s.body, s.var, s.lo, best_W, v_max_len);
        auto vec
            = w_.inj(stmts_, Stmts_ctor::Vec,
                     w_.tuple({w_.lit_nat(best_W), w_.lit_nat(s.var), ex(s.lo), ex(full_ex), w_.lit_nat(0), vb, tail}));
        return StmtsRes{vec, false, 0};
    }

    StmtsRes stmts(const std::vector<Stmt>& ss) {
        const Def* res    = w_.inj(stmts_, Stmts_ctor::Nil, w_.tuple());
        bool all_unrolled = true;
        size_t total_ops  = 0;

        for (const auto& s : ss | std::views::reverse) {
            auto buf = w_.lit_nat(s.buf);
            switch (s.k) {
                case StK::For: {
                    if (auto vres = try_vectorize(s, res, all_unrolled, total_ops)) {
                        res          = vres->def;
                        all_unrolled = vres->all_unrolled_vec;
                        total_ops    = vres->unrolled_ops;
                        break;
                    }
                    auto sp        = span(s.lo, s.hi);
                    auto const_len = (sp->k == ExK::Const && sp->c >= 0) ? std::optional<Int>(sp->c) : std::nullopt;
                    auto saved     = env_.find(s.var);
                    auto had       = saved != env_.end();
                    auto old       = had ? saved->second : LoopInfo{};
                    env_[s.var]    = {s.lo, s.hi, s.step, const_len};
                    auto body_r    = stmts(s.body);
                    if (had)
                        env_[s.var] = old;
                    else
                        env_.erase(s.var);

                    bool pure_stores = !s.body.empty()
                                    && std::ranges::all_of(s.body, [](const Stmt& st) { return st.k == StK::Store; });
                    if (lanes_ > 1 && !s.par && s.allocs.empty() && s.step == 1 && s.at == 0 && s.at_n == 0 && const_len
                        && *const_len >= 1 && *const_len <= 24
                        && ((body_r.all_unrolled_vec && body_r.unrolled_ops > 0
                             && size_t(*const_len) * body_r.unrolled_ops <= 96)
                            || (pure_stores && *const_len <= 16 && size_t(*const_len) * s.body.size() <= 16))) {
                        res = w_.inj(
                            stmts_, Stmts_ctor::Unroll,
                            w_.tuple({w_.lit_nat(s.var), ex(s.lo), w_.lit_nat(nat_t(*const_len)), body_r.def, res}));
                        if (body_r.all_unrolled_vec && body_r.unrolled_ops > 0)
                            total_ops += size_t(*const_len) * body_r.unrolled_ops;
                        else
                            all_unrolled = false;
                    } else if (lanes_ > 1 && !s.par && s.allocs.empty() && s.step == 1 && s.at == 0 && s.at_n == 0
                               && body_r.all_unrolled_vec && body_r.unrolled_ops >= 4 && body_r.unrolled_ops <= 32
                               && (!const_len || *const_len >= 8)) {
                        constexpr Int U = 2;
                        size_t kv       = vars_++;
                        auto kve        = std::make_shared<ExNode>();
                        kve->k          = ExK::Var;
                        kve->c          = Int(kv);
                        auto unroll4    = w_.inj(stmts_, Stmts_ctor::Unroll,
                                                 w_.tuple({w_.lit_nat(s.var), ex(kve), w_.lit_nat(nat_t(U)), body_r.def,
                                                           w_.inj(stmts_, Stmts_ctor::Nil, w_.tuple())}));
                        if (const_len) {
                            Int full_len = *const_len / U * U;
                            Int rem      = *const_len % U;
                            const Def* t = res;
                            if (rem > 0) {
                                auto tlo = mk_bin(ExK::Add, s.lo, mk_const(full_len));
                                t        = w_.inj(
                                    stmts_, Stmts_ctor::Unroll,
                                    w_.tuple({w_.lit_nat(s.var), ex(tlo), w_.lit_nat(nat_t(rem)), body_r.def, res}));
                            }
                            res = w_.inj(stmts_, Stmts_ctor::For,
                                         w_.tuple({w_.lit_nat(kv), ex(s.lo), ex(mk_const(full_len)), i64(U),
                                                   w_.lit_bool(false), w_.lit_bool(false), w_.lit_nat(0), w_.lit_nat(0),
                                                   w_.lit_nat(0), bufs({}), unroll4, t}));
                        } else {
                            auto clamped = mk_bin(ExK::Max, sp, mk_const(0));
                            auto rem_ex  = mk_mod(clamped, U);
                            auto full_ex = mk_bin(ExK::Sub, clamped, rem_ex);
                            auto tlo     = mk_bin(ExK::Add, s.lo, full_ex);
                            auto tail    = w_.inj(stmts_, Stmts_ctor::For,
                                                  w_.tuple({w_.lit_nat(s.var), ex(tlo), ex(rem_ex), i64(1),
                                                            w_.lit_bool(false), w_.lit_bool(false), w_.lit_nat(0),
                                                            w_.lit_nat(0), w_.lit_nat(0), bufs({}), body_r.def, res}));
                            res = w_.inj(stmts_, Stmts_ctor::For,
                                         w_.tuple({w_.lit_nat(kv), ex(s.lo), ex(full_ex), i64(U), w_.lit_bool(false),
                                                   w_.lit_bool(false), w_.lit_nat(0), w_.lit_nat(0), w_.lit_nat(0),
                                                   bufs({}), unroll4, tail}));
                        }
                        all_unrolled = false;
                    } else {
                        res = w_.inj(stmts_, Stmts_ctor::For,
                                     w_.tuple({w_.lit_nat(s.var), ex(s.lo), ex(sp), i64(s.step), w_.lit_bool(s.par),
                                               w_.lit_bool(innermost(s.body)), w_.lit_nat(s.at), w_.lit_nat(s.at_n),
                                               w_.lit_nat(s.ahead), bufs(s.allocs), body_r.def, res}));
                        all_unrolled = false;
                    }
                    break;
                }
                case StK::When: {
                    auto body_r  = stmts(s.body);
                    res          = w_.inj(stmts_, Stmts_ctor::When, w_.tuple({ex(span(s.lo, s.hi)), body_r.def, res}));
                    all_unrolled = false;
                    break;
                }
                case StK::Atom: {
                    auto body_r  = stmts(s.body);
                    res          = w_.inj(stmts_, Stmts_ctor::Atom, w_.tuple({w_.lit_nat(s.at), body_r.def, res}));
                    all_unrolled = false;
                    break;
                }
                case StK::Init:
                    res = w_.inj(stmts_, Stmts_ctor::Init,
                                 w_.tuple({buf, w_.lit_nat(nat_t(prog_.bufs[s.buf].cells)), w_.lit_nat(s.comb), res}));
                    all_unrolled = false;
                    break;
                case StK::Store:
                    res = s.acc ? w_.inj(stmts_, Stmts_ctor::Accum,
                                         w_.tuple({buf, ex(s.idx), sc(s.val), w_.lit_nat(comb_tag(s.comb)), res}))
                                : w_.inj(stmts_, Stmts_ctor::Store, w_.tuple({buf, ex(s.idx), sc(s.val), res}));
                    all_unrolled = false;
                    break;
                case StK::Sync: break;
            }
        }
        return {res, all_unrolled, total_ops};
    }

    size_t vars() const { return vars_; }

private:
    World& w_;
    const ir::Prog& prog_;
    MathSpec spec_;
    u64 lanes_;
    bool horizontal_;
    size_t vars_;
    std::unordered_map<std::pair<u64, u64>, const Def*, PairHash> horizontal_cache_;
    std::unordered_map<u64, const Def*> op_cache_;
    std::unordered_map<std::pair<u64, u64>, const Def*, PairHash> op_reg_cache_;
    std::unordered_map<std::pair<const Def*, u64>, const Def*, PairHash> fn_reg_cache_;
    std::unordered_map<size_t, LoopInfo> env_;
    const Def *ex_, *sc_, *bufs_, *stmts_, *vsc_, *vstmts_;
};

} // namespace

const Def* encode(World& w, const Def* type, const ir::Prog& prog, MathSpec spec, u64 lanes) {
    Encode e(w, prog, spec, lanes);
    nat_t np = 0;
    for (const auto& b : prog.bufs)
        np += b.param.has_value();
    std::vector<size_t> params;
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (prog.bufs[b].param) params.push_back(b);
    auto body = e.stmts(prog.body).def;
    auto nt   = ir::declared_nt(prog);
    auto mnt  = ir::required_nt(prog);
    return w.inj(type, w.tuple({w.lit_nat(e.vars()), w.lit_nat(prog.bufs.size()), w.lit_nat(np), w.lit_nat(nt),
                                w.lit_nat(mnt), e.bufs(params), e.bufs(prog.allocs), body}));
}

} // namespace mim::plug::sched
