#include <bit>
#include <ranges>
#include <unordered_map>
#include <utility>

#include <mim/world.h>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/sched.h"

namespace mim::plug::sched {

namespace {

using namespace ir;

class Encode {
public:
    Encode(World& w, const ir::Prog& prog, MathSpec spec)
        : w_(w)
        , prog_(prog)
        , spec_(spec)
        , ex_(w.annex<sched::Ex>())
        , sc_(w.annex<sched::Sc>())
        , bufs_(w.annex<sched::Bufs>())
        , stmts_(w.annex<sched::Stmts>()) {}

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
                if (!std::has_single_bit(u64(e->c)))
                    throw Violation{std::format("an index divides by {}, which is not a power of two", e->c)};
                return w_.inj(ex_, Ex_ctor::Shr, w_.tuple({ex(e->a), i64(std::countr_zero(u64(e->c)))}));
        }
        std::unreachable();
    }

    const Def* op_fn(u64 op) {
        auto& slot = op_cache_[op];
        if (!slot) slot = emit_op(w_, op, spec_);
        return slot;
    }

    nat_t comb_tag(u64 comb) const { return comb + 2 * std::to_underlying(spec_); }

    const Def* sc(const ir::Sc& s) {
        auto none = w_.inj(sc_, Sc_ctor::None, w_.tuple());
        switch (s->k) {
            case ScK::Load: return w_.inj(sc_, Sc_ctor::Load, w_.tuple({w_.lit_nat(s->buf), ex(s->idx)}));
            case ScK::Comb:
                return w_.inj(sc_, Sc_ctor::Comb,
                              w_.tuple({w_.lit_nat(comb_tag(s->op)), sc(s->args[0]), sc(s->args[1])}));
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
        for (auto b : bs | std::views::reverse)
            res = w_.inj(bufs_, Bufs_ctor::Buf, w_.tuple({w_.lit_nat(b), w_.lit_nat(nat_t(prog_.bufs[b].cells)), w_.lit_nat(nat_t(prog_.bufs[b].own)), res}));
        return res;
    }

    static bool innermost(const std::vector<Stmt>& ss) {
        return std::ranges::none_of(ss, [](const Stmt& s) { return s.k == StK::For || !innermost(s.body); });
    }

    const Def* stmts(const std::vector<Stmt>& ss) {
        auto res = w_.inj(stmts_, Stmts_ctor::Nil, w_.tuple());
        for (const auto& s : ss | std::views::reverse) {
            auto buf = w_.lit_nat(s.buf);
            switch (s.k) {
                case StK::For:
                    res = w_.inj(
                        stmts_, Stmts_ctor::For,
                        w_.tuple({w_.lit_nat(s.var), ex(s.lo), ex(span(s.lo, s.hi)), i64(s.step), w_.lit_bool(s.par),
                                  w_.lit_bool(innermost(s.body)), w_.lit_nat(s.at), w_.lit_nat(s.at_n), w_.lit_nat(s.ahead), bufs(s.allocs), stmts(s.body), res}));
                    break;
                case StK::When:
                    res = w_.inj(stmts_, Stmts_ctor::When, w_.tuple({ex(span(s.lo, s.hi)), stmts(s.body), res}));
                    break;
                case StK::Atom:
                    res = w_.inj(stmts_, Stmts_ctor::Atom, w_.tuple({w_.lit_nat(s.at), stmts(s.body), res}));
                    break;
                case StK::Init:
                    res = w_.inj(stmts_, Stmts_ctor::Init,
                                 w_.tuple({buf, w_.lit_nat(nat_t(prog_.bufs[s.buf].cells)), w_.lit_nat(s.comb), res}));
                    break;
                case StK::Store:
                    res = s.acc ? w_.inj(stmts_, Stmts_ctor::Accum,
                                         w_.tuple({buf, ex(s.idx), sc(s.val), w_.lit_nat(comb_tag(s.comb)), res}))
                                : w_.inj(stmts_, Stmts_ctor::Store, w_.tuple({buf, ex(s.idx), sc(s.val), res}));
                    break;
            }
        }
        return res;
    }

private:
    World& w_;
    const ir::Prog& prog_;
    MathSpec spec_;
    std::unordered_map<u64, const Def*> op_cache_;
    const Def *ex_, *sc_, *bufs_, *stmts_;
};

} // namespace

const Def* encode(World& w, const Def* type, const ir::Prog& prog, MathSpec spec) {
    Encode e(w, prog, spec);
    nat_t np = 0;
    for (const auto& b : prog.bufs)
        np += b.param.has_value();
    std::vector<size_t> params;
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (prog.bufs[b].param) params.push_back(b);
    return w.inj(type, w.tuple({w.lit_nat(prog.vars), w.lit_nat(prog.bufs.size()), w.lit_nat(np), e.bufs(params),
                                e.bufs(prog.allocs), e.stmts(prog.body)}));
}

} // namespace mim::plug::sched
