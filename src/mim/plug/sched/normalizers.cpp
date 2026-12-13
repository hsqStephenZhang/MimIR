#include <mim/driver.h>
#include <mim/nom.h>
#include <mim/world.h>

#include <mim/plug/ll/ll.h>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/run.h"
#include "mim/plug/sched/sched.h"

namespace mim::plug::sched {

const Def* encode(World& w, const Def* type, const ir::Prog& prog, MathSpec spec = MathSpec::Torch, u64 lanes = 8);
const Def* bridge(World& w, const Def* fn, size_t V, size_t X);

namespace {

struct Input {
    ir::Spec spec;
    ir::NodeP root;
    std::vector<u64> holes;
};

std::optional<Input> gather(const Def* c, const Def* spec, const Def* s, const Def* h, const Def* holes) {
    auto [V, X] = c->as<App>()->arg()->projs<2>([](const Def* d) { return Lit::isa(d); });
    auto n      = Lit::isa(h);
    if (!V || !X || !n) return std::nullopt;
    auto sp = ir::decode_spec(spec, *V, *X);
    auto rt = ir::decode_sched(s, *V, *X);
    auto hs = ir::decode_nats(holes, *n);
    if (!sp || !rt || !hs) return std::nullopt;
    return Input{std::move(*sp), std::move(rt), std::move(*hs)};
}

const Def* reject(const Def* type, const Def* arg, std::string_view axm, const ir::Violation& v) {
    auto& e = arg->blame("`{}` rejects the schedule: {}", axm, v.what);
    if (arg->world().driver().arg_nat("sched", "strict").value_or(0)) e.bail();
    return type->world().bot(type);
}

} // namespace

const Def* normalize_replay(const Def* type, const Def* c, const Def* arg) {
    auto& w                  = type->world();
    auto [spec, s, h, holes] = arg->projs<4>();
    auto in                  = gather(c, spec, s, h, holes);
    if (!in) return nullptr;
    try {
        return w.lit_nat(ir::replay(in->spec, *in->root, in->holes, math_spec(w.driver())));
    } catch (const ir::Violation& v) {
        return reject(type, arg, "sched.replay", v);
    }
}

const Def* normalize_peak(const Def* type, const Def* c, const Def* arg) {
    auto& w                       = type->world();
    auto [spec, s, h, holes, mem] = arg->projs<5>();
    auto in                       = gather(c, spec, s, h, holes);
    auto m                        = Lit::isa(mem);
    if (!in || !m) return nullptr;
    try {
        return w.lit_nat(ir::peak(in->spec, ir::facts(in->spec, *in->root), *in->root, in->holes, *m));
    } catch (const ir::Violation& v) {
        return reject(type, arg, "sched.peak", v);
    }
}

const Def* normalize_spec_of(const Def* type, const Def* c, const Def* arg) {
    auto [V, X] = c->as<App>()->callee()->as<App>()->args<2>([](const Def* d) { return Lit::isa(d); });
    if (!V || !X || !arg->is_closed()) return nullptr;
    try {
        return bridge(type->world(), arg, *V, *X);
    } catch (const ir::Violation& v) {
        return reject(type, arg, "sched.spec_of", v);
    }
}

const Def* normalize_mark(const Def* type, const Def*, const Def* arg) {
    auto& w        = type->world();
    auto [hint, c] = arg->projs<2>();
    if (auto h = Lit::isa(hint)) {
        if (*h == 0 || !w.driver().is_loaded("ll")) return c;
        return w.app(w.app(*h == 1 ? w.annex<ll::vec>() : w.annex<ll::novec>(), type), c);
    }
    return nullptr;
}

namespace {

const Def* lower_impl(const Def* type,
                      const Def* c,
                      const Def* arg,
                      const Def* spec_def,
                      const Def* s,
                      const Def* h,
                      const Def* holes,
                      MathSpec ms,
                      std::string_view axm) {
    auto in = gather(c, spec_def, s, h, holes);
    if (!in) return nullptr;
    try {
        auto lanes        = cpu_lanes(type->world().driver());
        bool is_gpu       = type->world().driver().is_loaded("sgpu");
        auto prog         = ir::lower(in->spec, *in->root, in->holes, {}, lanes, !is_gpu);
        // Mandatory pre-emit verification: prevent invalid GPU schedules from bypassing Machine checks.
        if (is_gpu) ir::verify(prog);
        return encode(type->world(), type, prog, ms, lanes);
    } catch (const ir::Violation& v) {
        return reject(type, arg, axm, v);
    }
}

const Def*
naive_impl(const Def* type, const Def* c, const Def* arg, const Def* spec, MathSpec ms, std::string_view axm) {
    auto [V, X] = c->as<App>()->arg()->projs<2>([](const Def* d) { return Lit::isa(d); });
    if (!V || !X) return nullptr;
    auto sp = ir::decode_spec(spec, *V, *X);
    if (!sp) return nullptr;
    ir::Node root;
    root.kind = Sched_ctor::Block;
    for (size_t v = 0; v != sp->vals.size(); ++v)
        if (!sp->vals[v].input) {
            root.kids.push_back(std::make_unique<ir::Node>());
            root.kids.back()->kind = Sched_ctor::Atom;
            root.kids.back()->vs   = {v};
        }
    try {
        auto lanes = cpu_lanes(type->world().driver());
        return encode(type->world(), type, ir::lower(*sp, root, {}, {}, lanes), ms, lanes);
    } catch (const ir::Violation& v) {
        return reject(type, arg, axm, v);
    }
}

} // namespace

const Def* normalize_lower(const Def* type, const Def* c, const Def* arg) {
    auto [spec, s, h, holes] = arg->projs<4>();
    try {
        return lower_impl(type, c, arg, spec, s, h, holes, math_spec(type->world().driver()), "sched.lower");
    } catch (const ir::Violation& v) {
        return reject(type, arg, "sched.lower", v);
    }
}

const Def* normalize_lower_with(const Def* type, const Def* c, const Def* arg) {
    auto [ms_def, spec, s, h, holes] = arg->projs<5>();
    auto ms_nat                      = Lit::isa(ms_def);
    if (!ms_nat) return nullptr;
    auto ms = math_spec_from_nat(*ms_nat);
    if (!ms) return reject(type, arg, "sched.lower_with", ir::Violation{std::format("unknown math specification id {}", *ms_nat)});
    return lower_impl(type, c, arg, spec, s, h, holes, *ms, "sched.lower_with");
}

const Def* normalize_naive(const Def* type, const Def* c, const Def* spec) {
    try {
        return naive_impl(type, c, spec, spec, math_spec(type->world().driver()), "sched.naive");
    } catch (const ir::Violation& v) {
        return reject(type, spec, "sched.naive", v);
    }
}

const Def* normalize_outputs(const Def* type, const Def* c, const Def* spec) {
    auto [V, X] = c->as<App>()->arg()->projs<2>([](const Def* d) { return Lit::isa(d); });
    if (!V || !X) return nullptr;
    auto sp = ir::decode_spec(spec, *V, *X);
    if (!sp) return nullptr;
    ir::Prog prog;
    for (size_t v = 0; v != sp->vals.size(); ++v) {
        bool out = std::ranges::find(sp->outs, v) != sp->outs.end();
        if (!sp->vals[v].input && !out) continue;
        ir::Int cells = 1;
        for (auto d : sp->vals[v].dims)
            cells *= ir::Int(sp->ext[d]);
        if (out) {
            ir::Stmt init;
            init.k    = ir::StK::Init;
            init.buf  = prog.bufs.size();
            init.comb = 1;
            prog.body.push_back(std::move(init));
        }
        prog.bufs.push_back({cells, v});
    }
    return encode(type->world(), type, prog, MathSpec::Torch);
}

const Def* normalize_naive_with(const Def* type, const Def* c, const Def* arg) {
    auto [ms_def, spec] = arg->projs<2>();
    auto ms_nat         = Lit::isa(ms_def);
    if (!ms_nat) return nullptr;
    auto ms = math_spec_from_nat(*ms_nat);
    if (!ms) return reject(type, arg, "sched.naive_with", ir::Violation{std::format("unknown math specification id {}", *ms_nat)});
    return naive_impl(type, c, arg, spec, *ms, "sched.naive_with");
}

const Def* normalize_check_launch(const Def* type, const Def*, const Def* arg) {
    auto [p, nt_def] = arg->projs<2>();
    if (p->isa<Bot>()) return p;
    auto caller_nt = Lit::isa(nt_def);
    if (!caller_nt) return nullptr;
    const Def* inner = p->isa<Name>() ? p->as<Name>()->op() : p;
    auto tup         = inner->isa<Tuple>();
    if (!tup || tup->num_ops() < 5) return nullptr;
    auto sched_nt = Lit::isa(tup->op(3));
    auto min_nt   = Lit::isa(tup->op(4));
    if (!sched_nt || !min_nt) return nullptr;
    const auto& target = ir::sm80_target();
    if (*caller_nt == 0 || *caller_nt > target.max_cta_threads)
        return reject(type, arg, "sched.check_launch",
                      ir::Violation{std::format("CTA launch requests {} threads (must be in 1..{})", *caller_nt,
                                                target.max_cta_threads)});
    if (*sched_nt > 0 && *caller_nt != *sched_nt)
        return reject(type, arg, "sched.check_launch",
                      ir::Violation{std::format("CTA launch requests {} threads where schedule declares {}",
                                                *caller_nt, *sched_nt)});
    if (*min_nt > 0 && *caller_nt < *min_nt)
        return reject(type, arg, "sched.check_launch",
                      ir::Violation{std::format("CTA launch provides {} threads but schedule requires at least {}",
                                                *caller_nt, *min_nt)});
    return p;
}

MIM_sched_NORMALIZER_IMPL

} // namespace mim::plug::sched
