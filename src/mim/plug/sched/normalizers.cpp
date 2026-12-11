#include <mim/driver.h>
#include <mim/world.h>

#include "mim/plug/sched/run.h"
#include "mim/plug/sched/sched.h"

namespace mim::plug::sched {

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

void reject(const Def* arg, std::string_view axm, const ir::Violation& v) {
    auto& e = arg->blame("`{}` rejects the schedule: {}", axm, v.what);
    if (arg->world().driver().arg_nat("sched", "strict").value_or(0)) e.bail();
}

} // namespace

const Def* normalize_replay(const Def* type, const Def* c, const Def* arg) {
    auto& w                  = type->world();
    auto [spec, s, h, holes] = arg->projs<4>();
    auto in                  = gather(c, spec, s, h, holes);
    if (!in) return nullptr;
    try {
        return w.lit_nat(ir::replay(in->spec, *in->root, in->holes));
    } catch (const ir::Violation& v) {
        reject(arg, "sched.replay", v);
        return nullptr;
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
        reject(arg, "sched.peak", v);
        return nullptr;
    }
}

MIM_sched_NORMALIZER_IMPL

} // namespace mim::plug::sched
