#include <algorithm>
#include <cstdlib>
#include <thread>

#include <mim/driver.h>
#include <mim/nom.h>
#include <mim/world.h>

#include <mim/plug/ll/ll.h>

#include "mim/plug/sched/fusion.h"
#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/run.h"
#include "mim/plug/sched/sched.h"
#include "mim/plug/sched/tile_port.h"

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

const Def* normalize_lay_of(const Def* type, const Def* c, const Def* arg) {
    auto& w                     = type->world();
    auto [spec, s, h, holes, v] = arg->projs<5>();
    auto in                     = gather(c, spec, s, h, holes);
    auto val                    = Lit::isa(v);
    if (!in || !val || !w.driver().is_loaded("samx")) return nullptr;
    try {
        auto target = ir::amx_target(w.driver().arg_nat("sched", "cores").value_or(1));
        ir::pad_tile_tails(in->spec, *in->root, target);
        for (const auto& n : ir::derive_tile_ports(in->spec, *in->root, target))
            if (n.val == *val && n.action != "direct") return w.lit_nat(n.lay);
        throw ir::Violation{std::format("no tile atom reads v{} from a buffer", *val)};
    } catch (const ir::Violation& e) { return reject(type, arg, "sched.lay_of", e); }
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
        auto& driver      = type->world().driver();
        bool is_gpu       = driver.is_loaded("sgpu");
        bool dump         = driver.arg_nat("sched", "dump").value_or(0);
        ir::Prog prog;
        if (driver.is_loaded("samx")) {
            auto target = ir::amx_target(driver.arg_nat("sched", "cores").value_or(1));
            auto pads   = ir::pad_tile_tails(in->spec, *in->root, target);
            auto notes  = ir::derive_tile_ports(in->spec, *in->root, target);
            if (dump)
                for (const auto& p : pads)
                    std::print(stderr, "{}\n", p);
            if (dump)
                for (const auto& n : notes)
                    std::print(stderr, "port {} v{}: {} lay {}{}{}\n", n.role, n.val, n.action, n.lay,
                               n.runs ? std::format(" ({} runs × {} B)", n.runs, n.bytes) : "",
                               n.why.empty() ? "" : "; direct: " + n.why);
            prog       = ir::lower(in->spec, *in->root, in->holes, {}, lanes, true, target);
            auto plans = ir::check_tile_atoms(prog, target);
            if (dump) {
                for (const auto& p : plans)
                    std::print(stderr, "tiles: {} acc + {} A + {} B, {}\n", p.accs, p.a, p.b,
                               p.resident ? "resident" : "streamed");
            }
        } else {
            prog = ir::lower(in->spec, *in->root, in->holes, {}, lanes, !is_gpu);
        }
        // Mandatory pre-emit verification: prevent invalid GPU schedules from bypassing Machine checks.
        if (is_gpu) ir::verify(prog);
        if (dump) std::fputs(ir::dump(prog).c_str(), stderr);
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

namespace {

bool same_cut(const ir::Cut& a, const ir::Cut& b) {
    if (a.shift != b.shift || a.den != b.den || a.terms.size() != b.terms.size()) return false;
    for (size_t i = 0; i < a.terms.size(); ++i)
        if (a.terms[i].d != b.terms[i].d || a.terms[i].c != b.terms[i].c) return false;
    return true;
}

bool same_access(const ir::Access& a, const ir::Access& b) {
    if (a.v != b.v || a.pad != b.pad || a.off != b.off || a.idx.size() != b.idx.size()) return false;
    for (size_t i = 0; i < a.idx.size(); ++i)
        if (!same_cut(a.idx[i], b.idx[i])) return false;
    return true;
}

bool same_search_spec(const ir::Spec& a, const ir::Spec& b) {
    if (a.ext != b.ext || a.outs != b.outs || a.vals.size() != b.vals.size()) return false;
    for (size_t i = 0; i < a.vals.size(); ++i) {
        const auto& va = a.vals[i];
        const auto& vb = b.vals[i];
        if (va.input != vb.input || va.op != vb.op || va.comb != vb.comb || va.fn != vb.fn
            || va.dims != vb.dims || va.red != vb.red || va.reads.size() != vb.reads.size())
            return false;
        for (size_t j = 0; j < va.reads.size(); ++j)
            if (!same_access(va.reads[j], vb.reads[j])) return false;
    }
    return true;
}

bool same_options(const ir::fusion::Options& a, const ir::fusion::Options& b) {
    return a.widths == b.widths && a.prune == b.prune && a.budget == b.budget && a.simd == b.simd
        && a.allow_split == b.allow_split && a.try_tree == b.try_tree && a.revised == b.revised
        && a.fallback == b.fallback && a.gpu == b.gpu && a.gpu_sm == b.gpu_sm && a.gpu_f16 == b.gpu_f16
        && a.gpu_threads == b.gpu_threads && a.allow_lift == b.allow_lift
        && a.cpu_layout == b.cpu_layout && a.cpu_cores == b.cpu_cores && a.top_k == b.top_k;
}

const ir::fusion::Result& cached_search(const ir::Spec& sp, const ir::fusion::Options& opts) {
    struct Entry {
        ir::Spec spec;
        ir::fusion::Options opts;
        ir::fusion::Result result;
    };
    static thread_local std::vector<Entry> cache;
    for (size_t i = 0; i < cache.size(); ++i) {
        if (same_options(cache[i].opts, opts) && same_search_spec(cache[i].spec, sp)) {
            if (i + 1 != cache.size()) {
                auto hit = std::move(cache[i]);
                cache.erase(cache.begin() + i);
                cache.push_back(std::move(hit));
            }
            return cache.back().result;
        }
    }
    auto res = ir::fusion::search(sp, opts);
    if (cache.size() >= 16) cache.erase(cache.begin());
    cache.push_back({sp, opts, std::move(res)});
    return cache.back().result;
}

} // namespace

static const Def* fusion_impl(const Def* type, const Def* c, const Def* arg, bool indexed) {
    auto [V, X]         = c->as<App>()->arg()->projs<2>([](const Def* d) { return Lit::isa(d); });
    auto [spec, budget] = arg->projs<2>();
    auto cells          = Lit::isa(budget);
    if (!V || !X || !cells) return nullptr;
    auto sp = ir::decode_spec(spec, *V, *X);
    if (!sp) return nullptr;
    try {
        auto& driver = type->world().driver();
        auto ms      = math_spec(driver);
        auto lanes   = cpu_lanes(driver);
        ir::fusion::Options opts;
        auto refine = driver.arg_nat("sched", "refine").value_or(0);
        if (driver.arg_nat("sched", "v2").value_or(0)) {
            opts.revised  = true;
            opts.fallback = true;
        }
        if (indexed && refine) {
            opts.try_tree    = refine >= 2;
            opts.simd        = lanes;
            opts.allow_split = ms != MathSpec::Strict;
        }
        bool gpu         = driver.is_loaded("sgpu");
        opts.gpu         = gpu;
        if (gpu) {
            opts.gpu_sm      = driver.arg_nat("nvptx", "sm").value_or(86);
            if (auto sm_ov = driver.arg_nat("sched", "sm")) opts.gpu_sm = *sm_ov;
            opts.gpu_f16     = driver.arg_nat("sched", "f16").value_or(0) != 0;
            opts.gpu_threads = driver.arg_nat("sched", "threads").value_or(0);
            opts.allow_lift  = ms != MathSpec::Strict;
            opts.allow_split = ms != MathSpec::Strict;
        } else {
            auto lay_opt = driver.arg_nat("sched", "layout");
            bool enable_cpu_layout = lay_opt ? (*lay_opt != 0) : !indexed;
            if (enable_cpu_layout) {
                opts.cpu_layout  = true;
                opts.simd        = lanes;
                opts.allow_split = ms != MathSpec::Strict;
                opts.allow_lift  = ms != MathSpec::Strict;
                u64 def_cores    = std::clamp<u64>(std::thread::hardware_concurrency(), 1, 64);
                if (const char* omp = std::getenv("OMP_NUM_THREADS")) {
                    if (long v = std::strtol(omp, nullptr, 10); v > 0) def_cores = std::clamp<u64>(u64(v), 1, 64);
                }
                opts.cpu_cores = driver.arg_nat("sched", "cores").value_or(def_cores);
            }
        }
        const auto& result = cached_search(*sp, opts);
        if (indexed && *cells >= result.plans.size()) throw ir::Violation{"frontier index out of bounds"};
        const auto& plan = indexed ? result.plans[*cells] : result.select(*cells);
        auto root        = plan.schedule();
        if (driver.arg_nat("sched", "verify").value_or(0)) ir::replay(*sp, *root, {}, ms);
        auto& w      = type->world();
        auto target  = gpu ? ir::gpu_target(opts.gpu_sm) : ir::cpu_target(lanes, opts.cpu_cores);
        auto lowered = ir::lower(*sp, *root, {}, {}, lanes, !gpu, target);
        if (gpu) ir::verify(lowered, target, opts.gpu_threads);
        auto prog = encode(w, indexed ? type->op(0) : type, lowered, ms, lanes);
        if (!indexed) return prog;
        const auto& cost = plan.cost;
        return w.tuple({prog, w.lit_nat(result.plans.size()), w.lit_nat(cost.steps), w.lit_nat(cost.traffic),
                        w.lit_nat(cost.peak), w.lit_nat(cost.stages)});
    } catch (const ir::Violation& v) { return reject(type, arg, indexed ? "sched.fusion_plan" : "sched.auto_fuse", v); }
}

const Def* normalize_auto_fuse(const Def* type, const Def* c, const Def* arg) {
    return fusion_impl(type, c, arg, false);
}

const Def* normalize_fusion_plan(const Def* type, const Def* c, const Def* arg) {
    return fusion_impl(type, c, arg, true);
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
