#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>

#include <doctest/doctest.h>

#include <mim/plug/sched/cost.h>
#include <mim/plug/sched/fusion.h>
#include <mim/plug/sched/prog.h>
#include <mim/plug/sched/target.h>
#include <mim/plug/sched/target_map.h>
#include <mim/plug/sched/run.h>

namespace mim::plug::sched::ir::fusion {
namespace {

Cut ax(size_t d) { return {{{d, 1}}, 0, 1}; }
Cut sum(size_t a, size_t b) { return {{{a, 1}, {b, 1}}, 0, 1}; }
Val src(std::vector<size_t> axes) { return {true, axes, 0, {}, {}, 0}; }
Val val(std::vector<size_t> axes, u64 op, std::vector<Access> reads, std::vector<size_t> red = {}, u64 comb = 0) {
    return {false, axes, op, reads, red, comb};
}
Access at(size_t v, std::initializer_list<size_t> axes) {
    Access a{v, {}, {}};
    for (auto d : axes)
        a.idx.push_back(ax(d));
    return a;
}

NodeP mk(nat_t kind, std::vector<NodeP> kids = {}) {
    auto n  = std::make_unique<Node>();
    n->kind = kind;
    n->kids = std::move(kids);
    return n;
}
template<class... Ns> std::vector<NodeP> kids(Ns&&... ns) {
    std::vector<NodeP> v;
    (v.push_back(std::move(ns)), ...);
    return v;
}
NodeP block(std::vector<NodeP> ks) { return mk(Sched_ctor::Block, std::move(ks)); }
NodeP atom(size_t v) {
    auto n = mk(Sched_ctor::Atom);
    n->vs  = {v};
    return n;
}
NodeP keep(size_t v, NodeP fill) {
    auto n = mk(Sched_ctor::Keep, kids(std::move(fill)));
    n->vs  = {v};
    n->mem = 1;
    return n;
}
NodeP keep(size_t v) { return keep(v, atom(v)); }
NodeP over(std::vector<std::pair<size_t, u64>> ts, NodeP body) {
    auto n = mk(Sched_ctor::Over, kids(std::move(body)));
    for (auto [d, s] : ts)
        n->tiles.push_back({d, {Size_ctor::Lit, s, 0}});
    return n;
}
NodeP chunk(std::vector<size_t> roots, size_t d, u64 s, NodeP body) {
    auto c  = mk(Sched_ctor::Carry);
    c->vs   = roots;
    c->axis = d;
    c->mem  = 0;
    return block(kids(std::move(c), over({{d, s}}, std::move(body))));
}

/// Where each materialized value is produced and resident, without tile sizes, atoms or levels (36 §3.2).
/// Values without an `Atom` or `Keep` are inlined at their reads and do not appear.
struct Signature {
    const Spec& spec;
    std::map<size_t, std::multiset<std::string>> at;

    Signature(const Spec& s, const Node& root)
        : spec(s) {
        if (root.kind == Sched_ctor::Block) {
            size_t stage = 0;
            for (auto& k : root.kids)
                if (computes(*k)) walk(*k, "k" + std::to_string(stage++), {}, {});
        } else {
            walk(root, "k0", {}, {});
        }
    }

    /// A top-level kid that only stages inputs, such as `keep_as (b, l3, panel, Hole)`, is not a stage.
    bool computes(const Node& n) const {
        if ((n.kind == Sched_ctor::Atom || n.kind == Sched_ctor::Keep)
            && std::ranges::any_of(n.vs, [&](auto v) { return !spec.vals[v].input; }))
            return true;
        return std::ranges::any_of(n.kids, [&](auto& k) { return computes(*k); });
    }

    /// The computed values whose `Atom` or `Keep` sits below `n`.
    void made_below(const Node& n, std::set<size_t>& vs) const {
        if (n.kind == Sched_ctor::Atom || n.kind == Sched_ctor::Keep)
            for (auto v : n.vs)
                if (!spec.vals[v].input) vs.insert(v);
        for (auto& k : n.kids)
            made_below(*k, vs);
    }

    /// A tile that bounds no `Keep` leaves the logical cost unchanged, so it is a physical choice.
    static bool holds_keep(const Node& n) {
        if (n.kind == Sched_ctor::Keep) return true;
        return std::ranges::any_of(n.kids, [](auto& k) { return holds_keep(*k); });
    }

    void walk(const Node& n, const std::string& path, const std::set<size_t>& carried, const std::set<size_t>& kept) {
        switch (n.kind) {
            case Sched_ctor::Block: {
                std::set<size_t> c;
                for (auto& k : n.kids)
                    if (k->kind == Sched_ctor::Carry) c.insert(k->axis);
                for (auto& k : n.kids)
                    walk(*k, path, c, kept);
                return;
            }
            case Sched_ctor::Over: {
                std::set<size_t> axes;
                bool red = false;
                for (auto& t : n.tiles) {
                    if (t.ts.kind == Size_ctor::Lit && t.ts.n >= spec.ext[t.d]) continue;
                    axes.insert(t.d);
                    red |= carried.contains(t.d);
                }
                // A reduction loop private to one value is that value's own order, not a shared chunk.
                if (red) {
                    std::set<size_t> vs;
                    made_below(n, vs);
                    if (vs.size() <= 1) axes.clear();
                }
                auto p = path;
                if (!axes.empty() && (red || holds_keep(n))) {
                    p += red ? "/R" : "/T";
                    for (auto d : axes)
                        p += std::to_string(d) + ",";
                }
                for (auto& k : n.kids)
                    walk(*k, p, {}, kept);
                return;
            }
            case Sched_ctor::Keep: {
                auto k = kept;
                for (auto v : n.vs) {
                    if (!spec.vals[v].input) at[v].insert(path);
                    k.insert(v);
                }
                for (auto& c : n.kids)
                    walk(*c, path + "/K", {}, k);
                return;
            }
            case Sched_ctor::Atom:
                for (auto v : n.vs)
                    if (!kept.contains(v) && !spec.vals[v].input) at[v].insert(path);
                return;
            default:
                for (auto& c : n.kids)
                    walk(*c, path, {}, kept);
        }
    }

    std::string str() const {
        std::string s;
        for (auto& [v, ps] : at) {
            s += "v" + std::to_string(v) + "{";
            for (auto& p : ps)
                s += p + " ";
            s += "} ";
        }
        return s;
    }
    bool operator==(const Signature& o) const { return at == o.at; }
};

size_t distance(const Signature& a, const Signature& b) {
    size_t d = 0;
    std::set<size_t> vs;
    for (auto& [v, _] : a.at)
        vs.insert(v);
    for (auto& [v, _] : b.at)
        vs.insert(v);
    for (auto v : vs) {
        auto ia = a.at.find(v), ib = b.at.find(v);
        if (ia == a.at.end() || ib == b.at.end() || ia->second != ib->second) ++d;
    }
    return d;
}

struct Gate {
    bool replay_ok = false;
    bool generated = false, kept = false;
    size_t candidates = 0, frontier = 0, nearest = 0;
    bool truncated = false;
    std::string near;
};

struct Config {
    const char* name;
    Options opts;
};

const std::vector<Config>& configs() {
    static const std::vector<Config> cs{
        {"logical", {}},
        {"revised", {.revised = true}},
        {"simd8", {.simd = 8}},
        {"cpu", {.simd = 8, .cpu_layout = true}},
    };
    return cs;
}

std::string cost_str(const Cost& c) {
    return std::to_string(c.steps) + "/" + std::to_string(c.traffic) + "/" + std::to_string(c.peak) + "/"
         + std::to_string(c.stages);
}

/// E: the reference replays; G: an equal signature is among the unpruned plans; P: and among the pruned frontier.
Gate check_one(const char* label, const Config& cfg, const Spec& spec, const Signature& want) {
    Gate g;
    g.nearest = size_t(-1);
    Result all, pruned;
    try {
        auto all_opts  = cfg.opts;
        all_opts.prune = false;
        all            = search(spec, all_opts);
        pruned         = search(spec, cfg.opts);
    } catch (const Violation& e) {
        std::printf("EXPERT %-16s %-8s search threw: %s\n", label, cfg.name, e.what.c_str());
        return g;
    }
    g.candidates = all.plans.size();
    g.frontier   = pruned.plans.size();
    g.truncated  = all.truncated || pruned.truncated;
    bool dump    = std::getenv("EXPERT_DUMP");
    std::string want_cost = "-";
    for (auto& p : all.plans) {
        Signature got(spec, *p.schedule());
        if (dump) std::printf("    cand %s %s\n", cost_str(p.cost).c_str(), got.str().c_str());
        if (got == want && !g.generated) {
            want_cost   = cost_str(p.cost);
            g.generated = true;
        }
        if (auto d = distance(got, want); d < g.nearest) {
            g.nearest = d;
            g.near    = got.str();
        }
    }
    std::vector<const Plan*> ranked;
    for (auto& p : pruned.plans) {
        Signature got(spec, *p.schedule());
        if (got == want) g.kept = true;
        if (dump) std::printf("    front %s %s\n", cost_str(p.cost).c_str(), got.str().c_str());
        ranked.push_back(&p);
    }
    std::ranges::stable_sort(ranked, [](auto a, auto b) { return a->cost < b->cost; });
    size_t rank = 0, rank_cap = 0;
    for (size_t i = 0; i != ranked.size() && !rank; ++i)
        if (Signature(spec, *ranked[i]->schedule()) == want) rank = i + 1;
    if (rank) {
        auto cap = ranked[rank - 1]->cost.peak;
        for (size_t i = 0; i != rank; ++i)
            rank_cap += ranked[i]->cost.peak <= cap;
    }
    bool sel = false;
    if (!pruned.plans.empty()) sel = Signature(spec, *pruned.select(u64(-1)).schedule()) == want;
    std::printf(
        "EXPERT %-16s %-8s G=%d P=%d K=%zu Kc=%zu sel=%d candidates=%zu frontier=%zu truncated=%d nearest=%zu cost=%s\n",
        label, cfg.name, g.generated, g.kept, rank, rank_cap, sel, g.candidates, g.frontier, g.truncated, g.nearest,
        want_cost.c_str());
    if (!g.generated && g.candidates) std::printf("  near %s\n", g.near.c_str());
    return g;
}

void check(const char* label, const Spec& spec, const Node& ref) {
    bool ok = true;
    try {
        replay(spec, ref, {});
    } catch (const Violation& e) {
        ok = false;
        std::printf("EXPERT %-16s reference rejected: %s\n", label, e.what.c_str());
    }
    CHECK_MESSAGE(ok, label);
    Signature want(spec, ref);
    std::printf("EXPERT %-16s E=%d want %s\n", label, ok, want.str().c_str());
    for (auto& cfg : configs())
        check_one(label, cfg, spec, want);
}

/// Inserts `id(v)` right after `v` and redirects every reader of `v` to it (34 §3).
Spec insert_id(const Spec& s, size_t v) {
    Spec r{s.ext, {}, {}};
    auto shift = [&](size_t u) { return u > v ? u + 1 : u; };
    for (size_t u = 0; u < s.vals.size(); ++u) {
        auto x = s.vals[u];
        for (auto& a : x.reads)
            a.v = a.v == v ? v + 1 : shift(a.v);
        r.vals.push_back(x);
        if (u == v) {
            Access a{v, {}, {}};
            for (auto d : s.vals[v].dims)
                a.idx.push_back(ax(d));
            r.vals.push_back(val(s.vals[v].dims, 0, {a}));
        }
    }
    for (auto o : s.outs)
        r.outs.push_back(shift(o));
    return r;
}

void renumber(Node& n, size_t v) {
    for (auto& u : n.vs)
        if (u > v) ++u;
    for (auto& k : n.kids)
        renumber(*k, v);
}

// G3, Triton `05-layer-norm.py:65-81`, lit/sched/layernorm.mim: per row, mean, then variance of `x - mean`, then y.
Spec layernorm() {
    return {{4, 16},
            {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 11, {at(0, {0, 1}), at(1, {0})}),
             val({0}, 0, {at(2, {0, 1})}, {1}), val({0}, 14, {at(3, {0})}),
             val({0, 1}, 13, {at(0, {0, 1}), at(1, {0}), at(4, {0})})},
            {5}};
}

// G1, lit/sched/shapes.mim `g1`: y = gelu(a·b + bias) written from the output tile that holds the accumulator.
Spec gemm_gelu() {
    return {{8, 8, 8},
            {src({0, 2}), src({2, 1}), val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}), src({1}),
             val({0, 1}, 4, {at(2, {0, 1}), at(3, {1})})},
            {4}};
}

// G4, lit/sched/shapes.mim `g4`: relu then a 1-D 3-tap conv; keep relu(x) with its halo per output tile, or recompute.
// Axes: 0 oh, 1 ci, 2 kh, 3 co, 4 ih.
Spec relu_conv() {
    Access win{1, {ax(1), sum(0, 2)}, {}};
    return {{8, 2, 3, 2, 10},
            {src({1, 4}), val({1, 4}, 3, {at(0, {1, 4})}), src({3, 1, 2}),
             val({3, 0}, 1, {win, at(2, {3, 1, 2})}, {1, 2})},
            {3}};
}

// G8, lit/sched/shapes.mim `g8`: p = relu(x) read by a GEMM and by a row sum.
Spec diamond() {
    return {{8, 4, 8},
            {src({0, 2}), val({0, 2}, 3, {at(0, {0, 2})}), src({2, 1}),
             val({0, 1}, 1, {at(1, {0, 2}), at(2, {2, 1})}, {2}), val({0}, 0, {at(1, {0, 2})}, {2})},
            {3, 4}};
}

// Welder Figure 5, lit/sched/welder.mim: conv → relu → 2×2 max pool. Axes: 0 h, 1 w, 2 co, 3 ci, 4 kh, 5 kw, 6 oh,
// 7 ow, 8 ph, 9 pw; the pool window is unpadded as in `ar`, the conv padding is the `padded` access `ax`.
Spec welder_fig5() {
    Access xa{0, {sum(0, 4), sum(1, 5), ax(3)}, {1, 1, 0}, true};
    Access ra{3, {sum(6, 8), sum(7, 9), ax(2)}, {0, 0, 0}, true};
    return {{4, 4, 2, 2, 3, 3, 3, 3, 2, 2},
            {src({0, 1, 3}), src({2, 3, 4, 5}), val({0, 1, 2}, 1, {xa, at(1, {2, 3, 4, 5})}, {3, 4, 5}),
             val({0, 1, 2}, 3, {at(2, {0, 1, 2})}), val({6, 7, 2}, 0, {ra}, {8, 9}, 1)},
            {4}};
}

// accept/cpu/src/gemm_ln.mim: c = a·b, row mean and variance of c, y = (c - mean)·rstd.
Spec gemm_ln() {
    Access inv{2, {}, {}};
    return {{4, 16, 4},
            {src({0, 2}), src({2, 1}), src({}), val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}),
             val({0}, 0, {at(3, {0, 1})}, {1}), val({0}, 1, {at(4, {0}), inv}),
             val({0}, 11, {at(3, {0, 1}), at(5, {0})}, {1}), val({0}, 1, {at(6, {0}), inv}), val({0}, 14, {at(7, {0})}),
             val({0, 1}, 13, {at(3, {0, 1}), at(5, {0}), at(8, {0})})},
            {9}};
}

// accept/cpu/src/mlp.mim at a small shape: three linear layers, relu after the first two. Axes: 0 b, 1 k0, 2 n0, 3 n1, 4 n2.
Spec mlp() {
    return {{2, 4, 4, 4, 4},
            {src({0, 1}), src({2, 1}), src({2}), val({0, 2}, 1, {at(0, {0, 1}), at(1, {2, 1})}, {1}),
             val({0, 2}, 9, {at(3, {0, 2}), at(2, {2})}), src({3, 2}), src({3}),
             val({0, 3}, 1, {at(4, {0, 2}), at(5, {3, 2})}, {2}), val({0, 3}, 9, {at(7, {0, 3}), at(6, {3})}),
             src({4, 3}), src({4}), val({0, 4}, 1, {at(8, {0, 3}), at(9, {4, 3})}, {3}),
             val({0, 4}, 2, {at(11, {0, 4}), at(10, {4})})},
            {12}};
}

} // namespace
} // namespace mim::plug::sched::ir::fusion

using namespace mim::plug::sched::ir::fusion;

TEST_CASE("expert: G3 LayerNorm keeps the row statistics in one row tile") {
    auto s   = layernorm();
    auto ref = over({{0, 1}}, block(kids(keep(1), keep(3), keep(4), atom(5))));
    check("G3-layernorm", s, *ref);
    // Triton recomputes rstd per element from var; that is also expert-equivalent.
    auto alt = over({{0, 1}}, block(kids(keep(1), keep(3), atom(5))));
    check("G3-inline-rstd", s, *alt);
    renumber(*ref, 0);
    check("G3-id(x)", insert_id(s, 0), *ref);
}

TEST_CASE("expert: G1 GEMM epilogue from the output tile") {
    auto s   = gemm_gelu();
    auto ref = over({{0, 2}, {1, 2}}, block(kids(keep(2), atom(4))));
    check("G1-gemm-gelu", s, *ref);
    auto row = over({{0, 2}}, block(kids(keep(2), atom(4))));
    check("G1-1axis", s, *row);
}

TEST_CASE("expert: G4 relu with halo kept per output tile, or recomputed") {
    auto s      = relu_conv();
    auto reside = over({{0, 4}}, block(kids(keep(1), atom(3))));
    check("G4-reside", s, *reside);
    auto recompute = over({{0, 4}}, atom(3));
    check("G4-recompute", s, *recompute);
}

TEST_CASE("expert: G8 diamond keeps the producer per row block, or recomputes it") {
    auto s = diamond();
    // lit/sched/shapes.mim `g8`: keep p for the row block, then both readers step over k.
    auto expert = over({{0, 2}}, block(kids(keep(1), chunk({3, 4}, 2, 2, block(kids(atom(3), atom(4)))))));
    check("G8-expert", s, *expert);
    auto share = over({{0, 2}}, block(kids(keep(1), atom(3), atom(4))));
    check("G8-share", s, *share);
    auto recompute = over({{0, 2}}, block(kids(atom(3), atom(4))));
    check("G8-recompute", s, *recompute);
    renumber(*share, 0);
    check("G8-id(x)", insert_id(s, 0), *share);
}

TEST_CASE("expert: Welder Figure 5 fuses conv, relu and pool over the pool output tile") {
    auto s     = welder_fig5();
    auto fused = over({{6, 1}, {7, 1}, {2, 1}}, block(kids(keep(3, block(kids(keep(2), atom(3)))), atom(4))));
    check("W5-fused", s, *fused);
    auto unfused = block(kids(over({{0, 1}, {1, 1}, {2, 1}}, block(kids(keep(2), atom(3)))),
                              over({{6, 1}, {7, 1}, {2, 1}}, atom(4))));
    check("W5-unfused", s, *unfused);
    // The same structures restricted to one tiled axis and flat keeps, which the A layer can emit.
    auto fused1 = over({{6, 1}}, block(kids(keep(2), keep(3), atom(4))));
    check("W5-fused-1axis", s, *fused1);
    auto unfused1 = block(kids(over({{0, 1}}, block(kids(keep(2), atom(3)))), atom(4)));
    check("W5-unfused-1axis", s, *unfused1);
}

TEST_CASE("expert: CPU GEMM+LayerNorm keeps the GEMM band per row block") {
    auto s = gemm_ln();
    auto fused =
        over({{0, 2}}, block(kids(keep(3), keep(4), keep(5), keep(6), keep(7), keep(8), atom(9))));
    check("CPU-gemm-ln", s, *fused);
    // The search always inlines a single-reader map such as var = s2·inv into its reader.
    auto var_inl = over({{0, 2}}, block(kids(keep(3), keep(4), keep(5), keep(6), keep(8), atom(9))));
    check("CPU-gemm-ln-var", s, *var_inl);
    auto apart = block(kids(over({{0, 2}}, atom(3)),
                            over({{0, 2}}, block(kids(keep(4), keep(5), keep(6), keep(8), atom(9))))));
    check("CPU-gemm-ln-apart", s, *apart);
}

TEST_CASE("expert: CPU MLP runs one kernel per layer over output features") {
    auto s      = mlp();
    auto layers = block(kids(over({{2, 2}}, block(kids(keep(3), atom(4)))), over({{3, 2}}, block(kids(keep(7), atom(8)))),
                             over({{4, 2}}, block(kids(keep(11), atom(12))))));
    check("CPU-mlp", s, *layers);
}

namespace mim::plug::sched::ir::fusion {
namespace {

/// The physical half of the S+B signature (36 §3.2): stages, where each value is kept, atom kinds and laws.
struct Phys {
    const TargetSpec& target;
    size_t stages = 0;
    std::map<size_t, std::set<std::string>> keeps;
    std::map<size_t, std::set<std::string>> atoms;
    std::set<std::string> laws;

    Phys(const TargetSpec& t, const Node& root)
        : target(t) {
        stages = root.kind == Sched_ctor::Block ? root.kids.size() : 1;
        walk(root);
    }

    std::string level(u64 m) const {
        if (m == target.reg_mem) return "reg";
        if (m == target.shared_mem) return target.is_gpu ? "smem" : "l1";
        return "mem" + std::to_string(m);
    }

    std::string kind(u64 id) const {
        if (auto a = target.find_atom(id)) switch (a->kind) {
                case AtomKind::Mma: return "mma";
                case AtomKind::Copy: return a->is_async ? "copy.async" : "copy";
                case AtomKind::CollectiveReduce: return "reduce" + std::to_string(a->reduce_group);
                default: return "scalar";
            }
        return id ? "atom" + std::to_string(id) : "scalar";
    }

    void walk(const Node& n) {
        if (n.kind == Sched_ctor::Keep)
            for (auto v : n.vs)
                keeps[v].insert(level(n.mem.value_or(0)));
        if (n.kind == Sched_ctor::Atom)
            for (auto v : n.vs)
                atoms[v].insert(kind(n.atom));
        if (n.kind == Sched_ctor::Lift) laws.insert("lift" + std::to_string(n.law));
        if (n.kind == Sched_ctor::Split) laws.insert("split");
        for (auto& k : n.kids)
            walk(*k);
    }

    bool has_kind(std::string_view k) const {
        for (auto& [_, ks] : atoms)
            for (auto& s : ks)
                if (s.starts_with(k)) return true;
        return false;
    }

    std::string str() const {
        std::string s = "stages=" + std::to_string(stages);
        for (auto& [v, ls] : keeps) {
            s += " keep" + std::to_string(v) + "{";
            for (auto& l : ls)
                s += l + " ";
            s += "}";
        }
        for (auto& [v, ks] : atoms) {
            s += " atom" + std::to_string(v) + "{";
            for (auto& k : ks)
                s += k + " ";
            s += "}";
        }
        for (auto& l : laws)
            s += " " + l;
        return s;
    }
};

void print_tree(const Node& n, int depth) {
    static const char* names[] = {"Block", "Over", "Lift", "Split", "Peel", "Keep", "Carry", "Atom", "Pipeline", "Either", "Hole"};
    std::printf("      %*s%s", depth * 2, "", n.kind < 11 ? names[n.kind] : "?");
    for (auto v : n.vs)
        std::printf(" v%zu", v);
    for (auto& t : n.tiles)
        std::printf(" tile(%zu,%llu)", t.d, (unsigned long long)t.ts.n);
    if (n.has_axis || n.kind == Sched_ctor::Carry || n.kind == Sched_ctor::Lift) std::printf(" axis=%zu", n.axis);
    if (n.par) std::printf(" par");
    if (n.atom) std::printf(" atom=%llu", (unsigned long long)n.atom);
    if (n.mem) std::printf(" mem=%llu", (unsigned long long)*n.mem);
    std::printf("\n");
    for (auto& k : n.kids)
        print_tree(*k, depth + 1);
}

struct PhysResult {
    std::vector<Phys> plans;
    size_t illegal = 0;
    std::string error;
};

/// Runs the GPU search and applies the legality gate of 36 §3.2 to every returned plan.
PhysResult gpu_check(const char* label, const Spec& spec, Options o) {
    PhysResult r;
    o.gpu = true;
    auto target = gpu_target(o.gpu_sm);
    Result res;
    try {
        res = search(spec, o);
    } catch (const Violation& e) {
        r.error = e.what;
        std::printf("PHYS %-18s search threw: %s\n", label, e.what.c_str());
        return r;
    }
    for (size_t i = 0; i < res.plans.size(); ++i) {
        auto root = res.plans[i].schedule();
        std::string why;
        try {
            replay(spec, *root, {});
            auto prog = ir::lower(spec, *root, {}, {}, 1, false, target);
            if (plan_smem(prog, target) > target.max_smem_bytes) why = "smem over limit";
            verify(prog, target);
        } catch (const Violation& e) { why = e.what; }
        if (!why.empty()) ++r.illegal;
        r.plans.emplace_back(target, *root);
        if (!why.empty() && std::getenv("EXPERT_DUMP")) {
            for (auto& st : res.plans[i].stages) {
                std::printf("      stage roots=");
                for (auto v : st.roots)
                    std::printf("%zu,", v);
                std::printf(" keeps=");
                for (auto v : st.keeps)
                    std::printf("%zu,", v);
                if (st.tile) std::printf(" tile=%zu/%llu", st.tile->d, (unsigned long long)st.tile->ts.n);
                if (st.chunk) std::printf(" chunk=%zu/%llu", st.chunk->d, (unsigned long long)st.chunk->ts.n);
                std::printf("\n");
            }
            if (res.plans[i].stages.empty()) print_tree(*root, 0);
        }
        std::printf("PHYS %-18s #%zu %s est_ns=%llu %s%s\n", label, i, r.plans.back().str().c_str(),
                    (unsigned long long)res.plans[i].cost.est_ns, why.empty() ? "legal" : "ILLEGAL: ", why.c_str());
    }
    return r;
}

Spec gemm_epi(u64 M, u64 N, u64 K, u64 op = 1) {
    return {{M, N, K},
            {src({0, 2}), src({2, 1}), val({0, 1}, op, {at(0, {0, 2}), at(1, {2, 1})}, {2}), src({1}),
             val({0, 1}, 4, {at(2, {0, 1}), at(3, {1})})},
            {4}};
}

Spec geglu(u64 M, u64 K, u64 N) {
    return {{M, K, N},
            {src({0, 1}), src({1, 2}), src({2}), src({1, 2}), val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}),
             val({0, 2}, 1, {at(0, {0, 1}), at(3, {1, 2})}, {1}), val({0, 2}, 16, {at(4, {0, 2}), at(2, {2})}),
             val({0, 2}, 1, {at(6, {0, 2}), at(5, {0, 2})})},
            {7}};
}

Spec chain(u64 M, u64 K1, u64 H, u64 N2) {
    return {{M, K1, H, N2},
            {src({0, 1}), src({1, 2}), src({2, 3}), val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}),
             val({0, 2}, 3, {at(3, {0, 2})}), val({0, 3}, 1, {at(4, {0, 2}), at(2, {2, 3})}, {2})},
            {5}};
}

Spec attention(u64 I, u64 J, u64 D) {
    return {{1, I, J, D, D},
            {src({0, 1, 3}), src({0, 3, 2}), src({0, 2, 4}),
             val({0, 1, 2}, 1, {at(0, {0, 1, 3}), at(1, {0, 3, 2})}, {3}), val({0, 1}, 0, {at(3, {0, 1, 2})}, {2}, 1),
             val({0, 1, 2}, 5, {at(3, {0, 1, 2}), at(4, {0, 1})}), val({0, 1}, 0, {at(5, {0, 1, 2})}, {2}),
             val({0, 1, 4}, 1, {at(5, {0, 1, 2}), at(2, {0, 2, 4})}, {2}), val({0, 1, 4}, 6, {at(7, {0, 1, 4}), at(6, {0, 1})})},
            {8}};
}

Spec rowsum(u64 R, u64 C) { return {{R, C}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1})}, {1}}; }

Options f16() { return {.gpu_sm = 80, .gpu_f16 = true}; }

} // namespace
} // namespace mim::plug::sched::ir::fusion

TEST_CASE("expert-phys: tier-two structures on sm80 from the B layer") {
    auto g1 = gpu_check("G1-gemm-gelu", gemm_epi(256, 256, 256), f16());
    auto g7 = gpu_check("G7-geglu", geglu(256, 128, 256), f16());
    auto g6 = gpu_check("G6-chain", chain(256, 64, 64, 64), f16());
    auto g3 = gpu_check("G3-layernorm", layernorm(), {.gpu_sm = 80});
    auto g8 = gpu_check("G8-diamond", diamond(), {.gpu_sm = 80});
    for (auto* r : {&g1, &g7, &g6, &g3, &g8})
        CHECK(r->illegal == 0);
}

TEST_CASE("expert-phys: tier-three online softmax is used only when the contract allows it") {
    auto spec  = attention(64, 64, 16);
    auto o     = f16();
    auto allow = gpu_check("FA2-allow-lift", spec, (o.allow_lift = true, o));
    auto deny  = gpu_check("FA2-strict", spec, f16());
    for (auto& p : deny.plans)
        CHECK_MESSAGE(p.laws.empty(), "strict plan uses a law: " << p.str());
    auto obs = spec;
    obs.outs = {8, 5};
    auto seen = gpu_check("FA2-observable-p", obs, (o.allow_lift = true, o));
    CHECK(allow.illegal == 0);
    CHECK(seen.illegal == 0);
}

TEST_CASE("expert-phys: contract negatives") {
    auto add = gpu_check("N-fn-add-gemm", gemm_epi(64, 64, 64, 2), f16());
    for (auto& p : add.plans)
        CHECK_MESSAGE(!p.has_kind("mma"), "non-multiplicative contraction bound to mma: " << p.str());
    auto red = gpu_check("N-strict-rowsum", rowsum(256, 1024), {.gpu_sm = 80});
    for (auto& p : red.plans)
        CHECK_MESSAGE(!p.has_kind("reduce"), "reassociating reduction without allow_split: " << p.str());
}

TEST_CASE("expert-phys: observable intermediate keeps topological stage order") {
    using namespace mim::plug::sched::ir;
    // p = relu(x) is an output and is also read by s = Σ_c p.
    Spec s{{256, 1024}, {fusion::src({0, 1}), fusion::val({0, 1}, 3, {fusion::at(0, {0, 1})}),
                          fusion::val({0}, 0, {fusion::at(1, {0, 1})}, {1})},
           {2, 1}};
    auto r = fusion::gpu_check("N-observable-relu", s, {.gpu_sm = 80});
    CHECK(r.illegal == 0);
    s.outs = {1, 2};
    auto q = fusion::gpu_check("N-observable-relu2", s, {.gpu_sm = 80});
    CHECK(q.illegal == 0);
}

TEST_CASE("expert-phys: Split appears only with allow_split, and no Welford lift exists") {
    using namespace mim::plug::sched::ir;
    using mim::nat_t;
    using mim::plug::sched::Sched_ctor;
    auto count = [](const fusion::Result& r, nat_t kind) {
        size_t n = 0;
        for (auto& p : r.plans) {
            auto root = p.schedule();
            fusion::Phys ph(cpu_target(8, 8), *root);
            if (kind == Sched_ctor::Split ? ph.laws.contains("split") : std::ranges::any_of(ph.laws, [](auto& l) {
                    return l.starts_with("lift");
                }))
                ++n;
        }
        return n;
    };
    auto s     = fusion::layernorm();
    auto deny  = fusion::search(s, {.simd = 8});
    auto allow = fusion::search(s, {.simd = 8, .allow_split = true});
    std::printf("LAW G3 split: deny=%zu/%zu allow=%zu/%zu lift(allow)=%zu\n", count(deny, Sched_ctor::Split),
                deny.plans.size(), count(allow, Sched_ctor::Split), allow.plans.size(), count(allow, Sched_ctor::Lift));
    CHECK(count(deny, Sched_ctor::Split) == 0);
}

TEST_CASE("expert-phys: capacity and budget negatives return legal fallbacks") {
    using namespace mim::plug::sched::ir;
    // A 64 Ki-column f32 row (256 KiB) cannot sit in SMEM.
    auto big = fusion::gpu_check("N-capacity-ln", fusion::rowsum(64, 65536), {.gpu_sm = 80});
    CHECK_FALSE(big.plans.empty());
    CHECK(big.illegal == 0);
    // accept/w15 keeps the hidden width 1024; M and K1 are reduced so that replay stays affordable.
    auto w15 = fusion::gpu_check("N-w15-chain", fusion::chain(256, 64, 1024, 64), fusion::f16());
    CHECK(w15.illegal == 0);
    // 34 §3: a long map chain under a small budget must still return a verified plan.
    Spec chain{{64, 64}, {fusion::src({0, 1})}, {}};
    for (size_t i = 1; i <= 24; ++i)
        chain.vals.push_back(fusion::val({0, 1}, 3, {fusion::at(i - 1, {0, 1})}));
    chain.vals.push_back(fusion::val({0}, 0, {fusion::at(24, {0, 1})}, {1}));
    chain.outs = {25};
    bool ok = true;
    try {
        auto r = fusion::search(chain, {.budget = 50, .fallback = true});
        std::printf("BUDGET chain24 plans=%zu truncated=%d\n", r.plans.size(), r.truncated);
        for (auto& p : r.plans)
            replay(chain, *p.schedule(), {});
    } catch (const Violation& e) {
        ok = false;
        std::printf("BUDGET chain24 threw: %s\n", e.what.c_str());
    }
    WARN(ok);
}

TEST_CASE("expert-phys: operand swap and axis renaming keep the decision") {
    using namespace mim::plug::sched::ir;
    auto s = fusion::gemm_epi(256, 256, 256);
    std::swap(s.vals[2].reads[0], s.vals[2].reads[1]);
    auto swapped = fusion::gpu_check("M-G1-swap-ab", s, fusion::f16());
    CHECK_FALSE(swapped.plans.empty());
    bool mma = !swapped.plans.empty() && swapped.plans.front().has_kind("mma");
    WARN(mma);
    CHECK(swapped.illegal == 0);
    // LayerNorm with the row and column axes renamed.
    auto ln = fusion::layernorm();
    Spec r{{ln.ext[1], ln.ext[0]}, {}, ln.outs};
    for (auto v : ln.vals) {
        for (auto& d : v.dims)
            d = 1 - d;
        for (auto& d : v.red)
            d = 1 - d;
        for (auto& a : v.reads)
            for (auto& c : a.idx)
                for (auto& t : c.terms)
                    t.d = 1 - t.d;
        r.vals.push_back(v);
    }
    auto ref = fusion::over({{1, 1}}, fusion::block(fusion::kids(fusion::keep(1), fusion::keep(3), fusion::keep(4), fusion::atom(5))));
    fusion::check("M-G3-rename", r, *ref);
}

#include <fstream>
#include <sstream>

#include <mim/driver.h>

#include <mim/ast/parser.h>

namespace mim::plug::sched::ir::fusion {
namespace {

const char* accept_dir() {
    if (auto d = std::getenv("EXPERT_ACCEPT_DIR")) return d;
    return "/workspaces/ml-compiler/am-coord/what-is-fusion/accept/cpu/src";
}

/// Loads an accept/ source without its externs and appends `extra`, so that its lets can be decoded directly.
struct Loaded {
    Driver driver;
    bool ok = false;

    Loaded(const std::string& file, const std::string& extra) {
        std::string text, line;
        if (!file.empty()) {
            std::ifstream in(std::string(accept_dir()) + "/" + file);
            if (!in) return;
            while (std::getline(in, line))
                if (!line.starts_with("extern ") && !line.starts_with("// extern")) text += line + "\n";
        }
        text += extra;
        auto& w = driver.world();
        w.set("expert");
        auto ast    = ast::AST(w);
        auto parser = ast::Parser(ast);
        auto source = std::istringstream(text);
        auto mod    = parser.import(source, file.empty() ? "inline" : file);
        if (!mod) return;
        mod->bind(ast);
        ast.error().ack();
        mod->compile(ast);
        ok = true;
    }

    const Def* value(const char* name) {
        auto lam = driver.world().externals()[driver.world().sym(name)];
        if (!lam) return nullptr;
        auto app = lam->as<Lam>()->body()->as<App>();
        auto arg = app->arg();
        auto n = arg->num_projs();
        return n > 1 ? arg->proj(n, n - 1) : arg;
    }
};

} // namespace
} // namespace mim::plug::sched::ir::fusion

TEST_CASE("expert-mim: GEMM+LN and MBConv decoded from accept/cpu sources") {
    using namespace mim::plug::sched::ir;
    {
        fusion::Loaded l("gemm_ln.mim", "extern fun e_spec (): sched.Spec (10, 3) = return (spec (19, 37, 29));\n"
                                        "extern fun e_fused (): S = return fused;\n"
                                        "extern fun e_apart (): S = return apart;\n");
        REQUIRE(l.ok);
        auto spec = decode_spec(l.value("e_spec"), 10, 3);
        REQUIRE(spec);
        for (auto name : {"e_fused", "e_apart"}) {
            auto root = decode_sched(l.value(name), 10, 3);
            REQUIRE(root);
            std::vector<mim::u64> holes{8, 16};
            bool ok = true;
            try {
                replay(*spec, *root, holes);
            } catch (const Violation& e) {
                ok = false;
                std::printf("EXPERT gemm_ln %s replay: %s\n", name, e.what.c_str());
            }
            fusion::Signature want(*spec, *root);
            std::printf("EXPERT mim-gemm-ln-%s E=%d want %s\n", name + 2, ok, want.str().c_str());
            for (auto& cfg : fusion::configs())
                fusion::check_one(name, cfg, *spec, want);
        }
    }
    {
        fusion::Loaded l("mb_small.mim", "extern fun e_spec (): sched.Spec (42, 20) = return net;\n"
                                         "extern fun e_fused (): S = return fused;\n");
        REQUIRE(l.ok);
        auto spec = decode_spec(l.value("e_spec"), 42, 20);
        REQUIRE(spec);
        auto root = decode_sched(l.value("e_fused"), 42, 20);
        REQUIRE(root);
        fusion::Signature want(*spec, *root);
        std::printf("EXPERT mim-mbconv vals=%zu axes=%zu want %s\n", spec->vals.size(), spec->ext.size(),
                    want.str().c_str());
        fusion::check_one("mim-mbconv", fusion::configs().front(), *spec, want);
        fusion::check_one("mim-mbconv", fusion::configs().back(), *spec, want);
    }
}

namespace mim::plug::sched::ir::fusion {
namespace {

// Liger `rope.py` with rd = 96: the rotated pair is (i, i + 48), an affine split of the 96 columns. Axes: 0 t, 1 i, 2 d.
Spec rope96() {
    Access lo{0, {ax(0), ax(1)}, {}}, hi{0, {ax(0), Cut{{{1, 1}}, 48, 1}}, {}};
    return {{8, 48, 96},
            {src({0, 2}), src({0, 1}), src({0, 1}), val({0, 1}, 1, {hi, at(2, {0, 1})}),
             val({0, 1}, 1, {lo, at(1, {0, 1})}), val({0, 1}, 8, {at(4, {0, 1}), at(3, {0, 1})}),
             val({0, 1}, 1, {lo, at(2, {0, 1})}), val({0, 1}, 10, {hi, at(1, {0, 1}), at(6, {0, 1})})},
            {5, 7}};
}

// Vocabulary cross-entropy statistics: logits = x·Wᵀ, the row max and the row sum of exp(logits - max).
// The label term is a Gather and stays outside the Spec. Axes: 0 t, 1 v, 2 h.
Spec vocab_ce(u64 T, u64 V, u64 H) {
    return {{T, V, H},
            {src({0, 2}), src({1, 2}), val({0, 1}, 1, {at(0, {0, 2}), at(1, {1, 2})}, {2}),
             val({0}, 0, {at(2, {0, 1})}, {1}, 1), val({0, 1}, 5, {at(2, {0, 1}), at(3, {0})}),
             val({0}, 0, {at(4, {0, 1})}, {1})},
            {3, 5}};
}

// FA2 backward with the saved row statistics lse and D = rowsum(dO·O) as inputs (Triton 06). Axes: 0 i, 1 j, 2 d.
Spec fa2_bwd(u64 I, u64 J, u64 D) {
    return {{I, J, D},
            {src({0, 2}), src({1, 2}), src({1, 2}), src({0, 2}), src({0}), src({0}),
             val({0, 1}, 1, {at(0, {0, 2}), at(1, {1, 2})}, {2}), val({0, 1}, 5, {at(6, {0, 1}), at(4, {0})}),
             val({0, 1}, 1, {at(3, {0, 2}), at(2, {1, 2})}, {2}), val({0, 1}, 13, {at(8, {0, 1}), at(5, {0}), at(7, {0, 1})}),
             val({1, 2}, 1, {at(7, {0, 1}), at(3, {0, 2})}, {0}), val({1, 2}, 1, {at(9, {0, 1}), at(0, {0, 2})}, {0}),
             val({0, 2}, 1, {at(9, {0, 1}), at(1, {1, 2})}, {1})},
            {10, 11, 12}};
}

} // namespace
} // namespace mim::plug::sched::ir::fusion

TEST_CASE("expert-pos: RoPE rd=96 computes both halves in one stage") {
    using namespace mim::plug::sched::ir::fusion;
    auto s   = rope96();
    auto apart = block(kids(atom(5), atom(7)));
    check("P-rope96-apart", s, *apart);
    // Liger: one program per token row writes both rotated halves.
    auto one = over({{0, 1}}, block(kids(atom(5), atom(7))));
    check("P-rope96", s, *one);
}

TEST_CASE("expert-pos: vocabulary cross-entropy, token-chunk materialization and streaming") {
    using namespace mim::plug::sched::ir::fusion;
    auto s = vocab_ce(4, 32, 8);
    // Liger: per token chunk, the [chunk, V] logits stay resident while max and sum read them.
    auto liger = over({{0, 1}}, block(kids(keep(2), keep(3), atom(5))));
    check("P-ce-liger", s, *liger);
    auto o       = f16();
    o.allow_lift = true;
    auto stream  = gpu_check("P-ce-gpu-lift", vocab_ce(64, 1024, 64), o);
    WARN(std::ranges::any_of(stream.plans, [](auto& p) { return !p.laws.empty(); }));
}

TEST_CASE("expert-pos: flash decoding splits the KV axis only with allow_split and allow_lift") {
    using namespace mim::plug::sched::ir::fusion;
    auto o        = f16();
    o.allow_lift  = true;
    o.allow_split = true;
    auto r = gpu_check("P-flashdecode", attention(16, 1024, 16), o);
    bool split_lift = std::ranges::any_of(r.plans, [](auto& p) { return p.laws.contains("split") && p.laws.size() > 1; });
    WARN(split_lift);
}

TEST_CASE("expert-pos: FA2 backward as two kernels that recompute P in each tile") {
    using namespace mim::plug::sched::ir::fusion;
    auto s = fa2_bwd(4, 4, 2);
    // Triton 06: a kernel over j blocks accumulates dV and dK over i; a second over i blocks accumulates dQ over j.
    auto kv = over({{1, 2}}, chunk({10, 11}, 0, 2, block(kids(keep(6), keep(7), keep(8), keep(9), atom(10), atom(11)))));
    auto q  = over({{0, 2}}, chunk({12}, 1, 2, block(kids(keep(6), keep(7), keep(8), keep(9), atom(12)))));
    auto ref = block(kids(std::move(kv), std::move(q)));
    check("P-fa2-bwd", s, *ref);
    auto o       = f16();
    o.allow_lift = true;
    gpu_check("P-fa2-bwd-gpu", fa2_bwd(64, 64, 16), o);
}

namespace {

// A GEMM shape whose product is `user` over the operands; only multiplication may become an MMA.
std::string gemm_call(const char* body) {
    return std::string(R"(plugin core;
plugin math;
plugin sched;
let (m, n, k) = (0_3, 1_3, 2_3);
let none = sched.list @0 @(Idx 3) ();
let user = λ (v: «3; math.F32»): math.F32 = )") + body + R"(;
let ra: sched.Access (3, 3) = sched.access (0_3, sched.list (sched.ax m, sched.ax k));
let rb: sched.Access (3, 3) = sched.access (1_3, sched.list (sched.ax k, sched.ax n));
let va: sched.Val (3, 3) = sched.input (sched.list (m, k));
let vb: sched.Val (3, 3) = sched.input (sched.list (k, n));
let vc: sched.Val (3, 3) = sched.call (sched.list (m, n), user, sched.list (ra, rb), sched.one k, sched.combs.sum);
let spec: sched.Spec (3, 3) = sched.spec (sched.list (64, 64, 64), sched.list (va, vb, vc), sched.one 2_3);
extern fun e_spec (): sched.Spec (3, 3) = return spec;
)";
}

bool uses_mma(const char* body) {
    using namespace mim::plug::sched::ir;
    Loaded l("", gemm_call(body));
    REQUIRE(l.ok);
    auto spec = decode_spec(l.value("e_spec"), 3, 3);
    REQUIRE(spec);
    REQUIRE(spec->vals[2].fn);
    auto r = fusion::gpu_check(body, *spec, fusion::f16());
    return std::ranges::any_of(r.plans, [](auto& p) { return p.has_kind("mma"); });
}

} // namespace

TEST_CASE("expert-p0: a custom operator becomes an MMA only if it multiplies") {
    CHECK(uses_mma("math.arith.mul 0 (v#0_3, v#1_3)"));
    CHECK_FALSE(uses_mma("math.arith.add 0 (v#0_3, v#1_3)"));
}

TEST_CASE("expert-p0: lowering rejects the roles of a pipeline") {
    using namespace mim::plug::sched::ir::fusion;
    auto s      = layernorm();
    auto root   = over({{0, 1}}, block(kids(keep(1), keep(3), keep(4), atom(5))));
    root->depth = {mim::plug::sched::Size_ctor::Lit, 2};
    auto lower  = [&] {
        try {
            mim::plug::sched::ir::lower(s, *root, {}, {}, 1, true);
            return std::string();
        } catch (const mim::plug::sched::ir::Violation& e) { return e.what; }
    };
    CHECK(lower() == "");
    root->roles = 2;
    CHECK(lower() == "the roles of a `Pipeline` are not lowered");
}

namespace mim::plug::sched::ir::fusion {
namespace {

// LayerNorm in the form `welford` matches: `ss` reduces `sq_sub(x, mean)` directly. Axes: 0 r, 1 c.
Spec ln_moments(u64 R, u64 C) {
    return {{R, C},
            {src({0, 1}), src({}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0}, 6, {at(2, {0}), at(1, {})}),
             val({0}, 11, {at(0, {0, 1}), at(3, {0})}, {1}), val({0}, 6, {at(4, {0}), at(1, {})}),
             val({0}, 14, {at(5, {0})}), val({0, 1}, 13, {at(0, {0, 1}), at(3, {0}), at(6, {0})})},
            {7}};
}

NodeP scoped(nat_t kind, std::vector<size_t> vs, size_t axis) {
    auto n      = mk(kind);
    n->vs       = std::move(vs);
    n->axis     = axis;
    n->has_axis = true;
    n->law      = kind == Sched_ctor::Lift ? 4 : 0;
    n->mem      = kind == Sched_ctor::Carry ? std::optional<u64>(0) : std::nullopt;
    return n;
}

} // namespace
} // namespace mim::plug::sched::ir::fusion

TEST_CASE("expert-law: Welford one-pass LayerNorm only when the contract allows a lift") {
    using namespace mim::plug::sched::ir::fusion;
    using mim::plug::sched::Sched_ctor;
    auto s       = ln_moments(4, 16);
    auto has_law = [&](const Result& r) {
        size_t n = 0;
        for (auto& p : r.plans) {
            auto root = p.schedule();
            CHECK_NOTHROW(replay(s, *root, {}));
            bool law = Phys(mim::plug::sched::ir::cpu_target(1, 1), *root).laws.contains("lift4");
            if (law) CHECK_NOTHROW(mim::plug::sched::ir::lower(s, *root, {}, {}, 1, true));
            n += law;
        }
        return n;
    };
    auto strict = search(s, {});
    auto lifted = search(s, {.allow_lift = true});
    CHECK(has_law(strict) == 0);
    CHECK(has_law(lifted) > 0);
    bool chosen = Phys(mim::plug::sched::ir::cpu_target(1, 1), *lifted.select(mim::u64(-1)).schedule()).laws.contains("lift4");
    // Whether the one-pass plan is selected depends on the logical order, which compares steps before traffic.
    // Since Step 1A the plan pays for the merges of its chunks, so on this 4x16 toy it has more steps and loses;
    // it stays on the frontier (checked above). The order itself is the open P1 item of briefs/fusion-search-expert-p0.md.
    WARN(chosen);
    std::printf("EXPERT law-welford      strict plans=%zu lifted plans=%zu with welford=%zu selected=%d\n",
                strict.plans.size(), lifted.plans.size(), has_law(lifted), chosen);
    // Reference: Liger LayerNorm reads x once for both statistics, then once more to normalize.
    auto tile  = block(kids(scoped(Sched_ctor::Carry, {2, 4}, 1), atom(2), atom(4)));
    auto stats = block(kids(scoped(Sched_ctor::Lift, {2, 4}, 1), scoped(Sched_ctor::Carry, {2, 4}, 1), over({{1, 8}}, std::move(tile))));
    auto ref   = over({{0, 1}}, block(kids(std::move(stats), keep(3), keep(6), atom(7))));
    std::string why;
    try {
        replay(s, *ref, {});
    } catch (const mim::plug::sched::ir::Violation& e) { why = e.what; }
    CHECK_MESSAGE(why.empty(), why);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 1A of what-is-fusion/45: deterministic defects.
// ---------------------------------------------------------------------------------------------------------------

TEST_CASE("expert-1a: the cost order is transitive across priced and unpriced plans") {
    using mim::plug::sched::ir::fusion::Cost;
    // The witness of 45-layout-search-lean `legacy_cost_cycle`: under the pair-dependent key, A < B < C < A.
    Cost a{.steps = 2, .est_ns = 10};
    Cost b{.steps = 3, .est_ns = 0};
    Cost c{.steps = 4, .est_ns = 5};
    std::vector<Cost> all{a, b, c, Cost{.steps = 1}, Cost{.steps = 1, .est_ns = 7}, Cost{.steps = 9, .est_ns = 5}};
    for (auto& x : all) {
        CHECK_FALSE(x < x);
        for (auto& y : all) {
            CHECK_FALSE((x < y && y < x));
            for (auto& z : all)
                if (x < y && y < z) CHECK(x < z);
        }
    }
    CHECK(c < a); // both priced: by `est_ns`
    CHECK(a < b); // a priced plan precedes an unpriced one
    CHECK(c < b);
}

TEST_CASE("expert-1a: a row reduction of exactly one warp chunk lowers with its Carry") {
    using namespace mim::plug::sched::ir;
    for (mim::u64 C : {31, 32, 33, 64, 96, 1024}) {
        fusion::Options o{.allow_split = true, .gpu_sm = 80};
        auto r = fusion::gpu_check(("1A-rowsum-" + std::to_string(C)).c_str(), fusion::rowsum(64, C), o);
        CAPTURE(C);
        CHECK_FALSE(r.plans.empty());
        CHECK(r.illegal == 0);
        bool warp = std::ranges::any_of(r.plans, [](auto& p) { return p.has_kind("reduce32"); });
        CHECK(warp == (C % 32 == 0));
    }
}

TEST_CASE("expert-1a: a polynomial that agrees with the product on the old probes is not an MMA") {
    // f(a, b) = a·b + (a − 2)(a + 1.5)(a − 0.5)(a − 3) equals a·b at a ∈ {2, −1.5, 0.5, 3} and is 3.5 at (1, 1).
    const char* quartic =
        "math.arith.add 0 (math.arith.mul 0 (v#0_3, v#1_3), "
        "math.arith.mul 0 (math.arith.mul 0 (math.arith.sub 0 (v#0_3, 2.0:math.F32), math.arith.add 0 (v#0_3, 1.5:math.F32)), "
        "math.arith.mul 0 (math.arith.sub 0 (v#0_3, 0.5:math.F32), math.arith.sub 0 (v#0_3, 3.0:math.F32))))";
    CHECK_FALSE(uses_mma(quartic));
    CHECK(uses_mma("math.arith.mul 0 (v#1_3, v#0_3)"));
    CHECK_FALSE(uses_mma("math.arith.mul 0 (v#0_3, v#0_3)"));
}

TEST_CASE("expert-1a: lowering checks what an MMA atom computes, whoever wrote the schedule") {
    using namespace mim::plug::sched::ir;
    auto s      = fusion::gemm_epi(256, 256, 256);
    auto o      = fusion::f16();
    o.gpu       = true;
    auto target = gpu_target(o.gpu_sm);
    auto res    = fusion::search(s, o);
    NodeP mma;
    for (auto& p : res.plans) {
        auto root = p.schedule();
        if (fusion::Phys(target, *root).has_kind("mma")) {
            mma = std::move(root);
            break;
        }
    }
    REQUIRE(mma);
    auto lower_why = [&](const Spec& spec) {
        try {
            mim::plug::sched::ir::lower(spec, *mma, {}, {}, 1, false, target);
            return std::string();
        } catch (const Violation& e) { return e.what; }
    };
    CHECK(lower_why(s) == "");
    // The same schedule over a specification that adds its operands, or takes a maximum of products.
    auto add = s;
    add.vals[2].op = 0;
    CHECK(lower_why(add).find("computes a sum of products") != std::string::npos);
    auto mx = s;
    mx.vals[2].comb = 1;
    CHECK(lower_why(mx).find("computes a sum of products") != std::string::npos);
    // C[m, n] = Σ_k B[k, n] · A[m, k]: the same mathematics, but not the operand order the emitter takes.
    auto swapped = s;
    std::swap(swapped.vals[2].reads[0], swapped.vals[2].reads[1]);
    CHECK(lower_why(swapped).find("(A along M, B along N)") != std::string::npos);
}

TEST_CASE("expert-1a: Welford needs both statistics to read the same cells") {
    using namespace mim::plug::sched::ir::fusion;
    using mim::plug::sched::Sched_ctor;
    // A square input: v2 sums row i, v4 sums the squared deviations of column i. Both read v0, through different accesses.
    auto s = ln_moments(8, 8);
    s.vals[4].reads[0] = at(0, {1, 0});
    auto lifted = search(s, {.allow_lift = true});
    for (auto& p : lifted.plans) {
        auto root = p.schedule();
        CHECK_FALSE(Phys(mim::plug::sched::ir::cpu_target(1, 1), *root).laws.contains("lift4"));
    }
    // The reference interpreter refuses the lift as well.
    auto tile  = block(kids(scoped(Sched_ctor::Carry, {2, 4}, 1), atom(2), atom(4)));
    auto stats = block(kids(scoped(Sched_ctor::Lift, {2, 4}, 1), scoped(Sched_ctor::Carry, {2, 4}, 1), over({{1, 4}}, std::move(tile))));
    auto ref   = over({{0, 1}}, block(kids(std::move(stats), keep(3), keep(6), atom(7))));
    CHECK_THROWS_AS(replay(s, *ref, {}), mim::plug::sched::ir::Violation);
}

TEST_CASE("expert-1a: sectors count the start offset, and a strided read counts the cells it visits") {
    using namespace mim::plug::sched::ir;
    using namespace mim::plug::sched::ir::fusion;
    Spec s{{64, 64},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0, 1}, 3, {Access{0, {ax(0), Cut{{{1, 2}}, 0, 1}}, {}}})},
           {1, 2}};
    // Eight F32 from element 0 fill one 32-byte sector; from element 1 they start 4 bytes in and touch two.
    auto [l0, p0] = physical_access_bytes(s, 1, s.vals[1].reads[0], Ranges{{0, 1}, {0, 8}}, 4, 32);
    auto [l1, p1] = physical_access_bytes(s, 1, s.vals[1].reads[0], Ranges{{0, 1}, {1, 9}}, 4, 32);
    CHECK(l0 == 32);
    CHECK(p0 == 32);
    CHECK(l1 == 32);
    CHECK(p1 == 64);
    // X[2 i] for 32 values of i visits 32 cells (128 bytes) spread over a span of 63 cells (252 bytes, 8 sectors).
    auto [ls, ps] = physical_access_bytes(s, 2, s.vals[2].reads[0], Ranges{{0, 1}, {0, 32}}, 4, 32);
    CHECK(ls == 128);
    CHECK(ps == 256);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 2 of what-is-fusion/46 §9: export the emitted `cp.async` rings for the independent Lean checker
// (lean-tam `AM/Exec/CpAsync.lean`).  One line per ring of every legal plan; `machine` is the verdict of `verify`.
// ---------------------------------------------------------------------------------------------------------------

TEST_CASE("expert-2: export the cp.async rings of the GPU plans") {
    using namespace mim::plug::sched::ir;
    auto out = std::getenv("EXPERT_RING_OUT") ? std::fopen(std::getenv("EXPERT_RING_OUT"), "w") : stdout;
    REQUIRE(out);
    size_t rings = 0;
    auto dump    = [&](const std::string& label, const Spec& spec, fusion::Options o) {
        o.gpu       = true;
        auto target = gpu_target(o.gpu_sm);
        fusion::Result res;
        try {
            res = fusion::search(spec, o);
        } catch (const Violation&) { return; }
        for (size_t i = 0; i != res.plans.size(); ++i) {
            auto root = res.plans[i].schedule();
            Prog prog;
            std::string machine = "ok";
            try {
                prog = lower(spec, *root, {}, {}, 1, false, target);
                plan_smem(prog, target);
                verify(prog, target);
            } catch (const Violation& e) { machine = "REJECT"; }
            auto variants = std::vector<std::tuple<std::string, Prog, std::string>>{{"", prog, machine}};
            // Mutant of the layout: the second filled buffer of the first ring is placed one slot into the first
            // one's arena, as a wrong interference graph in `plan_smem` would do.
            if (auto rs = ring_skeletons(prog, target); machine == "ok" && !rs.empty() && rs[0].fills.size() >= 2) {
                auto alias                    = prog;
                auto &a = rs[0].fills[0], &b = rs[0].fills[1];
                alias.bufs[b.buf].smem_leader = a.leader;
                alias.bufs[b.buf].smem_off    = mim::plug::sched::ir::Int(a.off + a.bytes);
                std::string verdict           = "ok";
                try {
                    verify(alias, target);
                } catch (const Violation&) { verdict = "REJECT"; }
                variants.emplace_back("~alias", std::move(alias), verdict);
            }
            for (auto& [tag, prog, machine] : variants)
            for (auto& r : ring_skeletons(prog, target)) {
                ++rings;
                // One request of lean-tam's wire protocol per ring (`AM/Exec/CpAsyncBridge.lean`), after our label.
                if (!r.trips) continue;
                std::fprintf(out, "RING %s#%zu%s machine=%s EXECAM %s %llu %llu %zu", label.c_str(), i, tag.c_str(),
                             machine.c_str(), r.twin ? "GPU_TWIN_RING" : "GPU_CP_RING", (unsigned long long)r.ahead,
                             (unsigned long long)*r.trips, r.fills.size());
                for (auto* slots : {&r.fills, &r.others})
                    for (auto& sl : *slots)
                        std::fprintf(out, " %zu %llu %llu", sl.leader, (unsigned long long)sl.off,
                                     (unsigned long long)sl.bytes);
                std::fprintf(out, "\n");
            }
        }
    };
    for (mim::u64 K : {16, 32, 48, 64, 80, 96, 144, 256, 1024})
        dump("gemm-k" + std::to_string(K), fusion::gemm_epi(256, 256, K), fusion::f16());
    dump("geglu", fusion::geglu(256, 256, 256), fusion::f16());
    dump("chain", fusion::chain(256, 64, 64, 64), fusion::f16());
    {
        auto o       = fusion::f16();
        o.allow_lift = true;
        for (mim::u64 J : {64, 256, 1024})
            dump("fa2-j" + std::to_string(J), fusion::attention(64, J, 64), o);
    }
    // Targets without `cp.async` fill synchronously into twin buffers (`prefetch2`).
    for (mim::u64 K : {64, 256})
        dump("simt-gemm-k" + std::to_string(K), fusion::gemm_epi(256, 256, K), {.gpu_sm = 75});
    dump("simt-chain", fusion::chain(256, 64, 64, 64), {.gpu_sm = 75});
    if (out != stdout) std::fclose(out);
    CHECK(rings > 0);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 6 of what-is-fusion/46 §9: how fine is the exit context of a prefix?  For every plan and every boundary
// between two statements of a CTA scope, the live shared buffers are keyed four ways:
//   scalar  the resident bytes;
//   sizes   the multiset of live buffer sizes (what "deferred placement" records);
//   holes   the occupied byte intervals, merged (what decides whether a later buffer fits);
//   exact   every live buffer's (offset, bytes) (the context with concrete offsets).
// Also: whether the lifetimes of a scope nest (a stack allocates them), and what a stack would cost in bytes.
// ---------------------------------------------------------------------------------------------------------------

namespace {

struct BoundaryStats {
    size_t plans = 0, lowered = 0, scopes = 0, boundaries = 0, empty = 0;
    size_t nested = 0, stack_worse = 0;
    mim::u64 planned = 0, stack = 0, live_peak = 0, max_extra = 0, max_extra_planned = 0;
    size_t max_bufs = 0;
    std::map<mim::u64, std::set<std::string>> by_scalar_sizes, by_scalar_holes, by_scalar_exact;
    std::set<std::string> sizes, holes, exact;

    void add(const mim::plug::sched::ir::SmemScope& sc) {
        ++scopes;
        // Lifetimes nest if no two of them cross.
        bool lam = true;
        for (auto& a : sc.bufs)
            for (auto& b : sc.bufs)
                if (a.first < b.first && b.first <= a.last && a.last < b.last) lam = false;
        nested += lam;
        // A stack: push at first use (longest-lived first), pop from the top once dead.
        std::vector<const mim::plug::sched::ir::SmemScopeBuf*> stk;
        mim::u64 top = 0, peak = 0, live_max = 0;
        for (size_t i = 0; i != sc.stmts; ++i) {
            std::vector<const mim::plug::sched::ir::SmemScopeBuf*> born;
            for (auto& b : sc.bufs)
                if (b.first == i) born.push_back(&b);
            std::ranges::sort(born, [](auto* a, auto* b) { return a->last > b->last; });
            for (auto* b : born) {
                stk.push_back(b);
                top += b->bytes;
            }
            peak = std::max(peak, top);
            mim::u64 live = 0;
            for (auto& b : sc.bufs)
                if (b.first <= i && i <= b.last) live += b.bytes;
            live_max = std::max(live_max, live);
            while (!stk.empty() && stk.back()->last <= i) {
                top -= stk.back()->bytes;
                stk.pop_back();
            }
        }
        planned += sc.planned;
        stack += peak;
        live_peak += live_max;
        stack_worse += peak > sc.planned;
        max_bufs = std::max(max_bufs, sc.bufs.size());
        if (peak > sc.planned && peak - sc.planned > max_extra) {
            max_extra         = peak - sc.planned;
            max_extra_planned = sc.planned;
        }
        for (size_t j = 0; j + 1 < sc.stmts; ++j) {
            std::vector<std::pair<mim::u64, mim::u64>> live;
            for (auto& b : sc.bufs)
                if (b.first <= j && j < b.last) live.emplace_back(b.off, b.bytes);
            ++boundaries;
            if (live.empty()) {
                ++empty;
                continue;
            }
            std::ranges::sort(live);
            mim::u64 scalar = 0;
            std::vector<mim::u64> sz;
            std::string k_exact, k_holes, k_sizes;
            std::vector<std::pair<mim::u64, mim::u64>> merged;
            for (auto [off, bytes] : live) {
                scalar += bytes;
                sz.push_back(bytes);
                k_exact += std::to_string(off) + "+" + std::to_string(bytes) + ",";
                if (!merged.empty() && off <= merged.back().second)
                    merged.back().second = std::max(merged.back().second, off + bytes);
                else
                    merged.emplace_back(off, off + bytes);
            }
            std::ranges::sort(sz);
            for (auto b : sz)
                k_sizes += std::to_string(b) + ",";
            for (auto [lo, hi] : merged)
                k_holes += std::to_string(lo) + "-" + std::to_string(hi) + ",";
            sizes.insert(k_sizes);
            holes.insert(k_holes);
            exact.insert(k_exact);
            by_scalar_sizes[scalar].insert(k_sizes);
            by_scalar_holes[scalar].insert(k_holes);
            by_scalar_exact[scalar].insert(k_exact);
        }
    }

    void print(const char* label) const {
        auto split = [](const auto& m) {
            size_t n = 0;
            for (auto& [_, s] : m)
                n += s.size() > 1;
            return n;
        };
        std::printf("BOUNDARY %s plans=%zu lowered=%zu scopes=%zu nested=%zu stack_worse=%zu planned=%llu stack=%llu "
                    "live_peak=%llu boundaries=%zu empty=%zu keys: scalar=%zu sizes=%zu holes=%zu exact=%zu "
                    "scalar_buckets_split_by: sizes=%zu holes=%zu exact=%zu max_bufs=%zu max_stack_extra=%llu(on %llu)\n",
                    label, plans, lowered, scopes, nested, stack_worse, (unsigned long long)planned,
                    (unsigned long long)stack, (unsigned long long)live_peak, boundaries, empty, by_scalar_exact.size(),
                    sizes.size(), holes.size(), exact.size(), split(by_scalar_sizes), split(by_scalar_holes),
                    split(by_scalar_exact), max_bufs, (unsigned long long)max_extra,
                    (unsigned long long)max_extra_planned);
    }
};

} // namespace

TEST_CASE("expert-6: how fine the exit context of a prefix is") {
    using namespace mim::plug::sched::ir;
    BoundaryStats all;
    auto measure = [&](const std::string& label, const Spec& spec, fusion::Options o) {
        o.gpu       = true;
        auto target = gpu_target(o.gpu_sm);
        BoundaryStats st;
        fusion::Result res;
        try {
            res = fusion::search(spec, o);
        } catch (const Violation& e) {
            std::printf("BOUNDARY %s search rejected: %s\n", label.c_str(), e.what.c_str());
            return;
        }
        for (auto& plan : res.plans) {
            ++st.plans;
            ++all.plans;
            try {
                auto root = plan.schedule();
                auto prog = lower(spec, *root, {}, {}, 1, false, target);
                plan_smem(prog, target);
                verify(prog, target);
                ++st.lowered;
                ++all.lowered;
                for (auto& sc : smem_scopes(prog, target)) {
                    st.add(sc);
                    all.add(sc);
                }
            } catch (const Violation&) {}
        }
        st.print(label.c_str());
    };
    {
        fusion::Loaded l("mb_small.mim", "extern fun e_spec (): sched.Spec (42, 20) = return net;\n");
        REQUIRE(l.ok);
        auto spec = decode_spec(l.value("e_spec"), 42, 20);
        REQUIRE(spec);
        for (bool f16 : {false, true})
            for (bool prune : {true, false}) {
                fusion::Options o;
                o.gpu_f16 = f16;
                o.prune   = prune;
                o.top_k   = 64;
                measure(std::string("mb_small") + (f16 ? "-f16" : "-f32") + (prune ? "-pruned" : "-all"), *spec, o);
            }
    }
    {
        auto o  = fusion::f16();
        o.top_k = 64;
        measure("gemm", fusion::gemm_epi(256, 256, 256), o);
        measure("geglu", fusion::geglu(256, 256, 256), o);
        measure("chain", fusion::chain(256, 64, 64, 64), o);
        o.allow_lift = true;
        measure("fa2", fusion::attention(64, 256, 64), o);
    }
    all.print("TOTAL");
    CHECK(all.plans > 0);
}

// `mb_small` is a CPU workload: on the GPU target its plans use no shared memory.  On the CPU target the exit
// context of a prefix is the set of live scratch buffers of each loop; they are separate allocations, so the
// `holes` and `exact` keys only reflect allocation order and the informative keys are `scalar` and `sizes`.
TEST_CASE("expert-6: the exit context on mb_small, CPU target") {
    using namespace mim::plug::sched::ir;
    fusion::Loaded l("mb_small.mim", "extern fun e_spec (): sched.Spec (42, 20) = return net;\n");
    REQUIRE(l.ok);
    auto spec = decode_spec(l.value("e_spec"), 42, 20);
    REQUIRE(spec);
    BoundaryStats all;
    for (bool prune : {true, false})
        for (auto& cfg : fusion::configs()) {
            auto o   = cfg.opts;
            o.prune  = prune;
            // `EXPERT_MB_BUDGET` bounds the search; the default keeps one configuration within a few minutes.
            o.budget = std::getenv("EXPERT_MB_BUDGET") ? std::strtoull(std::getenv("EXPERT_MB_BUDGET"), nullptr, 10) : 2000;
            BoundaryStats st;
            auto t0 = std::chrono::steady_clock::now();
            fusion::Result res;
            try {
                res = fusion::search(*spec, o);
            } catch (const Violation& e) {
                std::printf("BOUNDARY mb_small-cpu-%s search rejected: %s\n", cfg.name, e.what.c_str());
                continue;
            }
            auto lanes  = std::max<mim::u64>(1, o.simd);
            auto target = cpu_target(lanes, o.cpu_cores);
            size_t limit = 2000;
            for (auto& plan : res.plans) {
                if (st.plans == limit) break;
                ++st.plans;
                ++all.plans;
                try {
                    auto root = plan.schedule();
                    auto prog = lower(*spec, *root, {}, {}, lanes, true, target);
                    ++st.lowered;
                    ++all.lowered;
                    for (auto& sc : scratch_scopes(prog)) {
                        st.add(sc);
                        all.add(sc);
                    }
                } catch (const Violation&) {}
            }
            std::printf("BOUNDARY (frontier=%zu truncated=%d budget=%llu %.0fs) ", res.plans.size(), int(res.truncated),
                        (unsigned long long)o.budget,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            st.print((std::string("mb_small-cpu-") + cfg.name + (prune ? "-pruned" : "-all")).c_str());
            std::fflush(stdout);
        }
    all.print("mb_small-cpu-TOTAL");
    CHECK(all.plans > 0);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 5 of what-is-fusion/46 §9: the chain of two GEMMs with the hidden block handed over in registers.
// One warp accumulates a whole block of the hidden axis, so the hand-over stays inside the warp (the positive
// case of `AM.Place.g6_same_warp` in lean-tam).  Every returned plan must replay, lower and pass `verify`.
// ---------------------------------------------------------------------------------------------------------------

namespace {

bool keeps_in(const mim::plug::sched::ir::Node& n, size_t v, mim::u64 mem) {
    using mim::plug::sched::Sched_ctor;
    if (n.kind == Sched_ctor::Keep && n.mem == mem && std::ranges::contains(n.vs, v)) return true;
    return std::ranges::any_of(n.kids, [&](auto& k) { return keeps_in(*k, v, mem); });
}

} // namespace

TEST_CASE("expert-5: G6 chain with the hidden block in registers") {
    using namespace mim::plug::sched::ir;
    for (mim::u64 H : {16, 32, 64, 128}) {
        auto spec   = fusion::chain(256, 64, H, 64);
        auto o      = fusion::f16();
        o.gpu       = true;
        o.top_k     = 64;
        auto target = gpu_target(o.gpu_sm);
        auto res    = fusion::search(spec, o);
        size_t reg = 0, smem = 0, bad = 0;
        mim::u64 best_reg = 0, best_smem = 0;
        for (auto& plan : res.plans) {
            auto root   = plan.schedule();
            bool in_reg = keeps_in(*root, 4, target.reg_mem);
            try {
                replay(spec, *root, {});
                auto prog = lower(spec, *root, {}, {}, 1, false, target);
                plan_smem(prog, target);
                verify(prog, target);
            } catch (const Violation& e) {
                ++bad;
                std::printf("G6REG H=%llu %s plan rejected: %s\n", (unsigned long long)H, in_reg ? "reg" : "smem",
                            e.what.c_str());
                continue;
            }
            auto& n    = in_reg ? reg : smem;
            auto& best = in_reg ? best_reg : best_smem;
            if (n++ == 0 || plan.cost.est_ns < best) best = plan.cost.est_ns;
        }
        std::printf("G6REG H=%llu plans=%zu reg=%zu smem=%zu rejected=%zu best_est_ns reg=%llu smem=%llu first=%s\n",
                    (unsigned long long)H, res.plans.size(), reg, smem, bad, (unsigned long long)best_reg,
                    (unsigned long long)best_smem,
                    res.plans.empty() ? "-" : keeps_in(*res.plans[0].schedule(), 4, target.reg_mem) ? "reg" : "smem");
        CHECK(bad == 0);
        CHECK(reg > 0);
    }
}

// Lists the frontier `sched.fusion_plan` indexes into for a chain of the given size, with the options the
// normalizer uses for `-X nvptx:sm=86 -X sched:f16=1 -X sched:math=fast`: EXPERT_G6_DIMS="M,K1,H,N2".
TEST_CASE("expert-5: list the chain frontier for a device run" * doctest::skip(!std::getenv("EXPERT_G6_DIMS"))) {
    using namespace mim::plug::sched::ir;
    unsigned long long M, K1, H, N2;
    REQUIRE(std::sscanf(std::getenv("EXPERT_G6_DIMS"), "%llu,%llu,%llu,%llu", &M, &K1, &H, &N2) == 4);
    auto spec = fusion::chain(M, K1, H, N2);
    fusion::Options o;
    o.gpu = true, o.gpu_sm = 86, o.gpu_f16 = true, o.allow_lift = true, o.allow_split = true;
    auto target = gpu_target(o.gpu_sm);
    auto res    = fusion::search(spec, o);
    for (size_t i = 0; i != res.plans.size(); ++i) {
        auto root = res.plans[i].schedule();
        auto prog = lower(spec, *root, {}, {}, 1, false, target);
        auto smem = plan_smem(prog, target);
        std::printf("G6LIST #%zu %s est_ns=%llu smem=%llu nt=%llu\n", i, keeps_in(*root, 4, target.reg_mem) ? "reg" : "smem",
                    (unsigned long long)res.plans[i].cost.est_ns, (unsigned long long)smem,
                    (unsigned long long)declared_nt(prog, target));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Step 4 of what-is-fusion/46 §9: the toy graph of 44 §0 through the real search.  T = f(X) (relu stands for the
// pure `f`), A = sum_j T, B = max_j T, C = sum_i T.  Every plan the search enumerates must replay against the
// specification, whether the three consumers share one production of T or some of them recompute it
// (lean-tam `AM.Exec.ToyFusion.kernel_correct` is the statement for every binding).
// ---------------------------------------------------------------------------------------------------------------

TEST_CASE("expert-4: the toy graph, shared and recomputed, replays in every enumerated plan") {
    using namespace mim::plug::sched::ir;
    using namespace mim::plug::sched::ir::fusion;
    Spec spec{{6, 8},
              {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
               val({0}, 0, {at(1, {0, 1})}, {1}, 1), val({1}, 0, {at(1, {0, 1})}, {0})},
              {2, 3, 4}};
    for (auto& cfg : configs()) {
        auto o  = cfg.opts;
        o.prune = false;
        auto res = search(spec, o);
        // Where T is produced.  `stored`: T is the root of a stage, so it is written once and its readers load it.
        // Otherwise T is inlined into every stage that holds one of its readers: `inline-1` is one production
        // shared inside a stage, `inline-k` is `k` productions (Recompute).
        std::map<std::string, size_t> kinds;
        size_t bad = 0;
        for (auto& plan : res.plans) {
            auto root = plan.schedule();
            try {
                replay(spec, *root, {});
            } catch (const Violation& e) {
                ++bad;
                std::printf("TOY %s plan rejected: %s\n", cfg.name, e.what.c_str());
                continue;
            }
            bool stored    = false;
            size_t readers = 0;
            for (auto& st : plan.stages) {
                stored |= std::ranges::contains(st.roots, size_t(1));
                readers += std::ranges::any_of(st.roots, [](size_t v) { return v >= 2; });
            }
            ++kinds[stored ? "stored" : "inline-" + std::to_string(readers)];
        }
        std::printf("TOY %-8s plans=%zu rejected=%zu", cfg.name, res.plans.size(), bad);
        for (auto& [k, n] : kinds)
            std::printf(" %s=%zu", k.c_str(), n);
        std::printf("\n");
        CHECK(bad == 0);
        CHECK(!res.plans.empty());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// what-is-fusion/47 §1: a wide copy is emitted as one transfer of consecutive elements from its first address, so
// the layout of its destination must make the scalar body move exactly that window.  A layout that is a fine
// bijection (panels narrower than the transfer, or panels along the other axis) must be refused by the target check.
// ---------------------------------------------------------------------------------------------------------------

namespace {

mim::plug::sched::ir::Node* keep_of(mim::plug::sched::ir::Node& n, size_t v) {
    using mim::plug::sched::Sched_ctor;
    if (n.kind == Sched_ctor::Keep && n.vs.size() == 1 && n.vs[0] == v) return &n;
    for (auto& k : n.kids)
        if (auto* x = keep_of(*k, v)) return x;
    return nullptr;
}

bool has_atom(const mim::plug::sched::ir::Node& n, mim::u64 atom) {
    using mim::plug::sched::Sched_ctor;
    if (n.kind == Sched_ctor::Atom && n.atom == atom) return true;
    return std::ranges::any_of(n.kids, [&](auto& k) { return has_atom(*k, atom); });
}

} // namespace

TEST_CASE("expert-47: the 16-byte copy refuses a destination layout that breaks its window") {
    using namespace mim::plug::sched::ir;
    using namespace mim::plug::sched::ir::fusion;
    auto spec    = gemm_epi(32, 32, 16);
    auto& t      = sm80_target();
    Options opts = f16();
    opts.gpu     = true;
    opts.gpu_sm  = 80;
    size_t tried = 0;
    for (auto& cand : map_region_to_target(spec, opts, t)) {
        auto* k = keep_of(*cand.sched, 0);
        if (!k || !has_atom(*k, 72) || !verify_target_candidate(spec, opts, t, cand)) continue;
        ++tried;
        auto accepted = [&](mim::u64 id) {
            k->lay = id;
            try {
                return verify_target_candidate(spec, opts, t, cand);
            } catch (const Violation& e) {
                INFO(e.what);
                CHECK(e.what.find("consecutive elements") != std::string::npos);
                return false;
            }
        };
        CHECK(accepted(lay::Swizzle));
        CHECK(accepted(lay::Rows));
        CHECK(accepted(lay::panel(1, 8)));
        CHECK(!accepted(lay::panel(1, 4)));
        CHECK(!accepted(lay::panel(0, 2)));
    }
    CHECK(tried > 0);
}

namespace mim::plug::sched::ir::fusion {
namespace {

struct LayoutRun {
    size_t plans = 0, illegal = 0, stages_min = size_t(-1), first_stages = 0;
    bool first_mma = false, any_mma = false;
    std::map<size_t, std::set<std::string>> keeps;
    std::set<u64> atoms;
    std::string first;
};

void atom_ids(const Node& n, std::set<u64>& ids) {
    if (n.kind == Sched_ctor::Atom && n.atom) ids.insert(n.atom);
    for (auto& k : n.kids)
        atom_ids(*k, ids);
}

/// Searches for the GPU, applies the legality gate of 36 §3.2 to every plan and records where `watch` is kept.
LayoutRun layout_gpu(const char* label, const Spec& spec, Options o, std::vector<size_t> watch = {}) {
    LayoutRun r;
    o.gpu       = true;
    auto target = gpu_target(o.gpu_sm);
    Result res;
    try {
        res = search(spec, o);
    } catch (const Violation& e) {
        std::printf("LAYOUT %-22s search threw: %s\n", label, e.what.c_str());
        r.illegal = 1;
        return r;
    }
    r.plans = res.plans.size();
    for (size_t i = 0; i < res.plans.size(); ++i) {
        auto root = res.plans[i].schedule();
        Phys ph(target, *root);
        std::string why;
        try {
            replay(spec, *root, {});
            auto prog = ir::lower(spec, *root, {}, {}, 1, false, target);
            if (plan_smem(prog, target) > target.max_smem_bytes) why = "smem over limit";
            verify(prog, target);
        } catch (const Violation& e) { why = e.what; }
        if (!why.empty()) {
            ++r.illegal;
            std::printf("LAYOUT %-22s #%zu ILLEGAL: %s | %s\n", label, i, why.c_str(), ph.str().c_str());
            continue;
        }
        r.stages_min = std::min(r.stages_min, ph.stages);
        for (auto v : watch)
            if (auto k = ph.keeps.find(v); k != ph.keeps.end())
                r.keeps[v].insert(k->second.begin(), k->second.end());
            else
                r.keeps[v].insert("inline");
        atom_ids(*root, r.atoms);
        r.any_mma |= ph.has_kind("mma");
        if (r.first.empty()) {
            r.first        = ph.str();
            r.first_stages = ph.stages;
            r.first_mma    = ph.has_kind("mma");
        }
    }
    std::string ks, as;
    for (auto& [v, ls] : r.keeps) {
        ks += " v" + std::to_string(v) + "{";
        for (auto& l : ls)
            ks += l + " ";
        ks += "}";
    }
    for (auto a : r.atoms)
        as += std::to_string(a) + " ";
    std::printf("LAYOUT %-22s plans=%zu illegal=%zu stages_min=%zd watch:%s atoms={%s} first: %s\n", label, r.plans,
                r.illegal, r.plans == r.illegal ? ssize_t(-1) : ssize_t(r.stages_min), ks.c_str(), as.c_str(),
                r.first.c_str());
    return r;
}

/// Runs the logical search and replays every plan of the unpruned space.
size_t layout_replay_all(const char* label, const Spec& spec, Options o = {}) {
    size_t bad = 0;
    o.prune    = false;
    Result res;
    try {
        res = search(spec, o);
    } catch (const Violation& e) {
        std::printf("LAYOUT %-22s search threw: %s\n", label, e.what.c_str());
        return 1;
    }
    for (auto& p : res.plans)
        try {
            replay(spec, *p.schedule(), {});
        } catch (const Violation& e) {
            if (!bad++) std::printf("LAYOUT %-22s plan rejected: %s\n", label, e.what.c_str());
        }
    std::printf("LAYOUT %-22s logical plans=%zu rejected=%zu truncated=%d\n", label, res.plans.size(), bad,
                res.truncated);
    return bad + res.plans.empty();
}

// Triton #10342: h = a·b, then a broadcast operand, then h2·c. `row` puts the vector on the row axis.
// Values: 0 a, 1 b, 2 c, 3 s, 4 h, 5 h2, 6 y.
Spec chain_broadcast(u64 M, u64 K1, u64 H, u64 N2, bool row, u64 op = 1) {
    size_t d = row ? 0 : 2;
    return {{M, K1, H, N2},
            {src({0, 1}), src({1, 2}), src({2, 3}), src({d}), val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}),
             val({0, 2}, op, {at(4, {0, 2}), at(3, {d})}), val({0, 3}, 1, {at(5, {0, 2}), at(2, {2, 3})}, {2})},
            {6}};
}

// The accumulator meets a full tensor that was loaded in its own layout: y = relu(a·b + r).
Spec gemm_residual(u64 M, u64 N, u64 K) {
    return {{M, N, K},
            {src({0, 2}), src({2, 1}), src({0, 1}), val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}),
             val({0, 1}, 9, {at(3, {0, 1}), at(2, {0, 1})})},
            {4}};
}

// 40 §1: p = relu(x) is the A operand of one GEMM, the B operand of another and, with `sum`, a row-sum input.
// Axes: 0 m, 1 k, 2 n, 3 q. Values: 0 x, 1 p, 2 w, 3 u, 4 y1 = p·w, 5 y2 = u·p, 6 Σ_k p.
Spec dual_role(u64 M, u64 K, u64 N, u64 Q, bool sum) {
    Spec s{{M, K, N, Q},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), src({1, 2}), src({3, 0}),
            val({0, 2}, 1, {at(1, {0, 1}), at(2, {1, 2})}, {1}), val({3, 1}, 1, {at(3, {3, 0}), at(1, {0, 1})}, {0})},
           {4, 5}};
    if (sum) {
        s.vals.push_back(val({0}, 0, {at(1, {0, 1})}, {1}));
        s.outs.push_back(6);
    }
    return s;
}

// g = p·pᵀ: one value read by both operands of a contraction under two index maps. Axes: 0 i, 1 j, 2 k.
Spec gram(u64 N, u64 K) {
    return {{N, N, K},
            {src({0, 2}), val({0, 2}, 3, {at(0, {0, 2})}), val({0, 1}, 1, {at(1, {0, 2}), at(1, {1, 2})}, {2})},
            {2}};
}

// TVM #20594: t = xᵀ on a square shape, then y = id(t). `transposed = false` is the identity it must differ from.
Spec transpose_id(u64 N, bool transposed) {
    auto t = transposed ? val({1, 0}, 0, {at(0, {0, 1})}) : val({0, 1}, 0, {at(0, {0, 1})});
    return {{N, N}, {src({0, 1}), t, val({0, 1}, 3, {at(1, {0, 1})})}, {2}};
}

// G9: y = a·bᵀ with the transpose as a value of its own. Axes: 0 m, 1 n, 2 k. Values: 0 a, 1 b[n, k], 2 bt, 3 y.
Spec gemm_transposed_b(u64 M, u64 N, u64 K) {
    return {{M, N, K},
            {src({0, 2}), src({1, 2}), val({2, 1}, 0, {at(1, {1, 2})}),
             val({0, 1}, 1, {at(0, {0, 2}), at(2, {2, 1})}, {2})},
            {3}};
}

// Triton #9169: o = u ⊗ v is a rank-one value that a GEMM reads. Axes: 0 m, 1 k, 2 n. Values: 0 u, 1 v, 2 c, 3 o, 4 y.
Spec outer_gemm(u64 M, u64 K, u64 N) {
    return {{M, K, N},
            {src({0}), src({1}), src({1, 2}), val({0, 1}, 1, {at(0, {0}), at(1, {1})}),
             val({0, 2}, 1, {at(3, {0, 1}), at(2, {1, 2})}, {1})},
            {4}};
}

// 44 §1.2: y[i] = Σ_k x[i]·w[k]; the read of x does not move along the reduction axis.
Spec broadcast_reduction(u64 M, u64 K) {
    return {{M, K}, {src({0}), src({1}), val({0}, 1, {at(0, {0}), at(1, {1})}, {1})}, {2}};
}

// Triton #8706 and G2: a' = a·s[k] and b' = relu(b) feed the GEMM. Values: 0 a, 1 s, 2 b, 3 a', 4 b', 5 y.
Spec gemm_prologue(u64 M, u64 N, u64 K) {
    return {{M, N, K},
            {src({0, 2}), src({2}), src({2, 1}), val({0, 2}, 1, {at(0, {0, 2}), at(1, {2})}),
             val({2, 1}, 3, {at(2, {2, 1})}), val({0, 1}, 1, {at(3, {0, 2}), at(4, {2, 1})}, {2})},
            {5}};
}

// Welder §2: s = a·b, p = exp(s - max_j s), y = p / Σ_j p. Values: 0 a, 1 b, 2 s, 3 mx, 4 p, 5 l, 6 y.
Spec matmul_softmax(u64 M, u64 N, u64 K) {
    return {{M, N, K},
            {src({0, 2}), src({2, 1}), val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}),
             val({0}, 0, {at(2, {0, 1})}, {1}, 1), val({0, 1}, 5, {at(2, {0, 1}), at(3, {0})}),
             val({0}, 0, {at(4, {0, 1})}, {1}), val({0, 1}, 6, {at(4, {0, 1}), at(5, {0})})},
            {6}};
}

// TVM depthwise and bias_add: depthwise 3×3 → + bias[c] → relu → pointwise.
// Axes: 0 h, 1 w, 2 c, 3 kh, 4 kw, 5 co. Values: 0 x, 1 wd, 2 bias, 3 d, 4 r, 5 wp, 6 y.
Spec dw_bias_pw(u64 H, u64 W, u64 C, u64 CO) {
    Access xa{0, {sum(0, 3), sum(1, 4), ax(2)}, {1, 1, 0}, true};
    return {{H, W, C, 3, 3, CO},
            {src({0, 1, 2}), src({2, 3, 4}), src({2}), val({0, 1, 2}, 1, {xa, at(1, {2, 3, 4})}, {3, 4}),
             val({0, 1, 2}, 9, {at(3, {0, 1, 2}), at(2, {2})}), src({5, 2}),
             val({0, 1, 5}, 1, {at(4, {0, 1, 2}), at(5, {5, 2})}, {2})},
            {6}};
}

} // namespace
} // namespace mim::plug::sched::ir::fusion

TEST_CASE("expert-layout: a broadcast operand between two MMAs keeps the register hand-over") {
    using namespace mim::plug::sched::ir::fusion;
    auto o    = f16();
    auto relu = layout_gpu("L1-chain-relu", chain(64, 64, 64, 32), o, {4});
    auto col  = layout_gpu("L1-chain-bcast-col", chain_broadcast(64, 64, 64, 32, false), o, {5});
    auto row  = layout_gpu("L1-chain-bcast-row", chain_broadcast(64, 64, 64, 32, true), o, {5});
    auto bias = layout_gpu("L1-chain-bias-col", chain_broadcast(64, 64, 64, 32, false, 2), o, {5});
    for (auto* r : {&relu, &col, &row, &bias}) {
        CHECK(r->plans > 0);
        CHECK(r->illegal == 0);
    }
    CHECK(relu.keeps[4].contains("reg"));
    for (auto* r : {&col, &row, &bias}) {
        CHECK(r->keeps[5].contains("reg"));
        WARN(r->first_stages == 1);
    }
}

TEST_CASE("expert-layout: the accumulator meets a full residual tensor in one stage") {
    using namespace mim::plug::sched::ir::fusion;
    auto r = layout_gpu("L2-gemm-residual", gemm_residual(96, 96, 64), f16(), {3});
    CHECK(r.plans > 0);
    CHECK(r.illegal == 0);
    WARN(r.first_stages == 1);
    WARN(r.first_mma);
}

TEST_CASE("expert-layout: one value as A operand, B operand and row-sum input") {
    using namespace mim::plug::sched::ir::fusion;
    auto two   = layout_gpu("L3-dual-role", dual_role(128, 64, 64, 64, false), f16(), {1});
    auto three = layout_gpu("L3-three-readers", dual_role(128, 64, 64, 64, true), f16(), {1});
    for (auto* r : {&two, &three}) {
        CHECK(r->plans > 0);
        CHECK(r->illegal == 0);
        WARN(r->first_mma);
    }
    CHECK(layout_replay_all("L3-three-readers", dual_role(8, 4, 4, 4, true)) == 0);
}

TEST_CASE("expert-layout: a Gram matrix reads one value under two index maps") {
    using namespace mim::plug::sched::ir::fusion;
    auto r = layout_gpu("L4-gram", gram(128, 64), f16(), {1});
    CHECK(r.plans > 0);
    CHECK(r.illegal == 0);
    WARN(r.first_mma);
    WARN(r.first_stages == 1);
    CHECK(layout_replay_all("L4-gram", gram(8, 4)) == 0);
}

TEST_CASE("expert-layout: a transpose on a square shape is not an identity") {
    using namespace mim::plug::sched::ir;
    auto t = fusion::transpose_id(8, true), i = fusion::transpose_id(8, false);
    CHECK(evaluate(t) != evaluate(i));
    CHECK(fusion::layout_replay_all("L5-transpose-id", t) == 0);
    CHECK(fusion::layout_replay_all("L5-transpose-id-simd", t, {.simd = 8}) == 0);
    auto g = fusion::layout_gpu("L5-transpose-id", fusion::transpose_id(64, true), {.gpu_sm = 80}, {1});
    CHECK(g.plans > 0);
    CHECK(g.illegal == 0);
    auto b = fusion::layout_gpu("L5-gemm-bt", fusion::gemm_transposed_b(96, 96, 64), fusion::f16(), {2});
    CHECK(b.plans > 0);
    CHECK(b.illegal == 0);
    WARN(b.first_stages == 1);
    WARN(b.first_mma);
}

TEST_CASE("expert-layout: a replicated value is neither stored at full size nor folded twice") {
    using namespace mim::plug::sched::ir;
    auto o = fusion::layout_gpu("L6-outer-gemm", fusion::outer_gemm(96, 64, 96), fusion::f16(), {3});
    CHECK(o.plans > 0);
    CHECK(o.illegal == 0);
    WARN(o.first_stages == 1);
    WARN(!o.keeps[3].contains("smem"));
    CHECK(fusion::layout_replay_all("L6-broadcast-red", fusion::broadcast_reduction(8, 16)) == 0);
    CHECK(fusion::layout_replay_all("L6-broadcast-red-split", fusion::broadcast_reduction(8, 16),
                                    {.simd = 8, .allow_split = true})
          == 0);
    auto g = fusion::layout_gpu("L6-broadcast-red", fusion::broadcast_reduction(256, 1024), {.gpu_sm = 80});
    CHECK(g.plans > 0);
    CHECK(g.illegal == 0);
}

TEST_CASE("expert-layout: operand prologues stay outside the reduction loop") {
    using namespace mim::plug::sched::ir::fusion;
    auto r = layout_gpu("L7-gemm-prologue", gemm_prologue(96, 96, 64), f16(), {3, 4});
    CHECK(r.plans > 0);
    CHECK(r.illegal == 0);
    WARN(r.first_stages == 1);
    WARN(r.first_mma);
}

TEST_CASE("expert-layout: extents that no tile divides") {
    using namespace mim::plug::sched::ir::fusion;
    auto g = layout_gpu("L8-gemm-96x80x48", gemm_epi(96, 80, 48), f16(), {2});
    auto c = layout_gpu("L8-chain-96-48-40-80", chain(96, 48, 40, 80), f16(), {4});
    auto n = layout_gpu("L8-rowsum-60x100", rowsum(60, 100), {.gpu_sm = 80});
    for (auto* r : {&g, &c, &n}) {
        CHECK(r->plans > 0);
        CHECK(r->illegal == 0);
    }
    WARN(g.first_mma);
    WARN(c.any_mma);
}

TEST_CASE("expert-layout: MMA accumulators feed a row reduction") {
    using namespace mim::plug::sched::ir::fusion;
    auto o        = f16();
    auto strict   = layout_gpu("L9-matmul-softmax", matmul_softmax(256, 128, 64), o, {2, 4});
    o.allow_split = true;
    auto split    = layout_gpu("L9-matmul-softmax-split", matmul_softmax(256, 128, 64), o, {2, 4});
    for (auto* r : {&strict, &split}) {
        CHECK(r->plans > 0);
        CHECK(r->illegal == 0);
    }
    WARN(strict.stages_min == 1);
    WARN(strict.first_mma);
    CHECK(!strict.atoms.contains(74));
    CHECK(!strict.atoms.contains(75));
}

TEST_CASE("expert-layout: depthwise, bias and pointwise share the channel axis") {
    using namespace mim::plug::sched::ir::fusion;
    auto f32 = layout_gpu("L10-dw-bias-pw", dw_bias_pw(16, 16, 32, 64), {.gpu_sm = 80}, {3, 4});
    auto h16 = layout_gpu("L10-dw-bias-pw-f16", dw_bias_pw(16, 16, 32, 64), f16(), {3, 4});
    for (auto* r : {&f32, &h16}) {
        CHECK(r->plans > 0);
        CHECK(r->illegal == 0);
    }
    CHECK(layout_replay_all("L10-dw-bias-pw", dw_bias_pw(4, 4, 2, 2)) == 0);
}

TEST_CASE("expert-layout: the element type decides the contraction atom") {
    using namespace mim::plug::sched::ir::fusion;
    auto h16 = layout_gpu("L11-gemm-f16", gemm_epi(96, 96, 64), f16());
    auto f32 = layout_gpu("L11-gemm-f32", gemm_epi(96, 96, 64), {.gpu_sm = 80});
    CHECK(h16.illegal == 0);
    CHECK(f32.illegal == 0);
    CHECK(h16.first_mma);
    CHECK(!f32.any_mma);
}
