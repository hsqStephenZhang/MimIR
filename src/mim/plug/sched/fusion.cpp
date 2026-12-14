#include "mim/plug/sched/fusion.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include "mim/plug/sched/cost.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/run.h"
#include "mim/plug/sched/target_map.h"

namespace mim::plug::sched::ir::fusion {

namespace {

using Mask  = u64;
using Plans = std::vector<Plan>;

Mask bit(size_t v) { return Mask(1) << v; }

std::vector<size_t> ids(Mask mask) {
    std::vector<size_t> values;
    for (; mask; mask &= mask - 1)
        values.push_back(std::countr_zero(mask));
    return values;
}

NodeP node(nat_t kind) {
    auto n  = std::make_unique<Node>();
    n->kind = kind;
    return n;
}

NodeP atom(size_t v) {
    auto n = node(Sched_ctor::Atom);
    n->vs  = {v};
    return n;
}

constexpr u64 LAW_WELFORD = 4;

/// The pair `welford` lifts: a sum and a sum of squares centered on a value read in place of the mean.
/// Both must read the same cells: on a square input, a row sum and a column sum of squares read the same value `v`
/// through different accesses and are not moments of one sample.
bool moments(const Spec& s, size_t a, size_t b) {
    const auto& s1 = s.vals[a];
    const auto& s2 = s.vals[b];
    return !s1.input && !s2.input && !s1.fn && !s2.fn && s1.op == 0 && s2.op == 11 && s1.comb == 0 && s2.comb == 0
        && s1.red.size() == 1 && s1.dims == s2.dims && s1.red == s2.red && s1.reads.size() == 1
        && s2.reads.size() == 2 && s1.reads[0] == s2.reads[0];
}

std::optional<size_t> kept_atom(const Node& n) {
    if (n.kind == Sched_ctor::Keep && n.vs.size() == 1 && n.kids.size() == 1 && n.kids[0]->kind == Sched_ctor::Atom
        && n.kids[0]->vs == n.vs)
        return n.vs[0];
    return std::nullopt;
}

/// Fuses the two passes of a kept sum and sum of squares into one `welford` pass over their reduction axis.
/// Returns the rewritten pair and the chunk width of its carry, if any.
std::optional<std::tuple<size_t, size_t, u64>> one_pass(const Spec& s, Node& n) {
    if (n.kind == Sched_ctor::Block)
        for (size_t i = 0; i != n.kids.size(); ++i)
            for (size_t j = i + 1; j != n.kids.size(); ++j) {
                auto a = kept_atom(*n.kids[i]), b = kept_atom(*n.kids[j]);
                if (!a || !b || !moments(s, *a, *b)) continue;
                auto c     = s.vals[*a].red[0];
                auto carry = [&] {
                    auto n      = node(Sched_ctor::Carry);
                    n->vs       = {*a, *b};
                    n->mem      = 0;
                    n->axis     = c;
                    n->has_axis = true;
                    return n;
                };
                // Each chunk needs its own carry: the deviations of a chunk are centered on that chunk's mean.
                u64 tc = 1;
                for (u64 t : {16, 8, 4, 2})
                    if (t < s.ext[c] && s.ext[c] % t == 0) {
                        tc = t;
                        break;
                    }
                auto body = node(Sched_ctor::Block);
                body->kids.push_back(carry());
                body->kids.push_back(atom(*a));
                body->kids.push_back(atom(*b));
                auto step = node(Sched_ctor::Over);
                step->tiles.push_back({c, {Size_ctor::Lit, tc, 0}});
                step->kids.push_back(std::move(body));
                auto lift      = node(Sched_ctor::Lift);
                lift->vs       = {*a, *b};
                lift->law      = LAW_WELFORD;
                lift->axis     = c;
                lift->has_axis = true;
                auto pass      = node(Sched_ctor::Block);
                pass->kids.push_back(std::move(lift));
                pass->kids.push_back(carry());
                pass->kids.push_back(std::move(step));
                n.kids[i] = std::move(pass);
                n.kids.erase(n.kids.begin() + ptrdiff_t(j));
                return std::tuple{*a, *b, tc};
            }
    for (auto& k : n.kids)
        if (auto pair = one_pass(s, *k)) return pair;
    return std::nullopt;
}

/// Adds the `welford` variant of each plan whose two statistics passes it can fuse, if the reference interpreter accepts it.
void add_welford_plans(const Spec& s, Result& res) {
    u64 work = 0;
    for (const auto& val : s.vals) {
        u64 n = 1;
        for (auto& ds : {val.dims, val.red})
            for (auto d : ds)
                n = std::min<u64>(n * std::max<u64>(1, s.ext[d]), u64(1) << 40);
        work += val.input ? 0 : n;
    }
    // Only plans the reference interpreter can afford to check are offered.
    if (work > (u64(1) << 21)) return;
    std::vector<Plan> extra;
    for (const auto& p : res.plans) {
        auto root = p.schedule();
        auto pair = one_pass(s, *root);
        if (!pair) continue;
        try {
            replay(s, *root, {});
        } catch (const Violation&) { continue; }
        Plan q;
        q.cost            = p.cost;
        q.target_schedule = std::shared_ptr<const Node>(std::move(root));
        // Only the rewritten pair changes: its second pass over the input disappears, and each chunk pays for the
        // carried pair and for the merge of Chan et al. (a count, a mean and a sum of squares per output cell).
        auto [sum_v, ss_v, tc] = *pair;
        const auto& ss         = s.vals[ss_v];
        u64 out = 1, red = 1;
        for (auto d : ss.dims)
            out *= s.ext[d];
        for (auto d : ss.red)
            red *= s.ext[d];
        u64 saved  = out * red;
        u64 merges = out * (red / std::max<u64>(1, tc)) * 3;
        q.cost.traffic = (q.cost.traffic > saved ? q.cost.traffic - saved : 0) + merges;
        q.cost.steps += merges;
        extra.push_back(std::move(q));
    }
    for (auto& q : extra)
        res.plans.push_back(std::move(q));
}

NodeP reduction(NodeP body, const std::vector<size_t>& roots, Tile chunk, u64 lanes, bool tree_merge) {
    auto scope = node(Sched_ctor::Block);
    if (lanes > 1) {
        auto split        = node(Sched_ctor::Split);
        split->tree_merge = tree_merge;
        split->vs         = roots;
        split->axis       = chunk.d;
        split->u          = {Size_ctor::Lit, lanes, 0};
        scope->kids.push_back(std::move(split));
    }
    auto carry  = node(Sched_ctor::Carry);
    carry->vs   = roots;
    carry->axis = chunk.d;
    carry->mem  = 0;
    scope->kids.push_back(std::move(carry));
    auto over = node(Sched_ctor::Over);
    over->tiles.push_back(chunk);
    over->kids.push_back(std::move(body));
    scope->kids.push_back(std::move(over));
    return scope;
}

NodeP emit_stage(const Stage& stage, bool tree_merge = false) {
    auto body = node(Sched_ctor::Block);
    for (size_t i = 0; i < stage.keeps.size(); ++i) {
        auto v    = stage.keeps[i];
        auto keep = node(Sched_ctor::Keep);
        keep->vs  = {v};
        keep->mem = 1;
        auto fill = atom(v);
        if (!stage.keep_splits.empty() && stage.keep_splits[i].ts.n)
            fill = reduction(std::move(fill), keep->vs, stage.keep_splits[i], stage.keep_splits[i].ts.n, tree_merge);
        keep->kids.push_back(std::move(fill));
        body->kids.push_back(std::move(keep));
    }
    for (auto v : stage.roots)
        body->kids.push_back(atom(v));
    if (stage.chunk) body = reduction(std::move(body), stage.roots, *stage.chunk, stage.split, tree_merge);
    if (!stage.tile && stage.outer_tiles.empty()) return body;
    auto over = node(Sched_ctor::Over);
    for (auto& t : stage.outer_tiles)
        over->tiles.push_back(t);
    if (stage.tile) over->tiles.push_back(*stage.tile);
    over->kids.push_back(std::move(body));
    return over;
}

bool dominates(const Cost& a, const Cost& b) {
    return a.steps <= b.steps && a.traffic <= b.traffic && a.peak <= b.peak && a.stages <= b.stages;
}

Cost append_logical(const Cost& a, const Cost& b) {
    Cost c;
    c.steps   = a.steps + b.steps;
    c.traffic = a.traffic + b.traffic;
    c.peak    = std::max(a.peak, b.peak);
    c.stages  = a.stages + b.stages;
    return c;
}

u64 cells(const Ranges& ranges, const std::vector<size_t>& axes) {
    u64 n = 1;
    for (auto d : axes)
        n *= u64(ranges[d].size());
    return n;
}

bool is_shift_invariant(const Spec& s) {
    for (const auto& val : s.vals)
        for (const auto& a : val.reads) {
            if (a.pad) return false;
            for (const auto& cut : a.idx)
                if (cut.den != 1) return false;
        }
    return true;
}

struct WeightedRange {
    Ranges ranges;
    u64 mult = 1;
};

// Collapse identical full tiles along each tiled axis into one weighted representative
// when all accesses are unpadded and integer-stride (`den == 1`), making cost evaluation O(1) in extent.
std::vector<WeightedRange> weighted_tiles(const Node& over, const Ranges& ranges, bool shift_inv) {
    auto fallback = [&]() {
        std::vector<WeightedRange> out;
        auto ts = tiles_of(over, ranges, {});
        out.reserve(ts.size());
        for (auto& r : ts)
            out.push_back({std::move(r), 1});
        return out;
    };
    if (!shift_inv || over.order != Order_ctor::Lex) return fallback();
    std::vector<WeightedRange> cur{{ranges, 1}};
    for (const auto& t : over.tiles) {
        if (t.ts.kind != Size_ctor::Lit || t.ts.n == 0) return fallback();
        auto r = ranges[t.d];
        if (r.lo >= r.hi) return {};
        auto ts  = Int(t.ts.n);
        auto len = r.hi - r.lo;
        auto q   = u64(len / ts);
        auto rem = len % ts;
        std::vector<std::pair<Interval, u64>> segs;
        if (q > 0) segs.push_back({{r.lo, r.lo + ts}, q});
        if (rem > 0) segs.push_back({{r.lo + Int(q) * ts, r.hi}, 1});
        std::vector<WeightedRange> next;
        next.reserve(cur.size() * segs.size());
        for (const auto& c : cur)
            for (const auto& [iv, m] : segs) {
                auto nr = c.ranges;
                nr[t.d] = iv;
                next.push_back({std::move(nr), c.mult * m});
            }
        cur = std::move(next);
    }
    return cur;
}

struct SymCut {
    std::vector<Term> terms;
    Int shift = 0;
    u64 den   = 1;

    bool operator==(const SymCut& o) const {
        if (shift != o.shift || den != o.den || terms.size() != o.terms.size()) return false;
        for (size_t i = 0; i < terms.size(); ++i)
            if (terms[i].d != o.terms[i].d || terms[i].c != o.terms[i].c) return false;
        return true;
    }
};

struct SymAccess {
    size_t v = 0;
    bool pad = false;
    std::vector<SymCut> idx;

    bool operator==(const SymAccess& o) const { return v == o.v && pad == o.pad && idx == o.idx; }
};

SymCut normalize_cut(SymCut c) {
    std::ranges::sort(c.terms, {}, &Term::d);
    std::vector<Term> merged;
    for (auto& t : c.terms) {
        if (!t.c) continue;
        if (!merged.empty() && merged.back().d == t.d)
            merged.back().c += t.c;
        else
            merged.push_back(t);
    }
    c.terms = std::move(merged);
    return c;
}

std::optional<SymCut> compose_cut(const Cut& cut, Int off, const std::vector<size_t>& dims,
                                  const std::vector<SymCut>& env) {
    if (dims.empty()) {
        SymCut out{cut.terms, Int(cut.shift) - off * Int(cut.den), cut.den};
        return normalize_cut(std::move(out));
    }
    if (cut.den != 1) return std::nullopt;
    SymCut out{{}, Int(cut.shift) - off, 1};
    for (auto& t : cut.terms) {
        auto it = std::ranges::find(dims, t.d);
        if (it == dims.end()) return std::nullopt;
        const auto& sub = env[size_t(it - dims.begin())];
        if (sub.den != 1) return std::nullopt;
        out.shift += Int(t.c) * sub.shift;
        for (auto& st : sub.terms)
            out.terms.push_back({st.d, t.c * st.c});
    }
    return normalize_cut(std::move(out));
}

bool same_tile(const std::optional<Tile>& a, const std::optional<Tile>& b) {
    if (a.has_value() != b.has_value()) return false;
    return !a || (a->d == b->d && a->ts.kind == b->ts.kind && a->ts.n == b->ts.n && a->ts.h == b->ts.h);
}

bool same_stage(const Stage& a, const Stage& b) {
    if (a.roots != b.roots || a.keeps != b.keeps || a.split != b.split || !same_tile(a.tile, b.tile)
        || !same_tile(a.chunk, b.chunk) || a.keep_splits.size() != b.keep_splits.size()
        || a.outer_tiles.size() != b.outer_tiles.size())
        return false;
    for (size_t i = 0; i < a.keep_splits.size(); ++i)
        if (!same_tile(a.keep_splits[i], b.keep_splits[i])) return false;
    for (size_t i = 0; i < a.outer_tiles.size(); ++i)
        if (!same_tile(a.outer_tiles[i], b.outer_tiles[i])) return false;
    return true;
}

bool same_plan(const Plan& a, const Plan& b) {
    if (a.tree_merge != b.tree_merge || a.stages.size() != b.stages.size()) return false;
    for (size_t i = 0; i < a.stages.size(); ++i)
        if (!same_stage(a.stages[i], b.stages[i])) return false;
    return true;
}

// ===========================================================================
// Unified Layer-1 Logical Graph Search Engine (single engine; legacy `Search` removed).
// ===========================================================================
struct GraphSearch {
    struct BudgetHit {};

    GraphSearch(const Spec& spec, const Options& opts)
        : s(spec)
        , options(opts)
        , shift_inv(is_shift_invariant(spec)) {}

    const Spec& s;
    const Options& options;
    bool shift_inv = false;
    Result result;
    Ranges full;
    Mask outs_mask  = 0;
    Mask compressed = 0;
    Mask inlined    = 0;
    bool has_empty  = false;
    std::map<std::pair<Mask, Mask>, Plans> dp_memo;
    std::map<std::pair<Mask, Mask>, Plans> stage_memo;

    void tick() {
        if (++result.transitions <= options.budget) return;
        if (options.fallback) {
            result.truncated = true;
            throw BudgetHit{};
        }
        throw Violation{"fusion search transition budget exceeded"};
    }

    Mask upstream_all(Mask roots, Mask stop) const {
        Mask reach = roots;
        for (size_t v = s.vals.size(); v-- > 0;)
            if ((reach & bit(v)) && !(stop & bit(v)))
                for (auto& a : s.vals[v].reads)
                    reach |= bit(a.v);
        return reach;
    }

    Mask need_nodes(Mask roots, Mask avail) const {
        Mask need = roots & ~avail;
        for (size_t v = s.vals.size(); v-- > 0;)
            if (need & bit(v))
                for (auto& a : s.vals[v].reads)
                    if (!s.vals[a.v].input && !(avail & bit(a.v))) need |= bit(a.v);
        return need;
    }

    // Single-consumer injective pointwise values have zero reuse and are strictly dominated unless inlined.
    bool strictly_inlinable(size_t v) const {
        if (s.vals[v].input || !s.vals[v].red.empty() || (outs_mask & bit(v))) return false;
        size_t uses        = 0;
        size_t owner       = 0;
        const Access* edge = nullptr;
        for (size_t w = 0; w < s.vals.size(); ++w)
            for (auto& a : s.vals[w].reads)
                if (a.v == v) {
                    if (++uses > 1) return false;
                    owner = w;
                    edge  = &a;
                }
        if (uses != 1 || edge->pad) return false;
        auto& consumer = s.vals[owner];
        if (edge->idx.size() != consumer.dims.size() + consumer.red.size()) return false;
        Mask seen_axes = 0;
        for (auto& cut : edge->idx) {
            if (cut.den != 1 || cut.terms.size() != 1 || cut.terms[0].c < 1) return false;
            auto d = cut.terms[0].d;
            if (d >= 64 || (seen_axes & bit(d))) return false;
            seen_axes |= bit(d);
        }
        return true;
    }

    void insert(Plans& plans, Plan p) {
        tick();
        if (options.prune) {
            if (std::ranges::any_of(plans, [&](auto& q) { return dominates(q.cost, p.cost); })) {
                ++result.pruned;
                return;
            }
            result.pruned += std::erase_if(plans, [&](auto& q) { return dominates(p.cost, q.cost); });
        }
        plans.push_back(std::move(p));
    }

    void insert_final(Plan p) {
        if (options.prune) {
            if (std::ranges::any_of(result.plans, [&](auto& q) { return dominates(q.cost, p.cost); })) {
                ++result.pruned;
                return;
            }
            result.pruned += std::erase_if(result.plans, [&](auto& q) { return dominates(p.cost, q.cost); });
        }
        result.plans.push_back(std::move(p));
    }

    void charge(Cost& cost, size_t v, u64 n, Mask avail) const {
        cost.steps += n;
        for (auto& a : s.vals[v].reads)
            if (inlined & bit(a.v))
                charge(cost, a.v, n, avail);
            else if (s.vals[a.v].input || (avail & bit(a.v)))
                cost.traffic += n;
    }

    bool is_unit_point(size_t v, const Ranges& r) const {
        for (auto d : s.vals[v].dims)
            if (r[d].size() != 1) return false;
        for (auto d : s.vals[v].red)
            if (r[d].size() != 1) return false;
        return true;
    }

    void charge_symbolic(Cost& cost,
                         size_t v,
                         const std::vector<size_t>& env_dims,
                         const std::vector<SymCut>& env,
                         Mask avail,
                         std::vector<SymAccess>& seen) const {
        cost.steps += 1;
        for (auto& a : s.vals[v].reads) {
            std::vector<SymCut> idx;
            idx.reserve(a.idx.size());
            bool ok = true;
            for (size_t i = 0; i < a.idx.size(); ++i) {
                auto off = a.pad ? Int(a.off[i]) : Int(0);
                auto c   = compose_cut(a.idx[i], off, env_dims, env);
                if (!c) {
                    ok = false;
                    break;
                }
                idx.push_back(std::move(*c));
            }
            if (inlined & bit(a.v)) {
                if (ok)
                    charge_symbolic(cost, a.v, s.vals[a.v].dims, idx, avail, seen);
                else
                    charge(cost, a.v, 1, avail);
            } else if (s.vals[a.v].input || (avail & bit(a.v))) {
                if (ok) {
                    SymAccess sa{a.v, a.pad, std::move(idx)};
                    if (!std::ranges::contains(seen, sa)) {
                        seen.push_back(std::move(sa));
                        cost.traffic += 1;
                    }
                } else {
                    cost.traffic += 1;
                }
            }
        }
    }

    Cost measure_stage(const Stage& stage, Mask avail) const {
        auto tree     = emit_stage(stage);
        bool has_over = stage.tile || !stage.outer_tiles.empty();
        auto& scope   = has_over ? *tree->kids.front() : *tree;
        auto& body    = stage.chunk ? *scope.kids.back()->kids.front() : scope;
        auto f        = facts(s, *tree);
        for (size_t v = 0; v < s.vals.size(); ++v)
            f.inlined[v] = (inlined & bit(v)) != 0;
        Cost cost;
        cost.stages = 1;
        for (auto v : stage.roots)
            cost.traffic += cells(full, s.vals[v].dims);
        std::vector<WeightedRange> outer;
        if (has_over)
            outer = weighted_tiles(*tree, full, shift_inv);
        else
            outer.push_back({full, 1});
        std::vector<SymAccess> seen;
        std::vector<size_t> empty_dims;
        std::vector<SymCut> empty_env;
        seen.reserve(8);
        for (const auto& [block, bmult] : outer) {
            u64 carried = 0;
            if (stage.chunk)
                for (auto v : stage.roots) {
                    auto n = cells(block, s.vals[v].dims);
                    carried += n * stage.split;
                    cost.steps += bmult * n * (stage.split - 1);
                }
            std::vector<WeightedRange> inner_tiles;
            if (stage.chunk)
                inner_tiles = weighted_tiles(*scope.kids.back(), block, shift_inv);
            else
                inner_tiles.push_back({block, 1});
            for (const auto& [r, imult] : inner_tiles) {
                auto mult = bmult * imult;
                auto live = carried;
                Cost tile_cost{};
                std::span<const NodeP> kids(body.kids);
                size_t index = 0;
                for (auto v : stage.keeps) {
                    auto inner = keep_ranges(s, f, {}, *kids.front(), kids.subspan(1), r);
                    kids       = kids.subspan(1);
                    auto n     = cells(inner, s.vals[v].dims);
                    live += n;
                    if (!stage.keep_splits.empty()) {
                        auto lanes = stage.keep_splits[index++].ts.n;
                        if (lanes) {
                            cost.peak = std::max(cost.peak, live + n * lanes);
                            tile_cost.steps += n * (lanes - 1);
                        }
                    }
                    charge(tile_cost, v, n * f.need[v], avail);
                }
                seen.clear();
                for (auto v : stage.roots) {
                    if (stage.roots.size() > 1 && is_unit_point(v, r))
                        charge_symbolic(tile_cost, v, empty_dims, empty_env, avail, seen);
                    else
                        charge(tile_cost, v, cells(r, s.vals[v].dims) * cells(r, s.vals[v].red), avail);
                }
                cost.steps += mult * tile_cost.steps;
                cost.traffic += mult * tile_cost.traffic;
                cost.peak = std::max(cost.peak, live);
            }
        }
        return cost;
    }

    Cost measure_plan(const Plan& plan) const {
        Cost total{};
        Mask avail = 0;
        for (auto& stage : plan.stages) {
            total = append_logical(total, measure_stage(stage, avail));
            for (auto v : stage.roots)
                avail |= bit(v);
        }
        return total;
    }

    bool contiguous(size_t v, size_t d) const {
        for (auto& a : s.vals[v].reads) {
            if (a.idx.empty()) continue;
            auto& idx = a.idx.back();
            if (idx.den != 1) continue;
            Int coeff = 0;
            for (auto& t : idx.terms)
                if (t.d == d) coeff += t.c;
            if (coeff == 1) return true;
        }
        return false;
    }

    void tile_split_carry(Stage& stage) const {
        if (stage.tile || stage.split <= 1 || stage.roots.empty()) return;
        std::optional<size_t> best;
        for (auto pd : s.vals[stage.roots.front()].dims) {
            if (s.ext[pd] <= 1) continue;
            auto has_pd = [&](size_t v) { return std::ranges::contains(s.vals[v].dims, pd); };
            if (std::ranges::all_of(stage.roots, has_pd) && std::ranges::all_of(stage.keeps, has_pd))
                if (!best || s.ext[pd] > s.ext[*best]) best = pd;
        }
        if (best) stage.tile = Tile{*best, {Size_ctor::Lit, 1, 0}};
    }

    bool keep_uses_dim(const Stage& stage, size_t kv, size_t d) const {
        if (std::ranges::contains(s.vals[kv].dims, d)) return true;
        auto reads_with = [&](size_t u) {
            for (auto& a : s.vals[u].reads) {
                if (a.v != kv) continue;
                for (auto& idx : a.idx)
                    for (auto& t : idx.terms)
                        if (t.d == d) return true;
            }
            return false;
        };
        return std::ranges::any_of(stage.roots, reads_with) || std::ranges::any_of(stage.keeps, reads_with);
    }

    void add_outer_unit_tiles(Stage& stage) const {
        if (!stage.tile || stage.roots.empty() || (stage.keeps.empty() && !stage.chunk)) return;
        stage.outer_tiles.clear();
        for (auto od : s.vals[stage.roots.front()].dims) {
            if (od == stage.tile->d || s.ext[od] <= 1) continue;
            if (std::ranges::all_of(stage.roots, [&](auto v) { return std::ranges::contains(s.vals[v].dims, od); })
                && std::ranges::all_of(stage.keeps, [&](auto kv) { return keep_uses_dim(stage, kv, od); }))
                stage.outer_tiles.push_back(Tile{od, {Size_ctor::Lit, 1, 0}});
        }
    }

    const Plans& stage_choices(Mask roots, Mask avail) {
        auto key         = std::pair<Mask, Mask>{roots, avail};
        auto [it, fresh] = stage_memo.try_emplace(key);
        auto& choices    = it->second;
        if (!fresh) return choices;
        Stage stage{ids(roots), ids(need_nodes(roots, avail) & ~(roots | inlined)), {}, {}};
        std::vector<std::optional<Tile>> outer{std::nullopt}, chunks{std::nullopt};
        if (!stage.keeps.empty() || stage.roots.size() > 1)
            for (size_t d = 0; d < s.ext.size(); ++d) {
                auto parallel = [&](size_t v) { return std::ranges::contains(s.vals[v].dims, d); };
                auto reduce   = [&](size_t v) { return !s.vals[v].red.empty() && s.vals[v].red.front() == d; };
                for (auto width : options.widths) {
                    if (width >= s.ext[d]) continue;
                    Tile tile{d, {Size_ctor::Lit, width, 0}};
                    if (std::ranges::all_of(stage.roots, reduce)) chunks.push_back(tile);
                    if (std::ranges::all_of(stage.roots, parallel)) outer.push_back(tile);
                }
            }
        for (auto& out : outer)
            for (auto& chunk : chunks) {
                stage.tile  = out;
                stage.chunk = chunk;
                insert(choices, {{stage}, measure_stage(stage, avail)});
            }
        return choices;
    }

    void collect_independent_subsets(const std::vector<size_t>& nodes,
                                     const std::array<Mask, 64>& conflict,
                                     size_t idx,
                                     Mask cur,
                                     Mask banned,
                                     std::vector<Mask>& out) const {
        if (idx == nodes.size()) {
            if (cur) out.push_back(cur);
            return;
        }
        collect_independent_subsets(nodes, conflict, idx + 1, cur, banned, out);
        auto u = nodes[idx];
        if (!(banned & bit(u)))
            collect_independent_subsets(nodes, conflict, idx + 1, cur | bit(u), banned | conflict[u], out);
    }

    std::vector<Mask> propose_groups(Mask cand, Mask todo_outs, Mask avail, bool ready_only) const {
        auto nodes = ids(cand);
        std::array<Mask, 64> strict_up{};
        std::array<Mask, 64> conflict{};
        for (auto u : nodes)
            strict_up[u] = need_nodes(bit(u), avail) & ~bit(u);
        std::erase_if(nodes, [&](size_t u) { return (strict_up[u] & todo_outs) != 0; });
        if (ready_only) std::erase_if(nodes, [&](size_t u) { return strict_up[u] != 0; });
        cand = 0;
        for (auto u : nodes)
            cand |= bit(u);
        for (auto u : nodes)
            for (auto w : nodes)
                if ((strict_up[w] & bit(u)) || (strict_up[u] & bit(w))) conflict[u] |= bit(w);
        Mask terminal_outs = todo_outs & cand;
        for (auto w : ids(todo_outs & cand))
            terminal_outs &= ~strict_up[w];
        Mask pivot     = terminal_outs ? bit(std::countr_zero(terminal_outs)) : 0;
        auto canonical = [&](Mask g) { return !pivot || (g & ~terminal_outs) || (g & pivot); };
        std::vector<Mask> groups;
        if (nodes.size() <= 6) {
            collect_independent_subsets(nodes, conflict, 0, 0, 0, groups);
            std::erase_if(groups, [&](Mask g) { return !canonical(g); });
            return groups;
        }
        auto add_unique = [&](Mask g) {
            if (g && canonical(g) && !std::ranges::contains(groups, g)) groups.push_back(g);
        };
        for (auto u : nodes)
            add_unique(bit(u));
        Mask out_max = 0, out_ban = 0;
        for (auto u : ids(todo_outs & cand))
            if (!(out_ban & bit(u))) {
                out_max |= bit(u);
                out_ban |= conflict[u];
            }
        add_unique(out_max);
        std::map<std::tuple<Mask, std::vector<size_t>, std::vector<size_t>>, Mask> sig_groups;
        for (auto u : ids(todo_outs & cand)) {
            Mask srcs = upstream_all(bit(u), avail) & (avail | ~need_nodes(bit(u), avail));
            sig_groups[{srcs, s.vals[u].dims, s.vals[u].red}] |= bit(u);
        }
        for (auto& [_, g] : sig_groups) {
            Mask clean = 0, ban = 0;
            for (auto u : ids(g))
                if (!(ban & bit(u))) {
                    clean |= bit(u);
                    ban |= conflict[u];
                }
            add_unique(clean);
        }
        for (auto u : ids(cand & ~todo_outs)) {
            Mask cons = 0, ban = 0;
            for (auto w : ids(todo_outs & cand))
                if ((strict_up[w] & bit(u)) && !(ban & bit(w))) {
                    cons |= bit(w);
                    ban |= conflict[w];
                }
            add_unique(cons);
        }
        return groups;
    }

    const Plans& solve_forward(Mask todo_outs, Mask avail) {
        Mask live_avail  = avail & upstream_all(todo_outs, avail);
        auto key         = std::pair<Mask, Mask>{todo_outs, live_avail};
        auto [it, fresh] = dp_memo.try_emplace(key);
        auto& plans      = it->second;
        if (!fresh) return plans;
        ++result.states;
        if (!todo_outs) {
            plans.emplace_back();
            return plans;
        }
        auto outs = ids(todo_outs);
        std::vector<Mask> reaches;
        reaches.reserve(outs.size());
        for (auto o : outs)
            reaches.push_back(upstream_all(bit(o), live_avail));
        std::vector<bool> vis(outs.size(), false);
        std::vector<Mask> comps;
        for (size_t i = 0; i < outs.size(); ++i) {
            if (vis[i]) continue;
            Mask comp = 0;
            std::vector<size_t> q{i};
            vis[i] = true;
            for (size_t h = 0; h < q.size(); ++h) {
                auto cur = q[h];
                comp |= bit(outs[cur]);
                for (size_t j = 0; j < outs.size(); ++j)
                    if (!vis[j] && (reaches[cur] & reaches[j])) {
                        vis[j] = true;
                        q.push_back(j);
                    }
            }
            comps.push_back(comp);
        }
        if (comps.size() > 1) {
            Plans acc;
            acc.emplace_back();
            for (auto comp : comps) {
                auto sub_avail  = live_avail & upstream_all(comp, live_avail);
                const auto& sub = solve_forward(comp, sub_avail);
                Plans next_acc;
                for (auto& a : acc)
                    for (auto& b : sub) {
                        auto p = a;
                        p.stages.insert(p.stages.end(), b.stages.begin(), b.stages.end());
                        p.cost = append_logical(a.cost, b.cost);
                        insert(next_acc, std::move(p));
                    }
                acc = std::move(next_acc);
            }
            for (auto& p : acc)
                insert(plans, std::move(p));
            if (!(need_nodes(todo_outs, live_avail) & ~(todo_outs | inlined))) {
                Stage batched{ids(todo_outs), {}, {}, {}};
                insert(plans, {{batched}, measure_stage(batched, live_avail)});
            }
            return plans;
        }
        Mask cand = need_nodes(todo_outs, live_avail) & ~inlined;
        for (auto group : propose_groups(cand, todo_outs, live_avail, has_empty)) {
            Mask next_todo   = todo_outs & ~group;
            Mask next_avail  = live_avail | group;
            const auto& next = solve_forward(next_todo, next_avail);
            for (auto& local : stage_choices(group, live_avail))
                for (auto& suffix : next) {
                    auto p = local;
                    p.stages.insert(p.stages.end(), suffix.stages.begin(), suffix.stages.end());
                    p.cost = append_logical(local.cost, suffix.cost);
                    insert(plans, std::move(p));
                }
        }
        return plans;
    }

    void add_baseline() {
        Mask req = need_nodes(outs_mask, 0) & ~compressed;
        inlined  = compressed;
        Plan base;
        Mask avail = 0;
        for (auto v : ids(req)) {
            Stage stage{{v}, {}, {}, {}};
            base.cost = append_logical(base.cost, measure_stage(stage, avail));
            base.stages.push_back(std::move(stage));
            avail |= bit(v);
        }
        insert_final(std::move(base));
    }

    void enumerate_inlined(Mask hubs) {
        if (!hubs) {
            dp_memo.clear();
            stage_memo.clear();
            for (auto& p : solve_forward(outs_mask, 0))
                insert_final(p);
            return;
        }
        auto v = std::countr_zero(hubs);
        auto b = bit(v);
        enumerate_inlined(hubs ^ b);
        inlined |= b;
        enumerate_inlined(hubs ^ b);
        inlined ^= b;
    }

    void record_unique(Plan p) {
        if (std::ranges::any_of(result.plans, [&](const Plan& q) { return same_plan(q, p); })) return;
        tick();
        p.cost = measure_plan(p);
        result.plans.push_back(std::move(p));
    }

    void refine() {
        auto count = result.plans.size();
        for (size_t i = 0; i < count; ++i) {
            auto base = result.plans[i];
            auto f    = facts(s, *base.schedule());
            inlined   = 0;
            for (size_t v = 0; v < s.vals.size(); ++v)
                if (f.inlined[v]) inlined |= bit(v);
            for (auto width : {options.simd, 2 * options.simd, 4 * options.simd}) {
                bool widened = false;
                auto p       = base;
                for (auto& stage : p.stages) {
                    if (stage.chunk && stage.tile) {
                        auto d = stage.tile->d;
                        if (s.ext[d] >= width
                            && std::ranges::all_of(stage.roots, [&](auto v) { return contiguous(v, d); })) {
                            stage.tile->ts.n  = width;
                            stage.chunk->ts.n = 1;
                            add_outer_unit_tiles(stage);
                            widened = true;
                        }
                    } else if (!stage.chunk && !stage.roots.empty()) {
                        auto& r0 = s.vals[stage.roots.front()].red;
                        if (!r0.empty()) {
                            auto rd      = r0.front();
                            auto same_rd = std::ranges::all_of(stage.roots, [&](auto v) {
                                return !s.vals[v].red.empty() && s.vals[v].red.front() == rd;
                            });
                            if (same_rd) {
                                for (auto pd : s.vals[stage.roots.front()].dims) {
                                    if (s.ext[pd] >= width && std::ranges::all_of(stage.roots, [&](auto v) {
                                            return std::ranges::contains(s.vals[v].dims, pd) && contiguous(v, pd);
                                        })) {
                                        stage.tile  = Tile{pd, {Size_ctor::Lit, width, 0}};
                                        stage.chunk = Tile{rd, {Size_ctor::Lit, 1, 0}};
                                        stage.split = 1;
                                        add_outer_unit_tiles(stage);
                                        widened = true;
                                        break;
                                    }
                                }
                            }
                        } else if (!stage.keeps.empty()) {
                            for (auto pd : s.vals[stage.roots.front()].dims) {
                                if (s.ext[pd] < width) continue;
                                if (stage.tile && stage.tile->d != pd) continue;
                                if (!std::ranges::all_of(stage.roots, [&](auto v) {
                                        return std::ranges::contains(s.vals[v].dims, pd);
                                    }))
                                    continue;
                                if (!stage.tile && !std::ranges::all_of(stage.keeps, [&](auto kv) {
                                        return keep_uses_dim(stage, kv, pd);
                                    }))
                                    continue;
                                bool any_keep = false;
                                for (size_t ki = 0; ki < stage.keeps.size(); ++ki) {
                                    auto kv = stage.keeps[ki];
                                    if (s.vals[kv].red.empty()) continue;
                                    if (std::ranges::contains(s.vals[kv].dims, pd) && contiguous(kv, pd)) {
                                        stage.keep_splits.resize(stage.keeps.size());
                                        stage.keep_splits[ki] = {s.vals[kv].red.front(), {Size_ctor::Lit, 1, 0}};
                                        any_keep              = true;
                                    }
                                }
                                if (any_keep) {
                                    stage.tile = Tile{pd, {Size_ctor::Lit, width, 0}};
                                    add_outer_unit_tiles(stage);
                                    widened = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (widened) record_unique(p);
                if (!options.allow_split || width > 2 * options.simd) continue;
                bool changed = false;
                auto sp      = base;
                for (auto& stage : sp.stages) {
                    if (stage.chunk) {
                        auto d = stage.chunk->d;
                        if (s.ext[d] >= width && std::ranges::all_of(stage.roots, [&](auto v) {
                                return s.vals[v].red.size() == 1 && contiguous(v, d);
                            })) {
                            stage.chunk->ts.n = width;
                            stage.split       = width;
                            tile_split_carry(stage);
                            changed = true;
                        }
                    } else if (!stage.roots.empty()) {
                        auto& r0 = s.vals[stage.roots.front()].red;
                        if (r0.size() == 1) {
                            auto rd = r0.front();
                            if (s.ext[rd] >= width && std::ranges::all_of(stage.roots, [&](auto v) {
                                    return s.vals[v].red.size() == 1 && s.vals[v].red.front() == rd
                                        && contiguous(v, rd);
                                })) {
                                stage.chunk = Tile{rd, {Size_ctor::Lit, width, 0}};
                                stage.split = width;
                                tile_split_carry(stage);
                                changed = true;
                            }
                        }
                    }
                    stage.keep_splits.resize(stage.keeps.size());
                    for (size_t k = 0; k < stage.keeps.size(); ++k) {
                        auto v    = stage.keeps[k];
                        auto& red = s.vals[v].red;
                        if (red.size() != 1 || s.ext[red[0]] < width || !contiguous(v, red[0])) continue;
                        stage.keep_splits[k] = {red[0], {Size_ctor::Lit, width, 0}};
                        changed              = true;
                    }
                }
                if (changed) {
                    record_unique(sp);
                    bool nested = false;
                    for (auto& stage : sp.stages) {
                        if (stage.split > 1
                            && std::ranges::any_of(stage.keep_splits, [](auto& t) { return t.ts.n > 0; })) {
                            stage.split       = 1;
                            stage.chunk->ts.n = 1;
                            nested            = true;
                        }
                    }
                    if (nested) record_unique(sp);
                }
            }
            bool has_multi = std::ranges::any_of(base.stages, [](const Stage& st) {
                return !st.chunk && st.keeps.empty() && st.roots.size() > 1;
            });
            if (has_multi) {
                for (auto width : {options.simd, 2 * options.simd}) {
                    Plan sep;
                    bool any_vec = false;
                    for (auto& st : base.stages) {
                        if (!st.chunk && st.keeps.empty() && st.roots.size() > 1) {
                            for (auto v : st.roots) {
                                Stage sub{{v}, {}, {}, {}};
                                auto& red = s.vals[v].red;
                                bool done = false;
                                if (!red.empty()) {
                                    auto rd = red.front();
                                    for (auto pd : s.vals[v].dims)
                                        if (s.ext[pd] >= width && contiguous(v, pd)) {
                                            sub.tile  = Tile{pd, {Size_ctor::Lit, width, 0}};
                                            sub.chunk = Tile{rd, {Size_ctor::Lit, 1, 0}};
                                            sub.split = 1;
                                            any_vec   = true;
                                            done      = true;
                                            break;
                                        }
                                    if (!done && options.allow_split && red.size() == 1 && s.ext[rd] >= width
                                        && contiguous(v, rd)) {
                                        sub.chunk = Tile{rd, {Size_ctor::Lit, width, 0}};
                                        sub.split = width;
                                        tile_split_carry(sub);
                                        any_vec = true;
                                    }
                                }
                                sep.stages.push_back(std::move(sub));
                            }
                        } else {
                            sep.stages.push_back(st);
                        }
                    }
                    if (any_vec) record_unique(sep);
                }
            }
        }
        if (options.try_tree && options.allow_split) {
            auto end = result.plans.size();
            for (size_t i = count; i < end; ++i) {
                auto p = result.plans[i];
                if (std::ranges::none_of(p.stages, [](const Stage& stage) {
                        return stage.split > 2
                            || std::ranges::any_of(stage.keep_splits, [](auto& t) { return t.ts.n > 2; });
                    }))
                    continue;
                p.tree_merge = true;
                if (std::ranges::any_of(result.plans, [&](const Plan& q) { return same_plan(q, p); })) continue;
                tick();
                result.plans.push_back(std::move(p));
            }
        }
    }

    void run() {
        has_empty   = std::ranges::contains(s.ext, 0);
        Mask needed = need_nodes(outs_mask, 0);
        if (!has_empty) {
            for (auto v : ids(needed & ~outs_mask))
                if (strictly_inlinable(v)) compressed |= bit(v);
        }
        if (options.fallback) add_baseline();
        try {
            if (has_empty) {
                inlined = 0;
                for (auto& p : solve_forward(outs_mask, 0))
                    insert_final(p);
            } else {
                Mask hubs = 0;
                for (auto v : ids(needed & ~(outs_mask | compressed)))
                    if (s.vals[v].red.empty()) hubs |= bit(v);
                inlined = compressed;
                enumerate_inlined(hubs);
            }
            if (options.simd > 1 && !has_empty) refine();
        } catch (const BudgetHit&) {}
    }
};

// Run pure logical `GraphSearch` (no target bypass).
Result run_logical_search(const Spec& s, const Options& options, Ranges full, Mask outs_mask) {
    GraphSearch planner{s, options};
    planner.full      = std::move(full);
    planner.outs_mask = outs_mask;
    planner.run();
    return std::move(planner.result);
}

// ===========================================================================
// Unified Layer-0/1 Target-Aware Graph Region Partitioning DP
// ===========================================================================

struct Cluster {
    std::set<size_t> vals;
    std::optional<OnlineSoftmaxLift> lift;
};

// Build atomic clusters in topological order:
// - Each discovered `OnlineSoftmaxLift` subgraph is a cluster (when `allow_lift`).
// - Sibling contractions sharing `(batch, m, n, k)` and a shared input or common epilogue form one cluster (GeGLU, QKV).
// - Every reduction absorbs its direct-read pointwise epilogue.
// - Remaining non-reduction nodes form pointwise clusters.
std::vector<Cluster> build_region_clusters(const Spec& spec, const Options& opts, const std::vector<bool>& live) {
    std::vector<bool> done(spec.vals.size(), false);
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (spec.vals[v].input || !live[v]) done[v] = true;

    std::vector<OnlineSoftmaxLift> lifts;
    if (opts.allow_lift) lifts = discover_online_softmax_lifts(spec, live);

    auto deps_ready = [&](const std::set<size_t>& group) {
        for (size_t v : group)
            for (const auto& r : spec.vals[v].reads)
                if (!done[r.v] && !group.contains(r.v)) return false;
        return true;
    };

    std::vector<Cluster> clusters;
    while (true) {
        // 1. Check if any ready `OnlineSoftmaxLift` cluster can fire.
        bool progressed = false;
        for (const auto& lift : lifts) {
            bool any_done = false;
            for (size_t v : lift.all_vals)
                if (done[v]) any_done = true;
            if (any_done || !deps_ready(lift.all_vals)) continue;
            for (size_t v : lift.all_vals)
                done[v] = true;
            clusters.push_back(Cluster{lift.all_vals, lift});
            progressed = true;
            break;
        }
        if (progressed) continue;

        // 2. Find ready reductions (all inputs done).
        std::vector<size_t> ready_reds;
        for (size_t v = 0; v < spec.vals.size(); ++v) {
            if (done[v] || spec.vals[v].red.empty()) continue;
            bool ok = true;
            for (const auto& r : spec.vals[v].reads)
                if (!done[r.v]) ok = false;
            if (ok) ready_reds.push_back(v);
        }

        if (!ready_reds.empty()) {
            std::set<size_t> grp;
            size_t r0 = ready_reds[0];
            grp.insert(r0);

            // Group sibling contractions sharing `(batch, m, n, k)` and a shared operand (GeGLU, QKV, ...).
            if (auto c0 = classify_contraction(spec, r0)) {
                for (size_t i = 1; i < ready_reds.size(); ++i) {
                    auto ci = classify_contraction(spec, ready_reds[i]);
                    if (!ci) continue;
                    if (ci->batch_axes == c0->batch_axes && ci->m_axis == c0->m_axis && ci->n_axis == c0->n_axis
                        && ci->k_axis == c0->k_axis && (ci->a_v == c0->a_v || ci->b_v == c0->b_v))
                        grp.insert(ci->v);
                }
            }

            // Absorb direct-read pointwise epilogue values with identical dims to `r0`.
            const auto& r0_dims = spec.vals[r0].dims;
            bool changed        = true;
            while (changed) {
                changed = false;
                for (size_t v = 0; v < spec.vals.size(); ++v) {
                    if (done[v] || grp.contains(v) || !spec.vals[v].red.empty()) continue;
                    if (spec.vals[v].dims != r0_dims) continue;
                    bool touches = false, ok = true;
                    for (const auto& a : spec.vals[v].reads) {
                        if (grp.contains(a.v))
                            touches = true;
                        else if (!done[a.v])
                            ok = false;
                    }
                    if (touches && ok) {
                        std::vector<size_t> single{v};
                        if (is_direct_read_epilogue(spec, grp, r0_dims, single)
                            || std::ranges::all_of(spec.vals[v].reads,
                                                   [&](const Access& a) { return grp.contains(a.v) || done[a.v]; })) {
                            grp.insert(v);
                            changed = true;
                        }
                    }
                }
            }

            for (size_t v : grp)
                done[v] = true;
            clusters.push_back(Cluster{std::move(grp), std::nullopt});
            continue;
        }

        // 3. No ready reductions: collect maximal ready pointwise batch.
        std::set<size_t> grp;
        bool added = true;
        while (added) {
            added = false;
            for (size_t v = 0; v < spec.vals.size(); ++v) {
                if (done[v] || grp.contains(v) || !spec.vals[v].red.empty()) continue;
                bool ok = true;
                for (const auto& a : spec.vals[v].reads)
                    if (!done[a.v] && !grp.contains(a.v)) ok = false;
                if (ok) {
                    grp.insert(v);
                    added = true;
                }
            }
        }
        if (grp.empty()) break;
        for (size_t v : grp)
            done[v] = true;
        clusters.push_back(Cluster{std::move(grp), std::nullopt});
    }
    return clusters;
}

// Schedule a single extracted region (`SubSpec`) on `target`, with CPU logical-DP fallback for non-contraction regions.
std::optional<TargetCandidate> schedule_best_region(const Spec& sub_spec,
                                                    const Options& opts,
                                                    const TargetSpec& target) {
    auto cands = map_region_to_target(sub_spec, opts, target);
    if (!cands.empty()) {
        std::ranges::stable_sort(cands, [](const TargetCandidate& a, const TargetCandidate& b) {
            return a.cost < b.cost;
        });
        size_t checked = 0;
        for (auto& c : cands) {
            if (++checked > 24) break;
            if (verify_target_candidate(sub_spec, opts, target, c)) return std::move(c);
        }
    }
    // Non-contraction CPU region fallback: run unified logical `GraphSearch` + optional OpenMP `par(core)`.
    if (!target.is_gpu) {
        Options lo       = opts;
        lo.gpu           = false;
        lo.cpu_layout    = false;
        lo.target        = std::nullopt;
        lo.revised       = true;
        lo.fallback      = true;
        lo.simd          = target.simd_lanes;
        auto base_res    = search(sub_spec, lo);
        if (base_res.plans.empty()) return std::nullopt;
        const Plan* best = &base_res.plans[0];
        for (const auto& p : base_res.plans)
            if (p.cost.traffic < best->cost.traffic
                || (p.cost.traffic == best->cost.traffic && p.cost.steps < best->cost.steps))
                best = &p;

        auto make_cpu_cand = [&](NodeP sched, bool is_par) -> std::optional<TargetCandidate> {
            TargetCandidate tc;
            tc.sched          = std::move(sched);
            bool has_pad      = std::ranges::any_of(sub_spec.vals, [](const Val& v) {
                return std::ranges::any_of(v.reads, [](const Access& a) { return a.pad; });
            });
            CpuStageMetrics cm;
            cm.flops          = double(std::max<u64>(1, best->cost.steps)) * (has_pad ? 6.0 : 2.0);
            cm.dram_logical_b = double(best->cost.traffic * 4);
            cm.dram_phys_b    = cm.dram_logical_b;
            cm.scratch_cells  = best->cost.peak;
            cm.par_tasks      = is_par ? target.num_exec_units * 2 : 1;
            cm.barriers       = is_par ? 1 : 0;
            cm.is_vectorized  = !has_pad && std::ranges::any_of(best->stages, [&](const Stage& st) {
                return (st.tile && st.tile->ts.n >= target.simd_lanes) || st.split >= target.simd_lanes;
            });
            tc.cost           = evaluate_cpu_stage(target, cm);
            tc.cost.stages    = best->stages.size();
            if (verify_target_candidate(sub_spec, opts, target, tc)) return tc;
            return std::nullopt;
        };
        if (auto par = try_parallelize_cpu_plan(sub_spec, *best, target))
            if (auto tc = make_cpu_cand(std::move(par), true)) return tc;
        if (auto tc = make_cpu_cand(best->schedule(), false)) return tc;
    }
    return std::nullopt;
}

std::vector<size_t> region_outputs(const Spec& spec,
                                   const std::set<size_t>& region_vals,
                                   const std::vector<std::vector<size_t>>& users,
                                   const std::vector<bool>& live) {
    std::set<size_t> spec_outs(spec.outs.begin(), spec.outs.end());
    std::vector<size_t> outs;
    for (size_t v : region_vals) {
        bool needed = spec_outs.contains(v);
        if (!needed) {
            for (size_t u : users[v])
                if (live[u] && !region_vals.contains(u)) {
                    needed = true;
                    break;
                }
        }
        if (needed) outs.push_back(v);
    }
    return outs;
}

u64 inter_stage_bytes_for(const Spec& spec,
                          const std::vector<size_t>& outs,
                          const std::set<size_t>& spec_outs,
                          u64 elem_b) {
    u64 bytes = 0;
    for (size_t ov : outs) {
        if (spec_outs.contains(ov)) continue;
        u64 sz = 1;
        for (auto d : spec.vals[ov].dims)
            sz *= spec.ext[d];
        bytes += sz * elem_b * 2; // write global + read global in next stage
    }
    return bytes;
}

// Layer-1 Multi-Region Partitioning DP:
// Explores BOTH single-cluster global cuts AND adjacent 2-cluster on-chip merges (e.g. DWConv+PWConv, GEMM1+GEMM2,
// GEMM+RowReduce) across arbitrary multi-reduction DAGs!
void run_region_partition_dp(const Spec& spec,
                             const Options& opts,
                             const TargetSpec& target,
                             const std::vector<bool>& live,
                             std::vector<TargetCandidate>& all_cands) {
    auto clusters = build_region_clusters(spec, opts, live);
    size_t C      = clusters.size();
    if (C < 2) return;

    auto users = build_users(spec);
    std::set<size_t> spec_outs(spec.outs.begin(), spec.outs.end());
    u64 elem_b = (target.is_gpu && opts.gpu_f16) ? 2 : 4;

    struct DpState {
        bool valid = false;
        std::vector<NodeP> stage_scheds;
        Cost cost;
        u64 max_nt   = 1;
        u64 max_smem = 0;
    };

    // Memoize optimal single/merged region schedules for intervals `[l, r)`.
    std::map<std::pair<size_t, size_t>, std::optional<TargetCandidate>> region_cache;
    auto solve_span = [&](size_t l, size_t r) -> const std::optional<TargetCandidate>& {
        auto key = std::pair{l, r};
        if (auto it = region_cache.find(key); it != region_cache.end()) return it->second;
        std::set<size_t> merged;
        for (size_t i = l; i < r; ++i)
            merged.insert(clusters[i].vals.begin(), clusters[i].vals.end());
        auto outs = region_outputs(spec, merged, users, live);
        if (outs.empty()) return region_cache[key] = std::nullopt;
        auto sub  = extract_subspec(spec, merged, outs);
        auto best = schedule_best_region(sub.spec, opts, target);
        if (!best) return region_cache[key] = std::nullopt;
        best->sched = remap_node(*best->sched, sub.orig_val, sub.orig_ax);
        // Add cross-stage global traffic cost for non-final outputs leaving `[l, r)`.
        if (r < C) {
            u64 ib = inter_stage_bytes_for(spec, outs, spec_outs, elem_b);
            best->cost.traffic += ib;
            best->cost.phys_traffic += ib;
            best->cost.est_ns += u64(std::llround(double(ib) / std::max(1.0, target.dram_gbps)));
        }
        return region_cache[key] = std::move(best);
    };

    // Run DP over prefixes `0..C` allowing span length 1 (split) or 2 (local on-chip fusion of adjacent clusters).
    std::vector<DpState> dp(C + 1);
    dp[0].valid = true;

    for (size_t i = 1; i <= C; ++i) {
        for (size_t span : {size_t(1), size_t(2)}) {
            if (span > i) continue;
            size_t prev = i - span;
            if (!dp[prev].valid) continue;
            // For span == 2, only try merging when cluster `prev` feeds `prev+1` or shares inputs.
            if (span == 2) {
                if (clusters[prev].lift || clusters[prev + 1].lift) continue;
                bool connected = false;
                for (size_t v : clusters[prev + 1].vals)
                    for (const auto& r : spec.vals[v].reads)
                        if (clusters[prev].vals.contains(r.v)) connected = true;
                if (!connected) continue;
            }
            const auto& seg = solve_span(prev, i);
            if (!seg) continue;
            // For span == 2, require that the merged region actually fused into 1 stage.
            if (span == 2 && seg->cost.stages > 1) continue;

            Cost cand_cost = (prev == 0) ? seg->cost : combine_stage_costs(dp[prev].cost, seg->cost, target, 0);
            if (!dp[i].valid || cand_cost < dp[i].cost) {
                dp[i].valid = true;
                dp[i].cost  = cand_cost;
                dp[i].stage_scheds.clear();
                for (const auto& n : dp[prev].stage_scheds)
                    dp[i].stage_scheds.push_back(clone_node(*n));
                dp[i].stage_scheds.push_back(clone_node(*seg->sched));
                dp[i].max_nt   = std::max(dp[prev].max_nt, seg->nt);
                dp[i].max_smem = std::max(dp[prev].max_smem, seg->smem_bytes);
            }
        }
    }

    auto emit_dp_state = [&](DpState& st) {
        if (!st.valid || st.stage_scheds.empty()) return;
        auto blk  = node(Sched_ctor::Block);
        blk->kids = std::move(st.stage_scheds);
        TargetCandidate cand;
        cand.sched      = (blk->kids.size() == 1) ? std::move(blk->kids[0]) : std::move(blk);
        cand.cost       = st.cost;
        cand.nt         = st.max_nt;
        cand.smem_bytes = st.max_smem;
        cand.bucket_key = (st.cost.stages & 0xFF) | (1ULL << 20);
        all_cands.push_back(std::move(cand));
    };

    emit_dp_state(dp[C]);

    // Also include the pure all-split 1-cluster-per-stage baseline if DP merged some clusters, so both compete.
    if (dp[C].valid && dp[C].cost.stages < C) {
        DpState split_st;
        split_st.valid = true;
        for (size_t i = 0; i < C; ++i) {
            const auto& seg = solve_span(i, i + 1);
            if (!seg) {
                split_st.valid = false;
                break;
            }
            split_st.cost = (i == 0) ? seg->cost : combine_stage_costs(split_st.cost, seg->cost, target, 0);
            split_st.stage_scheds.push_back(clone_node(*seg->sched));
            split_st.max_nt   = std::max(split_st.max_nt, seg->nt);
            split_st.max_smem = std::max(split_st.max_smem, seg->smem_bytes);
        }
        emit_dp_state(split_st);
    }
}

Result search_target_graph(const Spec& s, const Options& opts, const TargetSpec& target, Ranges full, Mask outs_mask) {
    // Delegate empty-extent specs cleanly to logical `GraphSearch`.
    if (std::ranges::contains(s.ext, 0)) {
        Options lo    = opts;
        lo.gpu        = false;
        lo.cpu_layout = false;
        lo.target     = std::nullopt;
        return run_logical_search(s, lo, std::move(full), outs_mask);
    }

    auto live      = reachable_from_outs(s);
    auto all_cands = map_region_to_target(s, opts, target);

    // Run Layer-1 multi-region partitioning DP when there are >= 2 reductions (or multiple clusters)
    // and not already matched as a single-region online-softmax lift.
    bool has_single_lift = false;
    if (opts.allow_lift) {
        for (const auto& l : discover_online_softmax_lifts(s, live)) {
            bool covers_all = true;
            for (size_t v = 0; v < s.vals.size(); ++v)
                if (live[v] && !s.vals[v].input && !l.all_vals.contains(v)) covers_all = false;
            if (covers_all) has_single_lift = true;
        }
    }
    if (!has_single_lift) run_region_partition_dp(s, opts, target, live, all_cands);

    if (!all_cands.empty()) {
        auto res = finalize_target_frontier(s, opts, target, all_cands);
        if (!res.plans.empty()) return res;
    }

    if (target.is_gpu) throw Violation{"no verified GPU fusion schedule found"};

    // Non-contraction CPU graph: run unified logical `GraphSearch` + SIMD refinement + outer `par(core)` when profitable.
    Options lo    = opts;
    lo.gpu        = false;
    lo.cpu_layout = false;
    lo.target     = std::nullopt;
    auto res      = run_logical_search(s, lo, std::move(full), outs_mask);
    if (!res.plans.empty()) {
        u64 max_cells = 0;
        for (size_t v = 0; v < s.vals.size(); ++v)
            if (live[v]) {
                u64 n = 1;
                for (auto d : s.vals[v].dims)
                    n *= s.ext[d];
                max_cells = std::max(max_cells, n);
            }
        if (max_cells >= 16384) {
            const Plan* best_p = &res.plans[0];
            for (const auto& p : res.plans)
                if (p.cost.traffic < best_p->cost.traffic
                    || (p.cost.traffic == best_p->cost.traffic && p.cost.steps < best_p->cost.steps))
                    best_p = &p;
            if (auto par_sched = try_parallelize_cpu_plan(s, *best_p, target)) {
                TargetCandidate tc;
                tc.sched = std::move(par_sched);
                if (verify_target_candidate(s, opts, target, tc)) {
                    Plan par_plan;
                    par_plan.target_schedule = std::shared_ptr<const Node>(std::move(tc.sched));
                    par_plan.cost            = Cost{std::max<u64>(1, best_p->cost.steps / target.num_exec_units),
                                         best_p->cost.traffic, tc.cost.peak, best_p->cost.stages};
                    res.plans.insert(res.plans.begin(), std::move(par_plan));
                }
            }
        }
    }
    return res;
}

} // namespace

NodeP Plan::schedule() const {
    if (target_schedule) return clone_node(*target_schedule);
    auto root = node(Sched_ctor::Block);
    for (auto& stage : stages)
        root->kids.push_back(emit_stage(stage, tree_merge));
    return root;
}

const Plan& Result::select(u64 cells) const& {
    const Plan* best = nullptr;
    for (const auto& p : plans)
        if (p.cost.peak <= cells && (!best || p.cost < best->cost)) best = &p;
    if (!best) throw Violation{"no fusion plan within the logical scratch budget"};
    return *best;
}

Result search(const Spec& s, const Options& options) {
    if (s.vals.size() > 64 || s.outs.empty()) throw Violation{"expected 1..64 values and nonempty outputs"};
    if (std::ranges::contains(options.widths, 0)) throw Violation{"invalid fusion width"};
    if (options.simd && (!std::has_single_bit(options.simd) || options.simd > 16))
        throw Violation{"invalid CPU SIMD width"};

    Ranges full;
    for (auto n : s.ext) {
        if (n > u64(std::numeric_limits<Int>::max())) throw Violation{"axis extent out of range"};
        full.push_back({0, Int(n)});
    }
    for (size_t v = 0; v < s.vals.size(); ++v) {
        const auto& val = s.vals[v];
        std::set<size_t> axes;
        for (auto& ds : {val.dims, val.red})
            for (auto d : ds)
                if (d >= s.ext.size() || !axes.insert(d).second) throw Violation{"invalid or repeated axis"};
        for (auto& a : val.reads) {
            if (a.v >= v) throw Violation{"fusion expects a topologically sorted Spec"};
            if (a.idx.size() != s.vals[a.v].dims.size() || (a.pad && a.off.size() != a.idx.size()))
                throw Violation{"invalid access rank"};
            for (auto& cut : a.idx) {
                if (!cut.den) throw Violation{"zero index denominator"};
                for (auto& t : cut.terms)
                    if (!axes.contains(t.d)) throw Violation{"access outside iteration axes"};
            }
        }
    }
    Mask outs_mask = 0;
    for (auto v : s.outs) {
        if (v >= s.vals.size() || s.vals[v].input) throw Violation{"expected computed outputs"};
        outs_mask |= bit(v);
    }

    if (options.target) return search_target_graph(s, options, *options.target, std::move(full), outs_mask);
    if (options.gpu) return search_target_graph(s, options, gpu_target(options.gpu_sm), std::move(full), outs_mask);
    if (options.cpu_layout)
        return search_target_graph(s, options, cpu_target(options.simd ? options.simd : 8, options.cpu_cores),
                                   std::move(full), outs_mask);
    auto res = run_logical_search(s, options, std::move(full), outs_mask);
    if (options.allow_lift) add_welford_plans(s, res);
    return res;
}

} // namespace mim::plug::sched::ir::fusion
