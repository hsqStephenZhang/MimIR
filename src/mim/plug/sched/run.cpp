#include "mim/plug/sched/run.h"

#include <cmath>

#include <format>
#include <limits>
#include <map>
#include <memory>

#include <mim/lam.h>

#include <mim/plug/math/math.h>

#include "mim/plug/sched/lift.h"
#include "mim/plug/sched/prog.h"

namespace mim::plug::sched::ir {

double call(const Def* fn, const std::vector<double>& r) { return eval_scalar(fn, r, active_math_spec()); }

double apply(u64 op, const std::vector<double>& r) { return eval_op(op, r, active_math_spec()); }

double identity(u64 comb) { return eval_identity(comb); }
double combine(u64 comb, double a, double b) { return eval_comb(comb, a, b, active_math_spec()); }

namespace {

using Point = std::vector<Int>;

std::string show(const Point& q) {
    std::string s = "(";
    for (size_t i = 0; i != q.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", q[i]);
    return s + ")";
}

Int index(const Cut& c, const Point& p) {
    Int num = Int(c.shift);
    for (auto t : c.terms)
        num += Int(t.c) * p[t.d];
    return num / Int(c.den);
}

/// Row-major cells of a box over the axes of one value.
struct Cells {
    std::vector<Interval> box;

    size_t size() const {
        size_t n = 1;
        for (auto i : box)
            n *= size_t(std::max<Int>(0, i.size()));
        return n;
    }
    bool contains(const Point& q) const {
        for (size_t i = 0; i != box.size(); ++i)
            if (q[i] < box[i].lo || q[i] >= box[i].hi) return false;
        return true;
    }
    size_t at(const Point& q) const {
        size_t c = 0;
        for (size_t i = 0; i != box.size(); ++i)
            c = c * size_t(box[i].size()) + size_t(q[i] - box[i].lo);
        return c;
    }
    Point coord(size_t c) const {
        Point q(box.size());
        for (size_t i = box.size(); i-- > 0;) {
            auto n = size_t(box[i].size());
            q[i]   = box[i].lo + Int(c % n);
            c /= n;
        }
        return q;
    }
};

enum class Kind { Global, Keep, Carry };

const char* name(Kind k) { return k == Kind::Keep ? "keep" : k == Kind::Carry ? "carry" : "global"; }

struct Binding {
    size_t v;
    Kind kind;
    Cells cells;
    size_t lanes = 1, lane_axis = 0;
    bool tree_merge = false;
    size_t epoch = 0;
    std::vector<double> val;
    std::vector<u64> cnt, owner;
    std::vector<char> done;
    u64 need = 1;
    /// A Welford sum of squares holds centered `M2 = Σ (x − μ_true)²`; `sum` is the value of its `Σ x`.
    bool raw      = false;
    bool centered = false;
    bool rescaled = false;
    size_t sum    = 0;
};

struct SplitRule {
    std::vector<size_t> vs;
    size_t r;
    u64 u;
    bool tree_merge;
};

class Run {
public:
    Run(const Spec& spec,
        const Facts& facts,
        std::span<const u64> holes,
        const std::vector<std::vector<double>>& ref,
        const std::map<const Node*, size_t>& choice)
        : spec_(spec)
        , facts_(facts)
        , holes_(holes)
        , ref_(ref)
        , choice_(choice)
        , bound_(spec.vals.size()) {
        for (size_t v = 0; v != spec.vals.size(); ++v) {
            if (spec.vals[v].input) continue;
            Cells cells;
            for (auto d : spec.vals[v].dims)
                cells.box.push_back({0, Int(spec.ext[d])});
            globals_.push_back(binding(v, Kind::Global, std::move(cells)));
            bound_[v].push_back(globals_.back().get());
        }
    }

    void root(const Node& n, const Ranges& r) {
        open();
        exec(n, r);
        close();
    }

    void exec(const Node& n, const Ranges& r) {
        switch (n.kind) {
            case Sched_ctor::Block: block(n.kids, r); break;
            case Sched_ctor::Over: over(n, r); break;
            case Sched_ctor::Peel:
                for (const auto& seg : segments_of(n, r))
                    exec(*n.kids[0], seg);
                break;
            case Sched_ctor::Keep:
                open();
                keep(n, {}, r);
                close();
                break;
            case Sched_ctor::Carry: carry(n, r); break;
            case Sched_ctor::Split:
                splits_.back().push_back({n.vs, n.axis, size_of(n.u, holes_, {0, 1}), n.tree_merge});
                break;
            case Sched_ctor::Atom: atom(n.vs[0], r); break;
            case Sched_ctor::Either: exec(*n.kids[choice_.at(&n)], r); break;
            case Sched_ctor::Hole:
                if (!fill_)
                    throw Violation{"a `Hole` outside the producer of a `keep` is left for the search; give `replay` a "
                                    "complete schedule"};
                for (auto w : *fill_)
                    atom(w, r);
                break;
            case Sched_ctor::Lift:
                if (n.law != 3 && n.law != 4 && n.law != 5)
                    throw Violation{std::format(
                        "`lift` by law {} is not executed yet; only `online_softmax` and `welford`", n.law)};
                if (n.law == 4) moments(n.vs);
                lifts_.back().push_back({n.vs, n.law});
                break;
            case Sched_ctor::Pipeline: throw Violation{"`pipeline` is executed from P4 on"};
            default: throw Violation{"unknown schedule constructor"};
        }
    }

    void check() const {
        auto spec = active_math_spec();
        for (auto o : spec_.outs) {
            const auto& b = *globals_[global_index(o)];
            double scale  = 1;
            for (auto x : ref_[o])
                if (std::isfinite(x)) scale = std::max(scale, std::abs(x));
            for (size_t c = 0; c != b.cells.size(); ++c) {
                if (!complete(b, c))
                    throw Violation{std::format("output v{} at {} is never completed", o, show(b.cells.coord(c)))};
                auto got = value(b, c), want = ref_[o][c];
                if (!math_spec_close(got, want, 1e-9 * scale, spec))
                    throw Violation{std::format("output v{} at {} is {} where the specification gives {}", o,
                                                show(b.cells.coord(c)), got, want)};
            }
        }
    }

private:
    std::unique_ptr<Binding> binding(size_t v, Kind kind, Cells cells, size_t lanes = 1, size_t lane_axis = 0) {
        auto b       = std::make_unique<Binding>();
        b->v         = v;
        b->kind      = kind;
        b->cells     = std::move(cells);
        b->lanes     = lanes;
        b->lane_axis = lane_axis;
        b->epoch     = par_.size();
        b->need      = facts_.need[v];
        auto n       = b->cells.size();
        b->val.assign(lanes * n, identity(spec_.vals[v].comb));
        b->cnt.assign(n, 0);
        b->owner.assign(n, 0);
        b->done.assign(n, 0);
        return b;
    }

    size_t global_index(size_t v) const {
        size_t i = 0;
        for (size_t u = 0; u != v; ++u)
            i += !spec_.vals[u].input;
        return i;
    }

    bool complete(const Binding& b, size_t c) const {
        return spec_.vals[b.v].red.empty() ? b.done[c] != 0 : b.cnt[c] == b.need;
    }

    double value(const Binding& b, size_t c) const {
        if (spec_.vals[b.v].red.empty()) return b.val[c];
        auto comb = spec_.vals[b.v].comb;
        if (b.tree_merge) {
            std::vector<double> partials;
            for (size_t l = 0; l != b.lanes; ++l)
                partials.push_back(b.val[l * b.cells.size() + c]);
            return merge_halves(std::move(partials), [&](double a, double rhs) { return combine(comb, a, rhs); });
        }
        auto acc  = identity(comb);
        for (size_t l = 0; l != b.lanes; ++l)
            acc = combine(comb, acc, b.val[l * b.cells.size() + c]);
        return acc;
    }

    void stamp(Binding& b, size_t c, const Point& q) {
        if (par_.size() <= b.epoch) return;
        auto [region, tile] = par_[b.epoch];
        u64 s               = region << 32 | (tile + 1);
        if (b.owner[c] != 0 && b.owner[c] >> 32 == region && b.owner[c] != s)
            throw Violation{std::format("two tiles of a `par` over write v{} at {}", b.v, show(q))};
        b.owner[c] = s;
    }

    void contribute(Binding& b, size_t c, const Point& q, size_t lane, double x, u64 count) {
        stamp(b, c, q);
        auto& slot = b.val[lane * b.cells.size() + c];
        slot       = combine(spec_.vals[b.v].comb, slot, x);
        b.cnt[c] += count;
        if (b.cnt[c] > b.need) throw Violation{std::format("v{} at {} receives a contribution twice", b.v, show(q))};
    }

    double read(size_t u, const Point& q) {
        const auto& val = spec_.vals[u];
        if (val.input && bound_[u].empty()) return input(u, q);
        const auto& b = *bound_[u].back();
        if (!b.cells.contains(q))
            throw Violation{std::format("v{} is read at {} outside the box its `{}` holds", u, show(q), name(b.kind))};
        auto c = b.cells.at(q);
        if (complete(b, c)) return b.raw ? settled(b, c, q) : value(b, c);
        if (facts_.inlined[u]) {
            Point p(spec_.ext.size(), 0);
            for (size_t i = 0; i != q.size(); ++i)
                p[val.dims[i]] = q[i];
            return eval(u, p);
        }
        throw Violation{std::format("v{} is read at {} before it is complete", u, show(q))};
    }

    double input(size_t u, const Point& q) const {
        size_t c = 0;
        for (size_t i = 0; i != q.size(); ++i) {
            auto e = Int(spec_.ext[spec_.vals[u].dims[i]]);
            if (q[i] < 0 || q[i] >= e)
                throw Violation{std::format("the specification reads v{} at {} out of bounds", u, show(q))};
            c = c * size_t(e) + size_t(q[i]);
        }
        return ref_[u][c];
    }

    double eval_read(const Access& a, const Point& p) {
        Point q;
        bool in = true;
        for (size_t i = 0; i != a.idx.size(); ++i) {
            q.push_back(index(a.idx[i], p) - (a.pad ? Int(a.off[i]) : 0));
            in &= q[i] >= 0 && q[i] < Int(spec_.ext[spec_.vals[a.v].dims[i]]);
        }
        return a.pad && !in ? 0.0 : read(a.v, q);
    }

    double eval(size_t w, const Point& p) {
        std::vector<double> r;
        for (const auto& a : spec_.vals[w].reads)
            r.push_back(eval_read(a, p));
        return spec_.vals[w].fn ? call(spec_.vals[w].fn, r) : apply(spec_.vals[w].op, r);
    }

    void atom(size_t w, const Ranges& r) {
        const auto& val = spec_.vals[w];
        if (val.input && bound_[w].empty())
            throw Violation{std::format("an `atom` copies the input v{} where no `keep` holds it", w)};
        auto& b              = *bound_[w].back();
        const Binding* staged = nullptr;
        if (!val.input && b.kind == Kind::Keep && bound_[w].size() >= 2) {
            const auto* prev = bound_[w][bound_[w].size() - 2];
            if (prev->kind == Kind::Keep || prev->kind == Kind::Global) {
                Point q0;
                for (auto d : val.dims)
                    q0.push_back(r[d].lo);
                if (prev->cells.contains(q0) && complete(*prev, prev->cells.at(q0))) staged = prev;
            }
        }
        auto axes = val.dims;
        if (!staged) axes.insert(axes.end(), val.red.begin(), val.red.end());
        for (auto d : axes)
            if (r[d].empty()) return;
        const Binding* welford_sum = nullptr;
        u64 tile_n                 = 1;
        for (auto d : val.red)
            tile_n *= u64(r[d].hi - r[d].lo);
        if (b.kind == Kind::Carry && bound_[w].size() > 1)
            if (auto rule = lifted(w); rule && rule->law == 4 && rule->vs[1] == w)
                welford_sum = bound_[rule->vs[0]].back();
        Point p(r.size(), 0);
        for (auto d : axes)
            p[d] = r[d].lo;
        while (true) {
            Point q;
            for (auto d : val.dims)
                q.push_back(p[d]);
            if (!b.cells.contains(q))
                throw Violation{
                    std::format("v{} is computed at {} outside the box its `{}` holds", w, show(q), name(b.kind))};
            auto c = b.cells.at(q);
            double x;
            if (val.input)
                x = input(w, q);
            else if (staged) {
                if (!staged->cells.contains(q))
                    throw Violation{std::format("v{} is staged at {} outside the box its outer `keep` holds", w, show(q))};
                auto sc = staged->cells.at(q);
                if (!complete(*staged, sc))
                    throw Violation{std::format("v{} is staged at {} before its outer `keep` is complete", w, show(q))};
                x = staged->raw ? settled(*staged, sc, q) : value(*staged, sc);
            } else if (welford_sum && welford_sum->cells.contains(q)
                     && welford_sum->cnt[welford_sum->cells.at(q)] == tile_n) {
                auto mu    = apply(6, {value(*welford_sum, welford_sum->cells.at(q)), double(tile_n)});
                x          = apply(11, {eval_read(val.reads[0], p), mu});
                b.centered = true;
            } else
                x = eval(w, p);
            if (val.red.empty() || staged) {
                stamp(b, c, q);
                b.val[c]  = x;
                b.done[c] = 1;
                if (staged) b.cnt[c] = b.need;
            } else {
                contribute(b, c, q, b.lanes > 1 ? size_t(p[b.lane_axis]) % b.lanes : 0, x, 1);
            }
            size_t i = axes.size();
            while (i-- > 0) {
                auto d = axes[i];
                if (++p[d] < r[d].hi) break;
                p[d] = r[d].lo;
            }
            if (i == size_t(-1)) return;
        }
    }

    void over(const Node& n, const Ranges& r) {
        auto tiles = tiles_of(n, r, holes_);
        if (tiles.size() == 1) return exec(*n.kids[0], tiles[0]);
        steps_.push_back(nullptr);
        if (!n.par) {
            for (const auto& t : tiles) {
                exec(*n.kids[0], t);
                steps_.back() = &t;
            }
        } else {
            auto region = ++regions_;
            for (size_t i = tiles.size(); i-- > 0;) {
                par_.emplace_back(region, i);
                exec(*n.kids[0], tiles[i]);
                par_.pop_back();
            }
        }
        steps_.pop_back();
    }

    void open() {
        scopes_.emplace_back();
        splits_.emplace_back();
        lifts_.emplace_back();
    }

    const LiftRule* lifted(size_t v) const {
        for (auto s = lifts_.rbegin(); s != lifts_.rend(); ++s)
            for (const auto& rule : *s)
                if (std::ranges::find(rule.vs, v) != rule.vs.end()) return &rule;
        return nullptr;
    }

    /// `welford` lifts `(Σ x, Σ (x − μ)²)`, where μ is any value the specification reads in place of the mean.
    void moments(const std::vector<size_t>& vs) const {
        if (vs.size() != 2) throw Violation{"`lift` by `welford` takes the sum and the sum of squared deviations"};
        const auto& s1 = spec_.vals[vs[0]];
        const auto& s2 = spec_.vals[vs[1]];
        if (s1.input || s2.input || s1.fn || s2.fn || s1.op != 0 || s2.op != 11 || s1.comb != 0 || s2.comb != 0
            || s1.dims != s2.dims || s1.red != s2.red || s1.reads.empty() || s2.reads.empty()
            || s1.reads[0] != s2.reads[0])
            throw Violation{std::format("`welford` does not match v{} and v{}", vs[0], vs[1])};
    }

    /// The value the sum of squares `v` subtracts at the cell `q`.
    double shift(size_t v, const Point& q) {
        const auto& val = spec_.vals[v];
        Point p(spec_.ext.size(), 0);
        for (size_t i = 0; i != q.size(); ++i)
            p[val.dims[i]] = q[i];
        Point at;
        for (const auto& c : val.reads[1].idx)
            at.push_back(index(c, p));
        return read(val.reads[1].v, at);
    }

    /// `Σ (x − μ)² = M2 + n·(μ_true − μ)²`, adding only a non-negative shift correction.
    double settled(const Binding& b, size_t c, const Point& q) {
        auto mu = shift(b.v, q);
        auto n  = double(b.cnt[c]);
        auto mt = apply(6, {read(b.sum, q), n});
        return apply(2, {value(b, c), apply(1, {n, apply(11, {mt, mu})})});
    }

    /// Merges centered tile moments via Chan et al.: `M2 = M2_a + M2_b + δ²·n_a·n_b/(n_a + n_b)`.
    void merge_moments(const LiftRule& rule, const std::vector<Binding*>& group) {
        auto b1 = std::ranges::find(group, rule.vs[0], &Binding::v);
        auto b2 = std::ranges::find(group, rule.vs[1], &Binding::v);
        if (b1 == group.end() || b2 == group.end())
            throw Violation{std::format("the lifted v{} and v{} do not end together", rule.vs[0], rule.vs[1])};
        auto& s1   = **b1;
        auto& s2   = **b2;
        auto& low1 = *bound_[s1.v][bound_[s1.v].size() - 2];
        auto& low2 = *bound_[s2.v][bound_[s2.v].size() - 2];
        for (size_t c = 0; c != s2.cells.size(); ++c) {
            if (s2.cnt[c] == 0) continue;
            auto q = s2.cells.coord(c);
            if (!low1.cells.contains(q) || !low2.cells.contains(q))
                throw Violation{std::format("the lifted v{} leaves {} outside the box below it", s2.v, show(q))};
            auto nb = double(s2.cnt[c]);
            auto sb = value(s1, c), m2b = value(s2, c);
            auto mub = apply(6, {sb, nb});
            if (!s2.raw && !s2.centered) {
                auto m = shift(s2.v, q);
                m2b    = apply(8, {m2b, apply(op_select_nz, {nb, apply(1, {nb, apply(11, {mub, m})})})});
            }
            auto lc   = low2.cells.at(q);
            auto na   = double(low2.cnt[lc]);
            auto sa   = value(low1, low1.cells.at(q));
            auto m2a  = value(low2, lc);
            auto mua  = apply(6, {sa, na});
            auto p    = apply(1, {na, nb});
            auto w    = apply(6, {p, apply(2, {na, nb})});
            auto corr = apply(op_select_nz, {p, apply(1, {apply(11, {mub, mua}), w})});
            stamp(low2, lc, q);
            low2.val[lc] = apply(2, {apply(2, {m2a, m2b}), corr});
            low2.cnt[lc] += s2.cnt[c];
            low2.raw = true;
            low2.sum = s1.v;
        }
        for (size_t c = 0; c != s1.cells.size(); ++c)
            if (s1.cnt[c] != 0) {
                auto q = s1.cells.coord(c);
                contribute(low1, low1.cells.at(q), q, 0, value(s1, c), s1.cnt[c]);
            }
    }

    /// Merges the carried states of a lifted group that end here into the states below them:
    /// with `m' = max(m, m_b)`, every sum becomes `s·exp(m − m') + s_b·exp(m_b − m')`.
    void merge(const LiftRule& rule, const std::vector<Binding*>& group) {
        if (rule.law == 4) return merge_moments(rule, group);
        auto lead = std::ranges::find(group, rule.vs[0], &Binding::v);
        if (lead == group.end())
            throw Violation{std::format("the lifted v{} ends without its maximum v{}", group[0]->v, rule.vs[0])};
        auto& bm    = **lead;
        auto& lm    = *bound_[bm.v][bound_[bm.v].size() - 2];
        if (bm.rescaled) {
            for (auto b : group) {
                if (b == &bm) continue;
                auto& low = *bound_[b->v][bound_[b->v].size() - 2];
                for (size_t c = 0; c != b->cells.size(); ++c) {
                    if (b->cnt[c] == 0) continue;
                    auto q = b->cells.coord(c);
                    if (!low.cells.contains(q))
                        throw Violation{std::format("the lifted v{} leaves {} outside the box below it", b->v, show(q))};
                    contribute(low, low.cells.at(q), q, 0, value(*b, c), b->cnt[c]);
                }
            }
            return;
        }
        auto mdims  = spec_.vals[bm.v].dims;
        auto at_max = [&](const Binding& b, const Point& q) {
            const auto& dims = spec_.vals[b.v].dims;
            Point qm;
            for (auto d : mdims) {
                auto i = std::ranges::find(dims, d);
                if (i == dims.end())
                    throw Violation{std::format("the lifted v{} lacks an axis of its maximum v{}", b.v, bm.v)};
                qm.push_back(q[size_t(i - dims.begin())]);
            }
            return qm;
        };
        for (auto b : group) {
            if (b == &bm) continue;
            auto& low = *bound_[b->v][bound_[b->v].size() - 2];
            for (size_t c = 0; c != b->cells.size(); ++c) {
                if (b->cnt[c] == 0) continue;
                auto q  = b->cells.coord(c);
                auto qm = at_max(*b, q);
                if (!low.cells.contains(q) || !lm.cells.contains(qm))
                    throw Violation{std::format("the lifted v{} leaves {} outside the box below it", b->v, show(q))};
                auto lc = low.cells.at(q), mc = lm.cells.at(qm);
                auto m_old = value(lm, mc), m_loc = value(bm, bm.cells.at(qm)), m_new = combine(1, m_old, m_loc);
                auto keep = apply(5, {m_old, m_new}), join = apply(5, {m_loc, m_new});
                stamp(low, lc, q);
                low.val[lc] = apply(10, {value(low, lc), keep, apply(1, {value(*b, c), join})});
                low.cnt[lc] += b->cnt[c];
            }
        }
        for (size_t c = 0; c != bm.cells.size(); ++c) {
            if (bm.cnt[c] == 0) continue;
            auto q = bm.cells.coord(c);
            if (!lm.cells.contains(q))
                throw Violation{std::format("the lifted v{} leaves {} outside the box below it", bm.v, show(q))};
            contribute(lm, lm.cells.at(q), q, 0, value(bm, c), bm.cnt[c]);
        }
    }

    void close() {
        auto& scope = scopes_.back();
        std::vector<std::pair<const LiftRule*, std::vector<Binding*>>> groups;
        for (auto& b : scope)
            if (auto rule = b->kind == Kind::Carry && bound_[b->v].size() > 1 ? lifted(b->v) : nullptr) {
                auto g = std::ranges::find(groups, rule, [](const auto& p) { return p.first; });
                if (g == groups.end()) g = groups.insert(g, {rule, {}});
                g->second.push_back(b.get());
            }
        for (const auto& [rule, group] : groups)
            merge(*rule, group);
        for (auto it = scope.rbegin(); it != scope.rend(); ++it) {
            auto& b = **it;
            bound_[b.v].pop_back();
            if (bound_[b.v].empty()) continue;
            if (b.kind == Kind::Carry && lifted(b.v)) continue;
            auto& below = *bound_[b.v].back();
            bool out    = std::ranges::find(spec_.outs, b.v) != spec_.outs.end();
            for (size_t c = 0; c != b.cells.size(); ++c) {
                auto q = b.cells.coord(c);
                if (b.kind == Kind::Carry && b.cnt[c] > 0) {
                    if (!below.cells.contains(q))
                        throw Violation{std::format("the `carry` of v{} leaves {} outside the box its outer `{}` holds",
                                                    b.v, show(q), name(below.kind))};
                    contribute(below, below.cells.at(q), q, 0, value(b, c), b.cnt[c]);
                } else if (b.kind == Kind::Keep && out && complete(b, c) && below.cells.contains(q)) {
                    auto bc = below.cells.at(q);
                    stamp(below, bc, q);
                    below.val[bc]  = value(b, c);
                    below.done[bc] = 1;
                    below.cnt[bc]  = facts_.need[b.v];
                }
            }
        }
        scopes_.pop_back();
        splits_.pop_back();
        lifts_.pop_back();
    }

    void maybe_rescale_inplace() {
        auto& scope = scopes_.back();
        auto in_scope = [&](size_t v) {
            return std::ranges::any_of(scope, [&](const auto& b) { return b->kind == Kind::Carry && b->v == v; });
        };
        for (auto& bp : scope) {
            auto& bm = *bp;
            if (bm.kind != Kind::Carry || bm.rescaled || bound_[bm.v].size() < 2) continue;
            if (std::ranges::none_of(bm.cnt, [](u64 c) { return c > 0; })) continue;
            auto plan = analyze_softmax_inplace(lifted(bm.v), bm.v, in_scope, [&](size_t v, bool inner) {
                if (inner) return bound_[v].size() >= 2 && bound_[v][bound_[v].size() - 2]->kind == Kind::Carry;
                return !bound_[v].empty() && bound_[v].back()->kind == Kind::Carry;
            });
            if (!plan.active) continue;
            size_t lv   = plan.sum_v;
            size_t ov   = plan.acc_v;
            auto& lm    = *bound_[bm.v][bound_[bm.v].size() - 2];
            auto& l_old = plan.sum_in_scope ? *bound_[lv][bound_[lv].size() - 2] : *bound_[lv].back();
            auto& o_old = *bound_[ov].back();
            auto mdims  = spec_.vals[bm.v].dims;
            const auto& odims = spec_.vals[ov].dims;
            // 1. Rescale `o_old *= exp_sub(m_old, max(m_old, m_loc))` before `m_old` is updated.
            for (size_t oc = 0; oc != o_old.cells.size(); ++oc) {
                auto q = o_old.cells.coord(oc);
                Point qm;
                for (auto d : mdims) {
                    auto i = std::ranges::find(odims, d);
                    if (i == odims.end())
                        throw Violation{std::format("the lifted v{} lacks an axis of its maximum v{}", ov, bm.v)};
                    qm.push_back(q[size_t(i - odims.begin())]);
                }
                if (!bm.cells.contains(qm)) continue;
                auto bmc = bm.cells.at(qm);
                if (bm.cnt[bmc] == 0) continue;
                if (!lm.cells.contains(qm))
                    throw Violation{std::format("the lifted v{} leaves {} outside the box below it", bm.v, show(qm))};
                auto mc    = lm.cells.at(qm);
                auto m_old = value(lm, mc), m_loc = value(bm, bmc), m_new = combine(1, m_old, m_loc);
                auto keep = apply(5, {m_old, m_new});
                for (size_t l = 0; l != o_old.lanes; ++l)
                    o_old.val[l * o_old.cells.size() + oc] = apply(1, {o_old.val[l * o_old.cells.size() + oc], keep});
            }
            // 2. Rescale `l_old *= keep`, advance `lm` to `m_new`, and set `bm = m_new` for `exp(S - m_new)`.
            for (size_t c = 0; c != bm.cells.size(); ++c) {
                if (bm.cnt[c] == 0) continue;
                auto q = bm.cells.coord(c);
                if (!lm.cells.contains(q) || !l_old.cells.contains(q))
                    throw Violation{std::format("the lifted v{} leaves {} outside the box below it", bm.v, show(q))};
                auto mc    = lm.cells.at(q);
                auto lc    = l_old.cells.at(q);
                auto m_old = value(lm, mc), m_loc = value(bm, c), m_new = combine(1, m_old, m_loc);
                auto keep = apply(5, {m_old, m_new});
                for (size_t l = 0; l != l_old.lanes; ++l)
                    l_old.val[l * l_old.cells.size() + lc] = apply(1, {l_old.val[l * l_old.cells.size() + lc], keep});
                contribute(lm, mc, q, 0, m_loc, bm.cnt[c]);
                for (size_t l = 0; l != bm.lanes; ++l)
                    bm.val[l * bm.cells.size() + c] = m_new;
            }
            bm.rescaled = true;
        }
    }

    void block(std::span<const NodeP> kids, const Ranges& r) {
        open();
        for (size_t i = 0; i != kids.size(); ++i) {
            if (kids[i]->kind == Sched_ctor::Keep)
                keep(*kids[i], kids.subspan(i + 1), r);
            else
                exec(*kids[i], r);
            maybe_rescale_inplace();
        }
        close();
    }

    /// Where the cells a ring already holds end along its axis: the previous step held a box that differs along that
    /// axis only.
    std::optional<Int> retained(const Node& n, std::span<const NodeP> rest, const Ranges& inner) {
        auto s = size_t(*n.slide);
        for (auto v : n.vs)
            if (std::ranges::find(spec_.vals[v].dims, s) == spec_.vals[v].dims.end())
                throw Violation{std::format("the `ring` of v{} slides along an axis the value lacks", v)};
        if (steps_.empty() || !steps_.back()) return {};
        auto was = keep_ranges(spec_, facts_, holes_, n, rest, *steps_.back());
        if (was[s].lo > inner[s].lo || was[s].hi > inner[s].hi) return {};
        for (auto v : n.vs)
            for (auto d : spec_.vals[v].dims)
                if (d != s && (was[d].lo != inner[d].lo || was[d].hi != inner[d].hi)) return {};
        return std::max(inner[s].lo, was[s].hi);
    }

    void inherit(Binding& b, const Binding& old, size_t axis, Int end) {
        const auto& dims = spec_.vals[b.v].dims;
        auto i           = size_t(std::ranges::find(dims, axis) - dims.begin());
        for (size_t c = 0; c != b.cells.size(); ++c) {
            auto q = b.cells.coord(c);
            if (q[i] >= end) continue;
            auto o     = old.cells.at(q);
            b.val[c]   = old.val[o];
            b.cnt[c]   = old.cnt[o];
            b.done[c]  = old.done[o];
            b.owner[c] = old.owner[o];
        }
    }

    void keep(const Node& n, std::span<const NodeP> rest, const Ranges& r) {
        if (n.pre) {
            for (auto v : n.vs)
                if (!spec_.vals[v].input)
                    throw Violation{std::format("`prepacked` holds v{}, which is not an input", v)};
            return;
        }
        auto inner = keep_ranges(spec_, facts_, holes_, n, rest, r);
        auto held  = n.slide ? retained(n, rest, inner) : std::nullopt;
        std::vector<Binding*> mine;
        for (auto v : n.vs) {
            Cells cells;
            for (auto d : spec_.vals[v].dims)
                cells.box.push_back(inner[d]);
            scopes_.back().push_back(binding(v, Kind::Keep, std::move(cells)));
            mine.push_back(scopes_.back().back().get());
            bound_[v].push_back(mine.back());
            if (held) inherit(*mine.back(), rings_.at({&n, v}), *n.slide, *held);
        }
        auto fresh = inner;
        if (held) fresh[*n.slide].lo = *held;
        auto saved = std::exchange(fill_, &n.vs);
        exec(*n.kids[0], fresh);
        fill_ = saved;
        if (n.slide)
            for (auto b : mine)
                rings_.insert_or_assign({&n, b->v}, *b);
        for (auto b : mine)
            for (size_t c = 0; c != b->cells.size(); ++c)
                if (!complete(*b, c))
                    throw Violation{std::format("the producer of the `keep` of v{} leaves {} incomplete", b->v,
                                                show(b->cells.coord(c)))};
    }

    void carry(const Node& n, const Ranges& r) {
        for (auto v : n.vs) {
            const auto& val = spec_.vals[v];
            if (val.red.empty()) throw Violation{std::format("`carry` of v{}, which is not a reduction", v)};
            Cells cells;
            for (auto d : val.dims)
                cells.box.push_back(r[d]);
            size_t lanes = 1, axis = 0;
            bool tree_merge = false;
            for (auto s = splits_.rbegin(); s != splits_.rend() && lanes == 1; ++s)
                for (const auto& rule : *s)
                    if (rule.vs.empty() ? std::ranges::find(val.red, rule.r) != val.red.end()
                                        : std::ranges::find(rule.vs, v) != rule.vs.end())
                        lanes = rule.u, axis = rule.r, tree_merge = rule.tree_merge;
            scopes_.back().push_back(binding(v, Kind::Carry, std::move(cells), lanes, axis));
            scopes_.back().back()->tree_merge = tree_merge;
            if (lifted(v)) {
                u64 need = 1;
                for (auto d : val.red)
                    need *= u64(r[d].size());
                scopes_.back().back()->need = need;
            }
            bound_[v].push_back(scopes_.back().back().get());
        }
    }

    const Spec& spec_;
    const Facts& facts_;
    std::span<const u64> holes_;
    const std::vector<std::vector<double>>& ref_;
    const std::map<const Node*, size_t>& choice_;
    std::vector<std::vector<Binding*>> bound_;
    std::vector<std::unique_ptr<Binding>> globals_;
    std::vector<std::vector<std::unique_ptr<Binding>>> scopes_;
    std::vector<std::vector<SplitRule>> splits_;
    std::vector<std::vector<LiftRule>> lifts_;
    std::vector<const Ranges*> steps_;
    std::map<std::pair<const Node*, size_t>, Binding> rings_;
    std::vector<std::pair<u64, u64>> par_;
    u64 regions_                     = 0;
    const std::vector<size_t>* fill_ = nullptr;
};

void eithers(const Node& n, std::vector<const Node*>& out) {
    if (n.kind == Sched_ctor::Either) out.push_back(&n);
    for (const auto& k : n.kids)
        eithers(*k, out);
}

} // namespace

std::vector<std::vector<double>> evaluate(const Spec& spec, MathSpec ms) {
    ScopedMathSpec guard(ms);
    std::vector<std::vector<double>> res;
    u64 seed = 0x9e3779b97f4a7c15;
    for (size_t v = 0; v != spec.vals.size(); ++v) {
        const auto& val = spec.vals[v];
        Cells cells;
        for (auto d : val.dims)
            cells.box.push_back({0, Int(spec.ext[d])});
        std::vector<double> out(cells.size());
        if (val.input) {
            for (auto& x : out) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                x    = double(seed >> 11) / double(1ull << 53) * 2 - 1;
                if (ms == MathSpec::Strict) x = double(float(x));
            }
            res.push_back(std::move(out));
            continue;
        }
        for (const auto& a : val.reads)
            if (a.v >= v) throw Violation{std::format("v{} reads v{}, which is not defined before it", v, a.v)};
        Cells red;
        for (auto d : val.red)
            red.box.push_back({0, Int(spec.ext[d])});
        for (size_t c = 0; c != cells.size(); ++c) {
            Point p(spec.ext.size(), 0);
            auto q = cells.coord(c);
            for (size_t i = 0; i != q.size(); ++i)
                p[val.dims[i]] = q[i];
            auto acc = val.red.empty() ? 0.0 : identity(val.comb);
            for (size_t k = 0; k != red.size(); ++k) {
                auto rq = red.coord(k);
                for (size_t i = 0; i != rq.size(); ++i)
                    p[val.red[i]] = rq[i];
                std::vector<double> r;
                for (const auto& a : val.reads) {
                    const auto& u = spec.vals[a.v];
                    size_t at     = 0;
                    bool in       = true;
                    for (size_t i = 0; i != a.idx.size(); ++i) {
                        auto x = index(a.idx[i], p) - (a.pad ? Int(a.off[i]) : 0);
                        auto e = Int(spec.ext[u.dims[i]]);
                        in &= x >= 0 && x < e;
                        if (!in && !a.pad)
                            throw Violation{std::format("the specification reads v{} out of bounds", a.v)};
                        at = at * size_t(e) + size_t(x);
                    }
                    r.push_back(in ? res[a.v][at] : 0.0);
                }
                auto x = val.fn ? call(val.fn, r) : apply(val.op, r);
                acc    = val.red.empty() ? x : combine(val.comb, acc, x);
            }
            out[c] = acc;
        }
        res.push_back(std::move(out));
    }
    return res;
}

namespace {

void agree(const Spec& spec, const std::vector<std::vector<double>>& ref, const std::vector<std::vector<double>>& got) {
    auto ms = active_math_spec();
    for (auto o : spec.outs) {
        double scale = 1;
        for (auto x : ref[o])
            if (std::isfinite(x)) scale = std::max(scale, std::abs(x));
        for (size_t c = 0; c != ref[o].size(); ++c)
            if (!math_spec_close(got[o][c], ref[o][c], 1e-9 * scale, ms))
                throw Violation{std::format("the loop program gives output v{} cell {} as {} where the specification "
                                            "gives {}",
                                            o, c, got[o][c], ref[o][c])};
    }
}

} // namespace

size_t replay(const Spec& spec, const Node& root, std::span<const u64> holes, MathSpec ms) {
    ScopedMathSpec guard(ms);
    auto ref = evaluate(spec, ms);
    std::vector<const Node*> es;
    eithers(root, es);
    if (es.size() > 12) throw Violation{"more than 12 `either`s"};
    Ranges full;
    for (auto e : spec.ext)
        full.push_back({0, Int(e)});
    size_t runs = 0;
    for (size_t mask = 0; mask != size_t(1) << es.size(); ++mask) {
        std::map<const Node*, size_t> choice;
        for (size_t i = 0; i != es.size(); ++i)
            choice[es[i]] = mask >> i & 1;
        auto f = facts(spec, root, &choice);
        Run run(spec, f, holes, ref, choice);
        run.root(root, full);
        run.check();
        agree(spec, ref, ir::run(spec, lower(spec, root, holes, choice), ref));
        ++runs;
    }
    return runs;
}

} // namespace mim::plug::sched::ir
