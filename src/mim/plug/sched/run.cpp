#include "mim/plug/sched/run.h"

#include <cmath>

#include <format>
#include <limits>
#include <map>
#include <memory>

namespace mim::plug::sched::ir {

namespace {

using Point = std::vector<Int>;

double apply(u64 op, const std::vector<double>& r) {
    auto x = [&](size_t i) {
        if (i >= r.size()) throw Violation{std::format("operator {} reads more operands than the value has", op)};
        return r[i];
    };
    switch (op) {
        case 0: return x(0);
        case 1: return x(0) * x(1);
        case 2: return x(0) + x(1);
        case 3: return std::max(x(0), 0.0);
        case 4: {
            auto v = x(0) + x(1);
            return 0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        }
        case 5: return std::exp(x(0) - x(1));
        case 6: return x(0) / x(1);
        case 7: return std::max(x(0) * x(1) + x(2), 0.0);
        case 8: return x(0) - x(1);
        case 9: return std::max(x(0) + x(1), 0.0);
        case 10: return x(0) * x(1) + x(2);
        case 11: return (x(0) - x(1)) * (x(0) - x(1));
        case 12: return 1 / std::sqrt(x(0) * x(0) + 1e-5);
        case 13: return (x(0) - x(1)) * x(2);
        default: throw Violation{std::format("unknown operator {}", op)};
    }
}

double identity(u64 comb) { return comb == 1 ? -std::numeric_limits<double>::infinity() : 0.0; }
double combine(u64 comb, double a, double b) { return comb == 1 ? std::max(a, b) : a + b; }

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
    size_t epoch = 0;
    std::vector<double> val;
    std::vector<u64> cnt, owner;
    std::vector<char> done;
};

struct SplitRule {
    std::vector<size_t> vs;
    size_t r;
    u64 u;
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
            case Sched_ctor::Split: splits_.back().push_back({n.vs, n.axis, size_of(n.u, holes_, {0, 1})}); break;
            case Sched_ctor::Atom: atom(n.vs[0], r); break;
            case Sched_ctor::Either: exec(*n.kids[choice_.at(&n)], r); break;
            case Sched_ctor::Hole:
                if (!fill_)
                    throw Violation{"a `Hole` outside the producer of a `keep` is left for the search; give `replay` a "
                                    "complete schedule"};
                for (auto w : *fill_)
                    atom(w, r);
                break;
            case Sched_ctor::Lift: throw Violation{"`lift` is executed from P2 on"};
            case Sched_ctor::Pipeline: throw Violation{"`pipeline` is executed from P4 on"};
            default: throw Violation{"unknown schedule constructor"};
        }
    }

    void check() const {
        for (auto o : spec_.outs) {
            const auto& b = *globals_[global_index(o)];
            double scale  = 1;
            for (auto x : ref_[o])
                scale = std::max(scale, std::abs(x));
            for (size_t c = 0; c != b.cells.size(); ++c) {
                if (!complete(b, c))
                    throw Violation{std::format("output v{} at {} is never completed", o, show(b.cells.coord(c)))};
                auto got = value(b, c), want = ref_[o][c];
                if (!(std::abs(got - want) <= 1e-9 * scale))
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
        return spec_.vals[b.v].red.empty() ? b.done[c] != 0 : b.cnt[c] == facts_.need[b.v];
    }

    double value(const Binding& b, size_t c) const {
        if (spec_.vals[b.v].red.empty()) return b.val[c];
        auto comb = spec_.vals[b.v].comb;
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
        if (b.cnt[c] > facts_.need[b.v])
            throw Violation{std::format("v{} at {} receives a contribution twice", b.v, show(q))};
    }

    double read(size_t u, const Point& q) {
        const auto& val = spec_.vals[u];
        if (val.input && bound_[u].empty()) return input(u, q);
        const auto& b = *bound_[u].back();
        if (!b.cells.contains(q))
            throw Violation{std::format("v{} is read at {} outside the box its `{}` holds", u, show(q), name(b.kind))};
        auto c = b.cells.at(q);
        if (complete(b, c)) return value(b, c);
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

    double eval(size_t w, const Point& p) {
        std::vector<double> r;
        for (const auto& a : spec_.vals[w].reads) {
            Point q;
            for (const auto& c : a.idx)
                q.push_back(index(c, p));
            r.push_back(read(a.v, q));
        }
        return apply(spec_.vals[w].op, r);
    }

    void atom(size_t w, const Ranges& r) {
        const auto& val = spec_.vals[w];
        if (val.input && bound_[w].empty())
            throw Violation{std::format("an `atom` copies the input v{} where no `keep` holds it", w)};
        auto axes = val.dims;
        axes.insert(axes.end(), val.red.begin(), val.red.end());
        for (auto d : axes)
            if (r[d].empty()) return;
        auto& b = *bound_[w].back();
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
            auto x = val.input ? input(w, q) : eval(w, p);
            if (val.red.empty()) {
                stamp(b, c, q);
                b.val[c]  = x;
                b.done[c] = 1;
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
        if (!n.par) {
            for (const auto& t : tiles)
                exec(*n.kids[0], t);
            return;
        }
        auto region = ++regions_;
        for (size_t i = tiles.size(); i-- > 0;) {
            par_.emplace_back(region, i);
            exec(*n.kids[0], tiles[i]);
            par_.pop_back();
        }
    }

    void open() {
        scopes_.emplace_back();
        splits_.emplace_back();
    }

    void close() {
        auto& scope = scopes_.back();
        for (auto it = scope.rbegin(); it != scope.rend(); ++it) {
            auto& b = **it;
            bound_[b.v].pop_back();
            if (bound_[b.v].empty()) continue;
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
    }

    void block(std::span<const NodeP> kids, const Ranges& r) {
        open();
        for (size_t i = 0; i != kids.size(); ++i)
            if (kids[i]->kind == Sched_ctor::Keep)
                keep(*kids[i], kids.subspan(i + 1), r);
            else
                exec(*kids[i], r);
        close();
    }

    void keep(const Node& n, std::span<const NodeP> rest, const Ranges& r) {
        if (n.pre) {
            for (auto v : n.vs)
                if (!spec_.vals[v].input)
                    throw Violation{std::format("`prepacked` holds v{}, which is not an input", v)};
            return;
        }
        auto inner = keep_ranges(spec_, facts_, holes_, n, rest, r);
        std::vector<Binding*> mine;
        for (auto v : n.vs) {
            Cells cells;
            for (auto d : spec_.vals[v].dims)
                cells.box.push_back(inner[d]);
            scopes_.back().push_back(binding(v, Kind::Keep, std::move(cells)));
            mine.push_back(scopes_.back().back().get());
            bound_[v].push_back(mine.back());
        }
        auto saved = std::exchange(fill_, &n.vs);
        exec(*n.kids[0], inner);
        fill_ = saved;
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
            for (auto s = splits_.rbegin(); s != splits_.rend() && lanes == 1; ++s)
                for (const auto& rule : *s)
                    if (rule.vs.empty() ? std::ranges::find(val.red, rule.r) != val.red.end()
                                        : std::ranges::find(rule.vs, v) != rule.vs.end())
                        lanes = rule.u, axis = rule.r;
            scopes_.back().push_back(binding(v, Kind::Carry, std::move(cells), lanes, axis));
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

std::vector<std::vector<double>> evaluate(const Spec& spec) {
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
                    for (size_t i = 0; i != a.idx.size(); ++i) {
                        auto x = index(a.idx[i], p);
                        auto e = Int(spec.ext[u.dims[i]]);
                        if (x < 0 || x >= e)
                            throw Violation{std::format("the specification reads v{} out of bounds", a.v)};
                        at = at * size_t(e) + size_t(x);
                    }
                    r.push_back(res[a.v][at]);
                }
                auto x = apply(val.op, r);
                acc    = val.red.empty() ? x : combine(val.comb, acc, x);
            }
            out[c] = acc;
        }
        res.push_back(std::move(out));
    }
    return res;
}

size_t replay(const Spec& spec, const Node& root, std::span<const u64> holes) {
    auto ref = evaluate(spec);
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
        ++runs;
    }
    return runs;
}

} // namespace mim::plug::sched::ir
