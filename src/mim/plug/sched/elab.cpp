#include "mim/plug/sched/elab.h"

#include <algorithm>
#include <format>
#include <numeric>

#include <salg/event.h>

namespace mim::plug::sched::ir {

using salg::foot::Affine;
using salg::foot::Box;
using salg::foot::Effect;

namespace {

void targets(const Node& n,
             const std::map<const Node*, size_t>* choice,
             std::vector<bool>& computed,
             std::vector<bool>& kept) {
    if (n.kind == Sched_ctor::Atom) computed[n.vs[0]] = true;
    if (n.kind == Sched_ctor::Keep && !n.pre)
        for (auto v : n.vs)
            kept[v] = true;
    if (n.kind == Sched_ctor::Either && choice) return targets(*n.kids[choice->at(&n)], choice, computed, kept);
    for (const auto& k : n.kids)
        targets(*k, choice, computed, kept);
}

Interval image(const Cut& c, const Ranges& ranges) {
    Affine f{1, ranges.size(), std::vector<Int>(ranges.size(), 0), {Int(c.shift)}};
    for (auto t : c.terms)
        f.a[t.d] += Int(t.c);
    return salg::foot::image_div(f, Box{ranges}, Int(c.den));
}

/// The cells of `v` that the `i`-th index of the access `a` reads over `ranges`.
Interval image(const Spec& spec, const Access& a, size_t i, const Ranges& ranges) {
    auto im = image(a.idx[i], ranges);
    if (!a.pad) return im;
    auto ext = Int(spec.ext[spec.vals[a.v].dims[i]]);
    Interval res{std::max<Int>(0, im.lo - Int(a.off[i])), std::min(ext, im.hi - Int(a.off[i]))};
    return res.empty() ? Interval{} : res;
}

Interval hull(Interval a, Interval b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}

/// The box of `v` that the readers below a scope need, gathered over the subtrees of the scope.
class Foot {
public:
    Foot(const Spec& spec, const Facts& facts, std::span<const u64> holes, size_t v)
        : spec_(spec)
        , facts_(facts)
        , holes_(holes)
        , v_(v)
        , box_(spec.vals[v].dims.size()) {}

    const std::vector<Interval>& box() const { return box_; }

    void block(std::span<const NodeP> kids, const Ranges& ranges, const std::vector<size_t>* fill) {
        for (size_t i = 0; i != kids.size(); ++i) {
            const auto& k = *kids[i];
            if (k.kind != Sched_ctor::Keep || k.pre) {
                node(k, ranges, fill);
                continue;
            }
            auto inner = keep_ranges(spec_, facts_, holes_, k, kids.subspan(i + 1), ranges);
            node(*k.kids[0], inner, &k.vs);
            if (std::ranges::find(k.vs, v_) != k.vs.end()) return;
        }
    }

    void node(const Node& n, const Ranges& ranges, const std::vector<size_t>* fill) {
        switch (n.kind) {
            case Sched_ctor::Atom: reads(n.vs[0], ranges); break;
            case Sched_ctor::Hole:
                if (fill)
                    for (auto w : *fill)
                        reads(w, ranges);
                break;
            case Sched_ctor::Block: block(n.kids, ranges, fill); break;
            case Sched_ctor::Keep:
                if (!n.pre) node(*n.kids[0], keep_ranges(spec_, facts_, holes_, n, {}, ranges), &n.vs);
                break;
            default:
                for (const auto& k : n.kids)
                    node(*k, ranges, fill);
        }
    }

    void reads(size_t w, const Ranges& ranges) {
        if (w == v_) {
            const auto& dims = spec_.vals[v_].dims;
            for (size_t i = 0; i != dims.size(); ++i)
                box_[i] = hull(box_[i], ranges[dims[i]]);
            return;
        }
        for (const auto& a : spec_.vals[w].reads) {
            const auto& u = spec_.vals[a.v];
            if (a.v == v_) {
                for (size_t i = 0; i != a.idx.size(); ++i)
                    box_[i] = hull(box_[i], image(spec_, a, i, ranges));
            } else if (facts_.inlined[a.v]) {
                auto inner = ranges;
                for (size_t i = 0; i != a.idx.size(); ++i)
                    inner[u.dims[i]] = image(spec_, a, i, ranges);
                reads(a.v, inner);
            }
        }
    }

private:
    const Spec& spec_;
    const Facts& facts_;
    std::span<const u64> holes_;
    size_t v_;
    std::vector<Interval> box_;
};

u64 hilbert(u64 n, u64 x, u64 y) {
    u64 d = 0;
    for (u64 s = n / 2; s > 0; s /= 2) {
        u64 rx = (x & s) > 0, ry = (y & s) > 0;
        d += s * s * ((3 * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) x = s - 1 - x, y = s - 1 - y;
            std::swap(x, y);
        }
    }
    return d;
}

} // namespace

Facts facts(const Spec& spec, const Node& root, const std::map<const Node*, size_t>* choice) {
    auto n = spec.vals.size();
    std::vector<bool> computed(n), kept(n);
    targets(root, choice, computed, kept);
    Facts f;
    for (size_t v = 0; v != n; ++v) {
        const auto& val = spec.vals[v];
        f.effect.push_back(val.input ? Effect::Read : val.red.empty() ? Effect::Write : Effect::Contribute);
        f.inlined.push_back(!val.input && val.red.empty() && !computed[v] && !kept[v]);
        u64 need = 1;
        for (auto d : val.red)
            need *= spec.ext[d];
        f.need.push_back(need);
    }
    return f;
}

u64 size_of(const Size& s, std::span<const u64> holes, Interval range) {
    auto hole = [&](u64 h) {
        if (h >= holes.size()) throw Violation{std::format("hole `?{}` has no value", h)};
        return holes[h];
    };
    u64 n = s.kind == Size_ctor::Lit  ? s.n
          : s.kind == Size_ctor::Hole ? hole(s.h)
          : s.kind == Size_ctor::Mul  ? s.n * hole(s.h)
                                      : u64(std::max<Int>(1, range.size()));
    if (n == 0) throw Violation{"a tile size is 0"};
    return n;
}

std::vector<Ranges> tiles_of(const Node& over, const Ranges& ranges, std::span<const u64> holes) {
    std::vector<std::vector<Interval>> per;
    for (const auto& t : over.tiles) {
        auto r  = ranges[t.d];
        auto ts = Int(size_of(t.ts, holes, r));
        std::vector<Interval> segs;
        for (Int lo = r.lo; lo < r.hi; lo += ts)
            segs.push_back({lo, std::min(lo + ts, r.hi)});
        per.push_back(std::move(segs));
    }
    std::vector<std::vector<size_t>> ids{{}};
    for (const auto& segs : per) {
        std::vector<std::vector<size_t>> next;
        for (const auto& id : ids)
            for (size_t i = 0; i != segs.size(); ++i)
                next.push_back(id), next.back().push_back(i);
        ids = std::move(next);
    }
    if (over.order == Order_ctor::Swizzle) {
        auto e = std::ranges::find(over.tiles, over.order_d, &Tile::d) - over.tiles.begin();
        auto g = size_of(over.group, holes, {0, 1});
        std::ranges::stable_sort(ids, {}, [&](const std::vector<size_t>& id) {
            if (size_t(e) >= id.size()) return id;
            std::vector<size_t> key{id[e] / g};
            for (size_t i = 0; i != id.size(); ++i)
                if (i != size_t(e)) key.push_back(id[i]);
            key.push_back(id[e] % g);
            return key;
        });
    } else if (over.order == Order_ctor::Hilbert && per.size() == 2) {
        u64 n = std::bit_ceil(std::max(per[0].size(), per[1].size()));
        std::ranges::stable_sort(ids, {}, [&](const std::vector<size_t>& id) { return hilbert(n, id[0], id[1]); });
    }
    std::vector<Ranges> res;
    for (const auto& id : ids) {
        auto r = ranges;
        for (size_t i = 0; i != id.size(); ++i)
            r[over.tiles[i].d] = per[i][id[i]];
        res.push_back(std::move(r));
    }
    return res;
}

std::vector<Ranges> segments_of(const Node& peel, const Ranges& ranges) {
    std::vector<Int> cuts;
    for (const auto& c : peel.cuts) {
        Int num = Int(c.shift);
        for (auto t : c.terms)
            num += Int(t.c) * ranges[t.d].lo;
        cuts.push_back(num / Int(c.den));
    }
    std::vector<Ranges> res;
    for (auto seg : salg::foot::peel(ranges[peel.axis], cuts)) {
        auto r       = ranges;
        r[peel.axis] = seg;
        res.push_back(std::move(r));
    }
    return res;
}

Ranges keep_ranges(const Spec& spec,
                   const Facts& facts,
                   std::span<const u64> holes,
                   const Node& keep,
                   std::span<const NodeP> rest,
                   const Ranges& ranges) {
    auto res = ranges;
    std::vector<bool> set(ranges.size());
    for (auto v : keep.vs) {
        const auto& val = spec.vals[v];
        Foot foot(spec, facts, holes, v);
        foot.block(rest, ranges, nullptr);
        auto box = foot.box();
        if (std::ranges::find(spec.outs, v) != spec.outs.end())
            for (size_t i = 0; i != box.size(); ++i)
                box[i] = hull(box[i], ranges[val.dims[i]]);
        for (size_t i = 0; i != box.size(); ++i) {
            auto d = val.dims[i];
            res[d] = set[d] ? hull(res[d], box[i]) : box[i];
            set[d] = true;
        }
        for (auto d : val.red)
            res[d] = {0, Int(spec.ext[d])};
    }
    return res;
}

namespace {

/// Walks the first tile of every `Over` and records when each `Keep` of one storage level is allocated and released.
class Lifetimes {
public:
    Lifetimes(const Spec& spec, const Facts& facts, std::span<const u64> holes, u64 mem)
        : spec_(spec)
        , facts_(facts)
        , holes_(holes)
        , mem_(mem) {}

    u64 peak() const {
        u64 best = 0;
        for (salg::event::Id e = 0; e != g_.size(); ++e) {
            u64 sum = 0;
            for (size_t i = 0; i != lives_.size(); ++i) {
                const auto& l = lives_[i];
                bool started  = l.from == e || g_.happens_before(l.from, e);
                bool ended    = std::ranges::any_of(l.until, [&](auto u) { return u == e || g_.happens_before(u, e); });
                if (started && !ended) sum += bytes_[i];
            }
            best = std::max(best, sum);
        }
        return best;
    }

    void block(std::span<const NodeP> kids, const Ranges& ranges) {
        std::vector<size_t> mine;
        for (size_t i = 0; i != kids.size(); ++i) {
            const auto& k = *kids[i];
            if (k.kind != Sched_ctor::Keep || k.pre) {
                node(k, ranges);
                continue;
            }
            auto inner = keep_ranges(spec_, facts_, holes_, k, kids.subspan(i + 1), ranges);
            if (k.mem == mem_) {
                u64 bytes = 0;
                for (auto v : k.vs) {
                    u64 cells = 1;
                    for (auto d : spec_.vals[v].dims)
                        cells *= u64(inner[d].size());
                    bytes += 4 * cells;
                }
                mine.push_back(lives_.size());
                lives_.push_back({event(), {}});
                bytes_.push_back(bytes);
            }
            node(*k.kids[0], inner);
        }
        auto end = event();
        for (auto i : mine)
            lives_[i].until.push_back(end);
    }

    void node(const Node& n, const Ranges& ranges) {
        switch (n.kind) {
            case Sched_ctor::Block: block(n.kids, ranges); break;
            case Sched_ctor::Over: {
                auto tiles = tiles_of(n, ranges, holes_);
                if (!tiles.empty()) node(*n.kids[0], tiles.front());
                break;
            }
            case Sched_ctor::Peel: {
                auto segs = segments_of(n, ranges);
                if (!segs.empty()) node(*n.kids[0], segs.front());
                break;
            }
            case Sched_ctor::Keep:
                if (!n.pre) node(*n.kids[0], keep_ranges(spec_, facts_, holes_, n, {}, ranges));
                break;
            default:
                for (const auto& k : n.kids)
                    node(*k, ranges);
                event();
        }
    }

private:
    salg::event::Id event() {
        auto id = g_.add({});
        if (id > 0) g_.order(id - 1, id);
        return id;
    }

    const Spec& spec_;
    const Facts& facts_;
    std::span<const u64> holes_;
    u64 mem_;
    salg::event::Graph g_;
    std::vector<salg::event::Live> lives_;
    std::vector<u64> bytes_;
};

} // namespace

u64 peak(const Spec& spec, const Facts& facts, const Node& root, std::span<const u64> holes, u64 mem) {
    Lifetimes l(spec, facts, holes, mem);
    Ranges full;
    for (auto e : spec.ext)
        full.push_back({0, Int(e)});
    l.node(root, full);
    return l.peak();
}

} // namespace mim::plug::sched::ir
