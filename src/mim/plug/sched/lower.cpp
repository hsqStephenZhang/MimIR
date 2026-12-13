#include <cmath>

#include <format>
#include <limits>
#include <numeric>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"

namespace mim::plug::sched::ir {

namespace {

Ex mk(ExK k, Int c, Ex a = {}, Ex b = {}) { return std::make_shared<ExNode>(ExNode{k, c, std::move(a), std::move(b)}); }
Ex cst(Int c) { return mk(ExK::Const, c); }
Ex var(size_t i) { return mk(ExK::Var, Int(i)); }
bool is_cst(const Ex& e) { return e->k == ExK::Const; }

bool same(const Ex& a, const Ex& b) {
    if (a == b) return true;
    if (!a || !b) return false;
    return a->k == b->k && a->c == b->c && same(a->a, b->a) && same(a->b, b->b);
}

Ex add(Ex a, Ex b) {
    if (is_cst(a)) std::swap(a, b);
    if (is_cst(a)) return cst(a->c + b->c);
    if (is_cst(b)) {
        if (b->c == 0) return a;
        if (a->k == ExK::Add && is_cst(a->b)) return add(a->a, cst(a->b->c + b->c));
    }
    return mk(ExK::Add, 0, a, b);
}

std::pair<Ex, Int> base(const Ex& e) {
    if (e->k == ExK::Add && is_cst(e->b)) return {e->a, e->b->c};
    if (is_cst(e)) return {nullptr, e->c};
    return {e, 0};
}

Ex sub(Ex a, Ex b) {
    if (is_cst(b)) return add(a, cst(-b->c));
    auto [x, c] = base(a);
    auto [y, d] = base(b);
    if (x && y && same(x, y)) return cst(c - d);
    return mk(ExK::Sub, 0, a, b);
}

Ex mul(Ex a, Int c) {
    if (c == 1) return a;
    if (c == 0) return cst(0);
    if (is_cst(a)) return cst(a->c * c);
    return mk(ExK::Mul, c, a);
}

Int floor_div(Int a, Int c) { return a >= 0 ? a / c : -((-a + c - 1) / c); }

Ex div(Ex a, Int c) {
    if (c == 1) return a;
    if (is_cst(a)) return cst(floor_div(a->c, c));
    return mk(ExK::Div, c, a);
}

Ex mod(Ex a, Int c) {
    if (c == 1) return cst(0);
    if (is_cst(a)) return cst(a->c - floor_div(a->c, c) * c);
    return mk(ExK::Mod, c, a);
}

Ex min(Ex a, Ex b) {
    if (same(a, b)) return a;
    if (is_cst(a) && is_cst(b)) return cst(std::min(a->c, b->c));
    return mk(ExK::Min, 0, a, b);
}

Ex max(Ex a, Ex b) {
    if (same(a, b)) return a;
    if (is_cst(a) && is_cst(b)) return cst(std::max(a->c, b->c));
    return mk(ExK::Max, 0, a, b);
}

Ex bxor(Ex a, Ex b) {
    if (is_cst(a)) std::swap(a, b);
    if (is_cst(a)) return cst(a->c ^ b->c);
    if (is_cst(b) && b->c == 0) return a;
    return mk(ExK::Xor, 0, a, b);
}

Sc load(size_t buf, Ex idx) {
    auto s = std::make_shared<ScNode>();
    s->k   = ScK::Load;
    s->buf = buf;
    s->idx = std::move(idx);
    return s;
}

Sc op(ScK k, u64 op, std::vector<Sc> args) {
    auto s  = std::make_shared<ScNode>();
    s->k    = k;
    s->op   = op;
    s->args = std::move(args);
    return s;
}

Sc count(Ex n) {
    auto s = std::make_shared<ScNode>();
    s->k   = ScK::Count;
    s->idx = std::move(n);
    return s;
}

Sc guard(Ex idx, u64 ext, Sc x) {
    auto s  = std::make_shared<ScNode>();
    s->k    = ScK::Guard;
    s->op   = ext;
    s->idx  = std::move(idx);
    s->args = {std::move(x)};
    return s;
}

/// A symbolic range `[lo, hi)` of at most `cap` points within `bound`; `size` is its number of points where that is
/// static.
struct SR {
    Ex lo, hi;
    Int cap = 0;
    std::optional<Int> size;
    Interval bound;
    /// When `size` is dynamic, if present, every runtime slice length `hi - lo` is either `cap` or `*tail`.
    std::optional<Int> tail = std::nullopt;
    /// Guaranteed divisor of `lo` (`0` means `lo == 0`, divisible by every positive integer).
    Int align = 1;
};
using SRs = std::vector<SR>;

SR whole(Int n) { return {cst(0), cst(n), n, n, {0, n}, std::nullopt, 0}; }

SR hull(const SR& a, const SR& b) {
    if (same(a.lo, b.lo) && same(a.hi, b.hi)) return a;
    Interval bound{std::min(a.bound.lo, b.bound.lo), std::max(a.bound.hi, b.bound.hi)};
    return {min(a.lo, b.lo), max(a.hi, b.hi),           bound.size(), std::nullopt, bound,
            std::nullopt,    std::gcd(a.align, b.align)};
}

SR image(const Cut& c, const SRs& r) {
    Ex lo = cst(Int(c.shift)), hi = cst(Int(c.shift));
    Int cap = 0, blo = Int(c.shift), bhi = Int(c.shift), size = 0;
    Int al     = std::abs(Int(c.shift));
    bool known = true;
    for (auto t : c.terms) {
        const auto& x = r[t.d];
        auto k        = Int(t.c);
        lo            = add(lo, mul(x.lo, k));
        hi            = add(hi, mul(sub(x.hi, cst(1)), k));
        cap += k * std::max<Int>(0, x.cap - 1);
        blo += k * x.bound.lo;
        bhi += k * (x.bound.hi - 1);
        al = std::gcd(al, std::abs(k) * x.align);
        if (x.size)
            size += k * (*x.size - 1);
        else
            known = false;
    }
    auto den = Int(c.den);
    Interval bound{floor_div(blo, den), floor_div(bhi, den) + 1};
    SR res{
        div(lo, den), add(div(hi, den), cst(1)), std::min(cap / den + 1 + (den > 1), bound.size()), std::nullopt, bound,
        std::nullopt, den == 1 ? al : 1};
    if (known && den == 1) res.size = size + 1;
    return res;
}

SR image(const Spec& spec, const Access& a, size_t i, const SRs& r) {
    auto im = image(a.idx[i], r);
    if (!a.pad) return im;
    auto ext = Int(spec.ext[spec.vals[a.v].dims[i]]), off = Int(a.off[i]);
    Interval bound{std::max<Int>(0, im.bound.lo - off), std::min(ext, im.bound.hi - off)};
    if (bound.empty()) bound = {0, 0};
    SR res{max(cst(0), sub(im.lo, cst(off))),
           min(cst(ext), sub(im.hi, cst(off))),
           std::min(im.cap, bound.size()),
           std::nullopt,
           bound,
           std::nullopt,
           std::gcd(im.align, std::abs(off))};
    if (im.bound.lo - off >= 0 && im.bound.hi - off <= ext) res.size = im.size;
    return res;
}

enum class Kind { Global, Keep, Carry };

/// Distributed register ownership layout of a `Bind` (tile partitioning, loop axis order, and collective fragment).
struct OwnerLayout {
    u64 at = 0, units = 0;
    std::vector<Int> part, part_in, part_out;
    std::vector<size_t> part_order;
    std::vector<Int> frag_p, frag_g, frag_in, frag_ex;
    Int own = 0, execs = 0, repl = 1;

    bool empty() const { return part.empty(); }
    bool same_owner(const OwnerLayout& o) const {
        return at == o.at && units == o.units && part == o.part && part_order == o.part_order
            && frag_p == o.frag_p && frag_g == o.frag_g && repl == o.repl;
    }
};

struct Bind {
    size_t v;
    Kind kind;
    SRs box;
    std::vector<Int> stride;
    Int cells    = 1;
    size_t buf   = 0;
    size_t lanes = 1, lane_axis = 0;
    mutable bool written  = false;
    bool rescaled         = false;
    std::optional<size_t> ring;
    Int ring_cap  = 1;
    bool raw      = false;
    bool centered = false;
    size_t sum    = 0;
    std::optional<size_t> cnt_buf;
    Ex count;
    /// The axis stored as panels of `panel_w`, the offset within a panel innermost; the other axes hold `panel_rest`
    /// cells.
    std::optional<size_t> panel;
    Int panel_w = 1, panel_rest = 1;
    /// The axis stored innermost as `comb_n` panels of `comb_w` with the offset within a panel major.
    std::optional<size_t> comb;
    Int comb_w = 1, comb_n = 1;
    /// Bank-conflict-free 16B-granule XOR swizzle for row-major 2D+ tiles (`idx ^ (((idx >> (swiz_shift + 3)) & ((1 << swiz_bits) - 1)) << 3)`).
    int swiz_bits = 0, swiz_shift = 0;
    /// Distributed register ownership layout, if the buffer is dealt out among parallel executors.
    OwnerLayout owner;
    /// Axis storage order from outermost to innermost for plain/carry layouts.
    std::vector<size_t> order;
    /// Non-negative expression that is 0 on the first outer sequential reduction slice and > 0 on subsequent slices.
    Ex first_red;
};

/// The storage of a ring, which every lowering of its `keep` within one allocation scope shares.
struct Ring {
    const std::vector<size_t>* scope;
    size_t buf;
    std::vector<Int> cap, stride;
    Int cells;
};

/// The tile loop around a statement: its axis, its tile size and where it starts.
struct Step {
    size_t d;
    Int ts;
    Ex lo;
    bool par;
    u64 at = 0, units = 0;
};

struct SplitRule {
    std::vector<size_t> vs;
    size_t r;
    u64 u;
};

struct LiftRule {
    std::vector<size_t> vs;
    u64 law;
};

class Lower {
public:
    Lower(const Spec& spec,
          const Facts& facts,
          std::span<const u64> holes,
          const std::map<const Node*, size_t>& choice,
          Int target_lanes,
          bool collapse_par)
        : spec_(spec)
        , facts_(facts)
        , holes_(holes)
        , choice_(choice)
        , target_lanes_(std::max<Int>(1, target_lanes))
        , collapse_par_(collapse_par)
        , bound_(spec.vals.size())
        , param_(spec.vals.size()) {}

    Prog go(const Node& root) {
        root_ = &root;
        blocks_.emplace_back();
        out_.push_back(&prog_.body);
        alloc_.push_back(&prog_.allocs);
        SRs full;
        for (auto e : spec_.ext)
            full.push_back(whole(Int(e)));
        // `exec` takes the parameters as the first buffers.
        for (size_t v = 0; v != spec_.vals.size(); ++v) {
            const auto& val = spec_.vals[v];
            Int cells       = 1;
            for (auto d : val.dims)
                cells *= Int(spec_.ext[d]);
            if (val.input || std::ranges::find(spec_.outs, v) != spec_.outs.end()) {
                param_[v] = prog_.bufs.size();
                prog_.bufs.push_back({cells, v});
                touched_.push_back(true);
                first_overwrites_.push_back(false);
                overwritten_.push_back(false);
                has_raw_acc_.push_back(false);
            }
        }
        for (size_t v = 0; v != spec_.vals.size(); ++v) {
            const auto& val = spec_.vals[v];
            if (val.input || facts_.inlined[v]) continue;
            SRs box;
            for (auto d : val.dims)
                box.push_back(full[d]);
            globals_.push_back(bind(v, Kind::Global, std::move(box), 1, 0));
            bound_[v].push_back(globals_.back().get());
            if (!val.red.empty()) init(*globals_.back());
        }
        open();
        exec(root, full);
        close();
        std::erase_if(prog_.allocs, [&](size_t b) { return !touched_[b]; });
        std::vector<bool> plain(prog_.bufs.size(), true);
        mark(prog_.body, plain);
        std::erase_if(prog_.body, [&](const Stmt& s) {
            return s.k == StK::Init
                && (!touched_[s.buf] || plain[s.buf] || (first_overwrites_[s.buf] && !has_raw_acc_[s.buf]));
        });
        prog_.vars = vars_;
        return std::move(prog_);
    }

private:
    void emit(Stmt s) { out_.back()->push_back(std::move(s)); }

    /// Clears `plain` for every buffer that `ss` does more to than store to it.
    static void mark(const std::vector<Stmt>& ss, std::vector<bool>& plain) {
        for (const auto& s : ss) {
            if (s.k == StK::Store && s.acc) plain[s.buf] = false;
            if (s.k == StK::Store) unmark(s.val, plain);
            mark(s.body, plain);
        }
    }

    static void unmark(const Sc& sc, std::vector<bool>& plain) {
        if (!sc) return;
        if (sc->k == ScK::Load) plain[sc->buf] = false;
        for (const auto& a : sc->args)
            unmark(a, plain);
    }

    static bool reads_or_acc(size_t buf, std::span<const Stmt> ss) {
        for (const auto& s : ss) {
            if (s.k == StK::Store && ((s.acc && s.buf == buf) || reads_sc_buf(s.val, buf))) return true;
            if (reads_or_acc(buf, s.body)) return true;
        }
        return false;
    }

    static bool reads_sc_buf(const Sc& sc, size_t buf) {
        if (!sc) return false;
        if (sc->k == ScK::Load && sc->buf == buf) return true;
        for (const auto& a : sc->args)
            if (reads_sc_buf(a, buf)) return true;
        return false;
    }

    size_t scratch(Int cells) {
        prog_.bufs.push_back({std::max<Int>(1, cells), std::nullopt});
        touched_.push_back(false);
        first_overwrites_.push_back(false);
        overwritten_.push_back(false);
        has_raw_acc_.push_back(false);
        alloc_.back()->push_back(prog_.bufs.size() - 1);
        return prog_.bufs.size() - 1;
    }

    std::unique_ptr<Bind>
    bind(size_t v, Kind kind, SRs box, size_t lanes, size_t lane_axis, std::optional<u64> lay = {},
         const Node* dealt = nullptr, std::span<const std::pair<Int, Int>> frag = {}, Int repl = 1,
         const Bind* inherit_owner = nullptr) {
        auto b = std::make_unique<Bind>();
        if (inherit_owner) {
            b->owner                 = inherit_owner->owner;
            b->v                     = v;
            b->kind                  = kind;
            b->lanes                 = lanes;
            b->stride.assign(box.size(), 1);
            b->cells                 = inherit_owner->cells;
            b->box                   = std::move(box);
            b->buf                   = scratch(b->cells);
            prog_.bufs[b->buf].own   = b->owner.own;
            prog_.bufs[b->buf].execs = b->owner.execs;
            prog_.bufs[b->buf].repl  = b->owner.repl;
            return b;
        }
        if (dealt) {
            auto n   = box.size();
            auto& ow = b->owner;
            ow.part.assign(n, 0);
            for (size_t i = 0; i != n; ++i) {
                ow.part[i] = *box[i].size;
                for (const auto& t : dealt->tiles)
                    if (t.d == spec_.vals[v].dims[i] && t.ts.kind == Size_ctor::Lit)
                        ow.part[i] = Int(size_of(t.ts, holes_, {0, 1}));
                if (!frag.empty()) {
                    if (ow.part[i] % frag[i].first != 0)
                        throw Violation{
                            std::format("a tile of {} cells is no multiple of its atom's {}", ow.part[i], frag[i].first)};
                    ow.frag_p.push_back(frag[i].first);
                    ow.frag_g.push_back(frag[i].second);
                }
            }
            // Record distributed loop axis order directly from `dealt->tiles` so consumers, merges, and flushes
            // reproduce the exact executor-to-tile mapping of the producer.
            const auto& dims = spec_.vals[v].dims;
            for (const auto& t : dealt->tiles)
                for (size_t j = 0; j != n; ++j)
                    if (t.d == dims[j] && *box[j].size != ow.part[j]
                        && std::ranges::find(ow.part_order, j) == ow.part_order.end())
                        ow.part_order.push_back(j);
            for (size_t j = 0; j != n; ++j)
                if (std::ranges::find(ow.part_order, j) == ow.part_order.end()) ow.part_order.push_back(j);
            if (ow.part_order.size() != n) throw Violation{"ambiguous distributed axis order"};

            if (!frag.empty()) {
                Int own = 1, execs = repl, tiles = 1;
                ow.repl = repl;
                ow.frag_in.assign(n, 1);
                ow.frag_ex.assign(n, 1);
                ow.part_out.assign(n, 1);
                for (size_t i = n; i-- != 0;) {
                    ow.frag_in[i]  = own;
                    ow.frag_ex[i]  = execs;
                    ow.part_out[i] = tiles;
                    own *= ow.part[i] / ow.frag_p[i] * ow.frag_g[i];
                    execs *= ow.frag_p[i] / ow.frag_g[i];
                    tiles *= *box[i].size / ow.part[i];
                }
                for (size_t i = 0; i != n; ++i)
                    ow.frag_ex[i] *= own, ow.part_out[i] *= own * execs;
                ow.own   = own;
                ow.execs = execs;
                b->cells = own * execs * tiles;
            } else {
                Int own = 1, tiles = 1;
                ow.part_in.assign(n, 1);
                ow.part_out.assign(n, 1);
                for (size_t i = n; i-- != 0;) {
                    ow.part_in[i]  = own;
                    ow.part_out[i] = tiles;
                    own *= ow.part[i];
                    tiles *= *box[i].size / ow.part[i];
                }
                for (auto& o : ow.part_out)
                    o *= own;
                ow.own   = own;
                ow.execs = 0;
                b->cells = own * tiles;
            }
            ow.at                    = dealt->at;
            ow.units                 = dealt->at_n;
            b->v                     = v;
            b->kind                  = kind;
            b->lanes                 = lanes;
            b->stride.assign(n, 1);
            b->box                   = std::move(box);
            b->buf                   = scratch(b->cells);
            prog_.bufs[b->buf].own   = ow.own;
            prog_.bufs[b->buf].execs = ow.execs;
            prog_.bufs[b->buf].repl  = ow.repl;
            return b;
        }
        b->v         = v;
        b->kind      = kind;
        b->lanes     = lanes;
        b->lane_axis = lane_axis;
        b->stride.assign(box.size(), 1);
        constexpr u64 Comb    = u64(1) << 20;
        constexpr u64 Swizzle = u64(1) << 21;
        if (lay && *lay == Swizzle) {
            if (box.size() >= 2) {
                auto cols = u64(std::max<Int>(1, box.back().cap));
                if (cols >= 16 && std::has_single_bit(cols)) {
                    int logC      = std::countr_zero(cols);
                    b->swiz_bits  = std::min(3, logC - 3);
                    b->swiz_shift = std::max(3, logC - 3);
                }
            }
        } else if (lay && *lay > Comb && (*lay - Comb - 1) % 8 < box.size()) {
            auto w = Int((*lay - Comb - 1) / 8);
            if (w > 1 && (w & (w - 1)) == 0) {
                b->comb   = (*lay - Comb - 1) % 8;
                b->comb_w = w;
                b->comb_n = (std::max<Int>(1, box[*b->comb].cap) + w - 1) / w;
                b->cells  = b->comb_n * w;
            }
        } else if (lay && *lay != 0 && (*lay - 1) % 8 < box.size() && (*lay - 1) / 8 > 1) {
            b->panel   = (*lay - 1) % 8;
            b->panel_w = Int((*lay - 1) / 8);
        }
        b->order.resize(box.size());
        std::iota(b->order.begin(), b->order.end(), size_t(0));
        // Keep the last axis contiguous when SIMD-wide; otherwise move the last SIMD-wide (or widest) axis innermost
        // so carry storage and micro-kernel loop order align without fighting row-major inputs.
        if (kind == Kind::Carry && !b->panel && !b->comb && box.size() > 1) {
            size_t pick = box.size() - 1;
            if (box[pick].cap < target_lanes_) {
                std::optional<size_t> wide;
                for (size_t i = box.size(); i-- != 0;)
                    if (box[i].cap >= target_lanes_) {
                        wide = i;
                        break;
                    }
                if (wide) {
                    pick = *wide;
                } else {
                    for (size_t i = 0; i != box.size(); ++i)
                        if (box[i].cap > box[pick].cap) pick = i;
                }
            }
            if (pick + 1 != box.size()) {
                b->order.erase(b->order.begin() + ptrdiff_t(pick));
                b->order.push_back(pick);
            }
        }
        if (b->panel && box.size() > 2) {
            // For multi-axis panel buffers (e.g. grouped GEMM `[K, G, C]` with `panel(C, 64)`), place axes that are
            // reduction axes of any consumer innermost right outside the panel so the inner reduction loop streams
            // sequentially (`stride = panel_w`) instead of striding across outer group axes (avoiding 4 KiB L1d
            // conflict misses).
            const auto& dims = spec_.vals[v].dims;
            auto is_red_dim  = [&](size_t i) {
                if (b->panel == i) return false;
                auto d = dims[i];
                for (const auto& cv : spec_.vals)
                    if (std::ranges::find(cv.red, d) != cv.red.end()) return true;
                return false;
            };
            std::stable_partition(b->order.begin(), b->order.end(), [&](size_t i) { return !is_red_dim(i); });
        }
        for (auto i : b->order | std::views::reverse) {
            if (b->panel == i || b->comb == i) continue;
            b->stride[i] = b->cells * b->panel_w;
            b->cells *= std::max<Int>(1, box[i].cap);
        }
        if (b->panel) {
            b->panel_rest = b->cells;
            auto cap      = std::max<Int>(1, box[*b->panel].cap);
            b->cells *= (cap + b->panel_w - 1) / b->panel_w * b->panel_w;
        }
        b->box = std::move(box);
        b->buf = kind == Kind::Global && param_[v] ? *param_[v] : scratch(b->cells * Int(lanes));
        return b;
    }

    void init(const Bind& b) {
        if (b.kind != Kind::Global) touched_[b.buf] = true;
        Stmt s;
        s.k    = StK::Init;
        s.buf  = b.buf;
        s.comb = spec_.vals[b.v].comb;
        emit(std::move(s));
    }

    void store(const Bind& b, Ex idx, Sc val, bool acc, bool guarded_first = false) {
        touched_[b.buf] = true;
        b.written       = true;
        if (acc && !guarded_first) has_raw_acc_[b.buf] = true;
        Stmt s;
        s.k    = StK::Store;
        s.buf  = b.buf;
        s.idx  = std::move(idx);
        s.val  = std::move(val);
        s.acc  = acc;
        s.comb = spec_.vals[b.v].comb;
        emit(std::move(s));
    }

    Ex cell(const Bind& b, const std::vector<Ex>& q) const {
        Ex idx = cst(0);
        for (size_t i = 0; i != q.size(); ++i) {
            auto x = b.ring == i ? mod(q[i], b.ring_cap) : sub(q[i], b.box[i].lo);
            if (!b.owner.frag_p.empty()) {
                auto in  = *b.box[i].size == b.owner.part[i] ? x : mod(x, b.owner.part[i]);
                auto p   = b.owner.frag_p[i], g = b.owner.frag_g[i];
                auto own = add(mul(div(in, p), g), mod(in, g));
                auto ex  = div(mod(in, p), g);
                idx      = add(idx, add(add(mul(own, b.owner.frag_in[i]), mul(ex, b.owner.frag_ex[i])),
                                        mul(div(sub(x, in), b.owner.part[i]), b.owner.part_out[i])));
            } else if (!b.owner.empty()) {
                auto in = *b.box[i].size == b.owner.part[i] ? x : mod(x, b.owner.part[i]);
                idx     = add(idx, add(mul(in, b.owner.part_in[i]),
                                       mul(div(sub(x, in), b.owner.part[i]), b.owner.part_out[i])));
            } else if (b.panel == i) {
                if (b.ring != i && q[i]->k == ExK::Var) {
                    if (auto it = var_range_.find(size_t(q[i]->c)); it != var_range_.end()) {
                        const auto& rx = it->second;
                        if (rx.cap <= b.panel_w && b.box[i].align % b.panel_w == 0 && rx.align % b.panel_w == 0) {
                            auto in   = sub(q[i], rx.lo);
                            auto base = sub(rx.lo, b.box[i].lo);
                            idx       = add(idx, add(mul(base, b.panel_rest), in));
                            continue;
                        }
                    }
                }
                auto in = mod(x, b.panel_w);
                idx     = add(idx, add(mul(sub(x, in), b.panel_rest), in));
            } else if (b.comb == i) {
                auto in = mod(x, b.comb_w);
                idx     = add(idx, add(mul(in, b.comb_n), div(sub(x, in), b.comb_w)));
            } else {
                idx = add(idx, mul(x, b.stride[i]));
            }
        }
        if (b.swiz_bits > 0) {
            auto row_bits = mod(div(idx, Int(1) << (b.swiz_shift + 3)), Int(1) << b.swiz_bits);
            idx           = bxor(idx, mul(row_bits, 8));
        }
        return idx;
    }

    Sc value(const Bind& b, const Ex& c) {
        touched_[b.buf] = true;
        if (b.lanes == 1) return load(b.buf, c);
        auto acc = load(b.buf, c);
        for (size_t l = 1; l != b.lanes; ++l)
            acc = op(ScK::Comb, spec_.vals[b.v].comb, {acc, load(b.buf, add(c, cst(Int(l) * b.cells)))});
        return acc;
    }

    Sc input(size_t u, const std::vector<Ex>& q) const {
        Ex idx = cst(0);
        for (size_t i = 0; i != q.size(); ++i)
            idx = add(mul(idx, Int(spec_.ext[spec_.vals[u].dims[i]])), q[i]);
        return load(*param_[u], idx);
    }

    /// A padded read needs no test along an axis it indexes by one loop that stays within the extent.
    bool within(const Access& a, size_t i) const {
        const auto& c = a.idx[i];
        return a.off[i] == 0 && c.shift == 0 && c.den == 1 && c.terms.size() == 1 && c.terms[0].c == 1
            && spec_.ext[c.terms[0].d] <= spec_.ext[spec_.vals[a.v].dims[i]];
    }

    Sc read(size_t u, std::vector<Ex> q, bool pad, const Access* a = nullptr) {
        const auto& val = spec_.vals[u];
        bool whole      = (val.input && bound_[u].empty()) || facts_.inlined[u];
        const Bind* b   = whole ? nullptr : bound_[u].back();
        if (pad)
            for (size_t i = 0; i != q.size(); ++i) {
                if (a && within(*a, i)) continue;
                auto lo = b ? b->box[i].lo : cst(0);
                auto hi = b ? b->box[i].hi : cst(Int(spec_.ext[val.dims[i]]));
                q[i]    = max(min(q[i], sub(hi, cst(1))), lo);
            }
        if (val.input && bound_[u].empty()) return input(u, q);
        if (facts_.inlined[u]) {
            std::vector<Ex> p(spec_.ext.size(), cst(0));
            for (size_t i = 0; i != q.size(); ++i)
                p[val.dims[i]] = q[i];
            return eval(u, p);
        }
        auto x = value(*b, cell(*b, q));
        if (!b->raw) return x;
        auto mu = shift(u, q);
        auto n  = count(cst(Int(facts_.need[u])));
        auto s  = read(b->sum, q, false);
        auto mt = op(ScK::Op, 6, {s, n});
        return op(ScK::Op, 2, {x, op(ScK::Op, 1, {n, op(ScK::Op, 11, {mt, mu})})});
    }

    Sc shift(size_t v, const std::vector<Ex>& q) {
        const auto& val = spec_.vals[v];
        std::vector<Ex> p(spec_.ext.size(), cst(0));
        for (size_t i = 0; i != q.size(); ++i)
            p[val.dims[i]] = q[i];
        std::vector<Ex> at;
        for (const auto& c : val.reads[1].idx) {
            Ex num = cst(Int(c.shift));
            for (auto t : c.terms)
                num = add(num, mul(p[t.d], Int(t.c)));
            at.push_back(div(num, Int(c.den)));
        }
        return read(val.reads[1].v, at, false);
    }

    void merge_moments(const LiftRule& rule, const std::vector<Bind*>& group) {
        auto b1 = std::ranges::find(group, rule.vs[0], &Bind::v);
        auto b2 = std::ranges::find(group, rule.vs[1], &Bind::v);
        if (b1 == group.end() || b2 == group.end())
            throw Violation{std::format("the lifted v{} and v{} do not end together", rule.vs[0], rule.vs[1])};
        auto& s1 = **b1;
        auto& s2 = **b2;
        if (!s1.written && !s2.written) return;
        auto& low1 = *bound_[s1.v][bound_[s1.v].size() - 2];
        auto& low2 = *bound_[s2.v][bound_[s2.v].size() - 2];
        if (!low2.cnt_buf) {
            size_t cb = prog_.bufs.size();
            prog_.bufs.push_back({std::max<Int>(1, low2.cells), std::nullopt});
            prog_.allocs.push_back(cb);
            touched_.push_back(true);
            Stmt init_cnt;
            init_cnt.k    = StK::Init;
            init_cnt.buf  = cb;
            init_cnt.comb = 0;
            prog_.body.insert(prog_.body.begin(), std::move(init_cnt));
            low2.cnt_buf = cb;
        }
        touched_[*low2.cnt_buf] = true;
        std::vector<Ex> q(s2.box.size());
        nest(s2.box, 0, q, [&] {
            auto c1 = cell(s1, q), c2 = cell(s2, q), l1 = cell(low1, q), l2 = cell(low2, q);
            auto sb = value(s1, c1), m2b = value(s2, c2);
            Sc nb;
            if (s2.raw && s2.cnt_buf) {
                nb = load(*s2.cnt_buf, c2);
            } else {
                if (!s2.count) throw Violation{"`welford` over several axes of unknown size is not lowered yet"};
                nb = count(s2.count);
            }
            auto mub = op(ScK::Op, 6, {sb, nb});
            if (!s2.raw && !s2.centered) {
                auto m = shift(s2.v, q);
                m2b    = op(ScK::Op, 8,
                            {m2b, op(ScK::Op, op_select_nz, {nb, op(ScK::Op, 1, {nb, op(ScK::Op, 11, {mub, m})})})});
            }
            auto sa   = value(low1, l1);
            auto m2a  = value(low2, l2);
            auto na   = load(*low2.cnt_buf, l2);
            auto mua  = op(ScK::Op, 6, {sa, na});
            auto p    = op(ScK::Op, 1, {na, nb});
            auto w    = op(ScK::Op, 6, {p, op(ScK::Op, 2, {na, nb})});
            auto corr = op(ScK::Op, op_select_nz, {p, op(ScK::Op, 1, {op(ScK::Op, 11, {mub, mua}), w})});
            auto m2   = op(ScK::Op, 2, {op(ScK::Op, 2, {m2a, m2b}), corr});
            store(low2, l2, m2, false);
            store(low1, l1, sb, true);
            Stmt cs;
            cs.k    = StK::Store;
            cs.buf  = *low2.cnt_buf;
            cs.idx  = l2;
            cs.val  = nb;
            cs.acc  = true;
            cs.comb = 0;
            emit(std::move(cs));
        });
        low2.raw = true;
        low2.sum = s1.v;
    }

    Sc eval_read(const Access& a, const std::vector<Ex>& p) {
        std::vector<Ex> q;
        for (size_t i = 0; i != a.idx.size(); ++i) {
            const auto& c = a.idx[i];
            Ex num        = cst(Int(c.shift));
            for (auto t : c.terms)
                num = add(num, mul(p[t.d], Int(t.c)));
            q.push_back(sub(div(num, Int(c.den)), cst(a.pad ? Int(a.off[i]) : 0)));
        }
        auto x = read(a.v, q, a.pad, &a);
        if (a.pad)
            for (size_t i = 0; i != q.size(); ++i)
                if (!within(a, i)) x = guard(q[i], spec_.ext[spec_.vals[a.v].dims[i]], std::move(x));
        return x;
    }

    Sc eval(size_t w, const std::vector<Ex>& p) {
        std::vector<Sc> args;
        for (const auto& a : spec_.vals[w].reads)
            args.push_back(eval_read(a, p));
        if (!spec_.vals[w].fn) return op(ScK::Op, spec_.vals[w].op, std::move(args));
        auto s  = std::make_shared<ScNode>();
        s->k    = ScK::Op;
        s->fn   = spec_.vals[w].fn;
        s->args = std::move(args);
        return s;
    }

    /// Loops over the ranges `r`, innermost last, binding `p[i]`; a range of one point needs no loop.
    template<class F>
    void nest(const SRs& r, size_t i, std::vector<Ex>& p, F&& leaf, bool threads = false) {
        if (i == r.size()) return leaf();
        if (r[i].size && *r[i].size == 1) {
            p[i] = r[i].lo;
            return nest(r, i + 1, p, leaf, threads);
        }
        Stmt f;
        f.k   = StK::For;
        f.var = vars_++;
        f.lo  = r[i].lo;
        f.hi  = r[i].hi;
        f.vec = !threads && i + 1 == r.size();
        if (threads) {
            f.at   = 2; // sm80.thread
            f.at_n = 1;
        }
        p[i]  = var(f.var);
        var_range_[f.var] = r[i];
        out_.push_back(&f.body);
        nest(r, i + 1, p, leaf, threads);
        out_.pop_back();
        var_range_.erase(f.var);
        emit(std::move(f));
    }

    void atom(size_t w, const SRs& r) {
        const auto& val = spec_.vals[w];
        if (val.input && bound_[w].empty())
            throw Violation{std::format("an `atom` copies the input v{} where no `keep` holds it", w)};
        auto& b            = *bound_[w].back();
        const Bind* staged = nullptr;
        if (!val.input && b.kind == Kind::Keep && bound_[w].size() >= 2) {
            const auto* prev = bound_[w][bound_[w].size() - 2];
            if (prev->kind == Kind::Keep && prev->written) staged = prev;
        }
        bool unit_red = std::ranges::all_of(val.red, [&](size_t d) { return r[d].size && *r[d].size == 1; });
        std::vector<size_t> dim_perm(val.dims.size());
        std::iota(dim_perm.begin(), dim_perm.end(), size_t(0));
        if (b.kind == Kind::Carry && b.owner.empty() && unit_red && b.order.size() == val.dims.size())
            dim_perm = b.order;
        std::vector<size_t> axes;
        axes.reserve(val.dims.size() + (staged ? 0 : val.red.size()));
        for (auto idx : dim_perm)
            axes.push_back(val.dims[idx]);
        if (!staged) axes.insert(axes.end(), val.red.begin(), val.red.end());
        const Bind* welford_sum = nullptr;
        if (b.kind == Kind::Carry && bound_[w].size() > 1 && b.count)
            if (auto rule = lifted(w); rule && rule->law == 4 && rule->vs[1] == w) {
                Ex ac = cst(1);
                for (auto d : val.red)
                    if (ac) ac = is_cst(ac) ? mul(sub(r[d].hi, r[d].lo), ac->c) : Ex{};
                const auto* b1 = bound_[rule->vs[0]].back();
                if (b1->written && same(ac, b.count) && same(b1->count, b.count)) {
                    welford_sum = b1;
                    b.centered  = true;
                }
            }
        SRs rs;
        for (auto d : axes)
            rs.push_back(r[d]);
        std::vector<Ex> ps(axes.size());
        auto leaf = [&] {
            std::vector<Ex> p(spec_.ext.size(), cst(0));
            for (size_t i = 0; i != axes.size(); ++i)
                p[axes[i]] = ps[i];
            std::vector<Ex> q(val.dims.size());
            for (size_t i = 0; i != dim_perm.size(); ++i)
                q[dim_perm[i]] = ps[i];
            auto c = cell(b, q);
            Sc x;
            if (val.input)
                x = input(w, q);
            else if (staged)
                x = value(*staged, cell(*staged, q));
            else if (welford_sum) {
                auto mu = op(ScK::Op, 6, {value(*welford_sum, cell(*welford_sum, q)), count(b.count)});
                x       = op(ScK::Op, 11, {eval_read(val.reads[0], p), std::move(mu)});
            } else
                x = eval(w, p);
            if (val.red.empty() || staged) return store(b, c, x, false);
            if (b.lanes > 1) c = add(c, mul(mod(p[b.lane_axis], Int(b.lanes)), b.cells));
            store(b, c, x, true);
        };
        if (!staged)
            if (auto from = holder(val, rs)) return part_nest(*from, rs, 0, ps, leaf);
        if (b.kind == Kind::Keep && b.panel && *b.panel + 1 < val.dims.size() && val.red.empty() && b.owner.empty()
            && !b.ring && b.panel_w > 1 && b.panel_w <= 16) {
            size_t pa = *b.panel;
            Int pw    = b.panel_w;
            auto pm   = r[val.dims[pa]];
            if (pm.cap >= 2 && b.box[pa].align % pw == 0 && pm.align % pw == 0) {
                std::vector<size_t> order;
                order.reserve(val.dims.size());
                for (size_t i = 0; i != val.dims.size(); ++i)
                    if (i != pa) order.push_back(i);
                order.push_back(pa);
                auto emit_strip = [&](const SR& strip) {
                    SRs srs;
                    srs.reserve(order.size());
                    for (size_t idx : order)
                        srs.push_back(idx == pa ? strip : r[val.dims[idx]]);
                    std::vector<Ex> sps(order.size());
                    nest(srs, 0, sps, [&] {
                        std::vector<Ex> p(spec_.ext.size(), cst(0));
                        std::vector<Ex> q(val.dims.size());
                        for (size_t j = 0; j != order.size(); ++j) {
                            q[order[j]]           = sps[j];
                            p[val.dims[order[j]]] = sps[j];
                        }
                        auto c = cell(b, q);
                        Sc x   = val.input ? input(w, q) : (staged ? value(*staged, cell(*staged, q)) : eval(w, p));
                        store(b, c, x, false);
                    });
                };
                if (pm.cap <= pw) {
                    emit_strip(pm);
                    return;
                }
                Int al    = std::gcd(pm.align, pw);
                bool even = (pm.size && *pm.size % pw == 0)
                         || (!pm.size && pm.tail && pm.cap % pw == 0 && *pm.tail % pw == 0);
                auto len  = sub(pm.hi, pm.lo);
                auto full = even ? pm.hi
                                 : (pm.size ? add(pm.lo, cst(*pm.size / pw * pw)) : add(pm.lo, sub(len, mod(len, pw))));
                Stmt f;
                f.k    = StK::For;
                f.var  = vars_++;
                f.lo   = pm.lo;
                f.hi   = full;
                f.step = pw;
                auto v = var(f.var);
                out_.push_back(&f.body);
                emit_strip({v, add(v, cst(pw)), pw, pw, pm.bound, std::nullopt, al});
                out_.pop_back();
                emit(std::move(f));
                if (!even) {
                    if (pm.size) {
                        Int rem = *pm.size % pw;
                        emit_strip({full, pm.hi, rem, rem, pm.bound, std::nullopt, al});
                    } else {
                        Stmt tw;
                        tw.k  = StK::When;
                        tw.lo = full;
                        tw.hi = pm.hi;
                        out_.push_back(&tw.body);
                        if (pm.tail && (pm.cap % pw == 0 || pm.cap % pw == *pm.tail % pw) && *pm.tail % pw != 0) {
                            Int rem = *pm.tail % pw;
                            emit_strip({full, add(full, cst(rem)), rem, rem, pm.bound, std::nullopt, al});
                        } else {
                            emit_strip(
                                {full, pm.hi, std::min(pw - 1, pm.cap), std::nullopt, pm.bound, std::nullopt, al});
                        }
                        out_.pop_back();
                        emit(std::move(tw));
                    }
                }
                return;
            }
        }
        nest(rs, 0, ps, leaf);
    }

    /// What `val` reads cell by cell from a buffer that is dealt out among executors over the box `rs`, if anything: its loops are theirs.
    /// Traces recursively through inlined pointwise expressions so mixed register+SMEM consumers follow the register owner.
    const Bind* holder(const Val& val, const SRs& rs) const {
        if (val.input || !val.red.empty()) return nullptr;
        const Bind* owner = nullptr;
        auto accept = [&](const Bind* b) {
            if (b && !owner) owner = b;
        };
        for (const auto& read : val.reads) {
            const auto& src = spec_.vals[read.v];
            if (facts_.inlined[read.v] && src.dims == val.dims) {
                accept(holder(src, rs));
                continue;
            }
            if (bound_[read.v].empty()) continue;
            const auto& b = *bound_[read.v].back();
            if (b.owner.empty() || src.dims != val.dims || b.box.size() != rs.size()) continue;
            bool whole = true;
            for (size_t i = 0; i != rs.size(); ++i)
                whole &= same(b.box[i].lo, rs[i].lo) && same(b.box[i].hi, rs[i].hi);
            if (whole) {
                accept(&b);
                continue;
            }
            if (auto rule = lifted(b.v); rule && rule->law == 3)
                throw Violation{"a register softmax epilogue must follow the accumulator's fragment"};
        }
        return owner;
    }

    /// The loops over the threads that share a tile of `b` by its fragment, then each thread's loops over its cells.
    template<class F>
    void frag_nest(const Bind& b, const SRs& tile, size_t phase, size_t i, std::vector<Ex>& ex, std::vector<Ex>& q, F&& leaf) {
        if (i == tile.size()) {
            if (phase == 0 && b.owner.repl > 1) {
                Stmt f;
                f.k    = StK::For;
                f.var  = vars_++;
                f.lo   = cst(0);
                f.hi   = cst(b.owner.repl);
                f.step = 1;
                f.at   = b.owner.at;
                f.at_n = 1;
                out_.push_back(&f.body);
                frag_nest(b, tile, 1, 0, ex, q, leaf);
                out_.pop_back();
                emit(std::move(f));
                return;
            }
            return phase == 2 ? leaf() : frag_nest(b, tile, phase + 1, 0, ex, q, leaf);
        }
        auto p = b.owner.frag_p[i], g = b.owner.frag_g[i];
        Stmt f;
        f.k   = StK::For;
        f.var = vars_++;
        auto v = var(f.var);
        if (phase == 0) {
            ex[i] = cst(0);
            if (p == g) return frag_nest(b, tile, phase, i + 1, ex, q, leaf);
            f.lo   = cst(0);
            f.hi   = cst(p);
            f.step = g;
            f.at   = b.owner.at;
            f.at_n = 1;
            ex[i]  = v;
        } else if (phase == 1) {
            q[i] = add(tile[i].lo, ex[i]);
            if (b.owner.part[i] == p) return frag_nest(b, tile, phase, i + 1, ex, q, leaf);
            f.lo   = tile[i].lo;
            f.hi   = tile[i].hi;
            f.step = p;
            q[i]   = add(v, ex[i]);
        } else {
            if (g == 1) return frag_nest(b, tile, phase, i + 1, ex, q, leaf);
            f.lo = cst(0);
            f.hi = cst(g);
            q[i] = add(q[i], v);
        }
        out_.push_back(&f.body);
        frag_nest(b, tile, phase, i + 1, ex, q, leaf);
        out_.pop_back();
        emit(std::move(f));
    }

    /// The fragment by which the threads of an executor share what the atom `k` accumulates, per axis `(p, g)`.
    static std::vector<std::pair<Int, Int>> fragment(u64 k) {
        // `mma.sync.aligned.m16n8k*`: lane `l` holds rows `l / 4` and `l / 4 + 8` of columns `2 (l mod 4)` and `2 (l mod 4) + 1`.
        if (k >= 64 && k <= 69) return {{8, 1}, {8, 2}};
        // `quad_reduce_4`: lane `l` holds rows `l / 4` and `l / 4 + 8`, replicated across the 4 lanes of each row's quad.
        if (k == 75) return {{8, 1}};
        return {};
    }

    static Int frag_repl(u64 k) { return k == 75 ? 4 : 1; }

    /// The collective atom that computes `v` below `kids`, or 0.
    u64 atom_of(size_t v, std::span<const NodeP> kids) const {
        for (const auto& k : kids) {
            if (k->kind == Sched_ctor::Atom && k->vs[0] == v && k->atom >= collective) return k->atom;
            if (auto a = atom_of(v, k->kids)) return a;
        }
        return 0;
    }

    /// The loops over the tiles `b` is dealt out among (in `part_order`), then the loops within a tile.
    template<class F>
    void part_nest(const Bind& b, SRs& tile, size_t i, std::vector<Ex>& q, F&& leaf) {
        if (i == tile.size() && !b.owner.frag_p.empty()) {
            std::vector<Ex> ex(tile.size());
            return frag_nest(b, tile, 0, 0, ex, q, leaf);
        }
        if (i == tile.size()) return nest(tile, 0, q, leaf);
        auto axis = b.owner.part_order.empty() ? i : b.owner.part_order[i];
        if (*tile[axis].size == b.owner.part[axis]) return part_nest(b, tile, i + 1, q, leaf);
        Stmt f;
        f.k    = StK::For;
        f.var  = vars_++;
        f.lo   = tile[axis].lo;
        f.hi   = tile[axis].hi;
        f.step = b.owner.part[axis];
        f.at   = b.owner.at;
        f.at_n = b.owner.units;
        auto v = var(f.var);
        auto x = tile[axis];
        tile[axis] = {v, add(v, cst(b.owner.part[axis])), b.owner.part[axis], b.owner.part[axis], x.bound};
        out_.push_back(&f.body);
        part_nest(b, tile, i + 1, q, leaf);
        out_.pop_back();
        tile[axis] = x;
        emit(std::move(f));
    }

    /// The parallel `Over` along the path producing `v` that splits `box` evenly into its tiles.
    const Node* dealer(size_t v, const SRs& box, std::span<const NodeP> kids, bool warp_only = false) {
        for (const auto& k : kids) {
            if (!names(v, *k)) continue;
            if (k->kind == Sched_ctor::Block || k->kind == Sched_ctor::Keep
                || (k->kind == Sched_ctor::Over && !k->par)) {
                if (auto n = dealer(v, box, k->kids, warp_only)) return n;
            } else if (k->kind == Sched_ctor::Over) {
                if (warp_only && (k->at != 2 || k->at_n != 32)) return nullptr;
                bool any         = false;
                const auto& dims = spec_.vals[v].dims;
                for (size_t i = 0; i != dims.size(); ++i) {
                    if (!box[i].size) return nullptr;
                    for (const auto& t : k->tiles)
                        if (t.d == dims[i]) {
                            if (t.ts.kind != Size_ctor::Lit) return nullptr;
                            auto ts = Int(size_of(t.ts, holes_, {0, 1}));
                            if (*box[i].size % ts != 0) return nullptr;
                            any |= ts < *box[i].size;
                        }
                }
                return any ? k.get() : nullptr;
            }
        }
        return nullptr;
    }

    void tiles(const Node& n, size_t i, SRs r) {
        if (i == n.tiles.size()) return exec(*n.kids[0], r);
        if (i == 0 && n.par && collapse_par_ && n.at_n <= 1 && n.tiles.size() >= 2) {
            bool ok = true;
            std::vector<Int> tss(n.tiles.size()), cnts(n.tiles.size());
            std::vector<size_t> seen;
            size_t multi = 0;
            for (size_t j = 0; j != n.tiles.size(); ++j) {
                const auto& tj = n.tiles[j];
                if (tj.ts.kind == Size_ctor::Auto || !r[tj.d].size || std::ranges::find(seen, tj.d) != seen.end()) {
                    ok = false;
                    break;
                }
                seen.push_back(tj.d);
                Int ts = Int(size_of(tj.ts, holes_, {0, 1}));
                if (ts <= 0) {
                    ok = false;
                    break;
                }
                tss[j]  = ts;
                cnts[j] = (*r[tj.d].size + ts - 1) / ts;
                if (cnts[j] > 1) ++multi;
            }
            if (ok && multi >= 2) {
                std::vector<Int> strides(n.tiles.size(), 1);
                Int total = 1;
                for (size_t j = n.tiles.size(); j-- != 0;) {
                    strides[j] = total;
                    if (cnts[j] > 0 && total > (Int(1) << 40) / cnts[j]) {
                        ok = false;
                        break;
                    }
                    total *= cnts[j];
                }
                if (ok && total > 1) {
                    Stmt f;
                    f.k    = StK::For;
                    f.var  = vars_++;
                    f.lo   = cst(0);
                    f.hi   = cst(total);
                    f.step = 1;
                    f.par  = true;
                    f.at   = n.at;
                    f.at_n = n.at_n;
                    if (n.depth.kind == Size_ctor::Lit) f.ahead = size_of(n.depth, holes_, {0, 1});
                    out_.push_back(&f.body);
                    alloc_.push_back(&f.allocs);
                    auto fv = var(f.var);
                    for (size_t j = 0; j != n.tiles.size(); ++j) {
                        const auto& tj = n.tiles[j];
                        auto xj        = r[tj.d];
                        Ex ti          = cnts[j] == 1 ? cst(0) : (strides[j] == 1 ? fv : div(fv, strides[j]));
                        if (j != 0 && cnts[j] > 1) ti = mod(ti, cnts[j]);
                        auto lo     = add(xj.lo, mul(ti, tss[j]));
                        bool single = cnts[j] == 1;
                        bool even   = single || tss[j] == 1 || *xj.size % tss[j] == 0;
                        auto hi     = single ? xj.hi : (even ? add(lo, cst(tss[j])) : min(add(lo, cst(tss[j])), xj.hi));
                        Int cap     = single ? *xj.size : (even ? tss[j] : std::min(tss[j], xj.cap));
                        auto sz     = single ? xj.size : (even ? std::optional<Int>(tss[j]) : std::nullopt);
                        auto tl     = even ? std::nullopt : std::optional<Int>(*xj.size % tss[j]);
                        Int al      = single ? xj.align : std::gcd(xj.align, tss[j]);
                        r[tj.d]     = {std::move(lo), std::move(hi), cap, sz, xj.bound, tl, al};
                        steps_.push_back({tj.d, tss[j], xj.lo, true});
                    }
                    exec(*n.kids[0], r);
                    for (size_t j = 0; j != n.tiles.size(); ++j)
                        steps_.pop_back();
                    alloc_.pop_back();
                    out_.pop_back();
                    emit(std::move(f));
                    return;
                }
            }
        }
        const auto& t = n.tiles[i];
        auto x        = r[t.d];
        if (t.ts.kind == Size_ctor::Auto) return tiles(n, i + 1, r);
        auto ts = Int(size_of(t.ts, holes_, {0, 1}));
        if (x.size && *x.size <= ts && !(n.par && n.at_n)) return tiles(n, i + 1, r);
        auto body = [&](Ex lo, Ex hi, Int cap, std::optional<Int> size, std::optional<Int> tail = std::nullopt,
                        Int align = 1) {
            r[t.d] = {std::move(lo), std::move(hi), cap, size, x.bound, tail, align};
            tiles(n, i + 1, r);
        };
        Int step_align = std::gcd(x.align, ts);
        auto loop = [&](Ex hi, bool par, bool exact) {
            Stmt f;
            f.k    = StK::For;
            f.var  = vars_++;
            f.lo   = x.lo;
            f.hi   = hi;
            f.step = ts;
            f.par  = par;
            if (n.par) f.at = n.at, f.at_n = n.at_n;
            if (par && n.at == 1 && n.par_units.kind != Size_ctor::Auto) {
                auto nt = size_of(n.par_units, holes_, {0, 1});
                if (nt == 0 || nt > 1024)
                    throw Violation{std::format("CTA launch requests {} threads (must be in 1..1024)", nt)};
                f.nt = nt;
            }
            if (n.depth.kind == Size_ctor::Lit) f.ahead = size_of(n.depth, holes_, {0, 1});
            out_.push_back(&f.body);
            if (par) alloc_.push_back(&f.allocs);
            steps_.push_back({t.d, ts, x.lo, par, n.at, n.at_n});
            auto v = var(f.var);
            if (exact) {
                body(v, add(v, cst(ts)), ts, ts, std::nullopt, step_align);
            } else if (x.size && *x.size <= ts) {
                body(v, x.hi, *x.size, *x.size, std::nullopt, x.align);
            } else {
                std::optional<Int> child_tail;
                if (x.size && *x.size > ts && *x.size % ts != 0)
                    child_tail = *x.size % ts;
                else if (!x.size && x.tail && x.cap % ts == 0 && *x.tail % ts != 0)
                    child_tail = *x.tail % ts;
                body(v, min(add(v, cst(ts)), x.hi), std::min(ts, x.cap), std::nullopt, child_tail, step_align);
            }
            steps_.pop_back();
            if (par) alloc_.pop_back();
            out_.pop_back();
            emit(std::move(f));
        };
        bool even
            = ts == 1 || (x.size && *x.size % ts == 0) || (!x.size && x.tail && x.cap % ts == 0 && *x.tail % ts == 0);
        if (n.par && i == 0) return loop(x.hi, true, even);
        if (even) return loop(x.hi, false, true);
        if (ts > peel_below) return loop(x.hi, false, false);
        auto len  = sub(x.hi, x.lo);
        auto full = x.size ? add(x.lo, cst(*x.size / ts * ts)) : add(x.lo, sub(len, mod(len, ts)));
        loop(full, false, true);
        steps_.push_back({t.d, ts, x.lo, false});
        if (x.size) {
            body(full, x.hi, *x.size % ts, *x.size % ts, std::nullopt, step_align);
        } else {
            Stmt w;
            w.k  = StK::When;
            w.lo = full;
            w.hi = x.hi;
            out_.push_back(&w.body);
            if (x.tail && (x.cap % ts == 0 || x.cap % ts == *x.tail % ts) && *x.tail % ts != 0) {
                auto rem = *x.tail % ts;
                body(full, add(full, cst(rem)), rem, rem, std::nullopt, step_align);
            } else {
                body(full, x.hi, std::min(ts - 1, x.cap), std::nullopt, std::nullopt, step_align);
            }
            out_.pop_back();
            emit(std::move(w));
        }
        steps_.pop_back();
    }

    void peel(const Node& n, SRs r) {
        auto x = r[n.axis];
        std::vector<Ex> at{x.lo};
        for (const auto& c : n.cuts) {
            Ex num = cst(Int(c.shift));
            for (auto t : c.terms)
                num = add(num, mul(r[t.d].lo, Int(t.c)));
            at.push_back(max(at.back(), min(div(num, Int(c.den)), x.hi)));
        }
        at.push_back(x.hi);
        ++in_peel_;
        for (size_t j = 0; j + 1 != at.size(); ++j) {
            Stmt w;
            w.k  = StK::When;
            w.lo = at[j];
            w.hi = at[j + 1];
            out_.push_back(&w.body);
            r[n.axis] = {at[j], at[j + 1], x.cap, std::nullopt, x.bound};
            exec(*n.kids[0], r);
            out_.pop_back();
            emit(std::move(w));
        }
        --in_peel_;
    }

    void exec(const Node& n, const SRs& r) {
        switch (n.kind) {
            case Sched_ctor::Block: block(n.kids, r); break;
            case Sched_ctor::Over: tiles(n, 0, r); break;
            case Sched_ctor::Peel: peel(n, r); break;
            case Sched_ctor::Keep:
                blocks_.emplace_back();
                open();
                keep(n, {}, r);
                close();
                blocks_.pop_back();
                break;
            case Sched_ctor::Carry: carry(n, r); break;
            case Sched_ctor::Split: splits_.back().push_back({n.vs, n.axis, size_of(n.u, holes_, {0, 1})}); break;
            case Sched_ctor::Atom:
                if (n.atom < collective) {
                    atom(n.vs[0], r);
                } else {
                    if (n.atom == 74) {
                        auto v = n.vs[0];
                        const auto& val = spec_.vals[v];
                        if (!in_warp()
                            || val.red.size() != 1 || r[val.red.front()].size != 32 || val.comb > 1
                            || !std::ranges::all_of(val.dims, [&](auto d) { return r[d].size == 1; })
                            || bound_[v].empty() || bound_[v].back()->kind != Kind::Carry
                            || bound_[v].back()->lanes != 1 || !bound_[v].back()->owner.empty())
                            throw Violation{"warp_reduce_32 needs a warp per row and 32 inputs for a shared sum or max"};
                    }
                    if (n.atom == 75) {
                        auto v          = n.vs[0];
                        const auto& val = spec_.vals[v];
                        if (!in_warp() || val.red.size() != 1 || val.comb > 1 || val.reads.size() != 1
                            || bound_[v].empty() || bound_[v].back()->kind != Kind::Carry
                            || bound_[v].back()->lanes != 1 || bound_[v].back()->owner.repl != 4)
                            throw Violation{"quad_reduce_4 needs a warp and a quad-replicated register carry for sum or max"};
                        auto& b_dst     = *bound_[v].back();
                        size_t src      = val.reads[0].v;
                        const auto& sv  = spec_.vals[src];
                        if (bound_[src].empty())
                            throw Violation{"quad_reduce_4 needs a register-dealt fragment input"};
                        const auto& b_src = *bound_[src].back();
                        if (b_src.owner.frag_p.empty())
                            throw Violation{"quad_reduce_4 needs an MMA fragment-dealt register input"};
                        auto red_it = std::ranges::find(sv.dims, val.red.front());
                        if (red_it == sv.dims.end())
                            throw Violation{"quad_reduce_4 input lacks the reduction axis"};
                        size_t red_pos = size_t(red_it - sv.dims.begin());
                        if (b_src.owner.frag_p[red_pos] != 8 || b_src.owner.frag_g[red_pos] != 2)
                            throw Violation{"quad_reduce_4 requires a 4-lane fragment (p=8, g=2) along the reduction axis"};
                        SRs tile_src;
                        for (size_t j = 0; j != sv.dims.size(); ++j) {
                            auto d = sv.dims[j];
                            if (!r[d].size || *r[d].size != b_src.owner.part[j])
                                throw Violation{"quad_reduce_4 tile must match the input fragment's warp tile"};
                            tile_src.push_back(r[d]);
                        }
                        Stmt a;
                        a.k    = StK::Atom;
                        a.at   = 75;
                        a.buf  = b_dst.buf;
                        a.comb = val.comb;
                        out_.push_back(&a.body);
                        std::vector<Ex> ex(tile_src.size()), q_src(tile_src.size());
                        frag_nest(b_src, tile_src, 0, 0, ex, q_src, [&] {
                            std::vector<Ex> q_dst;
                            q_dst.reserve(val.dims.size());
                            for (auto d : val.dims) {
                                auto it = std::ranges::find(sv.dims, d);
                                if (it == sv.dims.end())
                                    throw Violation{"quad_reduce_4 input lacks an output axis"};
                                q_dst.push_back(q_src[size_t(it - sv.dims.begin())]);
                            }
                            store(b_dst, cell(b_dst, q_dst), value(b_src, cell(b_src, q_src)), true);
                        });
                        out_.pop_back();
                        emit(std::move(a));
                        break;
                    }
                    Stmt a;
                    a.k  = StK::Atom;
                    a.at = n.atom;
                    out_.push_back(&a.body);
                    atom(n.vs[0], r);
                    out_.pop_back();
                    emit(std::move(a));
                }
                break;
            case Sched_ctor::Either: {
                auto it = choice_.find(&n);
                exec(*n.kids[it == choice_.end() ? 0 : it->second], r);
                break;
            }
            case Sched_ctor::Hole:
                if (!fill_) throw Violation{"a `Hole` outside the producer of a `keep` is left for the search"};
                for (auto w : *fill_)
                    atom(w, r);
                break;
            case Sched_ctor::Lift:
                if (n.law != 3 && n.law != 4 && n.law != 5)
                    throw Violation{
                        std::format("`lift` by law {} is not lowered yet; only `online_softmax` and `welford`", n.law)};
                lifts_.back().push_back({n.vs, n.law});
                break;
            case Sched_ctor::Pipeline: throw Violation{"`pipeline` is lowered from P4 on"};
            default: throw Violation{"unknown schedule constructor"};
        }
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

    // A cooperative merge belongs to the CTA, outside any lane or warp loop.
    bool in_cta() const {
        for (auto it = steps_.rbegin(); it != steps_.rend(); ++it)
            if (it->units) return it->at == 1;
        return false;
    }

    bool in_warp() const {
        for (auto it = steps_.rbegin(); it != steps_.rend(); ++it)
            if (it->units) return it->at == 2 && it->units == 32;
        return false;
    }

    // Follow only the path that produces this MMA result. Earlier sibling
    // loops may distribute unrelated reductions over individual lanes.
    const Node* warp_dealer(size_t v, const SRs& box, std::span<const NodeP> kids) {
        return dealer(v, box, kids, /*warp_only=*/true);
    }

    void merge(const LiftRule& rule, const std::vector<Bind*>& group) {
        if (rule.law == 4) return merge_moments(rule, group);
        auto lead = std::ranges::find(group, rule.vs[0], &Bind::v);
        if (lead == group.end())
            throw Violation{std::format("the lifted v{} ends without its maximum v{}", group[0]->v, rule.vs[0])};
        auto& bm     = **lead;
        auto& lm     = *bound_[bm.v][bound_[bm.v].size() - 2];
        if (bm.rescaled) {
            // In-place FlashAttention-2 mode: `o_old` and `l_old` were already rescaled by `exp(m_old - m_new)` and
            // `m_old` was updated to `m_new` right after `mx` was produced; only `l_old += l_loc` remains.
            bool threads = rule.law == 3 && in_cta();
            for (auto b : group) {
                if (b == &bm) continue;
                auto& low = *bound_[b->v][bound_[b->v].size() - 2];
                std::vector<Ex> q(b->box.size());
                auto add_l = [&] { store(low, cell(low, q), value(*b, cell(*b, q)), true); };
                if (!b->owner.empty()) {
                    auto tile = b->box;
                    part_nest(*b, tile, 0, q, add_l);
                } else {
                    nest(b->box, 0, q, add_l, threads);
                }
            }
            return;
        }
        auto mdims   = spec_.vals[bm.v].dims;
        bool threads = rule.law == 3 && in_cta();
        auto same_box = [&](const Bind& a, const Bind& b) {
            return spec_.vals[a.v].dims == spec_.vals[b.v].dims
                && std::ranges::equal(a.box, b.box, [](const auto& x, const auto& y) {
                       return same(x.lo, y.lo) && same(x.hi, y.hi);
                   });
        };
        std::vector<Bind*> fused_with_m;
        for (auto b : group) {
            if (b == &bm) continue;
            auto& low = *bound_[b->v][bound_[b->v].size() - 2];
            if (!low.owner.empty()
                && (!low.owner.same_owner(b->owner)
                    || !std::ranges::equal(low.box, b->box, [](const auto& a, const auto& b) {
                           return same(a.lo, b.lo) && same(a.hi, b.hi);
                       })))
                throw Violation{"online_softmax requires matching accumulator ownership"};
            if (b->owner.same_owner(bm.owner) && low.owner.same_owner(lm.owner) && same_box(*b, bm)) {
                fused_with_m.push_back(b);
                continue;
            }
            const auto& dims = spec_.vals[b->v].dims;
            std::vector<Ex> q(b->box.size());
            auto combine = [&] {
                std::vector<Ex> qm;
                for (auto d : mdims) {
                    auto i = std::ranges::find(dims, d);
                    if (i == dims.end())
                        throw Violation{std::format("the lifted v{} lacks an axis of its maximum v{}", b->v, bm.v)};
                    qm.push_back(q[size_t(i - dims.begin())]);
                }
                auto m_old = value(lm, cell(lm, qm)), m_loc = value(bm, cell(bm, qm));
                auto m_new = op(ScK::Comb, 1, {m_old, m_loc});
                auto keep = op(ScK::Op, 5, {m_old, m_new}), join = op(ScK::Op, 5, {m_loc, m_new});
                auto lc = cell(low, q);
                store(low, lc, op(ScK::Op, 10, {value(low, lc), keep, op(ScK::Op, 1, {value(*b, cell(*b, q)), join})}),
                      false);
            };
            if (!b->owner.empty()) {
                auto tile = b->box;
                part_nest(*b, tile, 0, q, combine);
            } else {
                nest(b->box, 0, q, combine, threads);
            }
        }
        std::vector<Ex> q(bm.box.size());
        auto merge_m = [&] {
            auto mc    = cell(lm, q);
            auto m_old = value(lm, mc), m_loc = value(bm, cell(bm, q));
            auto m_new = op(ScK::Comb, 1, {m_old, m_loc});
            if (!fused_with_m.empty()) {
                auto keep = op(ScK::Op, 5, {m_old, m_new}), join = op(ScK::Op, 5, {m_loc, m_new});
                for (auto b : fused_with_m) {
                    auto& low = *bound_[b->v][bound_[b->v].size() - 2];
                    auto lc   = cell(low, q);
                    store(low, lc,
                          op(ScK::Op, 10, {value(low, lc), keep, op(ScK::Op, 1, {value(*b, cell(*b, q)), join})}),
                          false);
                }
            }
            store(lm, mc, m_new, false);
        };
        if (!bm.owner.empty()) {
            auto tile = bm.box;
            part_nest(bm, tile, 0, q, merge_m);
        } else {
            nest(bm.box, 0, q, merge_m, threads);
        }
    }

    /// How many computing `atom` nodes below `n` produce `v`.
    size_t names(size_t v, const Node& n) const {
        size_t res = n.kind == Sched_ctor::Atom && std::ranges::find(n.vs, v) != n.vs.end();
        for (const auto& k : n.kids)
            res += names(v, *k);
        return res;
    }

    /// Whether every value that reads `v` is scheduled in the block being closed only.
    bool local(size_t v) const {
        for (size_t w = 0; w != spec_.vals.size(); ++w) {
            const auto& reads = spec_.vals[w].reads;
            if (std::ranges::none_of(reads, [&](const Access& a) { return a.v == v; })) continue;
            // An inlined epilogue has no Atom of its own. Its consumers
            // determine whether the reduction has to escape the block.
            if (facts_.inlined[w]) {
                if (!local(w)) return false;
                continue;
            }
            size_t in = 0;
            for (const auto& k : blocks_.back())
                in += names(w, *k);
            if (in == 0 || in != names(w, *root_)) return false;
        }
        return true;
    }

    /// Whether `b` carries the whole reduction of its value, so that it is the value.
    bool complete(const Bind& b) const {
        if (b.lanes != 1 || lifted(b.v) || !b.count || !is_cst(b.count)) return false;
        Int all = 1;
        for (auto d : spec_.vals[b.v].red)
            all *= Int(spec_.ext[d]);
        return b.count->c == all;
    }

    void close() {
        auto& scope = scopes_.back();
        std::vector<std::pair<const LiftRule*, std::vector<Bind*>>> groups;
        for (auto& b : scope)
            if (auto rule = b->kind == Kind::Carry && bound_[b->v].size() > 1 ? lifted(b->v) : nullptr) {
                auto g = std::ranges::find(groups, rule, [](const auto& p) { return p.first; });
                if (g == groups.end()) g = groups.insert(g, {rule, {}});
                g->second.push_back(b.get());
            }
        for (const auto& [rule, group] : groups) {
            // An enclosing CTA that also normalizes the entire state needs no global scratch merge.
            if (rule->law == 3 && in_cta() && group.size() == rule->vs.size()
                && std::ranges::all_of(group, [&](const Bind* b) {
                       return bound_[b->v].size() == 2 && bound_[b->v].front()->kind == Kind::Global
                           && std::ranges::find(spec_.outs, b->v) == spec_.outs.end() && local(b->v);
                   }))
                continue;
            merge(*rule, group);
        }
        for (auto it = scope.rbegin(); it != scope.rend(); ++it) {
            auto& b = **it;
            if (b.cnt_buf && !touched_[*b.cnt_buf]) {
                std::erase(*alloc_.back(), *b.cnt_buf);
                std::erase_if(*out_.back(), [&](const Stmt& s) { return s.k == StK::Init && s.buf == *b.cnt_buf; });
            }
            bound_[b.v].pop_back();
            if (bound_[b.v].empty()) continue;
            if (b.kind == Kind::Carry && lifted(b.v)) continue;
            auto& below = *bound_[b.v].back();
            bool out    = std::ranges::find(spec_.outs, b.v) != spec_.outs.end();
            if (b.kind != Kind::Carry && !(b.kind == Kind::Keep && out)) continue;
            if (b.kind == Kind::Carry && !b.written) continue;
            if (b.kind == Kind::Carry && !out && below.kind == Kind::Global && local(b.v)) continue;
            auto rs      = b.box;
            bool covered = true;
            if (below.kind != Kind::Global)
                for (size_t i = 0; i != rs.size(); ++i) {
                    bool same_box = same(rs[i].lo, below.box[i].lo) && same(rs[i].hi, below.box[i].hi);
                    bool inside   = is_cst(below.box[i].lo) && is_cst(below.box[i].hi)
                                 && below.box[i].lo->c <= rs[i].bound.lo && rs[i].bound.hi <= below.box[i].hi->c;
                    if (same_box || inside) continue;
                    rs[i].lo   = max(rs[i].lo, below.box[i].lo);
                    rs[i].hi   = min(rs[i].hi, below.box[i].hi);
                    rs[i].size = std::nullopt;
                    covered    = false;
                }
            std::vector<Ex> q(rs.size());
            bool acc = b.kind == Kind::Carry && !complete(b);
            if (acc && below.kind == Kind::Global && b.first_red && b.owner.empty() && names(b.v, *root_) == 1) {
                {
                    Stmt w;
                    w.k  = StK::When;
                    w.lo = b.first_red;
                    w.hi = cst(1);
                    out_.push_back(&w.body);
                    nest(rs, 0, q, [&] { store(below, cell(below, q), value(b, cell(b, q)), false); });
                    out_.pop_back();
                    emit(std::move(w));
                }
                {
                    Stmt w;
                    w.k  = StK::When;
                    w.lo = cst(0);
                    w.hi = b.first_red;
                    out_.push_back(&w.body);
                    nest(rs, 0, q, [&] { store(below, cell(below, q), value(b, cell(b, q)), true, true); });
                    out_.pop_back();
                    emit(std::move(w));
                }
                first_overwrites_[below.buf] = true;
            } else {
                auto flush = [&] { store(below, cell(below, q), value(b, cell(b, q)), acc); };
                if (!b.owner.empty() && covered)
                    part_nest(b, rs, 0, q, flush);
                else
                    nest(rs, 0, q, flush);
                if (!acc && covered) overwritten_[below.buf] = true;
            }
        }
        scopes_.pop_back();
        splits_.pop_back();
        lifts_.pop_back();
    }

    void maybe_rescale_inplace() {
        auto& scope = scopes_.back();
        for (auto& bp : scope) {
            auto& bm = *bp;
            if (bm.kind != Kind::Carry || !bm.written || bm.rescaled || bound_[bm.v].size() < 2) continue;
            auto rule = lifted(bm.v);
            if (!rule || rule->law != 3 || rule->vs.size() < 3 || rule->vs[0] != bm.v) continue;
            size_t lv = rule->vs[1], ov = rule->vs[2];
            // Trigger in-place FlashAttention-2 rescaling when `o` is NOT re-carried in this inner scope
            // (so `o` accumulates directly into the outer carry `o_old`).
            auto in_scope = [&](size_t v) {
                return std::ranges::any_of(scope, [&](const auto& b) { return b->kind == Kind::Carry && b->v == v; });
            };
            if (in_scope(ov) || bound_[ov].empty() || bound_[ov].back()->kind != Kind::Carry) continue;
            if (bound_[lv].size() < (in_scope(lv) ? 2 : 1)) continue;
            auto& lm      = *bound_[bm.v][bound_[bm.v].size() - 2];
            auto& l_old   = in_scope(lv) ? *bound_[lv][bound_[lv].size() - 2] : *bound_[lv].back();
            auto& o_old   = *bound_[ov].back();
            auto mdims    = spec_.vals[bm.v].dims;
            bool threads  = in_cta();
            // 1. Rescale `o_old *= exp_sub(m_old, max(m_old, m_loc))` before `m_old` is overwritten.
            {
                const auto& dims = spec_.vals[ov].dims;
                std::vector<Ex> q(o_old.box.size());
                auto rescale_o = [&] {
                    std::vector<Ex> qm;
                    for (auto d : mdims) {
                        auto it = std::ranges::find(dims, d);
                        if (it == dims.end())
                            throw Violation{std::format("the lifted v{} lacks an axis of its maximum v{}", ov, bm.v)};
                        qm.push_back(q[size_t(it - dims.begin())]);
                    }
                    auto m_old = value(lm, cell(lm, qm)), m_loc = value(bm, cell(bm, qm));
                    auto m_new = op(ScK::Comb, 1, {m_old, m_loc});
                    auto keep  = op(ScK::Op, 5, {m_old, m_new});
                    auto oc    = cell(o_old, q);
                    store(o_old, oc, op(ScK::Op, 1, {value(o_old, oc), keep}), false);
                };
                if (!o_old.owner.empty()) {
                    auto tile = o_old.box;
                    part_nest(o_old, tile, 0, q, rescale_o);
                } else {
                    nest(o_old.box, 0, q, rescale_o, threads);
                }
            }
            // 2. Rescale `l_old *= keep`, set `m_old = m_new`, and set `m_loc = m_new` so `prob` computes `exp(S - m_new)`.
            {
                std::vector<Ex> q(bm.box.size());
                auto rescale_ml = [&] {
                    auto mc    = cell(lm, q);
                    auto bmc   = cell(bm, q);
                    auto m_old = value(lm, mc), m_loc = value(bm, bmc);
                    auto m_new = op(ScK::Comb, 1, {m_old, m_loc});
                    auto keep  = op(ScK::Op, 5, {m_old, m_new});
                    auto lc    = cell(l_old, q);
                    store(l_old, lc, op(ScK::Op, 1, {value(l_old, lc), keep}), false);
                    store(lm, mc, m_new, false);
                    store(bm, bmc, m_new, false);
                };
                if (!bm.owner.empty()) {
                    auto tile = bm.box;
                    part_nest(bm, tile, 0, q, rescale_ml);
                } else {
                    nest(bm.box, 0, q, rescale_ml, threads);
                }
            }
            bm.rescaled = true;
        }
    }

    void block(std::span<const NodeP> kids, const SRs& r) {
        blocks_.push_back(kids);
        open();
        for (size_t i = 0; i != kids.size(); ++i) {
            if (kids[i]->kind == Sched_ctor::Keep)
                keep(*kids[i], kids.subspan(i + 1), r);
            else if (kids[i]->kind == Sched_ctor::Carry)
                carry(*kids[i], r, kids.subspan(i + 1));
            else
                exec(*kids[i], r);
            maybe_rescale_inplace();
        }
        close();
        blocks_.pop_back();
    }

    void keep(const Node& n, std::span<const NodeP> rest, const SRs& r) {
        if (n.pre) {
            if (n.lay.value_or(0) != 0)
                throw Violation{"`prepacked` in a layout is not lowered: a kernel takes its inputs in row-major order"};
            return;
        }
        auto inner = keep_ranges(n, rest, r);
        auto fresh = inner;
        bool held  = n.slide.has_value();
        if (n.slide)
            for (auto v : n.vs) {
                auto it = rings_.find({&n, v});
                if (it == rings_.end() || it->second.scope != alloc_.back()) continue;
                const auto& dims = spec_.vals[v].dims;
                for (size_t i = 0; i != dims.size(); ++i)
                    held &= inner[dims[i]].cap <= it->second.cap[i];
            }
        if (held) fresh[*n.slide] = unheld(n, rest, r, inner);
        std::vector<size_t> init_bufs;
        size_t before_init = out_.back()->size();
        for (auto v : n.vs) {
            const auto& dims = spec_.vals[v].dims;
            SRs box;
            for (auto d : dims)
                box.push_back(inner[d]);
            const Bind* inh = nullptr;
            if (n.mem == 0 && !n.slide && !n.lay && in_cta() && n.vs.size() == 1 && spec_.vals[v].red.empty()) {
                auto h = holder(spec_.vals[v], box);
                if (h && !h->owner.empty() && h->owner.repl == 1) inh = h;
            }
            scopes_.back().push_back(bind(v, Kind::Keep, std::move(box), 1, 0, n.lay, nullptr, {}, 1, inh));
            auto& b = *scopes_.back().back();
            bound_[v].push_back(&b);
            if (n.slide) {
                b.ring  = size_t(std::ranges::find(dims, size_t(*n.slide)) - dims.begin());
                auto it = rings_.find({&n, v});
                if (!held || it == rings_.end() || it->second.scope != alloc_.back()) {
                    Ring ring{alloc_.back(), b.buf, {}, b.stride, b.cells};
                    for (const auto& x : b.box)
                        ring.cap.push_back(std::max<Int>(1, x.cap));
                    it = rings_.insert_or_assign({&n, v}, std::move(ring)).first;
                }
                b.buf      = it->second.buf;
                b.stride   = it->second.stride;
                b.cells    = it->second.cells;
                b.ring_cap = it->second.cap[*b.ring];
            }
            if (spec_.vals[v].red.empty()) continue;
            if (!n.slide) {
                init(b);
                init_bufs.push_back(b.buf);
                continue;
            }
            SRs rs;
            for (auto d : dims)
                rs.push_back(fresh[d]);
            std::vector<Ex> q(dims.size());
            nest(rs, 0, q, [&] { store(b, cell(b, q), op(ScK::Ident, spec_.vals[v].comb, {}), false); });
        }
        size_t after_init = out_.back()->size();
        auto saved        = std::exchange(fill_, &n.vs);
        exec(*n.kids[0], fresh);
        fill_ = saved;
        if (!init_bufs.empty()) {
            auto& stmts = *out_.back();
            std::vector<size_t> dead;
            std::span<const Stmt> body_span(stmts.data() + after_init, stmts.size() - after_init);
            for (auto buf : init_bufs)
                if (overwritten_[buf] && !reads_or_acc(buf, body_span)) dead.push_back(buf);
            for (auto buf : dead)
                for (size_t k = before_init; k < after_init; ++k)
                    if (stmts[k].k == StK::Init && stmts[k].buf == buf) {
                        stmts.erase(stmts.begin() + ptrdiff_t(k));
                        --after_init;
                        break;
                    }
        }
    }

    /// The part of a ring's box along its axis that the previous step of the enclosing loop does not hold.
    SR unheld(const Node& n, std::span<const NodeP> rest, const SRs& r, const SRs& inner) {
        auto s = size_t(*n.slide);
        for (auto v : n.vs)
            if (std::ranges::find(spec_.vals[v].dims, s) == spec_.vals[v].dims.end())
                throw Violation{std::format("the `ring` of v{} slides along an axis the value lacks", v)};
        if (steps_.empty() || steps_.back().par) return inner[s];
        const auto& step = steps_.back();
        auto prev        = r;
        prev[step.d]     = {sub(r[step.d].lo, cst(step.ts)), r[step.d].lo, step.ts, step.ts, r[step.d].bound};
        auto was         = keep_ranges(n, rest, prev);
        for (auto v : n.vs)
            for (auto d : spec_.vals[v].dims)
                if (d != s && !(same(was[d].lo, inner[d].lo) && same(was[d].hi, inner[d].hi))) return inner[s];
        static constexpr Int far = Int(1) << 40;
        auto first               = add(inner[s].lo, mul(sub(r[step.d].lo, step.lo), far));
        auto res                 = inner[s];
        res.lo                   = max(inner[s].lo, min(min(was[s].hi, inner[s].hi), first));
        res.size.reset();
        return res;
    }

    void carry(const Node& n, const SRs& r, std::span<const NodeP> rest = {}) {
        for (auto v : n.vs) {
            const auto& val = spec_.vals[v];
            if (val.red.empty()) throw Violation{std::format("`carry` of v{}, which is not a reduction", v)};
            SRs box;
            for (auto d : val.dims)
                box.push_back(r[d]);
            size_t lanes = 1, axis = 0;
            for (auto s = splits_.rbegin(); s != splits_.rend() && lanes == 1; ++s)
                for (const auto& rule : *s)
                    if (rule.vs.empty() ? std::ranges::find(val.red, rule.r) != val.red.end()
                                        : std::ranges::find(rule.vs, v) != rule.vs.end())
                        lanes = rule.u, axis = rule.r;
            auto rule  = lifted(v);
            auto ak    = atom_of(v, rest);
            bool has_f = !fragment(ak).empty();
            auto dealt = lanes == 1 && !rule ? dealer(v, box, rest) : nullptr;
            if (lanes == 1 && !rule && n.mem == 0 && in_cta() && has_f) dealt = warp_dealer(v, box, rest);
            if (lanes == 1 && rule && rule->law == 3 && n.mem == 0 && in_cta() && has_f)
                dealt = warp_dealer(v, box, rest);
            auto frag = dealt ? fragment(ak) : std::vector<std::pair<Int, Int>>{};
            auto repl = dealt ? frag_repl(ak) : Int(1);
            if (!frag.empty() && frag.size() < box.size()) {
                std::vector<std::pair<Int, Int>> padded;
                size_t fi = 0;
                for (const auto& bx : box)
                    if (box.size() - padded.size() > frag.size() - fi && bx.size && *bx.size == 1)
                        padded.push_back({1, 1});
                    else if (fi < frag.size())
                        padded.push_back(frag[fi++]);
                if (padded.size() == box.size() && fi == frag.size()) frag = std::move(padded);
            }
            if (!frag.empty() && frag.size() != box.size()) throw Violation{"an atom's fragment has other axes than what it accumulates"};
            scopes_.back().push_back(bind(v, Kind::Carry, std::move(box), lanes, axis, {}, dealt, frag, repl));
            auto& b = *scopes_.back().back();
            bound_[v].push_back(&b);
            init(b);
            if (auto rule = lifted(v); rule && rule->law == 4 && rule->vs[1] == v) {
                b.cnt_buf = scratch(b.cells);
                Stmt init_cnt;
                init_cnt.k    = StK::Init;
                init_cnt.buf  = *b.cnt_buf;
                init_cnt.comb = 0;
                emit(std::move(init_cnt));
            }
            Ex points = cst(1);
            for (auto d : val.red)
                if (points) points = is_cst(points) ? mul(sub(r[d].hi, r[d].lo), points->c) : Ex{};
            b.count = points;
            if (in_peel_ == 0 && lanes == 1 && !lifted(v) && !dealt) {
                Ex sum  = cst(0);
                bool ok = true;
                for (auto d : val.red) {
                    if (same(r[d].lo, cst(0)) && same(r[d].hi, cst(Int(spec_.ext[d])))) continue;
                    bool found = false, first_zero = false;
                    for (const auto& st : steps_) {
                        if (st.d != d) continue;
                        if (st.par) {
                            ok = false;
                            break;
                        }
                        if (!found) first_zero = same(st.lo, cst(0));
                        found = true;
                    }
                    if (!ok || !found || !first_zero || r[d].bound.lo != 0) {
                        ok = false;
                        break;
                    }
                    sum = add(std::move(sum), r[d].lo);
                }
                if (ok && !is_cst(sum)) b.first_red = std::move(sum);
            }
        }
    }

    /// The symbolic counterpart of `ir::keep_ranges`.
    SRs keep_ranges(const Node& keep, std::span<const NodeP> rest, const SRs& r) {
        auto res = r;
        std::vector<bool> set(r.size());
        for (auto v : keep.vs) {
            const auto& val = spec_.vals[v];
            std::vector<std::optional<SR>> box(val.dims.size());
            foot_block(v, box, rest, r, nullptr);
            bool out = std::ranges::find(spec_.outs, v) != spec_.outs.end();
            for (size_t i = 0; i != box.size(); ++i) {
                auto d = val.dims[i];
                auto b = box[i] ? *box[i] : SR{cst(0), cst(0), 0, 0, {0, 0}};
                if (out) b = box[i] ? hull(b, r[d]) : r[d];
                res[d] = set[d] ? hull(res[d], b) : b;
                set[d] = true;
            }
            for (auto d : val.red)
                res[d] = whole(Int(spec_.ext[d]));
        }
        return res;
    }

    using FootBox = std::vector<std::optional<SR>>;

    bool
    foot_block(size_t v, FootBox& box, std::span<const NodeP> kids, const SRs& r, const std::vector<size_t>* fill) {
        for (size_t i = 0; i != kids.size(); ++i) {
            const auto& k = *kids[i];
            if (k.kind != Sched_ctor::Keep || k.pre) {
                foot_node(v, box, k, r, fill);
                continue;
            }
            foot_node(v, box, *k.kids[0], keep_ranges(k, kids.subspan(i + 1), r), &k.vs);
            if (std::ranges::find(k.vs, v) != k.vs.end()) return true;
        }
        return false;
    }

    void foot_node(size_t v, FootBox& box, const Node& n, const SRs& r, const std::vector<size_t>* fill) {
        switch (n.kind) {
            case Sched_ctor::Atom: foot_reads(v, box, n.vs[0], r); break;
            case Sched_ctor::Hole:
                if (fill)
                    for (auto w : *fill)
                        foot_reads(v, box, w, r);
                break;
            case Sched_ctor::Block: foot_block(v, box, n.kids, r, fill); break;
            case Sched_ctor::Keep:
                if (!n.pre) foot_node(v, box, *n.kids[0], keep_ranges(n, {}, r), &n.vs);
                break;
            case Sched_ctor::Either: {
                auto it = choice_.find(&n);
                foot_node(v, box, *n.kids[it == choice_.end() ? 0 : it->second], r, fill);
                break;
            }
            default:
                for (const auto& k : n.kids)
                    foot_node(v, box, *k, r, fill);
        }
    }

    void foot_reads(size_t v, FootBox& box, size_t w, const SRs& r) {
        if (w == v) {
            const auto& dims = spec_.vals[v].dims;
            for (size_t i = 0; i != dims.size(); ++i)
                box[i] = box[i] ? hull(*box[i], r[dims[i]]) : r[dims[i]];
            return;
        }
        for (const auto& a : spec_.vals[w].reads) {
            const auto& u = spec_.vals[a.v];
            if (a.v == v) {
                for (size_t i = 0; i != a.idx.size(); ++i) {
                    auto im = image(spec_, a, i, r);
                    box[i]  = box[i] ? hull(*box[i], im) : im;
                }
            } else if (facts_.inlined[a.v]) {
                auto inner = r;
                for (size_t i = 0; i != a.idx.size(); ++i)
                    inner[u.dims[i]] = image(spec_, a, i, r);
                foot_reads(v, box, a.v, inner);
            }
        }
    }

    static constexpr Int peel_below = 64;
    /// From this id on, an atom computes its box at once and lowering keeps the box as one statement.
    static constexpr u64 collective = 64;

    const Spec& spec_;
    const Facts& facts_;
    std::span<const u64> holes_;
    const std::map<const Node*, size_t>& choice_;
    Int target_lanes_  = 8;
    bool collapse_par_ = false;
    Prog prog_;
    size_t vars_ = 0;
    std::vector<bool> touched_;
    std::vector<bool> first_overwrites_;
    std::vector<bool> overwritten_;
    std::vector<bool> has_raw_acc_;
    int in_peel_ = 0;
    std::map<size_t, SR> var_range_;
    std::vector<std::vector<Stmt>*> out_;
    std::vector<std::vector<size_t>*> alloc_;
    std::vector<std::vector<Bind*>> bound_;
    std::vector<std::optional<size_t>> param_;
    std::vector<std::unique_ptr<Bind>> globals_;
    std::vector<std::vector<std::unique_ptr<Bind>>> scopes_;
    std::vector<std::span<const NodeP>> blocks_;
    const Node* root_ = nullptr;
    std::vector<std::vector<SplitRule>> splits_;
    std::vector<std::vector<LiftRule>> lifts_;
    std::vector<Step> steps_;
    std::map<std::pair<const Node*, size_t>, Ring> rings_;
    const std::vector<size_t>* fill_ = nullptr;
};

/// The threads `[lo, hi)` of each of the blocks `[cta_lo, cta_hi)`; a negative `lo` stands for all threads.
struct Team {
    Int cta_lo = 0, cta_hi = 0;
    Int lo = -1, hi = 0;

    bool within(const Team& t) const {
        return t.lo < 0 || (lo >= 0 && t.cta_lo <= cta_lo && cta_hi <= t.cta_hi && t.lo <= lo && hi <= t.hi);
    }
};

std::string show(const Team& t) {
    auto blocks = t.cta_hi - t.cta_lo == 1 ? std::format("block {}", t.cta_lo)
                                           : std::format("blocks [{}, {})", t.cta_lo, t.cta_hi);
    return std::format("threads [{}, {}) of {}", t.lo, t.hi, blocks);
}

struct Machine {
    static constexpr Int unbounded = Int(1) << 40;
    static constexpr u64 cta = 1, thread = 2;

    enum class Space { Global, Shared, Reg };
    struct CellSync {
        u64 w_epoch = 0, r_epoch = 0;
        Team w_team{}, r_team{};
        bool r_multi = false;
    };

    const Prog& prog;
    std::vector<Int> vars;
    std::vector<std::vector<double>> bufs;
    std::vector<Space> space            = std::vector<Space>(prog.bufs.size(), Space::Global);
    std::vector<std::vector<Team>> held = std::vector<std::vector<Team>>(prog.bufs.size());
    std::vector<std::vector<CellSync>> sync = std::vector<std::vector<CellSync>>(prog.bufs.size());
    Team team{};
    Int cta_nt   = 0;
    u64 epoch    = 1;
    bool kernel  = false, atom = false, in_thread = false, calm = false, tail = false;

    void barrier() { ++epoch; }

    static bool same_team(const Team& a, const Team& b) { return a.within(b) && b.within(a); }

    bool writes_shared(const std::vector<Stmt>& ss) const {
        for (const auto& s : ss) {
            if ((s.k == StK::Store || s.k == StK::Init) && space[s.buf] == Space::Shared) return true;
            if (writes_shared(s.body)) return true;
        }
        return false;
    }

    static bool reads_sc(const Sc& sc, size_t buf) {
        if (!sc) return false;
        if (sc->k == ScK::Load && sc->buf == buf) return true;
        for (const auto& a : sc->args)
            if (reads_sc(a, buf)) return true;
        return false;
    }

    static bool reads_buf(const std::vector<Stmt>& ss, size_t buf) {
        for (const auto& s : ss) {
            if (s.k == StK::Store && reads_sc(s.val, buf)) return true;
            if (reads_buf(s.body, buf)) return true;
        }
        return false;
    }

    bool writes_shared_read_by(const std::vector<Stmt>& reader, std::span<const Stmt> writer) const {
        for (const auto& s : writer) {
            if ((s.k == StK::Store || s.k == StK::Init) && space[s.buf] == Space::Shared && reads_buf(reader, s.buf))
                return true;
            if (writes_shared_read_by(reader, s.body)) return true;
        }
        return false;
    }

    bool is_shared_fill(const Stmt& s) const {
        if (s.k != StK::For || s.at != thread || s.at_n == 0) return false;
        return writes_shared(s.body);
    }

    Int ex(const Ex& e) const {
        switch (e->k) {
            case ExK::Const: return e->c;
            case ExK::Var: return vars[size_t(e->c)];
            case ExK::Add: return ex(e->a) + ex(e->b);
            case ExK::Sub: return ex(e->a) - ex(e->b);
            case ExK::Mul: return ex(e->a) * e->c;
            case ExK::Div: return floor_div(ex(e->a), e->c);
            case ExK::Mod: return ex(e->a) - floor_div(ex(e->a), e->c) * e->c;
            case ExK::Min: return std::min(ex(e->a), ex(e->b));
            case ExK::Max: return std::max(ex(e->a), ex(e->b));
            case ExK::Xor: return ex(e->a) ^ ex(e->b);
        }
        return 0;
    }

    /// The threads that access cell `i` of the register buffer `buf`: a collective atom spreads its cells over its team.
    Team accessor(size_t buf, Int i) const {
        const auto& b = prog.bufs[buf];
        if (!atom || b.execs <= 1) return team;
        if (team.lo < 0 || team.hi - team.lo != b.execs)
            throw Violation{std::format("a collective atom on buffer {} needs a team of {} threads", buf, b.execs)};
        auto t = team.lo + i / b.own % b.execs;
        return {team.cta_lo, team.cta_hi, t, t + 1};
    }

    Team shared_actor(size_t buf, Int i) const {
        if (atom && prog.bufs[buf].execs > 1) return accessor(buf, i);
        if (in_thread) return team;
        return {team.cta_lo, team.cta_hi, 0, 1};
    }

    double& at(size_t buf, const Ex& idx, bool read = true, bool write = false) {
        auto i = ex(idx);
        if (prog.bufs[buf].repl > 1) {
            if (team.lo < 0 || team.hi - team.lo != 1)
                throw Violation{std::format("replicated register buffer {} accessed outside a lane team", buf)};
            i += (team.lo % prog.bufs[buf].repl) * prog.bufs[buf].own;
        }
        if (i < 0 || size_t(i) >= bufs[buf].size())
            throw Violation{std::format("the loop program accesses buffer {} at {} of {}", buf, i, bufs[buf].size())};
        if (prog.bufs[buf].own != 0 || space[buf] == Space::Reg) {
            auto t  = accessor(buf, i);
            auto& h = held[buf][size_t(i)];
            if (read && !t.within(h))
                throw Violation{
                    std::format("{} read register cell {} of buffer {}, which {} hold", show(t), i, buf, show(h))};
            if (write) h = t;
        } else if (kernel && space[buf] == Space::Shared) {
            auto t  = shared_actor(buf, i);
            auto& c = sync[buf][size_t(i)];
            if (read) {
                if (c.w_epoch == epoch && !t.within(c.w_team))
                    throw Violation{std::format("{} read shared cell {} of buffer {} written by {} without a barrier",
                                                show(t), i, buf, show(c.w_team))};
                if (c.r_epoch != epoch) {
                    c.r_epoch = epoch;
                    c.r_team  = t;
                    c.r_multi = false;
                } else if (!same_team(t, c.r_team)) {
                    c.r_multi = true;
                }
            }
            if (write) {
                if (c.r_epoch == epoch && (c.r_multi || !same_team(t, c.r_team)))
                    throw Violation{std::format("{} overwrote shared cell {} of buffer {} read by {} without a barrier",
                                                show(t), i, buf, show(c.r_team))};
                if (c.w_epoch == epoch && !same_team(t, c.w_team))
                    throw Violation{std::format("{} wrote shared cell {} of buffer {} also written by {} without a barrier",
                                                show(t), i, buf, show(c.w_team))};
                c.w_epoch = epoch;
                c.w_team  = t;
            }
        }
        return bufs[buf][size_t(i)];
    }

    double sc(const Sc& s) {
        switch (s->k) {
            case ScK::Load: return at(s->buf, s->idx);
            case ScK::Ident: return identity(s->op);
            case ScK::Count: {
                auto n = ex(s->idx);
                return active_math_spec() == MathSpec::Strict ? double(float(n)) : double(n);
            }
            case ScK::Guard: {
                auto x = sc(s->args[0]);
                auto i = ex(s->idx);
                return i >= 0 && i < Int(s->op) ? x : 0.0;
            }
            case ScK::Comb: return combine(s->op, sc(s->args[0]), sc(s->args[1]));
            case ScK::Op: {
                std::vector<double> r;
                for (const auto& a : s->args)
                    r.push_back(sc(a));
                return s->fn ? call(s->fn, r) : apply(s->op, r);
            }
        }
        return 0;
    }

    void alloc(const std::vector<size_t>& bs) {
        for (auto b : bs) {
            const auto& info = prog.bufs[b];
            if (!kernel)
                space[b] = Space::Global;
            else if (info.own > 0 || in_thread)
                space[b] = Space::Reg;
            else
                space[b] = Space::Shared;
            if (kernel && cta_nt > 0 && info.own > 0 && info.cells > cta_nt * info.own)
                throw Violation{std::format("buffer {} needs {} executors of {} cells, exceeding CTA's {} threads", b,
                                            (info.cells + info.own - 1) / info.own, info.own, cta_nt)};
            bufs[b].assign(size_t(info.cells), std::numeric_limits<double>::quiet_NaN());
            held[b].assign(size_t(info.cells), Team{});
            sync[b].assign(size_t(info.cells), CellSync{});
        }
    }

    /// How many teams of `units` units at `at` the loops at the head of `ss` take.
    Int fanout(const std::vector<Stmt>& ss, u64 at, u64 units) const {
        if (ss.empty() || ss[0].k != StK::For || ss[0].at != at || ss[0].at_n != units) return 1;
        const auto& g = ss[0];
        auto len      = std::max<Int>(0, ex(g.hi) - ex(g.lo));
        return (len + g.step - 1) / g.step * fanout(g.body, at, units);
    }

    /// The units of `[lo, hi)` that run step `k` of the loop `f`, as `sgpu` deals them out.
    std::pair<Int, Int> share(const Stmt& f, Int k, Int lo, Int hi) const {
        auto u     = Int(f.at_n);
        auto below = fanout(f.body, f.at, f.at_n);
        if (hi >= unbounded) return {lo + k * below * u, lo + (k + 1) * below * u};
        auto n = (hi - lo) / u;
        if (n == 0)
            throw Violation{std::format("team of {} threads is too small for a loop taking {} threads per step",
                                        hi - lo, u)};
        if (u == 1 && below >= n) below = n;
        if (below == 0 || n % below != 0) below = 1;
        auto mine = k % ((n + below - 1) / below);
        return {lo + mine * below * u, lo + (mine + 1) * below * u};
    }

    Team deal(const Stmt& f, Int k) const {
        auto t = team;
        if (!kernel || f.at_n == 0) return t;
        if (f.at == cta) std::tie(t.cta_lo, t.cta_hi) = share(f, k, t.cta_lo, t.cta_hi);
        if (f.at == thread) std::tie(t.lo, t.hi) = share(f, k, std::max<Int>(0, t.lo), t.lo < 0 ? unbounded : t.hi);
        return t;
    }

    void run(const std::vector<Stmt>& ss) {
        for (size_t idx = 0; idx != ss.size(); ++idx) {
            const auto& s = ss[idx];
            bool is_last  = idx + 1 == ss.size();
            switch (s.k) {
                case StK::For: {
                    auto saved       = team;
                    auto saved_nt    = cta_nt;
                    bool saved_tail  = tail;
                    bool launch      = !kernel && s.par;
                    bool enters_thr  = kernel && !in_thread && s.at == thread && s.at_n > 0;
                    bool is_pipeline = kernel && !in_thread && s.at == 0 && s.ahead >= 2;
                    size_t nf        = 0;
                    if (is_pipeline)
                        while (nf < s.body.size() && is_shared_fill(s.body[nf]))
                            ++nf;
                    if (nf == 0) is_pipeline = false;
                    Int k = 0;
                    for (Int i = ex(s.lo), e = ex(s.hi); i < e; i += s.step, ++k) {
                        vars[s.var] = i;
                        if (launch) {
                            kernel     = true;
                            cta_nt     = Int(s.nt);
                            auto below = fanout(s.body, cta, 1);
                            team       = {k * below, (k + 1) * below, 0, s.nt > 0 ? Int(s.nt) : unbounded};
                            barrier();
                        } else {
                            team = saved;
                            team = deal(s, k);
                        }
                        bool prev_thr = in_thread;
                        if (enters_thr) in_thread = true;
                        alloc(s.allocs);
                        if (is_pipeline) {
                            std::vector<Stmt> filling(s.body.begin(), s.body.begin() + ptrdiff_t(nf));
                            std::vector<Stmt> using_ss(s.body.begin() + ptrdiff_t(nf), s.body.end());
                            tail = false;
                            run(filling);
                            barrier();
                            bool prev_calm = std::exchange(calm, true);
                            tail           = true;
                            run(using_ss);
                            calm = prev_calm;
                            tail = saved_tail;
                            barrier();
                        } else {
                            tail = false;
                            run(s.body);
                            tail = saved_tail;
                        }
                        in_thread = prev_thr;
                    }
                    team   = saved;
                    cta_nt = saved_nt;
                    tail   = saved_tail;
                    if (enters_thr && !s.no_sync) {
                        std::span<const Stmt> rest(ss.data() + idx + 1, ss.size() - idx - 1);
                        bool hazard    = writes_shared(s.body) || writes_shared_read_by(s.body, rest);
                        bool calm_sync = !(tail && is_last) && hazard;
                        if (!calm || calm_sync) barrier();
                    }
                    if (launch) kernel = false;
                    break;
                }
                case StK::When:
                    if (ex(s.lo) < ex(s.hi)) {
                        bool saved_tail = std::exchange(tail, tail && is_last);
                        run(s.body);
                        tail = saved_tail;
                    }
                    break;
                case StK::Init: {
                    std::ranges::fill(bufs[s.buf], identity(s.comb));
                    std::ranges::fill(held[s.buf], Team{});
                    std::ranges::fill(sync[s.buf], CellSync{});
                    bool next_sh_init = !is_last && ss[idx + 1].k == StK::Init && ss[idx + 1].buf != s.buf
                                     && space[ss[idx + 1].buf] == Space::Shared;
                    if (kernel && !in_thread && space[s.buf] == Space::Shared && !next_sh_init) barrier();
                    break;
                }
                case StK::Atom: {
                    if (s.at == 75) {
                        // `quad_reduce_4`: lane-local accumulation via explicit `par lane` loops, then 4-lane quad exchange.
                        run(s.body);
                        const auto& b = prog.bufs[s.buf];
                        if (team.lo < 0 || team.hi - team.lo != 32 || b.repl != 4 || b.own <= 0)
                            throw Violation{"quad_reduce_4 requires a 32-thread warp and a quad-replicated register carry"};
                        for (Int r = 0; r != 8; ++r) {
                            for (Int ri = 0; ri != b.own; ++ri) {
                                double acc = bufs[s.buf][size_t((team.lo + 4 * r) * b.own + ri)];
                                for (Int c = 1; c != 4; ++c)
                                    acc = combine(s.comb, acc, bufs[s.buf][size_t((team.lo + 4 * r + c) * b.own + ri)]);
                                for (Int c = 0; c != 4; ++c) {
                                    Int lane = team.lo + 4 * r + c;
                                    size_t sl = size_t(lane * b.own + ri);
                                    bufs[s.buf][sl] = acc;
                                    held[s.buf][sl] = {team.cta_lo, team.cta_hi, lane, lane + 1};
                                }
                            }
                        }
                        break;
                    }
                    auto saved = std::exchange(atom, true);
                    run(s.body);
                    atom = saved;
                    break;
                }
                case StK::Store: {
                    auto x    = sc(s.val);
                    auto& dst = at(s.buf, s.idx, s.acc, true);
                    dst       = s.acc ? combine(s.comb, dst, x) : x;
                    if (kernel && !in_thread && space[s.buf] == Space::Shared) barrier();
                    break;
                }
                case StK::Sync: barrier(); break;
            }
        }
    }
};

size_t count(const std::vector<Stmt>& ss) {
    size_t n = ss.size();
    for (const auto& s : ss)
        n += count(s.body);
    return n;
}

void first(const Node& n, std::map<const Node*, size_t>& choice) {
    if (n.kind == Sched_ctor::Either) choice.try_emplace(&n, 0);
    for (const auto& k : n.kids)
        first(*k, choice);
}

} // namespace

Ex span(const Ex& lo, const Ex& hi) { return sub(hi, lo); }

Prog lower(const Spec& spec,
           const Node& root,
           std::span<const u64> holes,
           const std::map<const Node*, size_t>& choice,
           u64 lanes,
           bool collapse_par) {
    auto all = choice;
    first(root, all);
    auto f = facts(spec, root, &all);
    return Lower(spec, f, holes, all, Int(lanes), collapse_par).go(root);
}

std::vector<std::vector<double>> run(const Spec& spec, const Prog& prog, const std::vector<std::vector<double>>& vals) {
    Machine m{prog, std::vector<Int>(prog.vars), std::vector<std::vector<double>>(prog.bufs.size())};
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (auto v = prog.bufs[b].param) {
            if (spec.vals[*v].input)
                m.bufs[b] = vals[*v];
            else
                m.bufs[b].assign(size_t(prog.bufs[b].cells), std::numeric_limits<double>::quiet_NaN());
        }
    for (size_t b = 0; b != prog.bufs.size(); ++b) {
        m.held[b].assign(size_t(prog.bufs[b].cells), Team{});
        m.sync[b].assign(size_t(prog.bufs[b].cells), Machine::CellSync{});
    }
    m.alloc(prog.allocs);
    m.run(prog.body);
    std::vector<std::vector<double>> res(spec.vals.size());
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (auto v = prog.bufs[b].param) res[*v] = std::move(m.bufs[b]);
    return res;
}

size_t count(const Prog& prog) { return count(prog.body); }

} // namespace mim::plug::sched::ir
