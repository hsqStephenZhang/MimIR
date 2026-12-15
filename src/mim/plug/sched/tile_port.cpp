#include "mim/plug/sched/tile_port.h"

#include <algorithm>
#include <bit>
#include <format>
#include <map>
#include <optional>
#include <ranges>
#include <set>

namespace mim::plug::sched::ir {

std::array<Int, 3> slot_coord(const TilePort& port, Int r, Int j) {
    std::array<Int, 3> x{};
    for (const auto& d : port.digits) {
        auto& i = d.col ? j : r;
        x[size_t(d.axis)] += i % d.extent * d.coef;
        i /= d.extent;
    }
    return x;
}

std::string TileConflict::str() const {
    return std::format("slot ({}, {}) needs element {} of the window, the layout holds it at {}", r, j, want, got);
}

std::expected<TileBind, TileConflict> bind_tile(const TilePort& port,
                                                const std::function<Int(std::array<Int, 3>)>& cell) {
    TileBind w{cell(slot_coord(port, 0, 0)), port.row_elems};
    if (port.rows > 1) w.stride = cell(slot_coord(port, 1, 0)) - w.base;
    // Overlapping rows would make a tile store clobber its own slots.
    if (w.stride < port.row_elems)
        return std::unexpected(TileConflict{1, 0, w.base + port.row_elems, w.base + w.stride});
    for (Int r = 0; r != port.rows; ++r)
        for (Int j = 0; j != port.row_elems; ++j)
            if (auto got = cell(slot_coord(port, r, j)), want = w.base + r * w.stride + j; got != want)
                return std::unexpected(TileConflict{r, j, want, got});
    return w;
}

u64 derive_lay(const TilePort& port, std::span<const MmaAxis> axes) {
    std::vector<TileDigit> cols;
    for (const auto& d : port.digits)
        if (d.col) cols.push_back(d);
    auto pos = [&](MmaAxis a) { return u64(std::ranges::find(axes, a) - axes.begin()); };
    if (cols.size() >= 2 && cols[1].axis != cols[0].axis)
        return lay::pair(pos(cols[1].axis), u64(cols[1].extent), pos(cols[0].axis), u64(cols[0].extent));
    auto inner = pos(cols[0].axis);
    return inner + 1 == axes.size() ? lay::Rows : lay::panel(inner, u64(port.row_elems));
}

u64 buffer_lay(const TilePort& port, std::span<const MmaAxis> axes, Int pair_ext, Int block) {
    auto lay = derive_lay(port, axes);
    auto pos = [&](MmaAxis a) { return u64(std::ranges::find(axes, a) - axes.begin()); };
    std::vector<TileDigit> rows, cols;
    for (const auto& d : port.digits)
        (d.col ? cols : rows).push_back(d);
    if (!lay::is_pair(lay) && rows.size() == 1 && cols.size() == 1 && rows[0].axis != cols[0].axis)
        lay = lay::pair(pos(rows[0].axis), u64(port.rows), pos(cols[0].axis), u64(port.row_elems));
    if (!lay::is_pair(lay)) return lay;
    auto pair_pos = (lay >> 3) & 7;
    auto v        = Int((lay >> 6) & 63);
    if (axes[pair_pos] == MmaAxis::K && block > 0 && block < pair_ext && std::has_single_bit(u64(block))
        && block % v == 0)
        lay |= u64(std::countr_zero(u64(block))) << 24;
    return lay;
}

namespace {

Int floor_div(Int a, Int b) { return a / b - (a % b != 0 && (a < 0) != (b < 0)); }

Int cut_at(const Cut& c, std::span<const Int> x) {
    Int s = Int(c.shift);
    for (const auto& t : c.terms)
        s += Int(t.c) * x[t.d];
    return floor_div(s, Int(c.den));
}

/// The tile atom `a` computes `C[m, n] += A[m, k] · B[k, n]` in the iteration dimensions `dim[M]`, `dim[N]`, `dim[K]`.
struct Contraction {
    std::array<size_t, 3> dim{};
    std::array<const Access*, 2> reads{};
    std::array<const TilePort*, 2> ports{};
};

std::optional<Contraction> contraction(const Spec& spec, const Node& a, const AtomSpec& atom) {
    if (a.vs.size() != 1) return {};
    const auto& c = spec.vals[a.vs[0]];
    if (c.dims.size() != 2 || c.red.size() != 1 || c.reads.size() != 2) return {};
    Contraction res{{c.dims[0], c.dims[1], c.red[0]}};
    for (size_t i = 0; i != 2; ++i) {
        std::set<size_t> used;
        for (const auto& cut : c.reads[i].idx)
            for (const auto& t : cut.terms)
                used.insert(t.d);
        res.reads[i] = &c.reads[i];
        if (used == std::set{res.dim[0], res.dim[2]})
            res.ports[i] = &atom.tile_ports[0];
        else if (used == std::set{res.dim[2], res.dim[1]})
            res.ports[i] = &atom.tile_ports[1];
        else
            return {};
    }
    return res;
}

const AtomSpec* tile_atom(const TargetSpec& target, u64 id) {
    const auto* a = target.find_atom(id);
    return a && a->tile_ports.size() == 3 ? a : nullptr;
}

void atoms_of(Node& n, const TargetSpec& target, std::vector<Node*>& out) {
    if (n.kind == Sched_ctor::Atom && tile_atom(target, n.atom)) out.push_back(&n);
    for (auto& k : n.kids)
        atoms_of(*k, target, out);
}

bool path_to(Node& n, const Node* goal, std::vector<Node*>& path) {
    path.push_back(&n);
    if (&n == goal) return true;
    for (auto& k : n.kids)
        if (path_to(*k, goal, path)) return true;
    path.pop_back();
    return false;
}

/// The `keep` of `v` that covers the last node of `path`, an ancestor or an earlier sibling in a `Block`, and the
/// index of the first node of `path` within it.
std::pair<Node*, size_t> keep_of(const std::vector<Node*>& path, size_t v) {
    auto has = [&](const Node* n) { return n->kind == Sched_ctor::Keep && std::ranges::contains(n->vs, v); };
    for (size_t i = path.size(); i-- != 0;) {
        if (has(path[i])) return {path[i], i + 1};
        if (i + 1 < path.size() && path[i]->kind == Sched_ctor::Block)
            for (auto& k : path[i]->kids) {
                if (k.get() == path[i + 1]) break;
                if (has(k.get())) return {k.get(), i + 1};
            }
    }
    return {nullptr, 0};
}

bool carries_tiles(const Node& n, const TargetSpec& target) {
    return n.kind == Sched_ctor::Block && std::ranges::any_of(n.kids, [&](const NodeP& k) {
               return k->kind == Sched_ctor::Carry && k->mem == target.reg_mem;
           });
}

/// The extent of axis `d` at `path[w]`, within the tiles of the loops above it.
Int extent_at(const Spec& spec, const std::vector<Node*>& path, size_t w, size_t d) {
    auto e = Int(spec.ext[d]);
    for (size_t i = 0; i != w; ++i)
        if (path[i]->kind == Sched_ctor::Over)
            for (const auto& t : path[i]->tiles)
                if (t.d == d && t.ts.kind == Size_ctor::Lit) e = std::min(e, Int(t.ts.n));
    return e;
}

/// The outermost tile of axis `d` from `path[w]` down to the accumulators in tiles: the part of a buffer that the
/// micro tiles below reuse together.
Int reuse_tile(const std::vector<Node*>& path, size_t w, size_t d, const TargetSpec& target) {
    for (size_t i = w; i != path.size() && !carries_tiles(*path[i], target); ++i)
        if (path[i]->kind == Sched_ctor::Over)
            for (const auto& t : path[i]->tiles)
                if (t.d == d && t.ts.kind == Size_ctor::Lit) return Int(t.ts.n);
    return 0;
}

} // namespace

std::vector<std::string> pad_tile_tails(Spec& spec, Node& root, const TargetSpec& target) {
    std::vector<Node*> atoms;
    atoms_of(root, target, atoms);
    std::map<size_t, Int> unit;
    std::set<size_t> tiled;
    for (auto* a : atoms) {
        const auto& atom = *tile_atom(target, a->atom);
        auto con         = contraction(spec, *a, atom);
        if (!con) continue;
        tiled.insert(a->vs[0]);
        std::vector<Node*> path;
        path_to(root, a, path);
        // Below the accumulator block the executor unrolls its loops, so their trip counts must not vary.
        std::array<Int, 3> u{atom.tile_shape[0], atom.tile_shape[1], atom.tile_shape[2]};
        for (auto* n : path) {
            if (n->kind == Sched_ctor::Block
                && std::ranges::any_of(n->kids, [](const NodeP& k) { return k->kind == Sched_ctor::Carry; }))
                break;
            if (n->kind == Sched_ctor::Over)
                for (const auto& t : n->tiles)
                    for (size_t ax = 0; ax != 2; ++ax)
                        if (t.d == con->dim[ax] && t.ts.kind == Size_ctor::Lit) u[ax] = Int(t.ts.n);
        }
        for (size_t ax = 0; ax != 3; ++ax)
            unit[con->dim[ax]] = std::max(unit[con->dim[ax]], u[ax]);
    }
    std::vector<std::string> notes;
    std::map<size_t, size_t> real;
    for (auto [d, u] : unit)
        if (auto e = Int(spec.ext[d]); e % u != 0) {
            real[d] = spec.ext.size();
            spec.ext.push_back(u64(e));
            spec.ext[d] = u64((e + u - 1) / u * u);
            notes.push_back(std::format("axis {}: {} padded to {}", d, e, spec.ext[d]));
        }
    if (real.empty()) return notes;
    for (size_t v = 0; v != spec.vals.size(); ++v)
        if (!spec.vals[v].input && !tiled.contains(v))
            for (auto d : spec.vals[v].red)
                if (real.contains(d))
                    throw Violation{
                        std::format("padding axis {} to whole tiles would change the reduction of v{}", d, v)};
    auto to_real  = [&](size_t d) { return real.contains(d) ? real[d] : d; };
    auto unit_cut = [](size_t d) { return Cut{{{d, 1}}, 0, 1}; };
    std::vector<bool> remapped(spec.vals.size(), false);
    for (size_t v = 0; v != spec.vals.size(); ++v)
        if (auto& val = spec.vals[v];
            val.input && std::ranges::any_of(val.dims, [&](size_t d) { return real.contains(d); })) {
            std::ranges::transform(val.dims, val.dims.begin(), to_real);
            remapped[v] = true;
        }
    // A producer is not zero beyond the reduction axes it shares with a tile atom, so it and what it reads keep their
    // real extent, and the atom reads it through a zero-padded copy as it reads an input.
    auto padded_dim
        = [&](const Val& val) { return std::ranges::any_of(val.dims, [&](size_t d) { return real.contains(d); }); };
    std::vector<size_t> work;
    for (auto t : tiled)
        for (const auto& acc : spec.vals[t].reads)
            if (!spec.vals[acc.v].input && std::ranges::any_of(spec.vals[t].red, [&](size_t d) {
                    return real.contains(d)
                        && std::ranges::find(spec.vals[acc.v].dims, d) != spec.vals[acc.v].dims.end();
                }))
                work.push_back(acc.v);
    while (!work.empty()) {
        auto v = work.back();
        work.pop_back();
        if (remapped[v]) continue;
        auto& val = spec.vals[v];
        std::ranges::transform(val.dims, val.dims.begin(), to_real);
        for (auto& r : val.reads) {
            for (auto& cut : r.idx)
                for (auto& term : cut.terms)
                    term.d = to_real(term.d);
            if (!spec.vals[r.v].input && padded_dim(spec.vals[r.v])) work.push_back(r.v);
        }
        remapped[v] = true;
    }
    std::map<std::pair<size_t, std::vector<size_t>>, size_t> copies;
    for (size_t v = 0, n = spec.vals.size(); v != n; ++v)
        for (size_t i = 0; i != spec.vals[v].reads.size(); ++i) {
            auto acc = spec.vals[v].reads[i];
            if (!remapped[acc.v]) continue;
            if (!tiled.contains(v)) {
                if (!acc.pad) acc.off.assign(acc.idx.size(), 0);
                acc.pad               = true;
                spec.vals[v].reads[i] = acc;
                continue;
            }
            // The tile atom reads the zero-padded copy over the iteration axes of its access, in their order.
            std::vector<size_t> dims;
            for (const auto& cut : acc.idx)
                dims.push_back(cut.terms[0].d);
            auto [it, fresh] = copies.try_emplace({acc.v, dims}, spec.vals.size());
            if (fresh) {
                auto padded = acc;
                padded.pad  = true;
                padded.off.assign(acc.idx.size(), 0);
                spec.vals.push_back({false, dims, 0, {padded}, {}, 0});
            }
            Access copy{it->second, {}, {}, false};
            for (auto d : dims)
                copy.idx.push_back(unit_cut(d));
            spec.vals[v].reads[i] = copy;
        }
    for (auto& o : spec.outs) {
        auto dims = spec.vals[o].dims;
        if (std::ranges::none_of(dims, [&](size_t d) { return real.contains(d); })) continue;
        Access back{o, {}, {}, false};
        for (auto d : dims)
            back.idx.push_back(unit_cut(to_real(d)));
        std::ranges::transform(dims, dims.begin(), to_real);
        o = spec.vals.size();
        spec.vals.push_back({false, dims, 0, {back}, {}, 0});
        if (root.kind != Sched_ctor::Block) {
            auto inner = std::make_unique<Node>(std::move(root));
            root       = Node{};
            root.kind  = Sched_ctor::Block;
            root.kids.push_back(std::move(inner));
        }
        auto copy  = std::make_unique<Node>();
        copy->kind = Sched_ctor::Atom;
        copy->vs   = {o};
        root.kids.push_back(std::move(copy));
    }
    return notes;
}

std::vector<PortNote> derive_tile_ports(const Spec& spec, Node& root, const TargetSpec& target) {
    std::vector<PortNote> notes;
    std::vector<Node*> atoms;
    atoms_of(root, target, atoms);
    for (auto* a : atoms) {
        const auto& atom = *tile_atom(target, a->atom);
        auto con         = contraction(spec, *a, atom);
        if (!con) throw Violation{std::format("`{}` needs a contraction C[m, n] = Σ_k A[m, k] · B[k, n]", atom.name)};
        for (size_t i = 0; i != 2; ++i) {
            const auto& acc  = *con->reads[i];
            const auto& port = *con->ports[i];
            const auto& src  = spec.vals[acc.v];
            PortNote note{acc.v, i == 0 ? 'A' : 'B'};
            std::vector<MmaAxis> axes;
            for (const auto& cut : acc.idx) {
                if (cut.terms.size() != 1 || cut.terms[0].c != 1 || cut.den != 1)
                    throw Violation{std::format("`{}` reads operand v{} through a non-unit index", atom.name, acc.v)};
                axes.push_back(MmaAxis(std::ranges::find(con->dim, cut.terms[0].d) - con->dim.begin()));
            }
            note.lay = derive_lay(port, axes);
            std::vector<Node*> path;
            path_to(root, a, path);
            auto kd       = con->dim[2];
            auto lay_from = [&](size_t w) {
                return buffer_lay(port, axes, extent_at(spec, path, w, kd), reuse_tile(path, w, kd, target));
            };
            if (auto [k, w] = keep_of(path, acc.v); k) {
                note.action = k->pre ? "prepacked" : k->lay ? "kept" : src.input ? "keep" : "producer";
                if (k->lay)
                    note.lay = *k->lay;
                else
                    k->lay = note.lay = lay_from(w);
                notes.push_back(std::move(note));
                continue;
            }
            std::vector<Int> stride(src.dims.size(), 1);
            for (size_t j = src.dims.size(); j-- > 1;)
                stride[j - 1] = stride[j] * Int(spec.ext[src.dims[j]]);
            auto global = [&](std::array<Int, 3> x) {
                std::vector<Int> it(spec.ext.size(), 0);
                for (size_t ax = 0; ax != 3; ++ax)
                    it[con->dim[ax]] = x[ax];
                Int cell = 0;
                for (size_t j = 0; j != acc.idx.size(); ++j)
                    cell += stride[j] * cut_at(acc.idx[j], it);
                return cell;
            };
            if (src.input) {
                auto direct = bind_tile(port, global);
                if (direct) {
                    note.action = "direct";
                    notes.push_back(std::move(note));
                    continue;
                }
                note.why = direct.error().str();
            }
            // Wrapping `path[w]` runs the copy once per iteration of the loops above it, over the operand's box there.
            std::vector<Int> scope(spec.ext.begin(), spec.ext.end());
            Int runs = 1;
            std::optional<size_t> best;
            Int best_cost = 0, best_bytes = 0, best_runs = 0;
            for (size_t w = 0; w != path.size(); ++w) {
                std::vector<Int> last(scope.size()), first(scope.size(), 0);
                std::ranges::transform(scope, last.begin(), [](Int e) { return e - 1; });
                Int bytes = port.elem_bytes;
                for (const auto& cut : acc.idx)
                    bytes *= cut_at(cut, last) - cut_at(cut, first) + 1;
                if (w != 0 && bytes <= Int(target.l2_bytes) && (!best || runs * bytes <= best_cost))
                    best = w, best_cost = runs * bytes, best_bytes = bytes, best_runs = runs;
                const auto* n = path[w];
                // Inside the block that carries the accumulators a copy would interrupt their tiles.
                if (n->kind == Sched_ctor::Block
                    && std::ranges::any_of(n->kids, [](const NodeP& k) { return k->kind == Sched_ctor::Carry; }))
                    break;
                if (n->kind != Sched_ctor::Over) continue;
                for (const auto& t : n->tiles) {
                    if (t.ts.kind != Size_ctor::Lit)
                        throw Violation{"a tile atom under a tile size that is not a literal"};
                    auto ts = Int(t.ts.n);
                    runs *= (scope[t.d] + ts - 1) / ts;
                    scope[t.d] = std::min(scope[t.d], ts);
                }
            }
            if (!best)
                throw Violation{std::format("`{}` operand v{} fits no scratch buffer of {} bytes", atom.name, acc.v,
                                            target.l2_bytes)};
            note.lay     = lay_from(*best);
            auto* parent = path[*best - 1];
            auto& slot   = *std::ranges::find_if(parent->kids, [&](const NodeP& k) { return k.get() == path[*best]; });
            // As `block(keep(v, Hole), body)` in a schedule: the body keeps the ranges it had.
            auto keep  = std::make_unique<Node>();
            keep->kind = Sched_ctor::Keep;
            keep->vs   = {acc.v};
            keep->mem  = target.l2_mem;
            keep->lay  = note.lay;
            keep->kids.push_back(std::make_unique<Node>());
            auto block  = std::make_unique<Node>();
            block->kind = Sched_ctor::Block;
            block->kids.push_back(std::move(keep));
            block->kids.push_back(std::move(slot));
            slot        = std::move(block);
            note.action = src.input ? "keep" : "producer";
            note.runs   = best_runs;
            note.bytes  = best_bytes;
            notes.push_back(std::move(note));
        }
    }
    return notes;
}

namespace {

Int ev(const Ex& e, std::span<const Int> x) {
    switch (e->k) {
        case ExK::Const: return e->c;
        case ExK::Var: return x[size_t(e->c)];
        case ExK::Add: return ev(e->a, x) + ev(e->b, x);
        case ExK::Sub: return ev(e->a, x) - ev(e->b, x);
        case ExK::Mul: return ev(e->a, x) * e->c;
        case ExK::Div: return floor_div(ev(e->a, x), e->c);
        case ExK::Mod: return ev(e->a, x) - floor_div(ev(e->a, x), e->c) * e->c;
        case ExK::Min: return std::min(ev(e->a, x), ev(e->b, x));
        case ExK::Max: return std::max(ev(e->a, x), ev(e->b, x));
        case ExK::Xor: return ev(e->a, x) ^ ev(e->b, x);
    }
    return 0;
}

bool uses(const Ex& e, size_t v) {
    if (!e) return false;
    if (e->k == ExK::Var) return size_t(e->c) == v;
    return uses(e->a, v) || uses(e->b, v);
}

/// The loops `m`, `n`, `k` of a tile atom's body and its accumulating store.
struct AtomBody {
    std::array<const Stmt*, 3> loops{};
    const Stmt* store = nullptr;
    const ScNode *a = nullptr, *b = nullptr;
};

AtomBody atom_body(const Stmt& s, const AtomSpec& atom) {
    AtomBody res;
    const auto* body = &s.body;
    for (auto& l : res.loops) {
        if (body->size() != 1 || body->front().k != StK::For)
            throw Violation{std::format("the body of `{}` is not three loops over one statement", atom.name)};
        l    = &body->front();
        body = &l->body;
    }
    if (body->size() != 1 || body->front().k != StK::Store)
        throw Violation{std::format("the body of `{}` is not three loops over one statement", atom.name)};
    res.store     = &body->front();
    const auto& v = res.store->val;
    if (!v || v->k != ScK::Op || v->args.size() != 2 || v->args[0]->k != ScK::Load || v->args[1]->k != ScK::Load)
        throw Violation{std::format("`{}` accumulates something other than the product of two cells", atom.name)};
    res.a = v->args[0].get();
    res.b = v->args[1].get();
    // The operand that reads `k` together with `m` is `A`.
    if (!uses(res.a->idx, res.loops[0]->var)) std::swap(res.a, res.b);
    return res;
}

struct Checker {
    const TargetSpec& target;
    std::vector<Int> x;
    std::vector<const Stmt*> outer;
    std::vector<TilePlan> plans;
    /// The tiles each K step of a block touches, by the loop of that step and the iteration of the loops around it.
    std::map<std::pair<const Stmt*, std::vector<Int>>, std::array<std::set<std::pair<size_t, Int>>, 3>> steps;

    std::array<TileBind, 3> bind(const AtomSpec& atom, const AtomBody& ab, std::span<const Int> at) {
        std::array<const Ex*, 3> idx{&ab.a->idx, &ab.b->idx, &ab.store->idx};
        std::array<TileBind, 3> res;
        std::array<Int, 3> lo;
        for (size_t i = 0; i != 3; ++i) {
            lo[i] = ev(ab.loops[i]->lo, at);
            if (ev(ab.loops[i]->hi, at) - lo[i] != atom.tile_shape[i])
                throw Violation{std::format("`{}` covers a partial tile; it needs {}×{}×{}", atom.name,
                                            atom.tile_shape[0], atom.tile_shape[1], atom.tile_shape[2])};
        }
        for (size_t p = 0; p != 3; ++p) {
            std::vector<Int> y(at.begin(), at.end());
            auto cell = [&](std::array<Int, 3> c) {
                for (size_t i = 0; i != 3; ++i)
                    y[ab.loops[i]->var] = lo[i] + c[i];
                return ev(*idx[p], y);
            };
            auto w = bind_tile(atom.tile_ports[p], cell);
            if (!w)
                throw Violation{std::format("`{}` port {} does not bind: {}", atom.name, "ABC"[p], w.error().str())};
            res[p] = *w;
        }
        return res;
    }

    void atom(const Stmt& s, const AtomSpec& atom) {
        auto ab = atom_body(s, atom);
        auto w  = bind(atom, ab, x);
        // A row stride that changes between iterations of an enclosing loop has no single tile load.
        for (size_t l = 0; l != outer.size(); ++l) {
            auto y = x;
            y[outer[l]->var] += outer[l]->step;
            if (y[outer[l]->var] >= ev(outer[l]->hi, x)) continue;
            for (size_t i = l + 1; i != outer.size(); ++i)
                y[outer[i]->var] = ev(outer[i]->lo, y);
            auto v = bind(atom, ab, y);
            for (size_t p = 0; p != 3; ++p)
                if (v[p].stride != w[p].stride)
                    throw Violation{std::format("`{}` port {} has row stride {} in one iteration and {} in the next",
                                                atom.name, "ABC"[p], w[p].stride, v[p].stride)};
        }
        size_t step = outer.size();
        while (step != 0 && slot_loop(*outer[step - 1]))
            --step;
        std::vector<Int> around;
        for (size_t l = 0; l + 1 < step; ++l)
            around.push_back(x[outer[l]->var]);
        auto& st = steps[{step ? outer[step - 1] : nullptr, std::move(around)}];
        st[0].insert({ab.a->buf, w[0].base});
        st[1].insert({ab.b->buf, w[1].base});
        st[2].insert({ab.store->buf, w[2].base});
    }

    /// A loop whose variable picks the accumulator tile, which the executor unrolls.
    bool slot_loop(const Stmt& l) {
        bool res = false;
        visit_atoms(l.body, [&](const Stmt& s, const AtomSpec& atom) {
            auto ab = atom_body(s, atom);
            res |= uses(ab.loops[0]->lo, l.var) || uses(ab.loops[1]->lo, l.var);
        });
        return res;
    }

    template<class F>
    void visit_atoms(const std::vector<Stmt>& ss, F&& f) {
        for (const auto& s : ss)
            if (const auto* a = s.k == StK::Atom ? tile_atom(target, s.at) : nullptr)
                f(s, *a);
            else
                visit_atoms(s.body, f);
    }

    void walk(const std::vector<Stmt>& ss) {
        for (const auto& s : ss) {
            if (s.k == StK::Atom)
                if (const auto* a = tile_atom(target, s.at)) {
                    atom(s, *a);
                    continue;
                }
            if (s.k != StK::For) {
                walk(s.body);
                continue;
            }
            outer.push_back(&s);
            auto lo = ev(s.lo, x), hi = ev(s.hi, x);
            auto last = slot_loop(s) ? hi : std::min(hi, lo + 1);
            for (Int i = lo; i < last; i += s.step) {
                x[s.var] = i;
                walk(s.body);
            }
            outer.pop_back();
        }
    }
};

} // namespace

std::vector<TilePlan> check_tile_atoms(const Prog& prog, const TargetSpec& target) {
    Checker c{target, std::vector<Int>(prog.vars, 0)};
    c.walk(prog.body);
    auto budget = Int(target.num_tiles);
    for (const auto& [_, st] : c.steps) {
        TilePlan p{Int(st[2].size()), Int(st[0].size()), Int(st[1].size())};
        p.resident = p.accs + p.a + p.b <= budget;
        if (!p.resident && p.accs + 2 > budget)
            throw Violation{std::format("{} accumulator tiles with {} A and {} B tiles per K step need {} tiles, and "
                                        "loading one A and one B per atom still needs {}; the target has {}",
                                        p.accs, p.a, p.b, p.accs + p.a + p.b, p.accs + 2, budget)};
        c.plans.push_back(p);
    }
    return c.plans;
}

} // namespace mim::plug::sched::ir
