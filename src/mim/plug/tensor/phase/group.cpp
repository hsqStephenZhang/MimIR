#include "mim/plug/tensor/phase/group.h"

#include <algorithm>
#include <array>
#include <format>

#include <fe/format.h>

#include <mim/nom.h>
#include <mim/variant.h>

#include <mim/plug/math/math.h>

#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor::phase {

u64 elem_bytes(const Def* T) {
    if (auto w = math::isa_f(T)) return *w / 8;
    if (auto size = Idx::isa(T); size && Lit::isa(size)) return std::bit_ceil((Idx::size2bitwidth(size) + 7) / 8);
    return 0;
}

const Def* elem(const Def* def, size_t n, size_t i) {
    if (!def || n == 1) return def;
    if (auto tuple = def->isa<Tuple>()) return tuple->op(i);
    if (auto pack = def->isa_imm<Pack>()) return pack->body();
    return nullptr;
}

namespace {

/// `tensor.levels_unbounded`.
constexpr u64 Unbounded = 1099511627776;

u64 sat_add(u64 a, u64 b) { return a >= Unbounded || b >= Unbounded ? Unbounded : std::min(a + b, Unbounded); }
u64 sat_mul(u64 a, u64 b) {
    if (a == 0 || b == 0) return 0;
    return a >= Unbounded || b >= Unbounded || a > Unbounded / b ? Unbounded : a * b;
}

const Inj* ctor(const Def* def) {
    auto name = def ? def->isa<Name>() : nullptr;
    return name ? name->op()->isa<Inj>() : nullptr;
}

std::string nat(const Def* def) {
    auto n = def ? Lit::isa(def) : std::nullopt;
    return n ? std::to_string(*n) : "?";
}

std::string bound(u64 n) { return n >= Unbounded ? "?" : std::to_string(n); }

std::string nats(const Def* tuple, size_t from, size_t to, size_t n) {
    auto res = fe::Vector<std::string>();
    for (size_t i = from; i != to; ++i)
        res.emplace_back(nat(elem(tuple, n, i)));
    return std::format("{}", fe::Join(res, ", "));
}

/// The literal of a `tensor.AffK`, or 0, as `tensor.aff_kstatic`.
u64 aff_k(const Def* k) {
    auto inj = ctor(k);
    return inj && inj->index() == AffK_ctor::Num ? Lit::isa(inj->value()).value_or(0) : 0;
}

/// `tensor.aff_reach` of the `tensor.AffE` @p e under @p caps, appending @p e to @p out in the notation of `show_maps`.
u64 aff_row(std::string& out, const Def* e, const Def* vals, size_t s, std::span<const u64> caps) {
    static constexpr std::array ops = {"dim", "sym", "lit", "add", "mul", "fdiv", "cdiv", "mod", "sub"};
    static_assert(ops.size() == AffE_ctor::Sub + 1);
    auto inj = ctor(e);
    if (!inj || inj->index() >= ops.size()) {
        out += " ?";
        return Unbounded;
    }
    auto i = inj->index();
    auto v = inj->value();
    if (i == AffE_ctor::Sym) {
        auto k   = Lit::isa(v);
        auto val = k && *k < s ? Lit::isa(elem(vals, s, *k)) : std::nullopt;
        out += val ? std::format(" lit {}", *val) : std::string(" sym");
        return 0;
    }
    if (i == AffE_ctor::Dim || i == AffE_ctor::Lit) {
        auto l = Lit::isa(v);
        out += l ? std::format(" {} {}", ops[i], *l) : std::string(" ?");
        if (i == AffE_ctor::Lit) return 0;
        return l && *l < caps.size() && caps[*l] < Unbounded ? caps[*l] - 1 : Unbounded;
    }
    out += std::format(" {}", ops[i]);
    auto w = aff_row(out, elem(v, 2, 0), vals, s, caps);
    if (i == AffE_ctor::Add || i == AffE_ctor::Sub) return sat_add(w, aff_row(out, elem(v, 2, 1), vals, s, caps));
    auto k   = elem(v, 2, 1);
    auto num = ctor(k);
    out += num && num->index() == AffK_ctor::Num ? std::format(" {}", nat(num->value())) : std::string(" ?");
    auto c = aff_k(k);
    if (i == AffE_ctor::Mul) return w == 0 || c != 0 ? sat_mul(w, c) : Unbounded;
    if (i == AffE_ctor::Mod) return w == 0 ? 0 : c == 0 ? Unbounded : c - 1;
    c = c == 0 ? 1 : c;
    return w + 1 < Unbounded ? (w + c - 1) / c : Unbounded;
}

/// A bound per coordinate of the box that @p map reads under @p caps, appending the rows of @p map to @p out.
fe::Vector<u64> aff_box(std::string& out, const Def* map, u64 r, std::span<const u64> caps) {
    auto box  = fe::Vector<u64>(r, Unbounded);
    auto name = map ? map->isa<Name>() : nullptr;
    auto body = name ? name->op() : map;
    if (!body || body->num_projs() != 3) {
        out += " ?";
        return box;
    }
    auto s = elem(body, 3, 0), vals = elem(body, 3, 1), rows = elem(body, 3, 2);
    auto ns = Lit::isa(s);
    for (size_t j = 0; j != r; ++j) {
        out += " row";
        if (ns)
            box[j] = sat_add(aff_row(out, elem(rows, r, j), vals, *ns, caps), 1);
        else
            out += " ?";
    }
    return box;
}

u64 volume(std::span<const u64> box) {
    auto n = u64(1);
    for (auto e : box)
        n = sat_mul(n, e);
    return n;
}

/// One staging of a member's tree.
struct Tile {
    std::string kind, site, storage;
    size_t slot;
    u64 elems, trips;
    fe::Vector<u64> box;
};

/// The walk over the tree of one member that fills its tile table.
struct Table {
    const Groups::Group& group;
    const Groups::Member& member;
    fe::Vector<Tile> tiles;
    u64 colive = 0;
    fe::Vector<std::optional<std::string>> allocs;

    void walk(const Def* tree, fe::Vector<u64> caps, fe::Vector<bool> dyn, std::string site, u64 trips, u64 live) {
        auto inj = ctor(tree);
        if (!inj) return;
        auto below = [&](std::string_view node) {
            return site.empty() ? std::string(node) : std::format("{} > {}", site, node);
        };
        auto arg = inj->value();
        auto n   = arg->num_projs();
        auto lit = [&](size_t i) { return Lit::isa(elem(arg, n, i)).value_or(0); };
        switch (inj->index()) {
            case SchedTree_ctor::Leaf: colive = std::max(colive, live); return;
            case SchedTree_ctor::Split: {
                auto d = lit(0), ts = lit(1);
                auto mode = ctor(elem(arg, n, 2));
                auto cap  = caps[d];
                bool rt   = dyn[d] || cap >= Unbounded || ts == 0;
                trips     = rt ? Unbounded : sat_mul(trips, (cap + ts - 1) / ts);
                caps[d]   = dyn[d] ? ts : std::min(cap, ts);
                if (mode && mode->index() == SplitMode_ctor::Loop) dyn[d] = true;
                return walk(elem(arg, n, 3), caps, dyn, below(std::format("Split {}, {}", d, ts)), trips, live);
            }
            case SchedTree_ctor::Reduce:
                return walk(elem(arg, n, 2), caps, dyn, below(std::format("Reduce {}, {}", lit(0), lit(1))), trips,
                            live);
            case SchedTree_ctor::Pack: {
                auto d = lit(0), w = lit(1), slot = lit(2);
                auto dep   = elem(arg, n, 3);
                auto count = w == 0 || caps[d] >= Unbounded ? Unbounded : (caps[d] + w - 1) / w + dyn[d];
                auto elems = sat_mul(w, count);
                auto rn    = caps.size();
                for (size_t e = 0; e != rn; ++e)
                    if (e != d && Lit::isa<bool>(elem(dep, rn, e)).value_or(false)) elems = sat_mul(elems, caps[e]);
                auto here = below(std::format("Pack {}, {}, {}", d, w, slot));
                tiles.emplace_back("pack", here, storage(slot), slot, elems, trips, fe::Vector<u64>());
                return walk(elem(arg, n, 5), caps, dyn, here, trips, sat_add(live, bytes(slot, elems)));
            }
            case SchedTree_ctor::Stage: {
                auto slot = lit(0);
                auto here = below(std::format("Stage {}", slot));
                auto& rd  = member.reads[slot];
                if (!group.slots[rd.slot].by) {
                    auto lay  = elem(arg, n, 1);
                    auto name = lay ? lay->isa<Name>() : nullptr;
                    auto view
                        = name && name->op()->num_projs() == 3 && Lit::isa(elem(name->op(), 3, 0)).value_or(0) != 0;
                    if (view) tiles.emplace_back("view", here, "the slot's buffer", slot, 0, trips, fe::Vector<u64>());
                    return walk(elem(arg, n, 2), caps, dyn, here, trips, live);
                }
                auto text  = std::string();
                auto box   = aff_box(text, rd.map, rd.r, caps);
                auto elems = volume(box);
                tiles.emplace_back("stage", here, storage(slot), slot, elems, trips, box);
                return walk(elem(arg, n, 2), caps, dyn, here, trips, sat_add(live, bytes(slot, elems)));
            }
            case SchedTree_ctor::Alloc: {
                auto slot = lit(0);
                auto here = below(std::format("Alloc {}", slot));
                auto _    = fe::Restore(allocs[slot], std::optional(here));
                return walk(elem(arg, n, 1), caps, dyn, here, trips, live);
            }
            case SchedTree_ctor::Switch: {
                auto d = lit(0), c = lit(1);
                auto small = caps;
                small[d]   = std::min(caps[d], c == 0 ? 0 : c - 1);
                walk(elem(arg, n, 2), small, dyn, below(std::format("Switch {}, {} small", d, c)), trips, live);
                return walk(elem(arg, n, 3), caps, dyn, below(std::format("Switch {}, {} big", d, c)), trips, live);
            }
            default: return;
        }
    }

    std::string storage(size_t slot) const {
        return allocs[slot] ? std::format("held by {}", *allocs[slot]) : std::string("its own allocation per fill");
    }

    u64 bytes(size_t slot, u64 elems) const { return sat_mul(elems, group.slots[member.reads[slot].slot].bytes); }
};

struct Printer {
    std::ostream& os;
    const Groups::Group& group;

    /// The tile table of member @p m whose loops run at most @p caps iterations each.
    void table(size_t m, fe::Vector<u64> caps, fe::Vector<bool> dyn, bool exact) {
        auto& member = group.members[m];
        auto text    = fe::Vector<std::string>();
        for (auto c : caps)
            text.emplace_back(bound(c));
        os << std::format("  tiles of member {}: caps ({}){}\n", m, fe::Join(text, ", "),
                          exact ? "" : ", bounds of the box its consumer asks for");
        // The boxes that the stagings of this member ask of each producer among its members, the widest per dimension.
        auto asked = fe::Vector<std::pair<size_t, fe::Vector<u64>>>();
        auto ask   = [&](size_t producer, const fe::Vector<u64>& box) {
            for (auto& [p, b] : asked)
                if (p == producer) {
                    for (size_t i = 0; i != b.size(); ++i)
                        b[i] = std::max(b[i], box[i]);
                    return;
                }
            asked.emplace_back(producer, box);
        };
        if (member.tree) {
            auto t = Table{group, member, {}, 0, fe::Vector<std::optional<std::string>>(member.reads.size())};
            t.walk(member.tree, caps, dyn, "", 1, 0);
            for (auto& tile : t.tiles) {
                auto& slot = group.slots[member.reads[tile.slot].slot];
                os << std::format("    {} slot {} at {}: fill scope unit, storage {}", tile.kind,
                                  member.reads[tile.slot].slot, tile.site, tile.storage);
                if (tile.kind != "view")
                    os << std::format(", elems <= {}, bytes <= {}, trips {}", bound(tile.elems),
                                      bound(sat_mul(tile.elems, slot.bytes)), bound(tile.trips));
                os << '\n';
                if (slot.by && tile.kind == "stage") ask(*slot.by, tile.box);
            }
            os << std::format("    co-live heap bytes <= {}\n", bound(t.colive));
        } else if (member.family == "tile") {
            os << "    no tree: the closure of its tile fills the box it is given\n";
        } else {
            // Partial evaluation builds the tree from the box, so a staging is bounded by the box its slot's map spans.
            for (size_t i = 0; i != member.reads.size(); ++i) {
                auto& rd   = member.reads[i];
                auto& slot = group.slots[rd.slot];
                if (!slot.by) continue;
                if (slot.what == "shared") {
                    os << std::format("    share slot {}: the box of member {} that a Stage around it holds\n", rd.slot,
                                      *slot.by);
                    continue;
                }
                auto text  = std::string();
                auto box   = aff_box(text, rd.map, rd.r, caps);
                auto elems = volume(box);
                os << std::format(
                    "    stage slot {} at a site of the tree that partial evaluation builds: fill scope unit, "
                    "elems <= {}, bytes <= {}, trips ?\n",
                    rd.slot, bound(elems), bound(sat_mul(elems, slot.bytes)));
                ask(*slot.by, box);
            }
            os << "    packs and co-live heap bytes: known once partial evaluation builds the tree\n";
        }
        for (auto& [p, box] : asked) {
            auto& producer = group.members[p];
            auto pcaps     = fe::Vector<u64>(producer.rn, Unbounded);
            for (size_t d = 0; d != producer.rn; ++d)
                if (d < producer.ro)
                    pcaps[d] = box[producer.inv.empty() ? d : producer.inv[d]];
                else if (producer.loops)
                    pcaps[d] = Lit::isa(elem(producer.loops, producer.rn, d)).value_or(Unbounded);
            table(p, pcaps, fe::Vector<bool>(producer.rn, false), false);
        }
    }
};

} // namespace

void Groups::print(std::ostream& os) const {
    // An operation is numbered where the dump first names it, and an external slot names the group that computes it.
    auto ids = fe::Vector<std::pair<size_t, size_t>>();
    auto id  = [&](size_t op) {
        for (auto [raw, dense] : ids)
            if (raw == op) return dense;
        ids.emplace_back(op, ids.size());
        return ids.back().second;
    };
    auto home = [&](size_t op) -> std::optional<size_t> {
        size_t g = 0;
        for (auto& group : groups_) {
            if (!group.live) continue;
            if (group.members.front().op == op) return g;
            ++g;
        }
        return {};
    };
    size_t g = 0;
    for (auto& group : groups_) {
        if (!group.live) continue;
        os << std::format("group {}\n", g++);
        for (size_t m = 0; m != group.members.size(); ++m) {
            auto& member = group.members[m];
            os << std::format("  member {}: op {} {}, family {}, loops ({} | {}), work {}, uses {}\n", m, id(member.op),
                              member.name, member.family, nats(member.loops, 0, member.ro, member.rn),
                              nats(member.loops, member.ro, member.rn, member.rn), member.work, member.uses);
            for (size_t i = 0; i != member.reads.size(); ++i) {
                auto& rd  = member.reads[i];
                auto text = std::string();
                if (rd.map)
                    aff_box(text, rd.map, rd.r, fe::Vector<u64>(member.rn, Unbounded));
                else
                    text = " its closure";
                os << std::format("    input {} reads slot {} through{}\n", i, rd.slot, text);
            }
            os << std::format("    writes slot {}\n", member.writes);
        }
        auto roots = fe::Vector<size_t>();
        for (size_t s = 0; s != group.slots.size(); ++s) {
            auto& slot = group.slots[s];
            if (slot.root) roots.emplace_back(s);
            os << std::format("  slot {}: ", s);
            if (slot.by) {
                os << std::format("internal by member {}{}", *slot.by,
                                  slot.what == "shared" ? ", read in place from the box a Stage of its sibling holds" : "");
            } else if (slot.root) {
                os << "external, the result";
            } else if (slot.op) {
                auto h = home(*slot.op);
                os << std::format("external, op {} {} materialised{}, uses {}", id(*slot.op), slot.what,
                                  h ? std::format(" by group {}", *h) : std::string(), slot.uses);
            } else {
                os << std::format("external, {}", slot.what);
            }
            os << std::format(", {} bytes an element\n", slot.bytes);
        }
        os << std::format("  roots: slot {}\n", fe::Join(roots, ", "));
        auto& root = group.members.front();
        auto caps  = fe::Vector<u64>(root.rn, Unbounded);
        auto dyn   = fe::Vector<bool>(root.rn, false);
        for (size_t d = 0; d != root.rn; ++d) {
            if (root.caps) caps[d] = Lit::isa(elem(root.caps, root.rn, d)).value_or(Unbounded);
            if (root.dyn) dyn[d] = Lit::isa<bool>(elem(root.dyn, root.rn, d)).value_or(true);
        }
        Printer{os, group}.table(0, caps, dyn, true);
    }
}

} // namespace mim::plug::tensor::phase
