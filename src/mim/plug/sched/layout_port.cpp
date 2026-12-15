#include "mim/plug/sched/layout_port.h"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <set>
#include <unordered_map>

namespace mim::plug::sched::ir::port {

namespace {

bool is_pow2(u64 x) { return x != 0 && (x & (x - 1)) == 0; }

u64 eval_modes(const std::vector<StrideMode>& modes, u64 idx) {
    u64 acc = 0;
    u64 rem = idx;
    for (const auto& m : modes) {
        if (m.shape == 0) return 0;
        u64 digit = rem % m.shape;
        rem /= m.shape;
        acc += digit * m.stride;
    }
    return acc;
}

std::optional<Coord> decode_shape_stride(const LayoutTerm::ShapeStride& n, u64 elem_idx) {
    struct TaggedMode {
        bool is_row = false;
        u64 shape   = 1;
        u64 stride  = 0;
        u64 weight  = 1;
    };
    std::vector<TaggedMode> tagged;
    tagged.reserve(n.row_modes.size() + n.col_modes.size());
    u64 rw = 1;
    for (const auto& m : n.row_modes) {
        if (m.shape == 0) return std::nullopt;
        tagged.push_back({true, m.shape, m.stride, rw});
        rw *= m.shape;
    }
    u64 cw = 1;
    for (const auto& m : n.col_modes) {
        if (m.shape == 0) return std::nullopt;
        tagged.push_back({false, m.shape, m.stride, cw});
        cw *= m.shape;
    }
    std::sort(tagged.begin(), tagged.end(), [](const TaggedMode& a, const TaggedMode& b) {
        if (a.stride != b.stride) return a.stride > b.stride;
        return a.shape > b.shape;
    });

    u64 rem = elem_idx;
    u64 r   = 0;
    u64 c   = 0;
    for (const auto& m : tagged) {
        if (m.shape <= 1) continue;
        if (m.stride == 0) return std::nullopt;
        u64 digit = rem / m.stride;
        if (digit >= m.shape) return std::nullopt;
        rem %= m.stride;
        if (m.is_row)
            r += digit * m.weight;
        else
            c += digit * m.weight;
    }
    if (rem != 0 || r >= n.rows || c >= n.cols) return std::nullopt;
    if (eval_modes(n.row_modes, r) + eval_modes(n.col_modes, c) != elem_idx) return std::nullopt;
    return Coord{r, c};
}

bool is_canonical_mem_exec(Space space, u64 cta, const ExecCoord& exec) {
    switch (space) {
        case Space::Global: return exec.cta == 0 && exec.warp == 0 && exec.lane == 0;
        case Space::Shared: return exec.cta == cta && exec.warp == 0 && exec.lane == 0;
        case Space::Reg: return true;
    }
    return false;
}

u64 eval_cut(const Cut& cut, Coord coord) {
    u64 acc = cut.shift;
    for (const auto& t : cut.terms) {
        u64 x = (t.d == 0) ? coord.r : coord.c;
        acc += t.c * x;
    }
    return cut.den == 0 ? acc : acc / cut.den;
}

bool layout_equal(const LayoutTerm& a, const LayoutTerm& b);

bool layout_node_equal(const LayoutTerm::Node& a, const LayoutTerm::Node& b) {
    if (a.index() != b.index()) return false;
    return std::visit(
        [&](const auto& lhs) -> bool {
            using T = std::decay_t<decltype(lhs)>;
            const auto& rhs = std::get<T>(b);
            if constexpr (std::is_same_v<T, LayoutTerm::Empty>) {
                return true;
            } else if constexpr (std::is_same_v<T, LayoutTerm::RowMajor>) {
                return lhs.space == rhs.space && lhs.arena == rhs.arena && lhs.cta == rhs.cta && lhs.rows == rhs.rows
                    && lhs.cols == rhs.cols && lhs.elem_bytes == rhs.elem_bytes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::PanelCol>) {
                return lhs.space == rhs.space && lhs.arena == rhs.arena && lhs.cta == rhs.cta && lhs.rows == rhs.rows
                    && lhs.cols == rhs.cols && lhs.width == rhs.width && lhs.elem_bytes == rhs.elem_bytes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::PanelRow>) {
                return lhs.space == rhs.space && lhs.arena == rhs.arena && lhs.cta == rhs.cta && lhs.rows == rhs.rows
                    && lhs.cols == rhs.cols && lhs.width == rhs.width && lhs.elem_bytes == rhs.elem_bytes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::Swizzle>) {
                return lhs.space == rhs.space && lhs.arena == rhs.arena && lhs.cta == rhs.cta && lhs.rows == rhs.rows
                    && lhs.cols == rhs.cols && lhs.elem_bytes == rhs.elem_bytes && lhs.block_elems == rhs.block_elems;
            } else if constexpr (std::is_same_v<T, LayoutTerm::ShapeStride>) {
                return lhs.space == rhs.space && lhs.arena == rhs.arena && lhs.cta == rhs.cta && lhs.rows == rhs.rows
                    && lhs.cols == rhs.cols && lhs.elem_bytes == rhs.elem_bytes && lhs.row_modes == rhs.row_modes
                    && lhs.col_modes == rhs.col_modes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::SwizzleComp>) {
                return lhs.b_bits == rhs.b_bits && lhs.m_bits == rhs.m_bits && lhs.s_bits == rhs.s_bits && lhs.base
                    && rhs.base && layout_equal(*lhs.base, *rhs.base);
            } else if constexpr (std::is_same_v<T, LayoutTerm::MmaFrag>) {
                return lhs.cta == rhs.cta && lhs.warp == rhs.warp && lhs.arena == rhs.arena && lhs.m0 == rhs.m0
                    && lhs.n0 == rhs.n0 && lhs.elem_bytes == rhs.elem_bytes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::MmaFragSplitWarp>) {
                return lhs.cta == rhs.cta && lhs.warp0 == rhs.warp0 && lhs.warp1 == rhs.warp1
                    && lhs.arena == rhs.arena && lhs.m0 == rhs.m0 && lhs.n0 == rhs.n0
                    && lhs.elem_bytes == rhs.elem_bytes;
            } else if constexpr (std::is_same_v<T, LayoutTerm::Replicate>) {
                if (lhs.replicas.size() != rhs.replicas.size()) return false;
                for (size_t i = 0; i < lhs.replicas.size(); ++i)
                    if (!layout_equal(*lhs.replicas[i], *rhs.replicas[i])) return false;
                return true;
            }
        },
        a);
}

bool layout_equal(const LayoutTerm& a, const LayoutTerm& b) { return layout_node_equal(a.node, b.node); }

void collect_leaf_terms(const LayoutTerm& term, std::vector<const LayoutTerm*>& out) {
    if (const auto* rep = std::get_if<LayoutTerm::Replicate>(&term.node)) {
        for (const auto& sub : rep->replicas)
            collect_leaf_terms(*sub, out);
    } else {
        out.push_back(&term);
    }
}

std::expected<std::vector<Place>, PortConflict>
check_contiguous_16b_leaf(const LayoutTerm& leaf, Space expected_space, u64 row, u64 col_base, ExecCoord exec, u64 elem_bytes) {
    if (elem_bytes == 0 || 16 % elem_bytes != 0)
        return std::unexpected(PortConflict{ConflictKind::Misaligned, "invalid element byte width for 16B copy"});

    const u64 n_elems = 16 / elem_bytes;
    std::vector<Place> places;
    places.reserve(n_elems);
    for (u64 k = 0; k < n_elems; ++k) {
        auto locs = leaf.locations({row, col_base + k});
        if (locs.size() != 1)
            return std::unexpected(
                PortConflict{ConflictKind::MissingValue,
                             std::format("coordinate ({}, {}) out of bounds", row, col_base + k)});
        const auto& p = locs.front();
        if (p.store.space != expected_space)
            return std::unexpected(
                PortConflict{ConflictKind::NotReachable, "operand space does not match copy port"});
        if (!reachable(exec, p))
            return std::unexpected(PortConflict{ConflictKind::NotReachable, "place not reachable by executor"});
        if (p.store.byte_len != elem_bytes)
            return std::unexpected(PortConflict{ConflictKind::Misaligned, "element byte length mismatch"});
        places.push_back(p);
    }

    const auto& base = places.front();
    if (base.store.byte_off % 16 != 0)
        return std::unexpected(PortConflict{
            ConflictKind::Misaligned,
            std::format("16B copy base byte offset {} is not 16-byte aligned", base.store.byte_off)});

    for (u64 k = 1; k < n_elems; ++k) {
        const auto& p = places[k];
        if (p.exec != base.exec || p.store.space != base.store.space || p.store.arena != base.store.arena
            || p.store.byte_off != base.store.byte_off + k * elem_bytes)
            return std::unexpected(PortConflict{
                ConflictKind::NonContiguous,
                std::format("element {} at byte offset {} breaks 16B contiguity from base {}",
                            k,
                            p.store.byte_off,
                            base.store.byte_off)});
    }
    return places;
}

} // namespace

Place mem_place(Space space, u64 cta, u64 arena, u64 byte_off, u64 byte_len) {
    ExecCoord exec = space == Space::Global ? ExecCoord{0, 0, 0} : ExecCoord{cta, 0, 0};
    return Place{exec, StoreCoord{space, arena, byte_off, byte_len}};
}

Place reg_place(u64 cta, u64 warp, u64 lane, u64 arena, u64 slot, u64 elem_bytes) {
    return Place{ExecCoord{cta, warp, lane}, StoreCoord{Space::Reg, arena, slot * elem_bytes, elem_bytes}};
}

bool phys_overlap(const Place& a, const Place& b) {
    if (a.store.space != b.store.space || a.store.arena != b.store.arena) return false;
    bool same_scope = false;
    switch (a.store.space) {
        case Space::Global: same_scope = true; break;
        case Space::Shared: same_scope = (a.exec.cta == b.exec.cta); break;
        case Space::Reg: same_scope = (a.exec == b.exec); break;
    }
    if (!same_scope) return false;
    return a.store.byte_off < b.store.byte_off + b.store.byte_len
        && b.store.byte_off < a.store.byte_off + a.store.byte_len;
}

bool reachable(const ExecCoord& exec, const Place& place) {
    switch (place.store.space) {
        case Space::Global: return true;
        case Space::Shared: return exec.cta == place.exec.cta;
        case Space::Reg: return exec == place.exec;
    }
    return false;
}

Coord mma_slot_coord(u64 m0, u64 n0, u64 lane, u64 slot) {
    u64 row = m0 + (lane / 4) + 8 * ((slot / 2) % 2);
    u64 col = n0 + 2 * (lane % 4) + (slot % 2) + 8 * (slot / 4);
    return {row, col};
}

u64 swizzle_bits(u64 b_bits, u64 m_bits, u64 s_bits, u64 addr) {
    if (b_bits == 0) return addr;
    u64 mask = (u64(1) << b_bits) - 1;
    u64 hi   = (addr >> (m_bits + s_bits)) & mask;
    return addr ^ (hi << m_bits);
}

LayoutTerm LayoutTerm::row_major(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 elem_bytes) {
    return {RowMajor{space, arena, cta, rows, cols, elem_bytes}};
}

LayoutTerm LayoutTerm::panel_col(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 width, u64 elem_bytes) {
    return {PanelCol{space, arena, cta, rows, cols, width, elem_bytes}};
}

LayoutTerm LayoutTerm::panel_row(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 width, u64 elem_bytes) {
    return {PanelRow{space, arena, cta, rows, cols, width, elem_bytes}};
}

LayoutTerm LayoutTerm::swizzle(Space space, u64 arena, u64 cta, u64 rows, u64 cols, u64 elem_bytes, u64 block_elems) {
    return {Swizzle{space, arena, cta, rows, cols, elem_bytes, block_elems}};
}

LayoutTerm LayoutTerm::shape_stride(Space space,
                                    u64 arena,
                                    u64 cta,
                                    u64 rows,
                                    u64 cols,
                                    u64 elem_bytes,
                                    std::vector<StrideMode> row_modes,
                                    std::vector<StrideMode> col_modes) {
    return {ShapeStride{space, arena, cta, rows, cols, elem_bytes, std::move(row_modes), std::move(col_modes)}};
}

LayoutTerm LayoutTerm::swizzle_comp(u64 b_bits, u64 m_bits, u64 s_bits, LayoutTerm base) {
    return {SwizzleComp{b_bits, m_bits, s_bits, std::make_shared<const LayoutTerm>(std::move(base))}};
}

LayoutTerm LayoutTerm::mma_frag(u64 cta, u64 warp, u64 arena, u64 m0, u64 n0, u64 elem_bytes) {
    return {MmaFrag{cta, warp, arena, m0, n0, elem_bytes}};
}

LayoutTerm
LayoutTerm::mma_frag_split_warp(u64 cta, u64 warp0, u64 warp1, u64 arena, u64 m0, u64 n0, u64 elem_bytes) {
    return {MmaFragSplitWarp{cta, warp0, warp1, arena, m0, n0, elem_bytes}};
}

LayoutTerm LayoutTerm::replicate(std::vector<LayoutTerm> replicas) {
    Replicate rep;
    rep.replicas.reserve(replicas.size());
    for (auto& r : replicas)
        rep.replicas.push_back(std::make_shared<const LayoutTerm>(std::move(r)));
    return {std::move(rep)};
}

std::vector<Place> LayoutTerm::locations(Coord coord) const {
    return std::visit(
        [&](const auto& n) -> std::vector<Place> {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, Empty>) {
                return {};
            } else if constexpr (std::is_same_v<T, RowMajor>) {
                if (coord.r >= n.rows || coord.c >= n.cols || n.elem_bytes == 0) return {};
                u64 off = (coord.r * n.cols + coord.c) * n.elem_bytes;
                return {mem_place(n.space, n.cta, n.arena, off, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, PanelCol>) {
                if (coord.r >= n.rows || coord.c >= n.cols || n.width == 0 || n.cols % n.width != 0 || n.elem_bytes == 0)
                    return {};
                u64 panel = coord.c / n.width;
                u64 inner = coord.c % n.width;
                u64 off   = ((panel * n.rows + coord.r) * n.width + inner) * n.elem_bytes;
                return {mem_place(n.space, n.cta, n.arena, off, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, PanelRow>) {
                if (coord.r >= n.rows || coord.c >= n.cols || n.width == 0 || n.rows % n.width != 0 || n.elem_bytes == 0)
                    return {};
                u64 panel = coord.r / n.width;
                u64 inner = coord.r % n.width;
                u64 off   = ((panel * n.cols + coord.c) * n.width + inner) * n.elem_bytes;
                return {mem_place(n.space, n.cta, n.arena, off, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, Swizzle>) {
                if (coord.r >= n.rows || coord.c >= n.cols || n.elem_bytes == 0 || n.block_elems == 0) return {};
                u64 blocks = n.cols / n.block_elems;
                if (n.cols % n.block_elems != 0 || blocks == 0 || (blocks & (blocks - 1)) != 0) return {};
                u64 blk      = coord.c / n.block_elems;
                u64 inner    = coord.c % n.block_elems;
                u64 mask     = blocks - 1;
                u64 phys_blk = blk ^ (coord.r & mask);
                u64 phys_col = phys_blk * n.block_elems + inner;
                u64 off      = (coord.r * n.cols + phys_col) * n.elem_bytes;
                return {mem_place(n.space, n.cta, n.arena, off, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, ShapeStride>) {
                if (coord.r >= n.rows || coord.c >= n.cols || n.elem_bytes == 0) return {};
                u64 elem_idx = eval_modes(n.row_modes, coord.r) + eval_modes(n.col_modes, coord.c);
                return {mem_place(n.space, n.cta, n.arena, elem_idx * n.elem_bytes, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, SwizzleComp>) {
                if (!n.base || n.b_bits > n.s_bits) return {};
                auto locs = n.base->locations(coord);
                for (auto& p : locs)
                    p.store.byte_off = swizzle_bits(n.b_bits, n.m_bits, n.s_bits, p.store.byte_off);
                return locs;
            } else if constexpr (std::is_same_v<T, MmaFrag>) {
                if (coord.r < n.m0 || coord.r >= n.m0 + 16 || coord.c < n.n0 || coord.c >= n.n0 + 16
                    || n.elem_bytes == 0)
                    return {};
                u64 dr   = coord.r - n.m0;
                u64 dc   = coord.c - n.n0;
                u64 lane = (dr % 8) * 4 + (dc % 8) / 2;
                u64 slot = (dc / 8) * 4 + (dr / 8) * 2 + (dc % 2);
                return {reg_place(n.cta, n.warp, lane, n.arena, slot, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, MmaFragSplitWarp>) {
                if (coord.r < n.m0 || coord.r >= n.m0 + 16 || coord.c < n.n0 || coord.c >= n.n0 + 16
                    || n.elem_bytes == 0)
                    return {};
                u64 dr   = coord.r - n.m0;
                u64 dc   = coord.c - n.n0;
                u64 lane = (dr % 8) * 4 + (dc % 8) / 2;
                u64 slot = (dc / 8) * 4 + (dr / 8) * 2 + (dc % 2);
                u64 w    = lane < 16 ? n.warp0 : n.warp1;
                return {reg_place(n.cta, w, lane, n.arena, slot, n.elem_bytes)};
            } else if constexpr (std::is_same_v<T, Replicate>) {
                std::vector<Place> out;
                for (const auto& sub : n.replicas) {
                    auto locs = sub->locations(coord);
                    out.insert(out.end(), locs.begin(), locs.end());
                }
                return out;
            }
        },
        node);
}

std::optional<Coord> LayoutTerm::decode(const Place& place) const {
    return std::visit(
        [&](const auto& n) -> std::optional<Coord> {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, Empty>) {
                return std::nullopt;
            } else if constexpr (std::is_same_v<T, RowMajor>) {
                if (place.store.space != n.space || place.store.arena != n.arena || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || n.cols == 0 || !is_canonical_mem_exec(n.space, n.cta, place.exec)
                    || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 idx = place.store.byte_off / n.elem_bytes;
                u64 r   = idx / n.cols;
                u64 c   = idx % n.cols;
                if (r >= n.rows) return std::nullopt;
                return Coord{r, c};
            } else if constexpr (std::is_same_v<T, PanelCol>) {
                if (place.store.space != n.space || place.store.arena != n.arena || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || n.rows == 0 || n.width == 0 || n.cols % n.width != 0
                    || !is_canonical_mem_exec(n.space, n.cta, place.exec) || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 idx   = place.store.byte_off / n.elem_bytes;
                u64 inner = idx % n.width;
                u64 q     = idx / n.width;
                u64 r     = q % n.rows;
                u64 panel = q / n.rows;
                u64 c     = panel * n.width + inner;
                if (c >= n.cols) return std::nullopt;
                return Coord{r, c};
            } else if constexpr (std::is_same_v<T, PanelRow>) {
                if (place.store.space != n.space || place.store.arena != n.arena || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || n.cols == 0 || n.width == 0 || n.rows % n.width != 0
                    || !is_canonical_mem_exec(n.space, n.cta, place.exec) || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 idx   = place.store.byte_off / n.elem_bytes;
                u64 inner = idx % n.width;
                u64 q     = idx / n.width;
                u64 c     = q % n.cols;
                u64 panel = q / n.cols;
                u64 r     = panel * n.width + inner;
                if (r >= n.rows) return std::nullopt;
                return Coord{r, c};
            } else if constexpr (std::is_same_v<T, Swizzle>) {
                if (place.store.space != n.space || place.store.arena != n.arena || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || n.cols == 0 || n.block_elems == 0 || n.cols % n.block_elems != 0
                    || !is_canonical_mem_exec(n.space, n.cta, place.exec) || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 blocks = n.cols / n.block_elems;
                if (blocks == 0 || (blocks & (blocks - 1)) != 0) return std::nullopt;
                u64 idx      = place.store.byte_off / n.elem_bytes;
                u64 r        = idx / n.cols;
                u64 phys_col = idx % n.cols;
                if (r >= n.rows) return std::nullopt;
                u64 phys_blk = phys_col / n.block_elems;
                u64 inner    = phys_col % n.block_elems;
                u64 mask     = blocks - 1;
                u64 blk      = phys_blk ^ (r & mask);
                return Coord{r, blk * n.block_elems + inner};
            } else if constexpr (std::is_same_v<T, ShapeStride>) {
                if (place.store.space != n.space || place.store.arena != n.arena || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || !is_canonical_mem_exec(n.space, n.cta, place.exec)
                    || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                return decode_shape_stride(n, place.store.byte_off / n.elem_bytes);
            } else if constexpr (std::is_same_v<T, SwizzleComp>) {
                if (!n.base || n.b_bits > n.s_bits) return std::nullopt;
                Place unswizzled         = place;
                unswizzled.store.byte_off = swizzle_bits(n.b_bits, n.m_bits, n.s_bits, place.store.byte_off);
                return n.base->decode(unswizzled);
            } else if constexpr (std::is_same_v<T, MmaFrag>) {
                if (place.store.space != Space::Reg || place.store.arena != n.arena || place.exec.cta != n.cta
                    || place.exec.warp != n.warp || place.exec.lane >= 32 || place.store.byte_len != n.elem_bytes
                    || n.elem_bytes == 0 || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 slot = place.store.byte_off / n.elem_bytes;
                if (slot >= 8) return std::nullopt;
                return mma_slot_coord(n.m0, n.n0, place.exec.lane, slot);
            } else if constexpr (std::is_same_v<T, MmaFragSplitWarp>) {
                if (place.store.space != Space::Reg || place.store.arena != n.arena || place.exec.cta != n.cta
                    || place.exec.lane >= 32 || place.store.byte_len != n.elem_bytes || n.elem_bytes == 0
                    || place.store.byte_off % n.elem_bytes != 0)
                    return std::nullopt;
                u64 expected_warp = place.exec.lane < 16 ? n.warp0 : n.warp1;
                if (place.exec.warp != expected_warp) return std::nullopt;
                u64 slot = place.store.byte_off / n.elem_bytes;
                if (slot >= 8) return std::nullopt;
                return mma_slot_coord(n.m0, n.n0, place.exec.lane, slot);
            } else if constexpr (std::is_same_v<T, Replicate>) {
                std::optional<Coord> found;
                for (const auto& sub : n.replicas) {
                    auto dec = sub->decode(place);
                    if (!dec) continue;
                    if (found && *found != *dec) return std::nullopt;
                    found = dec;
                }
                return found;
            }
        },
        node);
}

std::vector<Coord> LayoutTerm::domain() const {
    return std::visit(
        [&](const auto& n) -> std::vector<Coord> {
            using T = std::decay_t<decltype(n)>;
            std::vector<Coord> out;
            if constexpr (std::is_same_v<T, Empty>) {
                return out;
            } else if constexpr (std::is_same_v<T, RowMajor> || std::is_same_v<T, PanelCol>
                                 || std::is_same_v<T, PanelRow> || std::is_same_v<T, Swizzle>
                                 || std::is_same_v<T, ShapeStride>) {
                out.reserve(n.rows * n.cols);
                for (u64 r = 0; r < n.rows; ++r)
                    for (u64 c = 0; c < n.cols; ++c)
                        out.push_back({r, c});
                return out;
            } else if constexpr (std::is_same_v<T, SwizzleComp>) {
                return n.base ? n.base->domain() : out;
            } else if constexpr (std::is_same_v<T, MmaFrag> || std::is_same_v<T, MmaFragSplitWarp>) {
                out.reserve(256);
                for (u64 r = 0; r < 16; ++r)
                    for (u64 c = 0; c < 16; ++c)
                        out.push_back({n.m0 + r, n.n0 + c});
                return out;
            } else if constexpr (std::is_same_v<T, Replicate>) {
                std::set<Coord> uniq;
                for (const auto& sub : n.replicas)
                    for (auto coord : sub->domain())
                        uniq.insert(coord);
                return {uniq.begin(), uniq.end()};
            }
        },
        node);
}

std::expected<LayoutTerm, std::string> from_legacy_lay(u64 lay_id,
                                                       Space space,
                                                       u64 arena,
                                                       u64 cta,
                                                       u64 rows,
                                                       u64 cols,
                                                       u64 elem_bytes,
                                                       std::optional<u64> swizzle_block_elems) {
    if (lay_id == lay::Rows) return LayoutTerm::row_major(space, arena, cta, rows, cols, elem_bytes);

    bool has_comb          = (lay_id & lay::Comb) != 0;
    bool has_swizzle       = (lay_id & lay::Swizzle) != 0;
    bool has_swizzle_param = lay::is_swizzle_param(lay_id);
    u64 unknown_bits       = lay_id & ~(lay::Comb | lay::Swizzle | lay::SwizzleParam | ((u64(1) << 20) - 1));
    if (unknown_bits != 0)
        return std::unexpected(std::format("legacy layout {:#x} carries unknown high bits", lay_id));

    // Reject ambiguous bit-packed combinations and silent Swizzle downgrades (47 §2.2).
    if ((has_comb && (has_swizzle || has_swizzle_param)) || (has_swizzle && has_swizzle_param))
        return std::unexpected("legacy layout combines Comb and Swizzle flags ambiguously");

    if (has_swizzle_param) {
        u64 payload = lay_id & ~lay::SwizzleParam;
        if ((payload & ~u64(0xFFFu)) != 0)
            return std::unexpected(std::format("SwizzleParam layout carries invalid payload {:#x}", payload));
        if (!is_pow2(elem_bytes))
            return std::unexpected("SwizzleParam layout requires power-of-2 elem_bytes");
        u64 b       = lay::swizzle_b(lay_id);
        u64 m_elems = lay::swizzle_m(lay_id);
        u64 s       = lay::swizzle_s(lay_id);
        u64 m_bytes = m_elems + std::countr_zero(elem_bytes);
        auto base   = LayoutTerm::shape_stride(space, arena, cta, rows, cols, elem_bytes, {StrideMode{rows, cols}},
                                               {StrideMode{cols, 1}});
        return LayoutTerm::swizzle_comp(b, m_bytes, s, std::move(base));
    }

    if (has_swizzle) {
        u64 payload = lay_id & ~lay::Swizzle;
        if (payload != 0)
            return std::unexpected(std::format("Swizzle bit cannot be mixed with panel payload {:#x}", payload));
        if (!swizzle_block_elems || *swizzle_block_elems == 0)
            return std::unexpected("legacy Swizzle flag has no block width; refusing silent downgrade to RowMajor");
        u64 blk = *swizzle_block_elems;
        if (is_pow2(cols) && is_pow2(blk) && is_pow2(elem_bytes) && cols >= 2 * blk) {
            u64 k       = std::countr_zero(cols / blk);
            u64 b       = std::min<u64>(k, 3);
            u64 s       = std::max<u64>(k, 3);
            u64 m_bytes = std::countr_zero(blk * elem_bytes);
            auto base   = LayoutTerm::shape_stride(space, arena, cta, rows, cols, elem_bytes,
                                                   {StrideMode{rows, cols}}, {StrideMode{cols, 1}});
            return LayoutTerm::swizzle_comp(b, m_bytes, s, std::move(base));
        }
        return LayoutTerm::swizzle(space, arena, cta, rows, cols, elem_bytes, blk);
    }

    u64 payload = lay_id & ~lay::Comb;
    if (payload == 0) return std::unexpected("legacy Comb flag without panel payload is invalid");
    u64 enc      = payload - 1;
    u64 axis_pos = enc % 8;
    u64 w        = enc / 8;
    if (w == 0) return std::unexpected("legacy panel layout has zero width");
    if (axis_pos == 0) return LayoutTerm::panel_row(space, arena, cta, rows, cols, w, elem_bytes);
    if (axis_pos == 1) return LayoutTerm::panel_col(space, arena, cta, rows, cols, w, elem_bytes);
    return std::unexpected(std::format("unsupported 2D panel axis position {}", axis_pos));
}

std::optional<std::string> check_layout_invariants(const LayoutTerm& term) {
    auto dom = term.domain();
    std::map<Place, Coord> place_to_coord;
    for (auto coord : dom) {
        auto locs = term.locations(coord);
        if (locs.empty())
            return std::format("Inv-L3 violation: coordinate ({}, {}) has no physical location", coord.r, coord.c);
        for (const auto& p : locs) {
            auto dec = term.decode(p);
            if (!dec || *dec != coord)
                return std::format("Inv-L3 violation: decode(location({}, {})) mismatch", coord.r, coord.c);
            auto [it, inserted] = place_to_coord.emplace(p, coord);
            if (!inserted && it->second != coord)
                return std::format("Inv-L2 violation: distinct coordinates ({}, {}) and ({}, {}) share physical place",
                                   it->second.r,
                                   it->second.c,
                                   coord.r,
                                   coord.c);
        }
    }
    return std::nullopt;
}

namespace {

ByteRegion place_to_region(const Place& p) {
    ExecCoord canon = p.exec;
    switch (p.store.space) {
        case Space::Global: canon = ExecCoord{0, 0, 0}; break;
        case Space::Shared: canon = ExecCoord{p.exec.cta, 0, 0}; break;
        case Space::Reg: break;
    }
    return ByteRegion{canon, p.store.space, p.store.arena, p.store.byte_off, p.store.byte_off + p.store.byte_len};
}

std::vector<ByteRegion> normalize_regions(std::vector<ByteRegion> regs) {
    if (regs.empty()) return regs;
    std::sort(regs.begin(), regs.end());
    std::vector<ByteRegion> out;
    out.reserve(regs.size());
    for (const auto& r : regs) {
        if (r.lo >= r.hi) continue;
        if (!out.empty() && out.back().exec == r.exec && out.back().space == r.space && out.back().arena == r.arena
            && r.lo <= out.back().hi) {
            out.back().hi = std::max(out.back().hi, r.hi);
        } else {
            out.push_back(r);
        }
    }
    return out;
}

std::vector<ByteRegion> layout_regions(const LayoutTerm& layout) {
    std::vector<ByteRegion> regs;
    for (auto coord : layout.domain())
        for (const auto& p : layout.locations(coord))
            regs.push_back(place_to_region(p));
    return normalize_regions(std::move(regs));
}

bool region_overlaps(const ByteRegion& a, const ByteRegion& b) {
    return a.exec == b.exec && a.space == b.space && a.arena == b.arena && a.lo < b.hi && b.lo < a.hi;
}

bool regions_overlap(const std::vector<ByteRegion>& a, const std::vector<ByteRegion>& b) {
    for (const auto& ra : a)
        for (const auto& rb : b)
            if (region_overlaps(ra, rb)) return true;
    return false;
}

bool region_covered_by(const ByteRegion& target, const std::vector<ByteRegion>& pool) {
    u64 cur = target.lo;
    for (const auto& r : pool) {
        if (r.exec != target.exec || r.space != target.space || r.arena != target.arena) continue;
        if (r.hi <= cur) continue;
        if (r.lo > cur) return false;
        cur = std::max(cur, r.hi);
        if (cur >= target.hi) return true;
    }
    return cur >= target.hi;
}

bool regions_cover_all(const std::vector<ByteRegion>& pool, const std::vector<ByteRegion>& req) {
    for (const auto& r : req)
        if (!region_covered_by(r, pool)) return false;
    return true;
}

std::vector<ByteRegion> subtract_region(const std::vector<ByteRegion>& pool, const ByteRegion& sub) {
    std::vector<ByteRegion> out;
    out.reserve(pool.size() + 1);
    for (const auto& r : pool) {
        if (!region_overlaps(r, sub)) {
            out.push_back(r);
            continue;
        }
        if (r.lo < sub.lo) out.push_back(ByteRegion{r.exec, r.space, r.arena, r.lo, sub.lo});
        if (sub.hi < r.hi) out.push_back(ByteRegion{r.exec, r.space, r.arena, sub.hi, r.hi});
    }
    return normalize_regions(std::move(out));
}

} // namespace

std::optional<PortConflict> BoundaryCtx::bind(size_t val, LayoutTerm layout) {
    if (auto err = check_layout_invariants(layout))
        return PortConflict{ConflictKind::BoundaryConflict, *err};

    auto new_regs = layout_regions(layout);

    for (const auto& [other_val, other_lay] : layouts) {
        if (other_val == val) continue;
        if (regions_overlap(new_regs, layout_regions(other_lay)))
            return PortConflict{
                ConflictKind::BoundaryConflict,
                std::format("value {} aliases physical byte interval already owned by value {}", val, other_val)};
    }

    layouts.insert_or_assign(val, std::move(layout));
    phases.insert_or_assign(val, BufState{BufPhase::Ready, 0});
    versions.insert_or_assign(val, 0);
    ready_regions.insert_or_assign(val, std::move(new_regs));
    inflight_regions.insert_or_assign(val, std::vector<InFlightInterval>{});
    return std::nullopt;
}

const LayoutTerm* BoundaryCtx::find(size_t val) const {
    auto it = layouts.find(val);
    return it == layouts.end() ? nullptr : &it->second;
}

BufState BoundaryCtx::phase_of(size_t val) const {
    auto it = phases.find(val);
    return it == phases.end() ? BufState{BufPhase::Ready, 0} : it->second;
}

void BoundaryCtx::set_phase(size_t val, BufState state) {
    phases.insert_or_assign(val, state);
    if (!layouts.contains(val)) return;
    auto full = layout_regions(layouts.at(val));
    if (state.phase == BufPhase::Ready) {
        ready_regions[val] = std::move(full);
        inflight_regions[val].clear();
    } else if (state.phase == BufPhase::InFlight) {
        ready_regions[val].clear();
        std::vector<InFlightInterval> ifs;
        for (const auto& r : full)
            ifs.push_back(InFlightInterval{r, state.bar_id});
        inflight_regions[val] = std::move(ifs);
    } else {
        ready_regions[val].clear();
        inflight_regions[val].clear();
    }
}

bool BoundaryCtx::is_place_readable(size_t val, const Place& place) const {
    if (!layouts.contains(val)) return false;
    ByteRegion reg = place_to_region(place);
    if (auto it = inflight_regions.find(val); it != inflight_regions.end()) {
        for (const auto& inf : it->second)
            if (region_overlaps(inf.region, reg)) return false;
    }
    auto rit = ready_regions.find(val);
    if (rit == ready_regions.end()) return false;
    return region_covered_by(reg, rit->second);
}

bool BoundaryCtx::is_region_inflight(size_t val, const Place& place) const {
    auto it = inflight_regions.find(val);
    if (it == inflight_regions.end()) return false;
    ByteRegion reg = place_to_region(place);
    for (const auto& inf : it->second)
        if (region_overlaps(inf.region, reg)) return true;
    return false;
}

u64 BoundaryCtx::published_bytes(size_t val) const {
    auto it = ready_regions.find(val);
    if (it == ready_regions.end()) return 0;
    u64 total = 0;
    for (const auto& r : it->second)
        total += (r.hi - r.lo);
    return total;
}

bool BoundaryCtx::is_readable(size_t val) const {
    auto lit = layouts.find(val);
    if (lit == layouts.end()) return false;
    if (auto iit = inflight_regions.find(val); iit != inflight_regions.end() && !iit->second.empty()) return false;
    auto rit = ready_regions.find(val);
    if (rit == ready_regions.end()) return false;
    return regions_cover_all(rit->second, layout_regions(lit->second));
}

std::optional<PortConflict>
BoundaryCtx::mark_async_write(size_t val, std::span<const Place> dst_places, u64 bar_id) {
    auto lit = layouts.find(val);
    if (lit == layouts.end())
        return PortConflict{ConflictKind::MissingValue, std::format("value {} missing from boundary", val)};

    std::vector<ByteRegion> write_regs;
    write_regs.reserve(dst_places.size());
    for (const auto& p : dst_places)
        write_regs.push_back(place_to_region(p));
    write_regs = normalize_regions(std::move(write_regs));

    auto& inflight = inflight_regions[val];
    auto& ready    = ready_regions[val];

    // Check against overlapping active in-flight writes (same-address reissue hazard before wait).
    for (const auto& wr : write_regs) {
        for (const auto& inf : inflight) {
            if (region_overlaps(wr, inf.region))
                return PortConflict{
                    ConflictKind::AsyncNotReady,
                    std::format("async write to value {} overlaps interval [{}, {}) still InFlight on barrier {}",
                                val,
                                inf.region.lo,
                                inf.region.hi,
                                inf.bar_id)};
        }
    }

    // Starting a fresh async write epoch on a fully Ready buffer invalidates prior-version readability
    // until intervals of the new version are individually published by commit_wait.
    auto full = layout_regions(lit->second);
    if (inflight.empty() && regions_cover_all(ready, full)) {
        versions[val] += 1;
        ready.clear();
    } else {
        for (const auto& wr : write_regs)
            ready = subtract_region(ready, wr);
    }

    for (const auto& wr : write_regs)
        inflight.push_back(InFlightInterval{wr, bar_id});
    phases[val] = BufState{BufPhase::InFlight, bar_id};
    return std::nullopt;
}

BoundaryCtx BoundaryCtx::commit_wait(u64 bar_id) const {
    BoundaryCtx next = *this;
    for (const auto& [v, lay] : next.layouts) {
        auto& inflight = next.inflight_regions[v];
        auto& ready    = next.ready_regions[v];
        std::vector<InFlightInterval> remaining;
        std::vector<ByteRegion> completed;
        for (const auto& inf : inflight) {
            if (inf.bar_id == bar_id)
                completed.push_back(inf.region);
            else
                remaining.push_back(inf);
        }
        if (completed.empty()) continue;

        ready.insert(ready.end(), completed.begin(), completed.end());
        ready    = normalize_regions(std::move(ready));
        inflight = std::move(remaining);

        if (!inflight.empty()) {
            next.phases[v] = BufState{BufPhase::InFlight, inflight.front().bar_id};
        } else if (regions_cover_all(ready, layout_regions(lay))) {
            next.phases[v] = BufState{BufPhase::Ready, 0};
        } else {
            next.phases[v] = BufState{BufPhase::Consumed, 0};
        }
    }
    return next;
}

std::optional<std::pair<size_t, Coord>> BoundaryCtx::owner_of(const Place& place) const {
    for (const auto& [val, lay] : layouts)
        if (auto dec = lay.decode(place)) return std::make_pair(val, *dec);
    return std::nullopt;
}

bool BoundaryCtx::contains_all(const BoundaryCtx& sub) const {
    for (const auto& [val, lay] : sub.layouts) {
        auto it = layouts.find(val);
        if (it == layouts.end() || !layout_equal(it->second, lay)) return false;

        // Every Ready region required by `sub` must be Ready (and non-InFlight) in `this`.
        if (auto sub_rit = sub.ready_regions.find(val); sub_rit != sub.ready_regions.end()) {
            auto my_rit = ready_regions.find(val);
            if (my_rit == ready_regions.end()) return false;
            if (!regions_cover_all(my_rit->second, sub_rit->second)) return false;
            if (auto my_iit = inflight_regions.find(val); my_iit != inflight_regions.end()) {
                for (const auto& r : sub_rit->second)
                    for (const auto& inf : my_iit->second)
                        if (region_overlaps(r, inf.region)) return false;
            }
        }

        // Every InFlight(bar_id) interval expected by `sub` must match an InFlight(bar_id) interval in `this`.
        if (auto sub_iit = sub.inflight_regions.find(val); sub_iit != sub.inflight_regions.end()) {
            auto my_iit = inflight_regions.find(val);
            for (const auto& req_inf : sub_iit->second) {
                bool matched = false;
                if (my_iit != inflight_regions.end()) {
                    for (const auto& my_inf : my_iit->second) {
                        if (my_inf.bar_id == req_inf.bar_id && my_inf.region.exec == req_inf.region.exec
                            && my_inf.region.space == req_inf.region.space
                            && my_inf.region.arena == req_inf.region.arena && my_inf.region.lo <= req_inf.region.lo
                            && my_inf.region.hi >= req_inf.region.hi) {
                            matched = true;
                            break;
                        }
                    }
                }
                if (!matched) return false;
            }
        }
    }
    return true;
}

bool BoundaryCtx::disjoint_from(const BoundaryCtx& other) const {
    for (const auto& [val, lay] : layouts) {
        if (other.layouts.contains(val)) return false;
        auto my_regs = layout_regions(lay);
        for (const auto& [oval, olay] : other.layouts) {
            if (regions_overlap(my_regs, layout_regions(olay))) return false;
        }
    }
    return true;
}

std::expected<BoundAtom, PortConflict> bind_copy_16b(const TargetSpec& target,
                                                     u64 atom_id,
                                                     const BoundaryCtx& pre,
                                                     size_t src_val,
                                                     size_t dst_val,
                                                     u64 row,
                                                     u64 col_base,
                                                     ExecCoord exec) {
    const auto* spec = target.find_atom(atom_id);
    if (!spec || spec->kind != AtomKind::Copy)
        return std::unexpected(
            PortConflict{ConflictKind::AtomNotFound, std::format("target has no Copy atom with id {}", atom_id)});

    const auto* src_lay = pre.find(src_val);
    const auto* dst_lay = pre.find(dst_val);
    if (!src_lay || !dst_lay)
        return std::unexpected(PortConflict{ConflictKind::MissingValue, "src or dst value missing from boundary"});

    u64 elem_bytes = 2;
    if (auto sample = src_lay->locations({row, col_base}); !sample.empty()) elem_bytes = sample.front().store.byte_len;

    std::vector<const LayoutTerm*> src_leaves, dst_leaves;
    collect_leaf_terms(*src_lay, src_leaves);
    collect_leaf_terms(*dst_lay, dst_leaves);

    std::expected<std::vector<Place>, PortConflict> src_res =
        std::unexpected(PortConflict{ConflictKind::MissingValue, "empty source layout"});
    for (const auto* leaf : src_leaves) {
        auto r = check_contiguous_16b_leaf(*leaf, Space::Global, row, col_base, exec, elem_bytes);
        if (r) {
            src_res = std::move(r);
            break;
        }
        src_res = std::move(r);
    }
    if (!src_res) return std::unexpected(src_res.error());

    for (const auto& sp : *src_res) {
        if (!pre.is_place_readable(src_val, sp))
            return std::unexpected(PortConflict{
                ConflictKind::AsyncNotReady,
                std::format("copy source value {} at byte offset {} is not Ready", src_val, sp.store.byte_off)});
    }

    std::expected<std::vector<Place>, PortConflict> dst_res =
        std::unexpected(PortConflict{ConflictKind::MissingValue, "empty destination layout"});
    for (const auto* leaf : dst_leaves) {
        auto r = check_contiguous_16b_leaf(*leaf, Space::Shared, row, col_base, exec, elem_bytes);
        if (r) {
            dst_res = std::move(r);
            break;
        }
        dst_res = std::move(r);
    }
    if (!dst_res) return std::unexpected(dst_res.error());

    for (const auto& dp : *dst_res) {
        if (pre.is_region_inflight(dst_val, dp))
            return std::unexpected(PortConflict{
                ConflictKind::AsyncNotReady,
                std::format("copy destination value {} at byte offset {} overlaps InFlight async write",
                            dst_val,
                            dp.store.byte_off)});
    }

    BoundAtom bound;
    bound.atom_id    = atom_id;
    bound.name       = std::string(spec->name);
    bound.exec       = exec;
    bound.src_val    = src_val;
    bound.dst_val    = dst_val;
    bound.byte_len   = 16;
    bound.src_places = std::move(*src_res);
    bound.dst_places = std::move(*dst_res);
    for (const auto& p : bound.src_places)
        bound.witness_src_offsets.push_back(p.store.byte_off);
    for (const auto& p : bound.dst_places)
        bound.witness_dst_offsets.push_back(p.store.byte_off);
    return bound;
}

std::vector<u64> infer_feasible_panel_widths(const TargetSpec& target,
                                             u64 atom_id,
                                             Space dst_space,
                                             u64 rows,
                                             u64 cols,
                                             u64 elem_bytes,
                                             std::span<const u64> candidates) {
    std::vector<u64> feasible;
    if (elem_bytes == 0 || 16 % elem_bytes != 0) return feasible;
    const u64 vec_elems = 16 / elem_bytes;

    for (u64 w : candidates) {
        if (w == 0 || cols % w != 0) continue;
        BoundaryCtx ctx;
        if (ctx.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, rows, cols, elem_bytes))) continue;
        if (ctx.bind(1, LayoutTerm::panel_col(dst_space, 1, 0, rows, cols, w, elem_bytes))) continue;

        bool all_ok = true;
        for (u64 r = 0; r < rows && all_ok; ++r) {
            for (u64 c = 0; c < cols; c += vec_elems) {
                auto bound = bind_copy_16b(target, atom_id, ctx, 0, 1, r, c, ExecCoord{0, 0, 0});
                if (!bound) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (all_ok) feasible.push_back(w);
    }
    return feasible;
}

std::expected<BoundAtom, PortConflict> bind_mma_a_port(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t a_val,
                                                       size_t dst_val,
                                                       ExecCoord team_warp,
                                                       const std::function<Coord(Coord)>& access_map) {
    const auto* spec = target.find_atom(atom_id);
    if (!spec || spec->kind != AtomKind::Mma)
        return std::unexpected(
            PortConflict{ConflictKind::AtomNotFound, std::format("target has no Mma atom with id {}", atom_id)});

    const auto* a_lay = pre.find(a_val);
    if (!a_lay) return std::unexpected(PortConflict{ConflictKind::MissingValue, "MMA A operand missing from boundary"});

    const u64 k_dim          = (spec->tile_shape.size() >= 3 && spec->tile_shape[2] > 0) ? u64(spec->tile_shape[2]) : 16;
    const u64 slots_per_lane = std::clamp<u64>(k_dim / 2, 1, 8);

    BoundAtom bound;
    bound.atom_id    = atom_id;
    bound.is_partial = true; // A-port-only witness; B/C/D ports are bound separately.
    bound.name       = std::string(spec->name);
    bound.exec       = team_warp;
    bound.src_val    = a_val;
    bound.dst_val    = dst_val;
    bound.src_places.reserve(32 * slots_per_lane);
    bound.witness_src_offsets.reserve(32 * slots_per_lane);

    for (u64 lane = 0; lane < 32; ++lane) {
        ExecCoord lane_exec{team_warp.cta, team_warp.warp, lane};
        for (u64 slot = 0; slot < slots_per_lane; ++slot) {
            Coord req_coord  = mma_slot_coord(0, 0, lane, slot);
            Coord src_coord  = access_map(req_coord);
            auto locs        = a_lay->locations(src_coord);
            if (locs.empty())
                return std::unexpected(PortConflict{
                    ConflictKind::MissingValue,
                    std::format("no physical location for A({}, {})", src_coord.r, src_coord.c)});

            const Place* chosen = nullptr;
            bool saw_cross_warp = false;
            bool saw_other_lane = false;
            for (const auto& p : locs) {
                if (p.store.space != Space::Reg) continue;
                if (p.exec.cta == lane_exec.cta && p.exec.warp != lane_exec.warp) {
                    saw_cross_warp = true;
                    continue;
                }
                if (p.exec != lane_exec) {
                    saw_other_lane = true;
                    continue;
                }
                chosen = &p;
                break;
            }

            if (!chosen) {
                if (saw_cross_warp)
                    return std::unexpected(PortConflict{
                        ConflictKind::CrossWarp,
                        std::format("lane {} slot {} needs coord ({}, {}) owned by another warp",
                                    lane,
                                    slot,
                                    src_coord.r,
                                    src_coord.c)});
                if (saw_other_lane)
                    return std::unexpected(PortConflict{
                        ConflictKind::AccessMismatch,
                        std::format("lane {} slot {} needs coord ({}, {}) held by a different lane",
                                    lane,
                                    slot,
                                    src_coord.r,
                                    src_coord.c)});
                return std::unexpected(PortConflict{
                    ConflictKind::NotReachable,
                    std::format("lane {} slot {} cannot reach A({}, {}) in registers",
                                lane,
                                slot,
                                src_coord.r,
                                src_coord.c)});
            }

            if (!pre.is_place_readable(a_val, *chosen))
                return std::unexpected(PortConflict{
                    ConflictKind::AsyncNotReady,
                    std::format("MMA A value {} at lane {} slot {} is not Ready", a_val, lane, slot)});

            bound.src_places.push_back(*chosen);
            bound.witness_src_offsets.push_back(chosen->store.byte_off);
            bound.byte_len += chosen->store.byte_len;
        }
    }
    return bound;
}

std::expected<BoundAtom, PortConflict> bind_mma_a_port(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t a_val,
                                                       size_t dst_val,
                                                       ExecCoord team_warp,
                                                       const Access& access) {
    if (access.idx.size() != 2)
        return std::unexpected(PortConflict{ConflictKind::AccessMismatch, "expected 2D Access for MMA A port"});
    return bind_mma_a_port(target, atom_id, pre, a_val, dst_val, team_warp, [&access](Coord c) -> Coord {
        return {eval_cut(access.idx[0], c), eval_cut(access.idx[1], c)};
    });
}

std::optional<std::string> check_refines(const BoundaryCtx& ctx, const PhysState& phys, const LogState& log) {
    for (const auto& [val, lay] : ctx.layouts) {
        for (auto coord : lay.domain()) {
            auto log_it = log.find({val, coord});
            if (log_it == log.end())
                return std::format("Inv-B1 violation: logical state missing val {} coord ({}, {})",
                                   val,
                                   coord.r,
                                   coord.c);
            for (const auto& p : lay.locations(coord)) {
                auto phys_it = phys.find(p);
                if (phys_it == phys.end())
                    return std::format("Inv-B1 violation: physical state missing place for val {} coord ({}, {})",
                                       val,
                                       coord.r,
                                       coord.c);
                if (phys_it->second != log_it->second)
                    return std::format("Inv-B1 violation: val {} coord ({}, {}) physical {} != logical {}",
                                       val,
                                       coord.r,
                                       coord.c,
                                       phys_it->second,
                                       log_it->second);
            }
        }
    }
    return std::nullopt;
}

TypedComp TypedComp::atom(BoundaryCtx pre,
                          BoundaryCtx post,
                          BoundAtom witness,
                          std::function<PhysState(const PhysState&)> phys_step,
                          std::function<LogState(const LogState&)> log_step) {
    TypedComp c;
    c.pre             = std::move(pre);
    c.post            = std::move(post);
    c.write_footprint = witness.dst_places;
    c.witnesses.push_back(std::move(witness));
    c.phys_step = std::move(phys_step);
    c.log_step  = std::move(log_step);
    return c;
}

std::expected<TypedComp, PortConflict> TypedComp::seq(const TypedComp& first, const TypedComp& second) {
    if (!first.post.contains_all(second.pre))
        return std::unexpected(
            PortConflict{ConflictKind::BoundaryConflict, "seq boundary mismatch: first.post does not cover second.pre"});

    TypedComp out;
    out.pre       = first.pre;
    out.post      = second.post;
    out.witnesses = first.witnesses;
    out.witnesses.insert(out.witnesses.end(), second.witnesses.begin(), second.witnesses.end());
    out.write_footprint = first.write_footprint;
    out.write_footprint.insert(out.write_footprint.end(),
                               second.write_footprint.begin(),
                               second.write_footprint.end());
    auto f_phys = first.phys_step;
    auto s_phys = second.phys_step;
    out.phys_step = [f_phys, s_phys](const PhysState& sigma) { return s_phys(f_phys(sigma)); };
    auto f_log  = first.log_step;
    auto s_log  = second.log_step;
    out.log_step = [f_log, s_log](const LogState& log) { return s_log(f_log(log)); };
    return out;
}

std::expected<TypedComp, PortConflict> TypedComp::par(const TypedComp& left, const TypedComp& right) {
    if (!left.pre.disjoint_from(right.pre) || !left.post.disjoint_from(right.post))
        return std::unexpected(
            PortConflict{ConflictKind::BoundaryConflict, "par requires disjoint pre and post boundaries"});

    for (const auto& lp : left.write_footprint)
        for (const auto& rp : right.write_footprint)
            if (phys_overlap(lp, rp))
                return std::unexpected(
                    PortConflict{ConflictKind::BoundaryConflict, "par write footprints physically overlap"});

    TypedComp out;
    auto copy_ctx_state = [](BoundaryCtx& dst, const BoundaryCtx& src) -> std::optional<PortConflict> {
        for (const auto& [v, l] : src.layouts) {
            if (auto err = dst.bind(v, l)) return err;
            if (auto it = src.phases.find(v); it != src.phases.end()) dst.phases[v] = it->second;
            if (auto it = src.versions.find(v); it != src.versions.end()) dst.versions[v] = it->second;
            if (auto it = src.ready_regions.find(v); it != src.ready_regions.end()) dst.ready_regions[v] = it->second;
            if (auto it = src.inflight_regions.find(v); it != src.inflight_regions.end())
                dst.inflight_regions[v] = it->second;
        }
        return std::nullopt;
    };
    out.pre = left.pre;
    if (auto err = copy_ctx_state(out.pre, right.pre)) return std::unexpected(*err);
    out.post = left.post;
    if (auto err = copy_ctx_state(out.post, right.post)) return std::unexpected(*err);

    out.witnesses = left.witnesses;
    out.witnesses.insert(out.witnesses.end(), right.witnesses.begin(), right.witnesses.end());
    out.write_footprint = left.write_footprint;
    out.write_footprint.insert(out.write_footprint.end(),
                               right.write_footprint.begin(),
                               right.write_footprint.end());

    auto l_phys = left.phys_step;
    auto r_phys = right.phys_step;
    out.phys_step = [l_phys, r_phys](const PhysState& sigma) { return r_phys(l_phys(sigma)); };
    auto l_log  = left.log_step;
    auto r_log  = right.log_step;
    out.log_step = [l_log, r_log](const LogState& log) { return r_log(l_log(log)); };
    return out;
}

std::expected<TypedComp, PortConflict> TypedComp::scope(const TypedComp& body, const BoundaryCtx& frame) {
    if (!body.pre.disjoint_from(frame) || !body.post.disjoint_from(frame))
        return std::unexpected(
            PortConflict{ConflictKind::BoundaryConflict, "scope frame must be disjoint from body pre/post"});

    for (const auto& wp : body.write_footprint) {
        ByteRegion wr = place_to_region(wp);
        for (const auto& [fv, flay] : frame.layouts) {
            if (regions_overlap({wr}, layout_regions(flay)))
                return std::unexpected(
                    PortConflict{ConflictKind::BoundaryConflict, "scope body writes into framed physical interval"});
        }
    }

    auto copy_ctx_state = [](BoundaryCtx& dst, const BoundaryCtx& src) -> std::optional<PortConflict> {
        for (const auto& [v, l] : src.layouts) {
            if (auto err = dst.bind(v, l)) return err;
            if (auto it = src.phases.find(v); it != src.phases.end()) dst.phases[v] = it->second;
            if (auto it = src.versions.find(v); it != src.versions.end()) dst.versions[v] = it->second;
            if (auto it = src.ready_regions.find(v); it != src.ready_regions.end()) dst.ready_regions[v] = it->second;
            if (auto it = src.inflight_regions.find(v); it != src.inflight_regions.end())
                dst.inflight_regions[v] = it->second;
        }
        return std::nullopt;
    };
    TypedComp out;
    out.pre = body.pre;
    if (auto err = copy_ctx_state(out.pre, frame)) return std::unexpected(*err);
    out.post = body.post;
    if (auto err = copy_ctx_state(out.post, frame)) return std::unexpected(*err);

    out.witnesses       = body.witnesses;
    out.write_footprint = body.write_footprint;
    out.phys_step       = body.phys_step;
    out.log_step        = body.log_step;
    return out;
}

u64 LinearLayout::eval(u64 x) const {
    u64 acc = 0;
    for (size_t i = 0; i < basis.size(); ++i)
        if ((x >> i) & 1U) acc ^= basis[i];
    return acc;
}

bool LinearLayout::canonical_equal(const LinearLayout& other) const { return basis == other.basis; }

u64 LinearLayout::rank() const {
    std::vector<u64> pivots;
    for (u64 v : basis) {
        for (u64 p : pivots)
            v = std::min(v, v ^ p);
        if (v != 0) {
            pivots.push_back(v);
            std::sort(pivots.begin(), pivots.end(), std::greater<u64>{});
        }
    }
    return pivots.size();
}

u64 LinearLayout::repl_factor() const {
    u64 nullity = basis.size() - rank();
    return u64(1) << nullity;
}

std::optional<LinearLayout> to_linear_layout(const LayoutTerm& term) {
    if (const auto* mma = std::get_if<LayoutTerm::MmaFrag>(&term.node)) {
        std::vector<u64> flat(256, 0);
        for (u64 lane = 0; lane < 32; ++lane) {
            for (u64 slot = 0; slot < 8; ++slot) {
                auto c           = mma_slot_coord(0, 0, lane, slot);
                flat[lane * 8 + slot] = c.r * 16 + c.c;
            }
        }
        LinearLayout ll;
        ll.basis.resize(8);
        for (size_t i = 0; i < 8; ++i)
            ll.basis[i] = flat[u64(1) << i];
        for (u64 x = 0; x < 256; ++x)
            if (ll.eval(x) != flat[x]) return std::nullopt;
        (void)mma;
        return ll;
    }

    auto dom = term.domain();
    if (dom.empty()) return std::nullopt;
    u64 max_r = 0, max_c = 0;
    for (auto c : dom) {
        max_r = std::max(max_r, c.r + 1);
        max_c = std::max(max_c, c.c + 1);
    }
    if (!is_pow2(max_r) || !is_pow2(max_c)) return std::nullopt;
    u64 total = max_r * max_c;
    if (!is_pow2(total) || total > 65536) return std::nullopt;

    auto sample_locs = term.locations(dom.front());
    if (sample_locs.size() != 1) return std::nullopt;
    u64 elem_bytes = sample_locs.front().store.byte_len;
    if (elem_bytes == 0) return std::nullopt;

    std::vector<std::optional<u64>> flat(total, std::nullopt);
    for (auto coord : dom) {
        auto locs = term.locations(coord);
        if (locs.size() != 1) return std::nullopt;
        const auto& p = locs.front();
        if (p.store.space == Space::Reg || p.store.byte_off % elem_bytes != 0) return std::nullopt;
        u64 phys_idx = p.store.byte_off / elem_bytes;
        if (phys_idx >= total) return std::nullopt;
        flat[phys_idx] = coord.r * max_c + coord.c;
    }
    for (u64 x = 0; x < total; ++x)
        if (!flat[x]) return std::nullopt;
    if (*flat[0] != 0) return std::nullopt;

    u64 bits = std::countr_zero(total);
    LinearLayout ll;
    ll.basis.resize(bits);
    for (u64 i = 0; i < bits; ++i)
        ll.basis[i] = *flat[u64(1) << i];
    for (u64 x = 0; x < total; ++x)
        if (ll.eval(x) != *flat[x]) return std::nullopt;
    return ll;
}

std::expected<BoundAtom, PortConflict> bind_by_inst_eq(const TargetSpec& target,
                                                       u64 atom_id,
                                                       const BoundaryCtx& pre,
                                                       size_t src_val,
                                                       size_t dst_val,
                                                       ExecCoord exec,
                                                       const InstPortSpec& spec) {
    const auto* atom = target.find_atom(atom_id);
    if (!atom)
        return std::unexpected(
            PortConflict{ConflictKind::AtomNotFound, std::format("target has no atom with id {}", atom_id)});

    if (spec.n_slots == 0)
        return std::unexpected(
            PortConflict{ConflictKind::Unsat, "empty instruction slot table cannot bind a hardware atom"});

    const auto* src_lay = pre.find(src_val);
    const auto* dst_lay = pre.find(dst_val);
    if (!src_lay || !dst_lay)
        return std::unexpected(PortConflict{ConflictKind::MissingValue, "src or dst missing from boundary"});

    BoundAtom bound;
    bound.atom_id = atom_id;
    bound.name    = std::string(atom->name);
    bound.exec    = exec;
    bound.src_val = src_val;
    bound.dst_val = dst_val;
    bound.src_places.reserve(spec.n_slots);
    bound.dst_places.reserve(spec.n_slots);
    bound.witness_src_offsets.reserve(spec.n_slots);
    bound.witness_dst_offsets.reserve(spec.n_slots);

    for (u64 t = 0; t < spec.n_slots; ++t) {
        u64 s_idx = spec.p_inv(t);
        u64 d_idx = spec.q_inv(t);
        if (spec.p(s_idx) != t || spec.q(d_idx) != t)
            return std::unexpected(PortConflict{
                ConflictKind::AccessMismatch,
                std::format("instruction slot {} violates quotient inverse p(p^-1(t))=t or q(q^-1(t))=t", t)});

        Coord src_coord = spec.f(s_idx);
        Coord dst_coord = spec.g(d_idx);
        if (src_coord != dst_coord)
            return std::unexpected(PortConflict{
                ConflictKind::AccessMismatch,
                std::format("instruction equation f(p^-1({}))=({},{}) != g(q^-1({}))=({},{})",
                            t,
                            src_coord.r,
                            src_coord.c,
                            t,
                            dst_coord.r,
                            dst_coord.c)});

        Place sp = spec.src_place(s_idx);
        Place dp = spec.dst_place(d_idx);
        if (!reachable(exec, sp) || !reachable(exec, dp))
            return std::unexpected(
                PortConflict{ConflictKind::NotReachable, std::format("slot {} place unreachable by executor", t)});

        if (!pre.is_place_readable(src_val, sp))
            return std::unexpected(PortConflict{
                ConflictKind::AsyncNotReady,
                std::format("slot {} source place (val {}, off {}) is not Ready", t, src_val, sp.store.byte_off)});
        if (pre.is_region_inflight(dst_val, dp))
            return std::unexpected(PortConflict{
                ConflictKind::AsyncNotReady,
                std::format("slot {} destination place (val {}, off {}) overlaps InFlight write",
                            t,
                            dst_val,
                            dp.store.byte_off)});

        auto s_dec = src_lay->decode(sp);
        auto d_dec = dst_lay->decode(dp);
        if (!s_dec || *s_dec != src_coord)
            return std::unexpected(PortConflict{ConflictKind::BoundaryConflict,
                                                std::format("slot {} src_place decode mismatch", t)});
        if (!d_dec || *d_dec != dst_coord)
            return std::unexpected(PortConflict{ConflictKind::BoundaryConflict,
                                                std::format("slot {} dst_place decode mismatch", t)});

        if (sp.store.byte_len != dp.store.byte_len)
            return std::unexpected(
                PortConflict{ConflictKind::Misaligned, std::format("slot {} src/dst byte width mismatch", t)});

        bound.src_places.push_back(sp);
        bound.dst_places.push_back(dp);
        bound.witness_src_offsets.push_back(sp.store.byte_off);
        bound.witness_dst_offsets.push_back(dp.store.byte_off);
        bound.byte_len += sp.store.byte_len;
    }

    // Target atom physical parameter existence check (`exists theta in Theta_A`):
    // Copy atoms require a single contiguous aligned source base and destination base in the atom's target spaces.
    if (atom->kind == AtomKind::Copy) {
        const auto& s0     = bound.src_places.front();
        const auto& d0     = bound.dst_places.front();
        const u64 elem_b   = s0.store.byte_len;
        const u64 expect_b = (atom->id == 72 || atom->id == 73) ? 16 : bound.byte_len;

        if (bound.byte_len != expect_b)
            return std::unexpected(PortConflict{
                ConflictKind::Misaligned,
                std::format("copy atom {} requires {}B transfer, got {}B", atom->name, expect_b, bound.byte_len)});
        if (atom->id == 72 && (s0.store.space != Space::Global || d0.store.space != Space::Shared))
            return std::unexpected(PortConflict{
                ConflictKind::NotReachable,
                std::format("copy atom {} requires Global->Shared operands", atom->name)});
        if (s0.store.byte_off % expect_b != 0 || d0.store.byte_off % expect_b != 0)
            return std::unexpected(PortConflict{
                ConflictKind::Misaligned,
                std::format("copy atom {} requires {}B-aligned base offsets (src={}, dst={})",
                            atom->name,
                            expect_b,
                            s0.store.byte_off,
                            d0.store.byte_off)});
        for (u64 t = 1; t < spec.n_slots; ++t) {
            const auto& sp = bound.src_places[t];
            const auto& dp = bound.dst_places[t];
            if (sp.exec != s0.exec || sp.store.space != s0.store.space || sp.store.arena != s0.store.arena
                || sp.store.byte_len != elem_b || sp.store.byte_off != s0.store.byte_off + t * elem_b)
                return std::unexpected(PortConflict{
                    ConflictKind::NonContiguous,
                    std::format("copy atom {} source slot {} breaks {}B contiguity (off {}, expected {})",
                                atom->name,
                                t,
                                expect_b,
                                sp.store.byte_off,
                                s0.store.byte_off + t * elem_b)});
            if (dp.exec != d0.exec || dp.store.space != d0.store.space || dp.store.arena != d0.store.arena
                || dp.store.byte_len != elem_b || dp.store.byte_off != d0.store.byte_off + t * elem_b)
                return std::unexpected(PortConflict{
                    ConflictKind::NonContiguous,
                    std::format("copy atom {} destination slot {} breaks {}B contiguity (off {}, expected {})",
                                atom->name,
                                t,
                                expect_b,
                                dp.store.byte_off,
                                d0.store.byte_off + t * elem_b)});
        }
    }
    return bound;
}

u64 measure_smem_bank_conflicts(const LayoutTerm& layout, u64 rows, u64 cols, u64 access_axis, u64 elem_bytes) {
    if (rows == 0 || cols == 0 || elem_bytes == 0) return 1;
    const u64 elems_per_word = std::max<u64>(1, 4 / elem_bytes);
    u64 worst                = 1;

    if (access_axis == 0) {
        // Column-wise / ldmatrix-style access across 8-row (or min(rows, 32)) concurrent transactions.
        const u64 win_rows = std::min<u64>(rows, 8);
        const u64 words_per_row = std::min<u64>(cols / elems_per_word, 32 / win_rows);
        const u64 stride_c      = std::max<u64>(1, words_per_row * elems_per_word);
        for (u64 r0 = 0; r0 + win_rows <= rows; r0 += win_rows) {
            for (u64 c0 = 0; c0 < cols; c0 += stride_c) {
                std::map<u64, std::set<u64>> bank_words;
                for (u64 dr = 0; dr < win_rows; ++dr) {
                    for (u64 w = 0; w < words_per_row && c0 + w * elems_per_word < cols; ++w) {
                        auto locs = layout.locations({r0 + dr, c0 + w * elems_per_word});
                        if (locs.empty()) continue;
                        u64 word_addr = locs.front().store.byte_off / 4;
                        u64 bank      = word_addr % 32;
                        bank_words[bank].insert(word_addr);
                    }
                }
                for (const auto& [b, words] : bank_words)
                    worst = std::max<u64>(worst, words.size());
            }
        }
    } else {
        // Row-wise vectorized access: 32 consecutive 4B words along rows.
        const u64 words_per_row = std::max<u64>(1, cols / elems_per_word);
        const u64 win_words     = std::min<u64>(32, rows * words_per_row);
        for (u64 start = 0; start + win_words <= rows * words_per_row; start += win_words) {
            std::map<u64, std::set<u64>> bank_words;
            for (u64 k = 0; k < win_words; ++k) {
                u64 lin  = start + k;
                u64 r    = lin / words_per_row;
                u64 c    = (lin % words_per_row) * elems_per_word;
                auto locs = layout.locations({r, c});
                if (locs.empty()) continue;
                u64 word_addr = locs.front().store.byte_off / 4;
                u64 bank      = word_addr % 32;
                bank_words[bank].insert(word_addr);
            }
            for (const auto& [b, words] : bank_words)
                worst = std::max<u64>(worst, words.size());
        }
    }
    return worst;
}

std::expected<SmemSynthResult, PortConflict> synthesize_smem_layout(Space space,
                                                                    u64 arena,
                                                                    u64 cta,
                                                                    u64 rows,
                                                                    u64 cols,
                                                                    u64 elem_bytes,
                                                                    std::span<const PortStrideReq> reqs) {
    if (rows == 0 || cols == 0 || elem_bytes == 0)
        return std::unexpected(PortConflict{ConflictKind::Unsat, "SMEM synthesis requires positive shape and elem_bytes"});

    bool need_row_contig = false;
    bool need_col_contig = false;
    u64 max_vec_bytes    = elem_bytes;

    for (const auto& req : reqs) {
        if (req.elem_bytes != elem_bytes)
            return std::unexpected(PortConflict{ConflictKind::Misaligned, "port elem_bytes mismatch"});
        if (req.vec_elems > 1) {
            if (req.axis == 1)
                need_col_contig = true;
            else if (req.axis == 0)
                need_row_contig = true;
            else
                return std::unexpected(PortConflict{ConflictKind::Unsat, "unsupported 2D axis in PortStrideReq"});
        }
        max_vec_bytes = std::max(max_vec_bytes, req.vec_elems * elem_bytes);
    }

    // Stage 1: algebraic stride intersection for base layout m.
    if (need_row_contig && need_col_contig)
        return std::unexpected(PortConflict{
            ConflictKind::NonContiguous,
            "transposed dual-port contiguity conflict: cannot satisfy both s_row=1 and s_col=1 simultaneously"});

    struct SynthCacheKey {
        Space space;
        u64 rows;
        u64 cols;
        u64 elem_bytes;
        bool need_row_contig;
        u64 max_vec_bytes;

        auto operator<=>(const SynthCacheKey&) const = default;
    };
    struct SynthCacheVal {
        u64 s_row;
        u64 s_col;
        u64 swizzle_b;
        u64 swizzle_m;
        u64 swizzle_s;
        u64 max_bank_conflicts;
        u64 unswizzled_bank_conflicts;
    };
    static thread_local std::map<SynthCacheKey, SynthCacheVal> cache;

    SynthCacheKey key{space, rows, cols, elem_bytes, need_row_contig, max_vec_bytes};
    if (auto it = cache.find(key); it != cache.end()) {
        const auto& cv = it->second;
        LayoutTerm base = LayoutTerm::shape_stride(space, arena, cta, rows, cols, elem_bytes,
                                                   {StrideMode{rows, cv.s_row}}, {StrideMode{cols, cv.s_col}});
        SmemSynthResult res;
        res.layout                    = LayoutTerm::swizzle_comp(cv.swizzle_b, cv.swizzle_m, cv.swizzle_s, std::move(base));
        res.s_row                     = cv.s_row;
        res.s_col                     = cv.s_col;
        res.swizzle_b                 = cv.swizzle_b;
        res.swizzle_m                 = cv.swizzle_m;
        res.swizzle_s                 = cv.swizzle_s;
        res.max_bank_conflicts        = cv.max_bank_conflicts;
        res.unswizzled_bank_conflicts = cv.unswizzled_bank_conflicts;
        return res;
    }

    u64 s_row = need_row_contig ? 1 : cols;
    u64 s_col = need_row_contig ? rows : 1;

    LayoutTerm base = LayoutTerm::shape_stride(space,
                                               arena,
                                               cta,
                                               rows,
                                               cols,
                                               elem_bytes,
                                               {StrideMode{rows, s_row}},
                                               {StrideMode{cols, s_col}});
    if (auto err = check_layout_invariants(base))
        return std::unexpected(PortConflict{ConflictKind::Unsat, *err});

    // Stage 2: search S = Swizzle(B, M, S_shift) preserving max_vec_bytes alignment & minimizing bank conflicts.
    u64 min_m = 0;
    while ((u64(1) << min_m) < max_vec_bytes)
        ++min_m;

    const u64 total_bytes = rows * cols * elem_bytes;
    const u64 pow2_bits   = std::countr_zero(total_bytes);

    auto score_layout = [&](const LayoutTerm& cand) -> u64 {
        u64 col_conf = measure_smem_bank_conflicts(cand, rows, cols, 0, elem_bytes);
        u64 row_conf = measure_smem_bank_conflicts(cand, rows, cols, 1, elem_bytes);
        return std::max(col_conf, row_conf);
    };

    const u64 unswizzled_conf = score_layout(base);

    SmemSynthResult best;
    best.layout                    = LayoutTerm::swizzle_comp(0, min_m, 0, base);
    best.s_row                     = s_row;
    best.s_col                     = s_col;
    best.swizzle_b                 = 0;
    best.swizzle_m                 = min_m;
    best.swizzle_s                 = 0;
    best.max_bank_conflicts        = unswizzled_conf;
    best.unswizzled_bank_conflicts = unswizzled_conf;

    for (u64 b = 1; b <= 4; ++b) {
        for (u64 s = b; min_m + s + b <= pow2_bits; ++s) {
            auto cand = LayoutTerm::swizzle_comp(b, min_m, s, base);
            if (check_layout_invariants(cand).has_value()) continue;
            u64 conf = score_layout(cand);
            if (conf < best.max_bank_conflicts
                || (conf == best.max_bank_conflicts && best.swizzle_b > 0 && b < best.swizzle_b)) {
                best.layout             = std::move(cand);
                best.swizzle_b          = b;
                best.swizzle_m          = min_m;
                best.swizzle_s          = s;
                best.max_bank_conflicts = conf;
            }
        }
    }
    cache[key] = SynthCacheVal{best.s_row,
                               best.s_col,
                               best.swizzle_b,
                               best.swizzle_m,
                               best.swizzle_s,
                               best.max_bank_conflicts,
                               best.unswizzled_bank_conflicts};
    return best;
}

std::expected<std::pair<BoundAtom, BoundaryCtx>, PortConflict> bind_copy_16b_async(const TargetSpec& target,
                                                                                   u64 atom_id,
                                                                                   const BoundaryCtx& pre,
                                                                                   size_t src_val,
                                                                                   size_t dst_val,
                                                                                   u64 row,
                                                                                   u64 col_base,
                                                                                   ExecCoord exec,
                                                                                   u64 bar_id) {
    const auto* spec = target.find_atom(atom_id);
    if (!spec || spec->kind != AtomKind::Copy)
        return std::unexpected(
            PortConflict{ConflictKind::AtomNotFound, std::format("target has no Copy atom with id {}", atom_id)});
    if (!spec->is_async)
        return std::unexpected(PortConflict{
            ConflictKind::AccessMismatch,
            std::format("copy atom {} (id {}) is synchronous and cannot be issued asynchronously",
                        spec->name,
                        atom_id)});

    auto bound = bind_copy_16b(target, atom_id, pre, src_val, dst_val, row, col_base, exec);
    if (!bound) return std::unexpected(bound.error());

    BoundaryCtx post = pre;
    if (auto err = post.mark_async_write(dst_val, bound->dst_places, bar_id))
        return std::unexpected(*err);
    return std::make_pair(std::move(*bound), std::move(post));
}

std::optional<PortConflict> verify_async_ring(const AsyncRingSpec& spec) {
    if (spec.num_stages == 0)
        return PortConflict{ConflictKind::BoundaryConflict, "async ring must have at least 1 stage"};
    if (spec.wait_distance >= spec.num_stages)
        return PortConflict{
            ConflictKind::AsyncNotReady,
            std::format("ring hazard: wait_distance {} >= num_stages {} overwrites in-flight slot before wait",
                        spec.wait_distance,
                        spec.num_stages)};

    // Simulate multi-stage pipeline: issue iter k into slot (k % S); wait completes iter (k - wait_distance).
    std::vector<BufState> slots(spec.num_stages, BufState{BufPhase::Ready, 0});
    for (u64 k = 0; k < spec.total_iters; ++k) {
        u64 slot = k % spec.num_stages;
        if (slots[slot].phase == BufPhase::InFlight)
            return PortConflict{
                ConflictKind::AsyncNotReady,
                std::format("iter {} overwrites ring slot {} still InFlight on barrier {}", k, slot, slots[slot].bar_id)};
        slots[slot] = BufState{BufPhase::InFlight, k};
        if (k >= spec.wait_distance) {
            u64 ready_iter = k - spec.wait_distance;
            u64 ready_slot = ready_iter % spec.num_stages;
            if (slots[ready_slot].phase != BufPhase::InFlight || slots[ready_slot].bar_id != ready_iter)
                return PortConflict{ConflictKind::AsyncNotReady,
                                    std::format("wait for iter {} at slot {} saw unexpected state", ready_iter, ready_slot)};
            slots[ready_slot] = BufState{BufPhase::Ready, 0};
        }
    }
    return std::nullopt;
}

u64 transfer_cost(TransferKind kind) {
    switch (kind) {
        case TransferKind::Zero: return 0;
        case TransferKind::RegPermute: return 1;
        case TransferKind::WarpShuffle: return 8;
        case TransferKind::SmemStage: return 32;
        case TransferKind::GlobalCopy: return 128;
    }
    return 128;
}

LayoutRelation classify_layout_relation(const LayoutTerm& src, const LayoutTerm& dst) {
    if (layout_equal(src, dst)) return LayoutRelation::SameLocation;

    auto s_dom = src.domain();
    auto d_dom = dst.domain();
    if (s_dom.empty() || d_dom.empty() || s_dom != d_dom) return LayoutRelation::Different;

    bool same_loc = true;
    bool same_map = true;
    for (auto c : s_dom) {
        auto sl = src.locations(c);
        auto dl = dst.locations(c);
        if (sl.size() != dl.size() || sl.empty()) return LayoutRelation::Different;
        for (size_t i = 0; i < sl.size(); ++i) {
            if (sl[i] != dl[i]) same_loc = false;
            if (sl[i].store.space != dl[i].store.space || sl[i].store.byte_off != dl[i].store.byte_off
                || sl[i].store.byte_len != dl[i].store.byte_len)
                same_map = false;
        }
    }
    if (same_loc) return LayoutRelation::SameLocation;
    if (same_map) return LayoutRelation::SameIndexMap;
    return LayoutRelation::Different;
}

TransferKind classify_transfer(const LayoutTerm& src, const LayoutTerm& dst) {
    if (layout_equal(src, dst)) return TransferKind::Zero;

    auto s_dom = src.domain();
    auto d_dom = dst.domain();
    if (s_dom.empty() || d_dom.empty()) return TransferKind::GlobalCopy;

    auto s_sample = src.locations(s_dom.front());
    auto d_sample = dst.locations(d_dom.front());
    if (s_sample.empty() || d_sample.empty()) return TransferKind::GlobalCopy;

    Space s_sp = s_sample.front().store.space;
    Space d_sp = d_sample.front().store.space;

    // Canonical GF(2) equivalence check requires identical space, scope, AND arena (never treat distinct arenas as Zero).
    if (s_sp == d_sp && s_sp != Space::Reg && s_sample.front().exec == d_sample.front().exec
        && s_sample.front().store.arena == d_sample.front().store.arena) {
        auto s_ll = to_linear_layout(src);
        auto d_ll = to_linear_layout(dst);
        if (s_ll && d_ll && s_ll->canonical_equal(*d_ll)) return TransferKind::Zero;
    }

    if (s_sp == Space::Global || d_sp == Space::Global) {
        if (s_sp == Space::Global && d_sp == Space::Global && s_dom == d_dom) {
            bool identical = true;
            for (auto c : s_dom) {
                if (src.locations(c) != dst.locations(c)) {
                    identical = false;
                    break;
                }
            }
            if (identical) return TransferKind::Zero;
        }
        return TransferKind::GlobalCopy;
    }

    if (s_sp == Space::Shared || d_sp == Space::Shared) {
        if (s_sp == Space::Shared && d_sp == Space::Shared && s_dom == d_dom) {
            bool identical = true;
            for (auto c : s_dom) {
                auto sl = src.locations(c);
                auto dl = dst.locations(c);
                if (sl.size() != dl.size() || sl.front().exec.cta != dl.front().exec.cta
                    || sl.front().store.arena != dl.front().store.arena
                    || sl.front().store.byte_off != dl.front().store.byte_off
                    || sl.front().store.byte_len != dl.front().store.byte_len) {
                    identical = false;
                    break;
                }
            }
            if (identical) return TransferKind::Zero;
        }
        return TransferKind::SmemStage;
    }

    // Both operands are in Space::Reg: distinguish Zero, RegPermute (same lane), WarpShuffle (same warp), SmemStage (cross warp).
    bool same_place = true;
    bool same_lane  = true;
    bool same_warp  = true;
    bool same_cta   = true;

    for (auto c : d_dom) {
        auto sl = src.locations(c);
        auto dl = dst.locations(c);
        if (sl.empty() || dl.empty()) return TransferKind::GlobalCopy;

        bool coord_exact = false, coord_lane = false, coord_warp = false, coord_cta = false;
        for (const auto& sp : sl) {
            for (const auto& dp : dl) {
                if (sp.exec.cta == dp.exec.cta) coord_cta = true;
                if (sp.exec.cta == dp.exec.cta && sp.exec.warp == dp.exec.warp) coord_warp = true;
                if (sp.exec == dp.exec) coord_lane = true;
                if (sp.exec == dp.exec && sp.store.arena == dp.store.arena && sp.store.byte_off == dp.store.byte_off
                    && sp.store.byte_len == dp.store.byte_len)
                    coord_exact = true;
            }
        }
        same_cta   = same_cta && coord_cta;
        same_warp  = same_warp && coord_warp;
        same_lane  = same_lane && coord_lane;
        same_place = same_place && coord_exact;
    }

    if (same_place) return TransferKind::Zero;
    if (same_lane) return TransferKind::RegPermute;
    if (same_warp) return TransferKind::WarpShuffle;
    if (same_cta) return TransferKind::SmemStage;
    return TransferKind::GlobalCopy;
}

std::expected<LayoutSolution, PortConflict> solve_layout_graph(const LayoutGraph& graph, const ResourceBudget& budget) {
    if (graph.nodes.empty()) return LayoutSolution{};

    const size_t n = graph.nodes.size();
    std::unordered_map<size_t, size_t> id_to_idx;
    for (size_t i = 0; i < n; ++i)
        id_to_idx[graph.nodes[i].id] = i;

    std::vector<std::vector<size_t>> valid_cands(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& node = graph.nodes[i];
        auto check_cand  = [&](size_t ci) -> bool {
            const auto& c = node.candidates[ci];
            return c.regs_per_thread <= budget.max_regs_per_thread && c.smem_bytes <= budget.max_smem_bytes
                && c.repl_factor <= budget.max_repl;
        };
        if (node.pinned_candidate) {
            size_t pin = *node.pinned_candidate;
            if (pin >= node.candidates.size() || !check_cand(pin))
                return std::unexpected(PortConflict{
                    ConflictKind::BudgetExceeded,
                    std::format("pinned candidate {} on node '{}' violates resource budget", pin, node.name)});
            valid_cands[i].push_back(pin);
        } else {
            for (size_t ci = 0; ci < node.candidates.size(); ++ci)
                if (check_cand(ci)) valid_cands[i].push_back(ci);
        }
        if (valid_cands[i].empty())
            return std::unexpected(PortConflict{
                ConflictKind::BudgetExceeded,
                std::format("node '{}' has no candidate within resource budget (max_regs={}, max_smem={}, max_repl={})",
                            node.name,
                            budget.max_regs_per_thread,
                            budget.max_smem_bytes,
                            budget.max_repl)});
    }

    struct ResolvedEdge {
        size_t u       = 0;
        size_t v       = 0;
        u64 scope_freq = 1;
        std::optional<u64> remat_cost;
    };
    std::vector<ResolvedEdge> edges;
    std::vector<std::vector<size_t>> edges_ending_at(n);
    for (const auto& e : graph.edges) {
        auto uit = id_to_idx.find(e.src);
        auto vit = id_to_idx.find(e.dst);
        if (uit == id_to_idx.end() || vit == id_to_idx.end())
            return std::unexpected(PortConflict{ConflictKind::MissingValue, "graph edge references unknown node id"});
        size_t ei = edges.size();
        edges.push_back({uit->second, vit->second, e.scope_freq, e.remat_cost});
        edges_ending_at[std::max(uit->second, vit->second)].push_back(ei);
    }

    auto eval_edge = [&](const ResolvedEdge& e, size_t cu, size_t cv) -> EdgeSolution {
        const auto& lu = graph.nodes[e.u].candidates[cu].layout;
        const auto& lv = graph.nodes[e.v].candidates[cv].layout;
        TransferKind tk = classify_transfer(lu, lv);
        u64 raw         = transfer_cost(tk);
        bool used_remat = false;
        u64 eff         = raw;
        if (e.remat_cost && *e.remat_cost < raw) {
            eff        = *e.remat_cost;
            used_remat = true;
        }
        return EdgeSolution{graph.nodes[e.u].id, graph.nodes[e.v].id, tk, used_remat, e.scope_freq * eff};
    };

    std::vector<size_t> cur(n, 0);
    std::vector<size_t> best_assign(n, 0);
    u64 best_cost = std::numeric_limits<u64>::max();

    auto dfs = [&](auto&& self, size_t idx, u64 cur_cost, u64 cur_smem) -> void {
        if (cur_cost >= best_cost) return;
        if (idx == n) {
            best_cost   = cur_cost;
            best_assign = cur;
            return;
        }
        for (size_t ci : valid_cands[idx]) {
            const auto& cand = graph.nodes[idx].candidates[ci];
            u64 next_smem    = cur_smem + cand.smem_bytes;
            if (next_smem > budget.max_smem_bytes) continue;
            cur[idx]     = ci;
            u64 add_cost = cand.node_cost;
            for (size_t ei : edges_ending_at[idx]) {
                const auto& e = edges[ei];
                add_cost += eval_edge(e, cur[e.u], cur[e.v]).weighted_cost;
            }
            if (cur_cost + add_cost < best_cost) self(self, idx + 1, cur_cost + add_cost, next_smem);
        }
    };

    dfs(dfs, 0, 0, 0);
    if (best_cost == std::numeric_limits<u64>::max())
        return std::unexpected(
            PortConflict{ConflictKind::BudgetExceeded, "no joint layout assignment satisfies cumulative SMEM budget"});

    LayoutSolution sol;
    sol.total_cost = best_cost;
    for (size_t i = 0; i < n; ++i)
        sol.chosen[graph.nodes[i].id] = best_assign[i];
    for (const auto& e : edges)
        sol.edge_solutions.push_back(eval_edge(e, best_assign[e.u], best_assign[e.v]));
    return sol;
}

} // namespace mim::plug::sched::ir::port
