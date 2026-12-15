#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <doctest/doctest.h>

#include <mim/plug/sched/fusion.h>
#include <mim/plug/sched/layout_port.h>
#include <mim/plug/sched/prog.h>
#include <mim/plug/sched/run.h>
#include <mim/plug/sched/target.h>
#include <mim/plug/sched/target_map.h>

namespace mim::plug::sched::ir::port {
namespace {

Cut ax(size_t d) { return {{{d, 1}}, 0, 1}; }
Val src_val(std::vector<size_t> axes) { return {true, std::move(axes), 0, {}, {}, 0}; }
Val out_val(std::vector<size_t> axes, u64 op, std::vector<Access> reads) {
    return {false, std::move(axes), op, std::move(reads), {}, 0};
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

} // namespace

TEST_CASE("LayoutPort: LayoutTerm invariants and legacy bridge rejection") {
    auto row = LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2);
    auto p8  = LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 8, 2);
    auto p4  = LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 4, 2);
    auto swz = LayoutTerm::swizzle(Space::Shared, 1, 0, 8, 16, 2, 8);
    auto mma = LayoutTerm::mma_frag(0, 0, 2, 0, 0, 4);
    auto spl = LayoutTerm::mma_frag_split_warp(0, 0, 1, 2, 0, 0, 4);

    CHECK_FALSE(check_layout_invariants(row).has_value());
    CHECK_FALSE(check_layout_invariants(p8).has_value());
    CHECK_FALSE(check_layout_invariants(p4).has_value());
    CHECK_FALSE(check_layout_invariants(swz).has_value());
    CHECK_FALSE(check_layout_invariants(mma).has_value());
    CHECK_FALSE(check_layout_invariants(spl).has_value());

    // Valid legacy conversions.
    auto from_rows = from_legacy_lay(lay::Rows, Space::Shared, 1, 0, 8, 16, 2);
    REQUIRE(from_rows.has_value());
    CHECK_FALSE(check_layout_invariants(*from_rows).has_value());

    auto from_p8 = from_legacy_lay(lay::panel(1, 8), Space::Shared, 1, 0, 8, 16, 2);
    REQUIRE(from_p8.has_value());
    CHECK_FALSE(check_layout_invariants(*from_p8).has_value());

    auto from_swz_ok = from_legacy_lay(lay::Swizzle, Space::Shared, 1, 0, 8, 16, 2, 8);
    REQUIRE(from_swz_ok.has_value());
    CHECK_FALSE(check_layout_invariants(*from_swz_ok).has_value());

    // Ambiguous bit-packed encodings and silent Swizzle downgrade must be rejected (47 §2.2).
    CHECK_FALSE(from_legacy_lay(lay::Swizzle, Space::Shared, 1, 0, 8, 16, 2).has_value());
    CHECK_FALSE(from_legacy_lay(lay::Comb | lay::Swizzle, Space::Shared, 1, 0, 8, 16, 2, 8).has_value());
    CHECK_FALSE(from_legacy_lay(lay::Swizzle | lay::panel(1, 8), Space::Shared, 1, 0, 8, 16, 2, 8).has_value());
    CHECK_FALSE(from_legacy_lay(lay::panel(1, 0), Space::Shared, 1, 0, 8, 16, 2).has_value());
}

TEST_CASE("LayoutPort: Atom 72 cp.async 16B positive, negative, replicate, and width inference") {
    const auto& sm80 = sm80_target();
    ExecCoord lane0{0, 0, 0};

    // Positive: RowMajor, PanelCol 8, PanelCol 16, Swizzle(block=8).
    for (const auto& dst_lay : {LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2),
                                LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 8, 2),
                                LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 16, 2),
                                LayoutTerm::swizzle(Space::Shared, 1, 0, 8, 16, 2, 8)}) {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
        REQUIRE_FALSE(pre.bind(1, dst_lay).has_value());
        auto bound = bind_copy_16b(sm80, 72, pre, 0, 1, 3, 8, lane0);
        REQUIRE(bound.has_value());
        CHECK(bound->byte_len == 16);
        CHECK(bound->src_places.size() == 8);
        CHECK(bound->dst_places.size() == 8);
        CHECK(bound->witness_dst_offsets.front() % 16 == 0);
        for (size_t k = 1; k < 8; ++k)
            CHECK(bound->witness_dst_offsets[k] == bound->witness_dst_offsets[0] + k * 2);
    }

    // Negative 1: PanelCol width=4 splits an 8-element (16B) vector across two panels.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
        REQUIRE_FALSE(pre.bind(1, LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 4, 2)).has_value());
        auto bound = bind_copy_16b(sm80, 72, pre, 0, 1, 0, 0, lane0);
        REQUIRE_FALSE(bound.has_value());
        CHECK(bound.error().kind == ConflictKind::NonContiguous);
    }

    // Negative 2: Unaligned col_base = 2 (byte offset 4) violates 16B alignment.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
        REQUIRE_FALSE(pre.bind(1, LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2)).has_value());
        auto bound = bind_copy_16b(sm80, 72, pre, 0, 1, 0, 2, lane0);
        REQUIRE_FALSE(bound.has_value());
        CHECK(bound.error().kind == ConflictKind::Misaligned);
    }

    // Multi-replica Replicate: dst has an invalid panel-4 replica and a valid swizzle replica.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
        auto rep = LayoutTerm::replicate({LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 4, 2),
                                          LayoutTerm::swizzle(Space::Shared, 2, 0, 8, 16, 2, 8)});
        REQUIRE_FALSE(pre.bind(1, rep).has_value());
        auto bound = bind_copy_16b(sm80, 72, pre, 0, 1, 5, 8, lane0);
        REQUIRE(bound.has_value());
        CHECK(bound->dst_places.front().store.arena == 2);
    }

    // Reverse width inference: among {1, 2, 4, 8, 16}, only {8, 16} satisfy Atom 72 everywhere.
    constexpr std::array<u64, 5> candidates{1, 2, 4, 8, 16};
    auto feasible = infer_feasible_panel_widths(sm80, 72, Space::Shared, 8, 16, 2, candidates);
    CHECK(feasible == std::vector<u64>{8, 16});
}

TEST_CASE("LayoutPort: G6 two-GEMM MMA register handover (same-warp vs split-warp vs transpose)") {
    const auto& sm80 = sm80_target();
    ExecCoord warp0{0, 0, 0};

    Access id_access{2, {ax(0), ax(1)}, {}};
    Access trans_access{2, {ax(1), ax(0)}, {}};

    // Positive: MMA1 output and MMA2 A-operand stay in the same warp with identity access.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(2, LayoutTerm::mma_frag(0, 0, 2, 0, 0, 4)).has_value());
        auto bound = bind_mma_a_port(sm80, 69, pre, 2, 3, warp0, id_access);
        REQUIRE(bound.has_value());
        CHECK(bound->src_places.size() == 256);
        CHECK(bound->byte_len == 256 * 4);
    }

    // Negative 1: Split-warp producer places lanes 16..31 in warp 1 -> rejected as CrossWarp.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(2, LayoutTerm::mma_frag_split_warp(0, 0, 1, 2, 0, 0, 4)).has_value());
        auto bound = bind_mma_a_port(sm80, 69, pre, 2, 3, warp0, id_access);
        REQUIRE_FALSE(bound.has_value());
        CHECK(bound.error().kind == ConflictKind::CrossWarp);
    }

    // Negative 2: Same warp, but logical transposed access H[c, r] asks for another lane's register.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(2, LayoutTerm::mma_frag(0, 0, 2, 0, 0, 4)).has_value());
        auto bound = bind_mma_a_port(sm80, 69, pre, 2, 3, warp0, trans_access);
        REQUIRE_FALSE(bound.has_value());
        CHECK(bound.error().kind == ConflictKind::AccessMismatch);
    }
}

TEST_CASE("LayoutPort: 3-stage cp.async -> mma1 -> mma2 TypedComp composition, Inv-B1 refinement, and substitutivity") {
    const auto& sm80 = sm80_target();
    ExecCoord warp0{0, 0, 0};

    auto make_pipeline = [&](LayoutTerm x_shared_lay) -> TypedComp {
        auto x_global_lay = LayoutTerm::row_major(Space::Global, 0, 0, 1, 8, 2);
        auto h_reg_lay    = LayoutTerm::mma_frag(0, 0, 2, 0, 0, 4);
        auto y_reg_lay    = LayoutTerm::mma_frag(0, 0, 3, 0, 0, 4);

        BoundaryCtx b0, b1, b2, b3;
        REQUIRE_FALSE(b0.bind(0, x_global_lay).has_value());
        REQUIRE_FALSE(b1.bind(0, x_global_lay).has_value());
        REQUIRE_FALSE(b1.bind(1, x_shared_lay).has_value());
        REQUIRE_FALSE(b2.bind(0, x_global_lay).has_value());
        REQUIRE_FALSE(b2.bind(1, x_shared_lay).has_value());
        REQUIRE_FALSE(b2.bind(2, h_reg_lay).has_value());
        REQUIRE_FALSE(b3.bind(0, x_global_lay).has_value());
        REQUIRE_FALSE(b3.bind(1, x_shared_lay).has_value());
        REQUIRE_FALSE(b3.bind(2, h_reg_lay).has_value());
        REQUIRE_FALSE(b3.bind(3, y_reg_lay).has_value());

        // Stage 1: Atom 72 cp.async 16B from Global (val 0) to Shared (val 1), executed strictly via BoundAtom witness.
        auto b_copy = bind_copy_16b(sm80, 72, b1, 0, 1, 0, 0, warp0);
        REQUIRE(b_copy.has_value());
        BoundAtom w_copy = *b_copy;
        auto s1          = TypedComp::atom(
            b0,
            b1,
            w_copy,
            [w_copy](const PhysState& sigma) {
                PhysState next = sigma;
                for (size_t i = 0; i < w_copy.src_places.size(); ++i)
                    next[w_copy.dst_places[i]] = sigma.at(w_copy.src_places[i]);
                return next;
            },
            [](const LogState& log) {
                LogState next = log;
                for (u64 k = 0; k < 8; ++k)
                    next[{1, Coord{0, k}}] = log.at({0, Coord{0, k}});
                return next;
            });

        // Stage 2: MMA1 computes H[r, c] = 3 * X_s[0, c % 8] + r into 256 register slots.
        BoundAtom w_mma1;
        w_mma1.atom_id = 69;
        w_mma1.name    = "mma1_stage";
        w_mma1.exec    = warp0;
        w_mma1.src_val = 1;
        w_mma1.dst_val = 2;
        for (u64 lane = 0; lane < 32; ++lane) {
            for (u64 slot = 0; slot < 8; ++slot) {
                Coord c     = mma_slot_coord(0, 0, lane, slot);
                auto s_locs = x_shared_lay.locations({0, c.c % 8});
                auto d_locs = h_reg_lay.locations(c);
                REQUIRE(s_locs.size() == 1);
                REQUIRE(d_locs.size() == 1);
                w_mma1.src_places.push_back(s_locs.front());
                w_mma1.dst_places.push_back(d_locs.front());
            }
        }
        auto s2 = TypedComp::atom(
            b1,
            b2,
            w_mma1,
            [w_mma1](const PhysState& sigma) {
                PhysState next = sigma;
                for (size_t idx = 0; idx < 256; ++idx) {
                    u64 lane = idx / 8, slot = idx % 8;
                    Coord c                    = mma_slot_coord(0, 0, lane, slot);
                    int64_t xval               = sigma.at(w_mma1.src_places[idx]);
                    next[w_mma1.dst_places[idx]] = 3 * xval + static_cast<int64_t>(c.r);
                }
                return next;
            },
            [](const LogState& log) {
                LogState next = log;
                for (u64 r = 0; r < 16; ++r)
                    for (u64 c = 0; c < 16; ++c)
                        next[{2, Coord{r, c}}] = 3 * log.at({1, Coord{0, c % 8}}) + static_cast<int64_t>(r);
                return next;
            });

        // Stage 3: MMA2 reads H directly from same-warp registers via verified G6 port witness.
        Access id_access{2, {ax(0), ax(1)}, {}};
        auto b_mma2 = bind_mma_a_port(sm80, 69, b2, 2, 3, warp0, id_access);
        REQUIRE(b_mma2.has_value());
        BoundAtom w_mma2 = *b_mma2;
        for (u64 lane = 0; lane < 32; ++lane)
            for (u64 slot = 0; slot < 8; ++slot)
                w_mma2.dst_places.push_back(reg_place(0, 0, lane, 3, slot, 4));
        auto s3 = TypedComp::atom(
            b2,
            b3,
            w_mma2,
            [w_mma2](const PhysState& sigma) {
                PhysState next = sigma;
                for (size_t idx = 0; idx < 256; ++idx) {
                    u64 lane = idx / 8, slot = idx % 8;
                    Coord c                    = mma_slot_coord(0, 0, lane, slot);
                    int64_t hval               = sigma.at(w_mma2.src_places[idx]);
                    next[w_mma2.dst_places[idx]] = 2 * hval - static_cast<int64_t>(c.c);
                }
                return next;
            },
            [](const LogState& log) {
                LogState next = log;
                for (u64 r = 0; r < 16; ++r)
                    for (u64 c = 0; c < 16; ++c)
                        next[{3, Coord{r, c}}] = 2 * log.at({2, Coord{r, c}}) - static_cast<int64_t>(c);
                return next;
            });

        auto s12 = TypedComp::seq(s1, s2);
        REQUIRE(s12.has_value());
        auto s123 = TypedComp::seq(*s12, s3);
        REQUIRE(s123.has_value());
        return *s123;
    };

    // Build initial physical and logical states refining B0.
    PhysState phys0;
    LogState log0;
    auto x_global_lay = LayoutTerm::row_major(Space::Global, 0, 0, 1, 8, 2);
    for (u64 k = 0; k < 8; ++k) {
        int64_t val = static_cast<int64_t>(10 + 7 * k);
        log0[{0, Coord{0, k}}]                 = val;
        phys0[x_global_lay.locations({0, k}).front()] = val;
    }

    // Pipeline A: X_s in RowMajor SMEM.
    auto pipe_row = make_pipeline(LayoutTerm::row_major(Space::Shared, 1, 0, 1, 8, 2));
    REQUIRE_FALSE(check_refines(pipe_row.pre, phys0, log0).has_value());
    auto phys_row = pipe_row.phys_step(phys0);
    auto log_row  = pipe_row.log_step(log0);
    CHECK_FALSE(check_refines(pipe_row.post, phys_row, log_row).has_value());

    // Pipeline B (substitutivity): replace stage-1 SMEM layout with PanelCol(8); Y register output is identical.
    auto pipe_pan = make_pipeline(LayoutTerm::panel_col(Space::Shared, 1, 0, 1, 8, 8, 2));
    auto phys_pan = pipe_pan.phys_step(phys0);
    auto log_pan  = pipe_pan.log_step(log0);
    CHECK_FALSE(check_refines(pipe_pan.post, phys_pan, log_pan).has_value());
    for (u64 r = 0; r < 16; ++r)
        for (u64 c = 0; c < 16; ++c)
            CHECK(log_row.at({3, Coord{r, c}}) == log_pan.at({3, Coord{r, c}}));
}

TEST_CASE("LayoutPort: par and scope combinators enforce disjointness and frame preservation") {
    BoundaryCtx b_left_pre, b_left_post, b_right_pre, b_right_post, b_frame;
    REQUIRE_FALSE(b_left_pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 1, 4, 4)).has_value());
    REQUIRE_FALSE(b_left_post.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 1, 4, 4)).has_value());
    REQUIRE_FALSE(b_right_pre.bind(1, LayoutTerm::row_major(Space::Global, 1, 0, 1, 4, 4)).has_value());
    REQUIRE_FALSE(b_right_post.bind(1, LayoutTerm::row_major(Space::Global, 1, 0, 1, 4, 4)).has_value());
    REQUIRE_FALSE(b_frame.bind(2, LayoutTerm::row_major(Space::Global, 2, 0, 1, 4, 4)).has_value());

    BoundAtom w_left, w_right;
    w_left.dst_places  = {mem_place(Space::Global, 0, 0, 0, 4)};
    w_right.dst_places = {mem_place(Space::Global, 0, 1, 0, 4)};

    auto id_phys = [](const PhysState& s) { return s; };
    auto id_log  = [](const LogState& l) { return l; };

    auto c_left  = TypedComp::atom(b_left_pre, b_left_post, w_left, id_phys, id_log);
    auto c_right = TypedComp::atom(b_right_pre, b_right_post, w_right, id_phys, id_log);

    auto c_par = TypedComp::par(c_left, c_right);
    REQUIRE(c_par.has_value());
    auto c_scoped = TypedComp::scope(*c_par, b_frame);
    REQUIRE(c_scoped.has_value());
    CHECK(c_scoped->post.find(2) != nullptr);

    // Self-parallel composition shares boundary and write footprint -> must be rejected.
    CHECK_FALSE(TypedComp::par(c_left, c_left).has_value());
}

TEST_CASE("LayoutPort: cross-check Atom 72 with ir::lower and ir::verify on sm80") {
    const auto& sm80 = sm80_target();
    Spec spec;
    spec.ext  = {8, 16};
    spec.vals = {
        src_val({0, 1}),
        out_val({0, 1}, 0, {{0, {ax(0), ax(1)}, {}}}),
    };
    spec.outs = {1};

    auto make_sched = [&](u64 copy_wy, u64 smem_lay) {
        auto fill_atom  = mk(Sched_ctor::Atom);
        fill_atom->vs   = {0};
        fill_atom->atom = 72;

        auto fill_lanes   = mk(Sched_ctor::Over, kids(std::move(fill_atom)));
        fill_lanes->par   = true;
        fill_lanes->at    = 2;
        fill_lanes->at_n  = 1;
        fill_lanes->tiles = {{0, {Size_ctor::Lit, 1, 0}}, {1, {Size_ctor::Lit, copy_wy, 0}}};

        auto keep_x  = mk(Sched_ctor::Keep, kids(std::move(fill_lanes)));
        keep_x->vs   = {0};
        keep_x->mem  = 1;
        keep_x->lay  = smem_lay;

        auto store_y = mk(Sched_ctor::Atom);
        store_y->vs  = {1};

        auto store_lanes   = mk(Sched_ctor::Over, kids(std::move(store_y)));
        store_lanes->par   = true;
        store_lanes->at    = 2;
        store_lanes->at_n  = 1;
        store_lanes->tiles = {{0, {Size_ctor::Lit, 1, 0}}, {1, {Size_ctor::Lit, 1, 0}}};

        auto body     = mk(Sched_ctor::Block, kids(std::move(keep_x), std::move(store_lanes)));
        auto cta_loop = mk(Sched_ctor::Over, kids(std::move(body)));
        cta_loop->par   = true;
        cta_loop->at    = 1;
        cta_loop->at_n  = 1;
        cta_loop->tiles = {{0, {Size_ctor::Lit, 8, 0}}, {1, {Size_ctor::Lit, 16, 0}}};
        return cta_loop;
    };

    // Positive: 8-element (16B) copy tile into RowMajor SMEM passes both ir::lower+verify and bind_copy_16b.
    auto good_sched = make_sched(8, lay::Rows);
    auto prog       = lower(spec, *good_sched, {}, {}, 8, false, sm80);
    CHECK_NOTHROW(verify(prog, sm80));

    BoundaryCtx pre_ok;
    REQUIRE_FALSE(pre_ok.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
    REQUIRE_FALSE(pre_ok.bind(1, LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2)).has_value());
    CHECK(bind_copy_16b(sm80, 72, pre_ok, 0, 1, 0, 0, ExecCoord{0, 0, 0}).has_value());

    // Negative: width-4 tile is rejected by ir::lower and PanelCol(4) is rejected by bind_copy_16b.
    auto bad_sched = make_sched(4, lay::panel(1, 4));
    CHECK_THROWS_AS(lower(spec, *bad_sched, {}, {}, 8, false, sm80), Violation);

    BoundaryCtx pre_bad;
    REQUIRE_FALSE(pre_bad.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
    REQUIRE_FALSE(pre_bad.bind(1, LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 4, 2)).has_value());
    CHECK_FALSE(bind_copy_16b(sm80, 72, pre_bad, 0, 1, 0, 0, ExecCoord{0, 0, 0}).has_value());
}

TEST_CASE("LayoutPort: M1 ShapeStride, SwizzleComp, GF(2) LinearLayout & Hexcute inst equation") {
    const auto& sm80 = sm80_target();

    // 1. RowMajor(8,16), PanelCol(8,16,width=16) and equivalent ShapeStride compile to identical canonical LinearLayout.
    auto row_m = LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2);
    auto pan_f = LayoutTerm::panel_col(Space::Shared, 1, 0, 8, 16, 16, 2);
    auto ss    = LayoutTerm::shape_stride(Space::Shared, 1, 0, 8, 16, 2, {StrideMode{8, 16}}, {StrideMode{16, 1}});
    CHECK_FALSE(check_layout_invariants(ss).has_value());

    auto ll_row = to_linear_layout(row_m);
    auto ll_pan = to_linear_layout(pan_f);
    auto ll_ss  = to_linear_layout(ss);
    REQUIRE(ll_row.has_value());
    REQUIRE(ll_pan.has_value());
    REQUIRE(ll_ss.has_value());
    CHECK(ll_row->canonical_equal(*ll_pan));
    CHECK(ll_row->canonical_equal(*ll_ss));
    CHECK(ll_row->repl_factor() == 1);
    CHECK(classify_transfer(row_m, pan_f) == TransferKind::Zero);
    CHECK(classify_transfer(row_m, ss) == TransferKind::Zero);

    // 2. Replication factor via GF(2) nullity: 4-way quad-broadcast basis has repl_factor == 4.
    LinearLayout quad_row{{0, 0, 1, 2, 4}};
    CHECK(quad_row.rank() == 3);
    CHECK(quad_row.repl_factor() == 4);

    // 3. Two-stage SMEM M = Swizzle(3, 4, 3) o RowMajor(32, 64, 2B): involutive bijection + 16B alignment preserved.
    auto base_smem = LayoutTerm::row_major(Space::Shared, 1, 0, 32, 64, 2);
    auto swiz_smem = LayoutTerm::swizzle_comp(3, 4, 3, base_smem);
    CHECK_FALSE(check_layout_invariants(swiz_smem).has_value());
    CHECK(to_linear_layout(swiz_smem).has_value());
    for (u64 addr = 0; addr < 4096; addr += 16) {
        u64 s = swizzle_bits(3, 4, 3, addr);
        CHECK(swizzle_bits(3, 4, 3, s) == addr);
        CHECK(s % 16 == 0);
    }

    // 4. Hexcute instruction equation f o p^-1 = g o q^-1.
    BoundaryCtx ctx;
    REQUIRE_FALSE(ctx.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
    REQUIRE_FALSE(ctx.bind(1, swiz_smem).has_value());

    InstPortSpec good_eq;
    good_eq.n_slots   = 8;
    good_eq.src_place = [&](u64 k) { return ctx.find(0)->locations({3, 8 + k}).front(); };
    good_eq.dst_place = [&](u64 k) { return ctx.find(1)->locations({3, 8 + k}).front(); };
    good_eq.f         = [](u64 k) { return Coord{3, 8 + k}; };
    good_eq.g         = [](u64 k) { return Coord{3, 8 + k}; };
    good_eq.p         = [](u64 k) { return k; };
    good_eq.q         = [](u64 k) { return k; };
    good_eq.p_inv     = [](u64 t) { return t; };
    good_eq.q_inv     = [](u64 t) { return t; };

    auto eq_ok = bind_by_inst_eq(sm80, 72, ctx, 0, 1, ExecCoord{0, 0, 0}, good_eq);
    REQUIRE(eq_ok.has_value());
    CHECK(eq_ok->byte_len == 16);
    CHECK(eq_ok->witness_dst_offsets.size() == 8);

    // Violate quotient equation (reversed q_inv) -> rejected with AccessMismatch.
    InstPortSpec bad_eq = good_eq;
    bad_eq.q            = [](u64 k) { return 7 - k; };
    bad_eq.q_inv        = [](u64 t) { return 7 - t; };
    auto eq_bad         = bind_by_inst_eq(sm80, 72, ctx, 0, 1, ExecCoord{0, 0, 0}, bad_eq);
    REQUIRE_FALSE(eq_bad.has_value());
    CHECK(eq_bad.error().kind == ConflictKind::AccessMismatch);
}

TEST_CASE("LayoutPort: M2 two-stage SMEM synthesis eliminates bank conflicts and rejects transpose") {
    const auto& sm80 = sm80_target();

    // Positive: dual 16B row-contiguous ports (cp.async write + ldmatrix read) on 32x64 F16 SMEM (128B row stride).
    std::vector<PortStrideReq> dual_row = {
        PortStrideReq{1, 8, 2},
        PortStrideReq{1, 8, 2},
    };
    auto synth = synthesize_smem_layout(Space::Shared, 1, 0, 32, 64, 2, dual_row);
    REQUIRE(synth.has_value());
    CHECK(synth->s_row == 64);
    CHECK(synth->s_col == 1);
    CHECK(synth->unswizzled_bank_conflicts == 8);
    CHECK(synth->max_bank_conflicts == 1);
    CHECK(synth->swizzle_b >= 3);
    CHECK(synth->swizzle_m == 4);
    CHECK_FALSE(check_layout_invariants(synth->layout).has_value());

    // Synthesized swizzled SMEM remains 100% 16B-aligned and contiguous for Atom 72 across all tiles!
    BoundaryCtx ctx;
    REQUIRE_FALSE(ctx.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 32, 64, 2)).has_value());
    REQUIRE_FALSE(ctx.bind(1, synth->layout).has_value());
    for (u64 r = 0; r < 32; ++r) {
        for (u64 c = 0; c < 64; c += 8) {
            auto b = bind_copy_16b(sm80, 72, ctx, 0, 1, r, c, ExecCoord{0, 0, 0});
            REQUIRE(b.has_value());
        }
    }

    // Negative: transposed dual-port contiguity (axis=1 8-elem AND axis=0 8-elem) is algebraically unsat.
    std::vector<PortStrideReq> transposed = {
        PortStrideReq{1, 8, 2},
        PortStrideReq{0, 8, 2},
    };
    auto bad_synth = synthesize_smem_layout(Space::Shared, 1, 0, 32, 64, 2, transposed);
    REQUIRE_FALSE(bad_synth.has_value());
    CHECK(bad_synth.error().kind == ConflictKind::NonContiguous);
}

TEST_CASE("LayoutPort: M3 async typestate rejects unread in-flight buffer and verifies ring buffer") {
    const auto& sm80 = sm80_target();

    BoundaryCtx b0;
    REQUIRE_FALSE(b0.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2)).has_value());
    REQUIRE_FALSE(b0.bind(1, LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2)).has_value());
    REQUIRE_FALSE(b0.bind(2, LayoutTerm::row_major(Space::Shared, 2, 0, 8, 16, 2)).has_value());

    // Issue cp.async on barrier 1 -> dst value 1 interval [0, 16) becomes InFlight(1).
    auto issued = bind_copy_16b_async(sm80, 72, b0, 0, 1, 0, 0, ExecCoord{0, 0, 0}, 1);
    REQUIRE(issued.has_value());
    const auto& [witness, b_inflight] = *issued;
    CHECK(witness.byte_len == 16);
    CHECK(b_inflight.phase_of(1).phase == BufPhase::InFlight);
    CHECK(b_inflight.phase_of(1).bar_id == 1);
    CHECK_FALSE(b_inflight.is_readable(1));
    CHECK_FALSE(b_inflight.contains_all(b0));

    // Reject synchronous Atom 73 on async entrypoint and same-address reissue before wait.
    auto sync_reject = bind_copy_16b_async(sm80, 73, b0, 0, 1, 0, 0, ExecCoord{0, 0, 0}, 1);
    REQUIRE_FALSE(sync_reject.has_value());
    CHECK(sync_reject.error().kind == ConflictKind::AccessMismatch);

    auto same_addr_reissue = bind_copy_16b_async(sm80, 72, b_inflight, 0, 1, 0, 0, ExecCoord{0, 0, 0}, 2);
    REQUIRE_FALSE(same_addr_reissue.has_value());
    CHECK(same_addr_reissue.error().kind == ConflictKind::AsyncNotReady);

    // Disjoint-interval concurrent async write on the same buffer succeeds!
    auto disjoint_issue = bind_copy_16b_async(sm80, 72, b_inflight, 0, 1, 0, 8, ExecCoord{0, 0, 0}, 2);
    REQUIRE(disjoint_issue.has_value());

    // Reading value 1 before commit_wait(1) must be rejected with AsyncNotReady.
    InstPortSpec read_spec;
    read_spec.n_slots   = 8;
    read_spec.src_place = [&](u64 k) { return b_inflight.find(1)->locations({0, k}).front(); };
    read_spec.dst_place = [&](u64 k) { return b_inflight.find(2)->locations({0, k}).front(); };
    read_spec.f         = [](u64 k) { return Coord{0, k}; };
    read_spec.g         = [](u64 k) { return Coord{0, k}; };
    read_spec.p         = [](u64 k) { return k; };
    read_spec.q         = [](u64 k) { return k; };
    read_spec.p_inv     = [](u64 t) { return t; };
    read_spec.q_inv     = [](u64 t) { return t; };

    auto early_read = bind_by_inst_eq(sm80, 73, b_inflight, 1, 2, ExecCoord{0, 0, 0}, read_spec);
    REQUIRE_FALSE(early_read.has_value());
    CHECK(early_read.error().kind == ConflictKind::AsyncNotReady);

    // Waiting on wrong barrier (bar 2) leaves value 1 InFlight on bar 1.
    auto b_wrong_wait = b_inflight.commit_wait(2);
    CHECK_FALSE(b_wrong_wait.is_readable(1));

    // Partial write (8/128 elements): commit_wait(1) publishes ONLY the written 16B slice, not the whole buffer.
    auto b_partial = b_inflight.commit_wait(1);
    CHECK_FALSE(b_partial.is_readable(1));
    CHECK(b_partial.published_bytes(1) == 16);
    CHECK(b_partial.is_place_readable(1, b_partial.find(1)->locations({0, 0}).front()));
    CHECK_FALSE(b_partial.is_place_readable(1, b_partial.find(1)->locations({0, 8}).front()));
    auto ready_slice_read = bind_by_inst_eq(sm80, 73, b_partial, 1, 2, ExecCoord{0, 0, 0}, read_spec);
    CHECK(ready_slice_read.has_value());

    // Full drain on 1x16 buffer (two disjoint 16B writes -> both waited) transitions whole buffer to Ready.
    BoundaryCtx b_full;
    REQUIRE_FALSE(b_full.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 1, 16, 2)).has_value());
    REQUIRE_FALSE(b_full.bind(1, LayoutTerm::row_major(Space::Shared, 1, 0, 1, 16, 2)).has_value());
    auto w0 = bind_copy_16b_async(sm80, 72, b_full, 0, 1, 0, 0, ExecCoord{0, 0, 0}, 10);
    REQUIRE(w0.has_value());
    auto w1 = bind_copy_16b_async(sm80, 72, w0->second, 0, 1, 0, 8, ExecCoord{0, 0, 0}, 11);
    REQUIRE(w1.has_value());
    auto after_10 = w1->second.commit_wait(10);
    CHECK_FALSE(after_10.is_readable(1));
    auto after_11 = after_10.commit_wait(11);
    CHECK(after_11.is_readable(1));
    CHECK(after_11.published_bytes(1) == 32);

    // Multi-stage ring buffer verification.
    CHECK_FALSE(verify_async_ring(AsyncRingSpec{3, 12, 2}).has_value());
    auto ring_hazard = verify_async_ring(AsyncRingSpec{2, 8, 2});
    REQUIRE(ring_hazard.has_value());
    CHECK(ring_hazard->kind == ConflictKind::AsyncNotReady);
}

TEST_CASE("LayoutPort: Doc 49 witness, interval ownership, arena transfer, and single layout truth") {
    const auto& sm80 = sm80_target();

    // 1. Empty slot table and non-contiguous panel(1,4) rejected by bind_by_inst_eq.
    {
        BoundaryCtx ctx;
        REQUIRE_FALSE(ctx.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 32, 16, 2)).has_value());
        REQUIRE_FALSE(ctx.bind(1, from_legacy_lay(lay::panel(1, 4), Space::Shared, 1, 0, 32, 16, 2).value()).has_value());

        InstPortSpec empty_spec;
        empty_spec.n_slots = 0;
        CHECK_FALSE(bind_by_inst_eq(sm80, 72, ctx, 0, 1, ExecCoord{0, 0, 0}, empty_spec).has_value());

        InstPortSpec panel4_spec;
        panel4_spec.n_slots   = 8;
        panel4_spec.src_place = [&](u64 k) { return ctx.find(0)->locations({0, k}).front(); };
        panel4_spec.dst_place = [&](u64 k) { return ctx.find(1)->locations({0, k}).front(); };
        panel4_spec.f         = [](u64 k) { return Coord{0, k}; };
        panel4_spec.g         = [](u64 k) { return Coord{0, k}; };
        panel4_spec.p         = [](u64 k) { return k; };
        panel4_spec.q         = [](u64 k) { return k; };
        panel4_spec.p_inv     = [](u64 t) { return t; };
        panel4_spec.q_inv     = [](u64 t) { return t; };
        auto res = bind_by_inst_eq(sm80, 72, ctx, 0, 1, ExecCoord{0, 0, 0}, panel4_spec);
        REQUIRE_FALSE(res.has_value());
        CHECK(res.error().kind == ConflictKind::NonContiguous);
    }

    // 2. Mixed-width interval aliasing (16x2B vs 8x4B over [0, 32)) caught by bind & disjoint_from.
    {
        auto f16_lay = LayoutTerm::row_major(Space::Shared, 1, 0, 1, 16, 2);
        auto f32_lay = LayoutTerm::row_major(Space::Shared, 1, 0, 1, 8, 4);
        BoundaryCtx a, b, both;
        REQUIRE_FALSE(a.bind(0, f16_lay).has_value());
        REQUIRE_FALSE(b.bind(1, f32_lay).has_value());
        CHECK_FALSE(a.disjoint_from(b));
        REQUIRE_FALSE(both.bind(0, f16_lay).has_value());
        CHECK(both.bind(1, f32_lay).has_value());
    }

    // 3. Distinct arenas never classify as TransferKind::Zero.
    {
        auto g0 = LayoutTerm::row_major(Space::Global, 0, 0, 8, 16, 2);
        auto g2 = LayoutTerm::row_major(Space::Global, 2, 0, 8, 16, 2);
        CHECK(classify_transfer(g0, g2) == TransferKind::GlobalCopy);
        CHECK(classify_layout_relation(g0, g2) == LayoutRelation::SameIndexMap);
        auto s0 = LayoutTerm::row_major(Space::Shared, 0, 0, 8, 16, 2);
        auto s1 = LayoutTerm::row_major(Space::Shared, 1, 0, 8, 16, 2);
        CHECK(classify_transfer(s0, s1) == TransferKind::SmemStage);
    }

    // 4. TypedComp::seq rejects InFlight -> Ready composition.
    {
        BoundaryCtx pre;
        REQUIRE_FALSE(pre.bind(0, LayoutTerm::row_major(Space::Global, 0, 0, 1, 16, 2)).has_value());
        REQUIRE_FALSE(pre.bind(1, LayoutTerm::row_major(Space::Shared, 1, 0, 1, 16, 2)).has_value());
        auto x = bind_copy_16b_async(sm80, 72, pre, 0, 1, 0, 0, ExecCoord{0, 0, 0}, 7).value();
        auto a = TypedComp::atom(pre, x.second, x.first, {}, {});
        auto b = TypedComp::atom(pre, x.second, x.first, {}, {});
        CHECK_FALSE(TypedComp::seq(a, b).has_value());
    }
}

TEST_CASE("LayoutPort: M3 global scope-aware layout solver (G6 / Triton #10342, #8706, #9169)") {
    auto frag_w0    = LayoutTerm::mma_frag(0, 0, 10, 0, 0, 4);
    auto frag_w1    = LayoutTerm::mma_frag(0, 1, 10, 0, 0, 4);
    auto frag_split = LayoutTerm::mma_frag_split_warp(0, 0, 1, 10, 0, 0, 4);

    CHECK(classify_transfer(frag_w0, frag_w0) == TransferKind::Zero);
    CHECK(classify_transfer(frag_split, frag_w0) == TransferKind::SmemStage);
    CHECK(classify_transfer(frag_w0, frag_w1) == TransferKind::SmemStage);

    // Case 1 (G6 / Triton #10342): auto-unifies producer & consumer to same-warp 0-cost;
    // pinning producer to split-warp inserts SmemStage transfer.
    {
        LayoutGraph g;
        g.nodes = {
            LayoutNode{0, "mma1_out", {{"same_w0", frag_w0, 0, 32, 0, 1}, {"split", frag_split, 0, 32, 0, 1}}, std::nullopt},
            LayoutNode{1, "mid_bcast", {{"same_w0", frag_w0, 0, 32, 0, 1}, {"w1", frag_w1, 0, 32, 0, 1}}, std::nullopt},
            LayoutNode{2, "mma2_a", {{"same_w0", frag_w0, 0, 32, 0, 1}}, 0},
        };
        g.edges = {
            LayoutEdge{0, 1, 1, std::nullopt},
            LayoutEdge{1, 2, 1, std::nullopt},
        };
        auto sol = solve_layout_graph(g, ResourceBudget{});
        REQUIRE(sol.has_value());
        CHECK(sol->total_cost == 0);
        CHECK(sol->chosen.at(0) == 0);
        CHECK(sol->chosen.at(1) == 0);

        // Pin producer to split-warp -> solver pays SmemStage (32) once.
        g.nodes[0].pinned_candidate = 1;
        auto sol_pinned             = solve_layout_graph(g, ResourceBudget{});
        REQUIRE(sol_pinned.has_value());
        CHECK(sol_pinned->total_cost == transfer_cost(TransferKind::SmemStage));
        CHECK(sol_pinned->edge_solutions[0].transfer == TransferKind::SmemStage);
    }

    // Case 2 (Triton #8706): scope_freq pushes convert outside high-frequency inner loop.
    {
        LayoutGraph g;
        g.nodes = {
            LayoutNode{0, "outer_src", {{"w0", frag_w0, 0, 32, 0, 1}}, 0},
            LayoutNode{1, "hoistable", {{"w0", frag_w0, 0, 32, 0, 1}, {"w1", frag_w1, 0, 32, 0, 1}}, std::nullopt},
            LayoutNode{2, "inner_mma", {{"w1", frag_w1, 0, 32, 0, 1}}, 0},
        };
        g.edges = {
            LayoutEdge{0, 1, 1, std::nullopt},  // outside loop: freq = 1
            LayoutEdge{1, 2, 64, std::nullopt}, // inside loop:  freq = 64
        };
        auto sol = solve_layout_graph(g, ResourceBudget{});
        REQUIRE(sol.has_value());
        // Choosing w1 for node 1 puts the SmemStage(32) on freq=1 edge (total 32) instead of freq=64 (total 2048).
        CHECK(sol->chosen.at(1) == 1);
        CHECK(sol->total_cost == 32);
    }

    // Case 3 (Triton #9169 + remat): high-replication candidate pruned by ResourceBudget, and remat beats SmemStage.
    {
        LayoutGraph g;
        g.nodes = {
            LayoutNode{
                0,
                "src",
                {
                    {"over_repl_0cost", frag_w0, 0, 32, 0, 16}, // repl=16 > max_repl=4 -> must be pruned
                    {"safe_w1", frag_w1, 0, 32, 0, 2},
                },
                std::nullopt},
            LayoutNode{1, "dst", {{"w0", frag_w0, 0, 32, 0, 1}}, 0},
        };
        g.edges = {LayoutEdge{0, 1, 4, 5}}; // remat_cost = 5 < SmemStage(32)

        ResourceBudget budget;
        budget.max_repl = 4;
        auto sol        = solve_layout_graph(g, budget);
        REQUIRE(sol.has_value());
        CHECK(sol->chosen.at(0) == 1);
        CHECK(sol->edge_solutions[0].used_remat);
        CHECK(sol->total_cost == 4 * 5);
    }
}

namespace {

Access mk_at(size_t v, std::initializer_list<size_t> axes) {
    Access a;
    a.v = v;
    for (size_t d : axes)
        a.idx.push_back(ax(d));
    return a;
}

Val mk_val(std::vector<size_t> axes, u64 op, std::vector<Access> reads, std::vector<size_t> red = {}, u64 comb = 0) {
    return {false, std::move(axes), op, std::move(reads), std::move(red), comb};
}

bool sched_has_atom(const Node& n, u64 atom_id) {
    if (n.kind == Sched_ctor::Atom && n.atom == atom_id) return true;
    for (const auto& k : n.kids)
        if (k && sched_has_atom(*k, atom_id)) return true;
    return false;
}

bool sched_has_swizzle_param(const Node& n) {
    if (n.kind == Sched_ctor::Keep && n.lay && lay::is_swizzle_param(*n.lay)) return true;
    for (const auto& k : n.kids)
        if (k && sched_has_swizzle_param(*k)) return true;
    return false;
}

bool sched_has_any_swizzle(const Node& n) {
    if (n.kind == Sched_ctor::Keep && n.lay && lay::is_swizzle(*n.lay)) return true;
    for (const auto& k : n.kids)
        if (k && sched_has_any_swizzle(*k)) return true;
    return false;
}

TargetSpec gpu_target_for_sm(u64 sm) {
    if (sm == 75) return sm75_target();
    if (sm == 80) return sm80_target();
    return sm86_target();
}

struct SceneReport {
    size_t plans    = 0;
    u64 stages      = 0;
    double est_ns   = 0.0;
    double search_ms = 0.0;
    u64 smem_bytes  = 0;
    bool has_ldm    = false;
    bool has_swz    = false;
    bool has_swz_p  = false;
    fusion::LayoutPortSearchStats stats{};
};

SceneReport run_scene(const char* name, const Spec& s, const fusion::Options& opts, bool run_replay = false) {
    SceneReport rep;
    try {
        fusion::reset_layout_port_stats();
        auto t0  = std::chrono::steady_clock::now();
        auto res = fusion::search(s, opts);
        auto t1  = std::chrono::steady_clock::now();

        rep.search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        rep.stats     = fusion::get_layout_port_stats();
        rep.plans     = res.plans.size();
        REQUIRE_FALSE(res.plans.empty());

        const auto& best = res.select(65536);
        auto root        = best.schedule();
        rep.stages       = best.cost.stages;
        rep.est_ns       = best.cost.est_ns;
        rep.has_ldm      = sched_has_atom(*root, 69);
        rep.has_swz      = sched_has_any_swizzle(*root);
        rep.has_swz_p    = sched_has_swizzle_param(*root);

        auto target    = gpu_target_for_sm(opts.gpu_sm);
        auto prog      = lower(s, *root, {}, {}, 1, false, target);
        rep.smem_bytes = plan_smem(prog, target);
        CHECK(rep.smem_bytes <= target.max_smem_bytes);
        verify(prog, target);
        if (run_replay) replay(s, *root, {});
    } catch (const Violation& v) {
        rep.stats = fusion::get_layout_port_stats();
        std::printf("SCENE %-28s | VIOLATION: %s (gsolve=%llu pruned=%llu mhop=%llu)\n",
                    name,
                    v.what.c_str(),
                    (unsigned long long)rep.stats.graph_solves,
                    (unsigned long long)rep.stats.graph_solve_pruned,
                    (unsigned long long)rep.stats.multi_hop_chains_fused);
        FAIL_CHECK("Violation in ", name, ": ", v.what);
        return rep;
    }

    std::printf(
        "SCENE %-28s | plans=%2zu | stages=%llu | est_ns=%10.1f | smem=%6llu B | ms=%6.2f | ldm=%d swz=%d swzP=%d | "
        "synth=%llu elim=%llu gsolve=%llu pruned=%llu ring=%llu/%llu mhop=%llu\n",
        name,
        rep.plans,
        (unsigned long long)rep.stages,
        rep.est_ns,
        (unsigned long long)rep.smem_bytes,
        rep.search_ms,
        int(rep.has_ldm),
        int(rep.has_swz),
        int(rep.has_swz_p),
        (unsigned long long)rep.stats.smem_syntheses,
        (unsigned long long)rep.stats.smem_conflicts_eliminated,
        (unsigned long long)rep.stats.graph_solves,
        (unsigned long long)rep.stats.graph_solve_pruned,
        (unsigned long long)rep.stats.async_ring_checks,
        (unsigned long long)rep.stats.async_ring_rejected,
        (unsigned long long)rep.stats.multi_hop_chains_fused);
    return rep;
}

} // namespace

TEST_CASE("LayoutPort: Real-Scene End-to-End Integration & Quantitative Experiments") {
    std::printf("\n=== LayoutPort Real-Scene End-to-End Quantitative Experiments ===\n");

    // S1: G1 Standard F16 GEMM (1024x1024x1024, SM86)
    {
        Spec s;
        s.ext  = {1024, 1024, 1024};
        s.outs = {2};
        s.vals = {src_val({0, 2}), src_val({2, 1}), mk_val({0, 1}, 1, {mk_at(0, {0, 2}), mk_at(1, {2, 1})}, {2}, 0)};
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S1_G1_GEMM_1024_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz);
        CHECK(rep.stats.smem_syntheses > 0);
        CHECK(rep.stats.smem_conflicts_eliminated > 0);
        CHECK(rep.stats.async_ring_checks > 0);
        CHECK(rep.stats.async_ring_rejected == 0);
    }

    // S2a & S2b: Non-power-of-two width GEMMs (384x384x384 & 48x48x48, F16, SM86)
    // Previously `has_single_bit(tile_cols)` rejected 48/96 tiles from mma_ldm (atom 69).
    // Now M2 synthesizes closed bijective `lay::swizzle_bms(B, M, S)` and unlocks TC ldm!
    {
        Spec s;
        s.ext  = {384, 384, 384};
        s.outs = {2};
        s.vals = {src_val({0, 2}), src_val({2, 1}), mk_val({0, 1}, 1, {mk_at(0, {0, 2}), mk_at(1, {2, 1})}, {2}, 0)};
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S2a_GEMM_384_nonpow2_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz);
    }
    {
        Spec s;
        s.ext  = {48, 48, 48};
        s.outs = {2};
        s.vals = {src_val({0, 2}), src_val({2, 1}), mk_val({0, 1}, 1, {mk_at(0, {0, 2}), mk_at(1, {2, 1})}, {2}, 0)};
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S2b_GEMM_48_nonpow2_SM86", s, o, /*run_replay=*/true);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz_p); // Uses parameterized Swizzle(B, M, S) on width=48!
    }

    // S3: FlashAttention-2 (H=12, M=512, N=512, D=64, DV=64, F16, SM86)
    {
        Spec s;
        s.ext  = {12, 512, 512, 64, 64};
        s.outs = {8};
        s.vals = {
            src_val({0, 1, 3}),
            src_val({0, 3, 2}),
            src_val({0, 2, 4}),
            mk_val({0, 1, 2}, 1, {mk_at(0, {0, 1, 3}), mk_at(1, {0, 3, 2})}, {3}, 0),
            mk_val({0, 1}, 0, {mk_at(3, {0, 1, 2})}, {2}, 1),
            mk_val({0, 1, 2}, 5, {mk_at(3, {0, 1, 2}), mk_at(4, {0, 1})}),
            mk_val({0, 1}, 0, {mk_at(5, {0, 1, 2})}, {2}, 0),
            mk_val({0, 1, 4}, 1, {mk_at(5, {0, 1, 2}), mk_at(2, {0, 2, 4})}, {2}, 0),
            mk_val({0, 1, 4}, 6, {mk_at(7, {0, 1, 4}), mk_at(6, {0, 1})}),
        };
        fusion::Options o;
        o.gpu        = true;
        o.gpu_sm     = 86;
        o.gpu_f16    = true;
        o.allow_lift = true;
        auto rep     = run_scene("S3_FA2_D64_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz);
    }

    // S4: FlashAttention-2 with non-power-of-two head dim (H=8, M=256, N=256, D=48, DV=48, F16, SM86)
    // Newly unlocked by M2 parameterized Swizzle(B, M, S)!
    {
        Spec s;
        s.ext  = {8, 256, 256, 48, 48};
        s.outs = {8};
        s.vals = {
            src_val({0, 1, 3}),
            src_val({0, 3, 2}),
            src_val({0, 2, 4}),
            mk_val({0, 1, 2}, 1, {mk_at(0, {0, 1, 3}), mk_at(1, {0, 3, 2})}, {3}, 0),
            mk_val({0, 1}, 0, {mk_at(3, {0, 1, 2})}, {2}, 1),
            mk_val({0, 1, 2}, 5, {mk_at(3, {0, 1, 2}), mk_at(4, {0, 1})}),
            mk_val({0, 1}, 0, {mk_at(5, {0, 1, 2})}, {2}, 0),
            mk_val({0, 1, 4}, 1, {mk_at(5, {0, 1, 2}), mk_at(2, {0, 2, 4})}, {2}, 0),
            mk_val({0, 1, 4}, 6, {mk_at(7, {0, 1, 4}), mk_at(6, {0, 1})}),
        };
        fusion::Options o;
        o.gpu        = true;
        o.gpu_sm     = 86;
        o.gpu_f16    = true;
        o.allow_lift = true;
        auto rep     = run_scene("S4_FA2_D48_nonpow2_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz_p);
    }

    // S5: G6 NeRF Dual-GEMM (M=256, K1=64, H=64, N2=64, F16, SM86) -> 1-stage fused via solve_layout_graph
    {
        Spec s;
        s.ext  = {256, 64, 64, 64}; // 0:M, 1:K1, 2:H, 3:N2
        s.outs = {5};
        s.vals = {
            src_val({0, 1}),                                                  // 0: X
            src_val({1, 2}),                                                  // 1: W1
            src_val({2, 3}),                                                  // 2: W2
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0), // 3: H1 = X @ W1
            mk_val({0, 2}, 3, {mk_at(3, {0, 2})}),                           // 4: A1 = relu(H1)
            mk_val({0, 3}, 1, {mk_at(4, {0, 2}), mk_at(2, {2, 3})}, {2}, 0), // 5: Y = A1 @ W2
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S5_G6_NeRF_DualGEMM_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.stats.graph_solves > 0);
    }

    // S6: G6 W15 Oversized Dual-GEMM (M=512, K1=512, H=1024, N2=512, F16, SM86) -> pruned by ResourceBudget to 2 stages
    {
        Spec s;
        s.ext  = {512, 512, 1024, 512};
        s.outs = {5};
        s.vals = {
            src_val({0, 1}),
            src_val({1, 2}),
            src_val({2, 3}),
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0),
            mk_val({0, 2}, 3, {mk_at(3, {0, 2})}),
            mk_val({0, 3}, 1, {mk_at(4, {0, 2}), mk_at(2, {2, 3})}, {2}, 0),
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S6_G6_W15_Oversized_SM86", s, o);
        CHECK(rep.stages == 2);
        CHECK(rep.stats.graph_solves > 0);
        CHECK(rep.stats.graph_solve_pruned > 0);
    }

    // S7a & S7b: 3-Layer NeRF MLP (GEMM1 -> ReLU -> GEMM2 -> ReLU -> GEMM3)
    // Newly unlocked by M3 multi-hop `solve_layout_graph` chain mapper!
    {
        // S7a: realistic 256x64->64->64->32 fused into 1 stage
        Spec s;
        s.ext  = {256, 64, 64, 64, 32}; // 0:M, 1:K0, 2:H1, 3:H2, 4:N3
        s.outs = {8};
        s.vals = {
            src_val({0, 1}),                                                  // 0: X
            src_val({1, 2}),                                                  // 1: W1
            src_val({2, 3}),                                                  // 2: W2
            src_val({3, 4}),                                                  // 3: W3
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0), // 4: Z1 = X @ W1
            mk_val({0, 2}, 3, {mk_at(4, {0, 2})}),                           // 5: A1 = relu(Z1)
            mk_val({0, 3}, 1, {mk_at(5, {0, 2}), mk_at(2, {2, 3})}, {2}, 0), // 6: Z2 = A1 @ W2
            mk_val({0, 3}, 3, {mk_at(6, {0, 3})}),                           // 7: A2 = relu(Z2)
            mk_val({0, 4}, 1, {mk_at(7, {0, 3}), mk_at(3, {3, 4})}, {3}, 0), // 8: Y  = A2 @ W3
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S7a_3Layer_NeRF_MLP_SM86", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.stats.graph_solves > 0);
        CHECK(rep.stats.multi_hop_chains_fused > 0);
    }
    {
        // S7b: small 3-layer MLP with full exact semantic `replay` verification!
        Spec s;
        s.ext  = {32, 32, 32, 32, 32};
        s.outs = {8};
        s.vals = {
            src_val({0, 1}),
            src_val({1, 2}),
            src_val({2, 3}),
            src_val({3, 4}),
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0),
            mk_val({0, 2}, 3, {mk_at(4, {0, 2})}),
            mk_val({0, 3}, 1, {mk_at(5, {0, 2}), mk_at(2, {2, 3})}, {2}, 0),
            mk_val({0, 3}, 3, {mk_at(6, {0, 3})}),
            mk_val({0, 4}, 1, {mk_at(7, {0, 3}), mk_at(3, {3, 4})}, {3}, 0),
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S7b_3Layer_MLP_Replay_SM86", s, o, /*run_replay=*/true);
        CHECK(rep.stages == 1);
        CHECK(rep.stats.multi_hop_chains_fused > 0);
    }

    // S8: 3-Layer Oversized MLP (M=512, K0=512, H1=512, H2=512, N3=512) -> ResourceBudget prunes 1-stage fusion to 3 stages
    {
        Spec s;
        s.ext  = {512, 512, 512, 512, 512};
        s.outs = {8};
        s.vals = {
            src_val({0, 1}),
            src_val({1, 2}),
            src_val({2, 3}),
            src_val({3, 4}),
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0),
            mk_val({0, 2}, 3, {mk_at(4, {0, 2})}),
            mk_val({0, 3}, 1, {mk_at(5, {0, 2}), mk_at(2, {2, 3})}, {2}, 0),
            mk_val({0, 3}, 3, {mk_at(6, {0, 3})}),
            mk_val({0, 4}, 1, {mk_at(7, {0, 3}), mk_at(3, {3, 4})}, {3}, 0),
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S8_3Layer_Large_MLP_SM86", s, o);
        CHECK(rep.stages == 3);
        CHECK(rep.stats.graph_solves > 0);
        CHECK(rep.stats.graph_solve_pruned > 0);
    }

    // S9: GeGLU Shared-Tile Dual-GEMM (M=2048, K=512, N=1024, F16, SM86)
    {
        Spec s;
        s.ext  = {2048, 512, 1024};
        s.outs = {7};
        s.vals = {
            src_val({0, 1}),
            src_val({1, 2}),
            src_val({2}),
            src_val({1, 2}),
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(1, {1, 2})}, {1}, 0),
            mk_val({0, 2}, 1, {mk_at(0, {0, 1}), mk_at(3, {1, 2})}, {1}, 0),
            mk_val({0, 2}, 16, {mk_at(4, {0, 2}), mk_at(2, {2})}),
            mk_val({0, 2}, 1, {mk_at(6, {0, 2}), mk_at(5, {0, 2})}),
        };
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto rep  = run_scene("S9_GeGLU_2048x512x1024", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.has_ldm);
        CHECK(rep.has_swz);
    }

    // S10: Local GTX 1650 SUPER Target (SM75, FP32 SIMT GEMM 256x256x256)
    {
        Spec s;
        s.ext  = {256, 256, 256};
        s.outs = {2};
        s.vals = {src_val({0, 2}), src_val({2, 1}), mk_val({0, 1}, 1, {mk_at(0, {0, 2}), mk_at(1, {2, 1})}, {2}, 0)};
        fusion::Options o;
        o.gpu     = true;
        o.gpu_sm  = 75;
        o.gpu_f16 = false;
        auto rep  = run_scene("S10_SM75_FP32_GEMM_256", s, o);
        CHECK(rep.stages == 1);
        CHECK(rep.stats.smem_syntheses > 0);
    }
    std::printf("=================================================================\n\n");
}

} // namespace mim::plug::sched::ir::port
