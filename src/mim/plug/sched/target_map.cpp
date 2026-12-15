#include "mim/plug/sched/target_map.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"
#include "mim/plug/sched/run.h"

namespace mim::plug::sched::ir::fusion {

namespace {

constexpr u64 LAW_ONLINE_SOFTMAX = 3;

constexpr u64 OP_ID      = 0;
constexpr u64 OP_MUL     = 1;
constexpr u64 OP_EXP_SUB = 5;
constexpr u64 OP_DIV     = 6;

constexpr u64 COMB_SUM = 0;
constexpr u64 COMB_MAX = 1;

constexpr u64 ATOM_SCALAR = 0;
constexpr u64 ATOM_STORE  = 3;

thread_local LayoutPortSearchStats g_lp_stats{};

bool check_async_ring_preflight(u64 stages, u64 total_iters) {
    if (stages < 2) return true;
    ++g_lp_stats.async_ring_checks;
    port::AsyncRingSpec ring;
    ring.num_stages    = stages;
    ring.total_iters   = std::max<u64>(stages, total_iters);
    ring.wait_distance = stages - 1;
    auto err           = port::verify_async_ring(ring);
    if (err.has_value()) {
        ++g_lp_stats.async_ring_rejected;
        return false;
    }
    return true;
}

// Compute the bank-conflict metric of a candidate's SMEM operands (worst operand conflict factor >= 1).
u64 combine_bank_conflicts(std::initializer_list<u64> cs) {
    u64 m = 1;
    for (u64 c : cs)
        m = std::max(m, c);
    return m;
}

// ---------------------------------------------------------------------------
// Unified Schedule IR builder helpers (shared by GPU and CPU mapping).
// ---------------------------------------------------------------------------
Size lit_sz(u64 n) { return Size{Size_ctor::Lit, n, 0}; }
Size auto_sz() { return Size{Size_ctor::Auto, 0, 0}; }

NodeP mk_node(nat_t kind) {
    auto n  = std::make_unique<Node>();
    n->kind = kind;
    return n;
}

NodeP mk_block(std::vector<NodeP> kids) {
    if (kids.size() == 1) return std::move(kids[0]);
    auto b  = mk_node(Sched_ctor::Block);
    b->kids = std::move(kids);
    return b;
}

template<class... Args>
NodeP mk_block_of(Args&&... args) {
    std::vector<NodeP> kids;
    kids.reserve(sizeof...(Args));
    (kids.push_back(std::forward<Args>(args)), ...);
    return mk_block(std::move(kids));
}

NodeP mk_hole() { return mk_node(Sched_ctor::Hole); }

NodeP mk_atom(u64 atom_id, size_t v) {
    auto n  = mk_node(Sched_ctor::Atom);
    n->atom = atom_id;
    n->vs.push_back(v);
    return n;
}

NodeP mk_over_seq(std::vector<Tile> tiles, NodeP body) {
    auto n   = mk_node(Sched_ctor::Over);
    n->tiles = std::move(tiles);
    n->par   = false;
    n->kids.push_back(std::move(body));
    return n;
}

NodeP mk_over_par(std::vector<Tile> tiles, u64 at, u64 at_n, Size units, NodeP body) {
    auto n       = mk_node(Sched_ctor::Over);
    n->tiles     = std::move(tiles);
    n->par       = true;
    n->at        = at;
    n->at_n      = at_n;
    n->par_units = units;
    n->kids.push_back(std::move(body));
    return n;
}

NodeP mk_cta_over(const TargetSpec& target, std::vector<Tile> tiles, u64 explicit_nt, NodeP body) {
    return mk_over_par(std::move(tiles), target.cta_level, 1, explicit_nt ? lit_sz(explicit_nt) : auto_sz(),
                       std::move(body));
}

NodeP mk_warp_over(const TargetSpec& target, std::vector<Tile> tiles, NodeP body) {
    return mk_over_par(std::move(tiles), target.thread_level, target.warp_size, auto_sz(), std::move(body));
}

NodeP mk_lane_over(const TargetSpec& target, std::vector<Tile> tiles, NodeP body) {
    return mk_over_par(std::move(tiles), target.thread_level, 1, auto_sz(), std::move(body));
}

NodeP mk_core_over(const TargetSpec& target, std::vector<Tile> tiles, NodeP body) {
    return mk_over_par(std::move(tiles), target.cta_level, 1, auto_sz(), std::move(body));
}

NodeP mk_keep(std::vector<size_t> vs, u64 mem, std::optional<u64> lay, NodeP body) {
    auto n = mk_node(Sched_ctor::Keep);
    n->vs  = std::move(vs);
    n->mem = mem;
    n->lay = lay;
    n->kids.push_back(std::move(body));
    return n;
}

NodeP mk_carry(std::vector<size_t> vs, u64 mem, size_t axis) {
    auto n      = mk_node(Sched_ctor::Carry);
    n->vs       = std::move(vs);
    n->mem      = mem;
    n->axis     = axis;
    n->has_axis = true;
    return n;
}

NodeP mk_lift(std::vector<size_t> vs, u64 law, size_t axis) {
    auto n      = mk_node(Sched_ctor::Lift);
    n->vs       = std::move(vs);
    n->law      = law;
    n->axis     = axis;
    n->has_axis = true;
    return n;
}

NodeP mk_pass(size_t v, size_t axis, u64 step, u64 atom_id = ATOM_SCALAR) {
    return mk_over_seq({Tile{axis, lit_sz(step)}}, mk_atom(atom_id, v));
}

NodeP mk_pipeline(size_t axis, u64 ts, u64 depth, std::vector<NodeP> stages) {
    auto n   = mk_node(Sched_ctor::Over);
    n->depth = lit_sz(depth);
    n->tiles.push_back(Tile{axis, lit_sz(ts)});
    n->kids.push_back(mk_block(std::move(stages)));
    return n;
}

NodeP mk_fill_node(const Spec& spec, const TargetSpec& target, size_t v, u64 copy_atom_id) {
    const auto& dims   = spec.vals[v].dims;
    const auto* cspec  = target.find_atom(copy_atom_id);
    u64 copy_vec_elems = (cspec && cspec->kind == AtomKind::Copy && cspec->tile_shape.size() >= 2)
                           ? u64(cspec->tile_shape.back())
                           : 1;
    if (dims.empty()) return mk_atom(copy_atom_id, v);
    std::vector<Tile> unit_tiles;
    if (dims.size() >= 2) {
        unit_tiles.push_back(Tile{dims[dims.size() - 2], lit_sz(1)});
        unit_tiles.push_back(Tile{dims.back(), lit_sz(copy_vec_elems)});
    } else {
        unit_tiles.push_back(Tile{dims.back(), lit_sz(copy_vec_elems)});
    }
    return mk_lane_over(target, std::move(unit_tiles), mk_atom(copy_atom_id, v));
}

/// Exact thread utilization of `sgpu.mim:run`'s 16B `fill_16` loop on a `[rows, cols]` f16 tile.
/// Matches `sgpu.mim:nat_gcd(nt, chunks)` thread distribution on static inner copy chunks.
double fill16_thread_eff(u64 nt, u64 rows, u64 cols) {
    u64 chunks      = std::max<u64>(1, cols / 8);
    u64 total       = std::max<u64>(1, rows * chunks);
    u64 nt_s        = std::max<u64>(1, nt);
    u64 below       = (chunks >= nt_s) ? nt_s : std::gcd(nt_s, chunks);
    u64 active_rows = std::min(std::max<u64>(1, rows), nt_s / std::max<u64>(1, below));
    u64 rounds      = ceil_div_u64(std::max<u64>(1, rows), active_rows) * ceil_div_u64(chunks, std::max<u64>(1, below));
    return double(total) / double(rounds * nt_s);
}

NodeP mk_mma_warp(const TargetSpec& target,
                  const AtomSpec& mma,
                  size_t v,
                  size_t m_axis,
                  size_t n_axis,
                  size_t k_axis,
                  u64 WM,
                  u64 WN,
                  bool k_outer = true) {
    u64 tm = u64(mma.tile_shape[0]);
    u64 tn = u64(mma.tile_shape[1]);
    u64 tk = u64(mma.tile_shape[2]);
    NodeP inner;
    if (k_outer) {
        inner = mk_over_seq({Tile{k_axis, lit_sz(tk)}},
                            mk_over_seq({Tile{m_axis, lit_sz(tm)}, Tile{n_axis, lit_sz(tn)}}, mk_atom(mma.id, v)));
    } else {
        inner = mk_over_seq({Tile{m_axis, lit_sz(tm)}, Tile{n_axis, lit_sz(tn)}},
                            mk_over_seq({Tile{k_axis, lit_sz(tk)}}, mk_atom(mma.id, v)));
    }
    return mk_warp_over(target, {Tile{m_axis, lit_sz(WM)}, Tile{n_axis, lit_sz(WN)}}, std::move(inner));
}

u64 align_up(u64 a, u64 b) { return b ? ceil_div_u64(a, b) * b : a; }

bool is_direct_axis(const Cut& c, size_t& d_out) {
    if (c.den != 1 || c.shift != 0 || c.terms.size() != 1 || c.terms[0].c != 1) return false;
    d_out = c.terms[0].d;
    return true;
}

bool access_matches_axes(const Access& a, std::vector<size_t>& axes_out) {
    if (a.pad) return false;
    axes_out.clear();
    axes_out.reserve(a.idx.size());
    for (const auto& c : a.idx) {
        size_t d = 0;
        if (!is_direct_axis(c, d)) return false;
        axes_out.push_back(d);
    }
    return true;
}

bool is_identity_cut(const Cut& c, size_t d) {
    return c.terms.size() == 1 && c.terms[0].d == d && c.terms[0].c == 1 && c.shift == 0 && c.den == 1;
}

bool is_identity_access(const Access& a, const std::vector<size_t>& expected_dims) {
    if (a.pad || a.idx.size() != expected_dims.size()) return false;
    for (size_t i = 0; i < expected_dims.size(); ++i)
        if (!is_identity_cut(a.idx[i], expected_dims[i])) return false;
    return true;
}

std::optional<size_t> axis_pos(const std::vector<size_t>& dims, size_t d) {
    for (size_t i = 0; i < dims.size(); ++i)
        if (dims[i] == d) return i;
    return std::nullopt;
}

bool has_axis(const std::vector<size_t>& dims, size_t d) { return axis_pos(dims, d).has_value(); }
bool is_out(const Spec& s, size_t v) { return std::ranges::find(s.outs, v) != s.outs.end(); }

bool is_pure_pointwise(const Spec& s, size_t v) {
    const auto& val = s.vals[v];
    if (val.input || !val.red.empty()) return false;
    for (const auto& a : val.reads) {
        std::vector<size_t> ax;
        if (!access_matches_axes(a, ax)) return false;
        for (auto d : ax)
            if (!has_axis(val.dims, d)) return false;
    }
    return true;
}

bool is_packable_operand(const Spec& s, size_t v) {
    if (s.vals[v].input) return true;
    if (!is_pure_pointwise(s, v)) return false;
    for (const auto& a : s.vals[v].reads)
        if (!is_packable_operand(s, a.v)) return false;
    return true;
}

u64 make_bucket(u64 stages, u64 primary_atom, bool has_lift, u64 smem_bytes) {
    u64 tier = smem_bytes == 0 ? 0 : (smem_bytes <= 16384 ? 1 : (smem_bytes <= 49152 ? 2 : 3));
    return (stages & 0xFF) | ((primary_atom & 0xFF) << 8) | ((has_lift ? 1ULL : 0ULL) << 16) | (tier << 17);
}

bool can_mma_tile(const AtomSpec& mma, const TargetSpec& target, u64 BM, u64 BN, u64 BK, u64 WM, u64 WN, u64& out_nt) {
    if (mma.tile_shape.size() != 3) return false;
    u64 tm = u64(mma.tile_shape[0]);
    u64 tn = u64(mma.tile_shape[1]);
    u64 tk = u64(mma.tile_shape[2]);
    if (BM == 0 || BN == 0 || BK == 0 || WM == 0 || WN == 0) return false;
    if (BM % tm != 0 || BN % tn != 0 || BK % tk != 0) return false;
    if (WM % tm != 0 || WN % tn != 0) return false;
    if (BM % WM != 0 || BN % WN != 0) return false;
    u64 warps = (BM / WM) * (BN / WN);
    if (warps == 0 || warps > target.max_cta_threads / std::max<u64>(1, target.warp_size)) return false;
    out_nt = warps * target.warp_size;
    return out_nt >= target.warp_size && out_nt <= target.max_cta_threads;
}

std::vector<u64> tile_candidates_aligned(u64 extent, u64 align, std::initializer_list<u64> base_list) {
    std::vector<u64> out;
    auto add = [&](u64 v) {
        if (v == 0 || v > extent || v % align != 0) return;
        if (std::ranges::find(out, v) == out.end()) out.push_back(v);
    };
    for (u64 b : base_list)
        if (extent % b == 0) add(b);
    // For dimensions that are multiples of `align` (e.g. M=48, 80, 96, 112) not divisible by standard powers of 2,
    // also include exact divisors of `extent` that are multiples of `align` up to 128!
    if (extent % align == 0) {
        for (u64 k = 1; k * align <= std::min<u64>(extent, 128); ++k) {
            u64 cand = k * align;
            if (extent % cand == 0) add(cand);
        }
    }
    return out;
}

// Compute sector-amplified physical traffic for reading a set of unique input tensors inside a CTA tile.
std::pair<double, double> compute_inputs_sector_traffic(const Spec& spec,
                                                        size_t consumer_v,
                                                        const std::vector<size_t>& unique_inputs,
                                                        const Ranges& tile_ranges,
                                                        u64 tile_mult,
                                                        u64 elem_bytes,
                                                        u64 sector_bytes) {
    double log_b = 0.0, phys_b = 0.0;
    const auto& cv = spec.vals[consumer_v];
    for (size_t uv : unique_inputs) {
        const Access* found = nullptr;
        for (const auto& a : cv.reads)
            if (a.v == uv) {
                found = &a;
                break;
            }
        if (found) {
            auto [lb, pb] = physical_access_bytes(spec, consumer_v, *found, tile_ranges, elem_bytes, sector_bytes);
            log_b += double(lb) * double(tile_mult);
            phys_b += double(pb) * double(tile_mult);
        } else {
            u64 elems = 1;
            for (auto d : spec.vals[uv].dims)
                elems *= u64(std::max<Int>(1, tile_ranges[d].size()));
            double b = double(elems * elem_bytes) * double(tile_mult);
            log_b += b;
            phys_b += b;
        }
    }
    return {log_b, phys_b};
}

Ranges full_ranges(const Spec& spec) {
    Ranges r;
    r.reserve(spec.ext.size());
    for (auto e : spec.ext)
        r.push_back({0, Int(e)});
    return r;
}

// ---------------------------------------------------------------------------
// Epilogue collector shared by CPU and GPU contraction groups.
// ---------------------------------------------------------------------------
struct EpilogueInfo {
    std::vector<size_t> all_vals;
    std::vector<size_t> roots;
    std::vector<size_t> keep_vals;
    bool has_transcend = false;
};

bool collect_pointwise_epilogue(const Spec& s,
                                const std::vector<size_t>& seeds,
                                const std::vector<size_t>& target_dims,
                                const std::vector<bool>& live,
                                EpilogueInfo& out) {
    std::set<size_t> avail(seeds.begin(), seeds.end());
    for (size_t v = 0; v < s.vals.size(); ++v)
        if (s.vals[v].input) avail.insert(v);

    auto users = build_users(s);
    for (size_t v = 0; v < s.vals.size(); ++v) {
        if (!live[v] || avail.contains(v)) continue;
        bool touches_seed = false;
        bool all_avail    = true;
        for (const auto& a : s.vals[v].reads) {
            if (!avail.contains(a.v)) all_avail = false;
            if (!s.vals[a.v].input && avail.contains(a.v)) touches_seed = true;
        }
        if (!touches_seed) continue;
        if (!all_avail || !is_pure_pointwise(s, v)) return false;
        if (s.vals[v].dims != target_dims) return false;
        out.all_vals.push_back(v);
        avail.insert(v);
        if (s.vals[v].fn || s.vals[v].op >= 4) out.has_transcend = true;
    }

    for (size_t v = 0; v < s.vals.size(); ++v)
        if (live[v] && !avail.contains(v)) return false;

    for (auto v : out.all_vals) {
        size_t live_cons = 0;
        for (auto w : users[v])
            if (live[w]) ++live_cons;
        if (is_out(s, v))
            out.roots.push_back(v);
        else if (live_cons >= 2)
            out.keep_vals.push_back(v);
    }
    return true;
}

// ===========================================================================
// GPU Mapping Rules (data-driven by TargetSpec::atoms + unify_layout).
// ===========================================================================

void map_gpu_online_softmax(const Spec& spec,
                            const Options& opts,
                            const TargetSpec& target,
                            const OnlineSoftmaxLift& lift,
                            std::vector<TargetCandidate>& out) {
    if (!opts.allow_lift || !lift.score_red || lift.o_vs.size() != 1) return;
    auto sc = classify_contraction(spec, *lift.score_red);
    if (!sc || sc->n_axis != lift.j_axis) return;
    if (!spec.vals[sc->a_v].input || !spec.vals[sc->b_v].input) return;

    size_t o_v = lift.o_vs[0];
    size_t v_v = lift.v_vs[0];
    if (!spec.vals[v_v].input) return;
    const auto& ov = spec.vals[o_v];
    if (ov.dims.size() < 2) return;
    size_t i_axis  = sc->m_axis;
    size_t j_axis  = lift.j_axis;
    size_t d_axis  = sc->k_axis;
    size_t dv_axis = ov.dims.back();
    if (ov.dims[ov.dims.size() - 2] != i_axis) return;

    // Require no live compute nodes outside `lift.all_vals` for single-region mapping.
    auto live = reachable_from_outs(spec);
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (live[v] && !spec.vals[v].input && !lift.all_vals.contains(v)) return;

    u64 B = 1;
    for (auto d : sc->batch_axes)
        B *= spec.ext[d];
    u64 M  = spec.ext[i_axis];
    u64 N  = spec.ext[j_axis];
    u64 D  = spec.ext[d_axis];
    u64 DV = spec.ext[dv_axis];

    // Query TargetSpec for Tensor Core MMA + quad_reduce_4 + async copy atoms (zero hardcoded SM checks!).
    const AtomSpec* mma_16x16 = nullptr;
    for (const auto* a : target.atoms_of(AtomKind::Mma))
        if (a->tile_shape == std::vector<Int>{16, 16, 16} && a->in_contracts.size() >= 2
            && a->in_contracts[0].space == OperandContract::Placement::RegOrShared)
            mma_16x16 = a;
    const AtomSpec* quad_red = target.find_reduce_atom(4, /*from_frag=*/true);

    // Path 1: Register-resident Tensor Core FlashAttention-2 (derived from layout unification!).
    // Unify `mma_16x16->out_frag` with `quad_red->in_contracts[0].reg_frag` and `mma_16x16->in_contracts[0].reg_frag`.
    if (opts.gpu_f16 && mma_16x16 && quad_red && !sc->b_transposed && lift.pre_chain.empty() && D % 16 == 0
        && DV % 16 == 0 && M % 16 == 0 && N % 16 == 0) {
        auto s_to_red = unify_layout(target, mma_16x16->out_frag, quad_red->in_contracts[0], true, true, N, N, 0, 1);
        auto p_to_pv  = unify_layout(target, mma_16x16->out_frag, mma_16x16->in_contracts[0], true, true, N, N, 0, 1);
        auto q_lay    = unify_layout(target, std::nullopt, mma_16x16->in_contracts[0], false, true, D, D, 0, 1, false,
                                     std::min<u64>(M, 64));
        auto v_lay    = unify_layout(target, std::nullopt, mma_16x16->in_contracts[1], false, true, DV, DV, 0, 1, false,
                                     std::min<u64>(N, 64));
        if (s_to_red.space == HandoffSpace::RegFrag && p_to_pv.space == HandoffSpace::RegFrag
            && q_lay.layout_id && lay::is_swizzle(*q_lay.layout_id)
            && v_lay.layout_id && lay::is_swizzle(*v_lay.layout_id)) {
            auto br_cands = tile_candidates_aligned(M, 16, {32, 64, 128});
            auto bc_cands = tile_candidates_aligned(N, 16, {32, 64, 128});
            const u64 wm_list[] = {16, 32};

            for (u64 BR : br_cands) {
                for (u64 BC : bc_cands) {
                    auto k_lay = unify_layout(target, std::nullopt, mma_16x16->in_contracts[1], false, true, N, BC, 0,
                                              1, false, D);
                    if (!k_lay.layout_id || !lay::is_swizzle(*k_lay.layout_id)) continue;
                    for (u64 WM : wm_list) {
                        if (BR % WM != 0) continue;
                        u64 warps = BR / WM;
                        u64 nt    = warps * target.warp_size;
                        if (nt < 64 || nt > 256) continue;
                        if (opts.gpu_threads > 0 && nt != opts.gpu_threads) continue;

                        u64 max_j_steps = N / BC;
                        for (u64 st_req : {u64(2), u64(3)}) {
                            if (st_req > max_j_steps && st_req > 2) continue;
                            u64 stages = std::max<u64>(1, std::min(st_req, max_j_steps));
                            if (!check_async_ring_preflight(stages, max_j_steps)) continue;
                            u64 smem_est = (BR * D + stages * (D * BC + BC * DV)) * 2;
                            if (smem_est > target.max_smem_bytes) continue;
                            u64 regs_est = (WM * DV) / 32 + (WM * BC * 3) / 64 + 52 + (WM > 16 ? 22 : 0);
                            if (regs_est > target.max_regs_per_thread) continue;

                            u64 bc_conflict = combine_bank_conflicts(
                                {q_lay.smem_bank_conflicts, k_lay.smem_bank_conflicts, v_lay.smem_bank_conflicts});

                            std::vector<Tile> cta_tiles;
                            for (auto d : sc->batch_axes)
                                cta_tiles.push_back(Tile{d, lit_sz(1)});
                            cta_tiles.push_back(Tile{i_axis, lit_sz(BR)});

                            auto load_q = mk_keep({sc->a_v}, target.shared_mem, q_lay.layout_id,
                                                  mk_fill_node(spec, target, sc->a_v, q_lay.copy_atom_id));
                            auto lift_n = mk_lift({lift.mx_v, lift.l_v, o_v}, LAW_ONLINE_SOFTMAX, j_axis);

                            std::vector<NodeP> pipe_stages;
                            pipe_stages.push_back(mk_keep({sc->b_v}, target.shared_mem, k_lay.layout_id,
                                                          mk_fill_node(spec, target, sc->b_v, k_lay.copy_atom_id)));
                            pipe_stages.push_back(mk_keep({v_v}, target.shared_mem, v_lay.layout_id,
                                                          mk_fill_node(spec, target, v_v, v_lay.copy_atom_id)));
                            pipe_stages.push_back(mk_carry({*lift.score_red}, target.reg_mem, d_axis));
                            pipe_stages.push_back(mk_carry({lift.mx_v, lift.l_v}, target.reg_mem, j_axis));
                            pipe_stages.push_back(
                                mk_mma_warp(target, *mma_16x16, *lift.score_red, i_axis, j_axis, d_axis, WM, BC, true));
                            pipe_stages.push_back(
                                mk_warp_over(target, {Tile{i_axis, lit_sz(WM)}}, mk_atom(quad_red->id, lift.mx_v)));
                            pipe_stages.push_back(
                                mk_keep({lift.p_v}, target.reg_mem, std::nullopt, mk_atom(ATOM_SCALAR, lift.p_v)));
                            pipe_stages.push_back(
                                mk_warp_over(target, {Tile{i_axis, lit_sz(WM)}}, mk_atom(quad_red->id, lift.l_v)));
                            pipe_stages.push_back(
                                mk_mma_warp(target, *mma_16x16, o_v, i_axis, dv_axis, j_axis, WM, DV, true));

                            NodeP stream = (stages >= 2)
                                             ? mk_pipeline(j_axis, BC, stages, std::move(pipe_stages))
                                             : mk_over_seq({Tile{j_axis, lit_sz(BC)}}, mk_block(std::move(pipe_stages)));

                            std::vector<NodeP> cta_body;
                            cta_body.push_back(std::move(load_q));
                            cta_body.push_back(mk_carry({lift.mx_v, lift.l_v}, target.reg_mem, j_axis));
                            cta_body.push_back(mk_carry({o_v}, target.reg_mem, j_axis));
                            cta_body.push_back(std::move(stream));
                            for (size_t ov_out : spec.outs)
                                cta_body.push_back(mk_atom(ATOM_SCALAR, ov_out));

                            std::vector<NodeP> top_body;
                            top_body.push_back(std::move(lift_n));
                            top_body.push_back(mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                           mk_block(std::move(cta_body))));

                            u64 grid        = B * ceil_div_u64(M, BR);
                            double q_tiles  = double(ceil_div_u64(M, BR));
                            double qo_bytes = double(B) * double(M * (D + DV)) * 2.0;
                            double kv_bytes = double(B) * q_tiles * double(N * (D + DV)) * 2.0;
                            double j_steps  = double(ceil_div_u64(N, BC));
                            double k_eff    = fill16_thread_eff(nt, D, BC);
                            double v_eff    = fill16_thread_eff(nt, BC, DV);
                            double kv_eff   = (double(D * BC) * k_eff + double(BC * DV) * v_eff)
                                            / std::max(1.0, double(D * BC + BC * DV));

                            GpuStageMetrics gm;
                            gm.matrix_flops      = 2.0 * double(B) * double(M) * double(N) * double(D + DV);
                            gm.sfu_flops         = 18.0 * double(B) * double(M) * double(N)
                                                 + 10.0 * j_steps * double(B) * double(M) * double(DV);
                            gm.ideal_hbm_bytes   = qo_bytes + double(B * N * (D + DV)) * 2.0;
                            gm.cta_logical_bytes = qo_bytes + kv_bytes;
                            gm.cta_phys_bytes    = gm.cta_logical_bytes;
                            gm.working_set_bytes = double(B * N * (D + DV)) * 2.0;
                            gm.smem_bytes        = smem_est;
                            gm.regs_per_thr      = regs_est;
                            gm.nt                = nt;
                            gm.grid_ctas         = grid;
                            gm.warps_per_cta     = warps;
                            gm.k_steps           = u64(j_steps);
                            gm.pipe_stages       = stages;
                            gm.mma_tile_n        = 16;
                            gm.warp_m              = WM;
                            gm.warp_n              = BC;
                            gm.elem_bytes          = 2;
                            gm.smem_bank_conflicts = double(bc_conflict);
                            gm.fill_copy_eff       = kv_eff;

                            TargetCandidate cand;
                            cand.sched               = mk_block(std::move(top_body));
                            cand.cost                = evaluate_gpu_stage(target, gm);
                            cand.metrics             = gm;
                            cand.nt                  = nt;
                            cand.smem_bytes          = smem_est;
                            cand.smem_bank_conflicts = bc_conflict;
                            cand.bucket_key          = make_bucket(1, mma_16x16->id, true, smem_est);
                            out.push_back(std::move(cand));
                        }
                    }
                }
            }
        }
    }

    // Path 2: SIMT Online Softmax (handles SM75, FP32, transposed K, scaled/masked pre_chain, non-divisible shapes).
    u64 elem_b = opts.gpu_f16 ? 2 : 4;
    for (u64 BR : {u64(1), u64(2), u64(4), u64(8), u64(16)}) {
        if (BR > M && BR > 1) continue;
        u64 br = std::min(BR, M);
        for (u64 BC : {u64(16), u64(32), u64(64)}) {
            u64 bc       = std::min(BC, N);
            u64 smem_est = (br * D + D * bc + bc * DV + br * bc * 2) * elem_b;
            if (smem_est > target.max_smem_bytes) continue;
            u64 nt = std::min<u64>(256, std::max<u64>(target.warp_size, br * std::min<u64>(DV, target.warp_size)));
            if (nt % target.warp_size != 0) nt = align_up(nt, target.warp_size);
            if (opts.gpu_threads > 0) nt = opts.gpu_threads;

            std::vector<Tile> cta_tiles;
            for (auto d : sc->batch_axes)
                cta_tiles.push_back(Tile{d, lit_sz(1)});
            cta_tiles.push_back(Tile{i_axis, lit_sz(br)});

            std::vector<NodeP> j_body;
            j_body.push_back(mk_keep({sc->b_v}, target.shared_mem, lay::Rows,
                                     mk_fill_node(spec, target, sc->b_v, ATOM_SCALAR)));
            j_body.push_back(mk_keep({v_v}, target.shared_mem, lay::Rows,
                                     mk_fill_node(spec, target, v_v, ATOM_SCALAR)));
            // Compute score (+ optional pre_chain like scale/bias/mask) into SMEM `score_in`.
            std::vector<NodeP> s_body;
            s_body.push_back(mk_carry({*lift.score_red}, target.reg_mem, d_axis));
            s_body.push_back(mk_pass(*lift.score_red, d_axis, 1, ATOM_SCALAR));
            if (!lift.pre_chain.empty()) s_body.push_back(mk_atom(ATOM_SCALAR, lift.score_in));
            j_body.push_back(mk_keep({lift.score_in}, target.shared_mem, lay::Rows,
                                     mk_lane_over(target, {Tile{i_axis, lit_sz(1)}, Tile{j_axis, lit_sz(1)}},
                                                  mk_block(std::move(s_body)))));
            j_body.push_back(mk_lane_over(target, {Tile{i_axis, lit_sz(1)}}, mk_atom(ATOM_SCALAR, lift.mx_v)));
            j_body.push_back(mk_keep({lift.p_v}, target.shared_mem, lay::Rows,
                                     mk_lane_over(target, {Tile{i_axis, lit_sz(1)}, Tile{j_axis, lit_sz(1)}},
                                                  mk_atom(ATOM_SCALAR, lift.p_v))));
            j_body.push_back(mk_lane_over(target, {Tile{i_axis, lit_sz(1)}}, mk_atom(ATOM_SCALAR, lift.l_v)));
            j_body.push_back(mk_lane_over(target, {Tile{i_axis, lit_sz(1)}, Tile{dv_axis, lit_sz(1)}},
                                          mk_pass(o_v, j_axis, 1, ATOM_SCALAR)));

            std::vector<NodeP> body;
            body.push_back(mk_keep({sc->a_v}, target.shared_mem, lay::Rows,
                                   mk_fill_node(spec, target, sc->a_v, ATOM_SCALAR)));
            body.push_back(mk_lift({lift.mx_v, lift.l_v, o_v}, LAW_ONLINE_SOFTMAX, j_axis));
            body.push_back(mk_carry({lift.mx_v, lift.l_v, o_v}, target.reg_mem, j_axis));
            body.push_back(mk_over_seq({Tile{j_axis, lit_sz(bc)}}, mk_block(std::move(j_body))));
            for (size_t ov_out : spec.outs)
                body.push_back(mk_lane_over(target, {Tile{i_axis, lit_sz(1)}, Tile{dv_axis, lit_sz(1)}},
                                            mk_atom(ATOM_SCALAR, ov_out)));

            u64 grid        = B * ceil_div_u64(M, br);
            double q_tiles  = double(ceil_div_u64(M, br));
            double qo_bytes = double(B * M * (D + DV) * elem_b);
            double kv_bytes = double(B) * q_tiles * double(N * (D + DV) * elem_b);

            GpuStageMetrics gm;
            gm.scalar_flops      = 2.0 * double(B) * double(M) * double(N) * double(D + DV);
            gm.sfu_flops         = 18.0 * double(B) * double(M) * double(N);
            gm.ideal_hbm_bytes   = qo_bytes + double(B * N * (D + DV) * elem_b);
            gm.cta_logical_bytes = qo_bytes + kv_bytes;
            gm.cta_phys_bytes    = gm.cta_logical_bytes;
            gm.working_set_bytes = double(B * N * (D + DV) * elem_b);
            gm.smem_bytes        = smem_est;
            gm.regs_per_thr      = 48;
            gm.nt                = nt;
            gm.grid_ctas         = grid;
            gm.warps_per_cta     = std::max<u64>(1, nt / target.warp_size);
            gm.k_steps           = ceil_div_u64(N, bc);
            gm.elem_bytes        = elem_b;

            TargetCandidate cand;
            cand.sched      = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads, mk_block(std::move(body)));
            cand.cost       = evaluate_gpu_stage(target, gm);
            cand.metrics = gm;
            cand.nt         = nt;
            cand.smem_bytes = smem_est;
            cand.bucket_key = make_bucket(1, ATOM_SCALAR, true, smem_est);
            out.push_back(std::move(cand));
        }
    }
}

void map_gpu_contraction_group(const Spec& spec,
                               const Options& opts,
                               const TargetSpec& target,
                               const std::vector<ContractionRole>& gemms,
                               const std::vector<size_t>& epi_vals,
                               std::vector<TargetCandidate>& out) {
    if (gemms.empty()) return;
    u64 B = 1;
    for (auto d : gemms[0].batch_axes)
        B *= spec.ext[d];
    size_t m_ax = gemms[0].m_axis;
    size_t n_ax = gemms[0].n_axis;
    size_t k_ax = gemms[0].k_axis;
    u64 M       = spec.ext[m_ax];
    u64 N       = spec.ext[n_ax];
    u64 K       = spec.ext[k_ax];
    u64 G       = gemms.size();

    std::vector<size_t> unique_a, unique_b, gemm_vs;
    bool any_b_transposed = false;
    for (const auto& g : gemms) {
        if (std::ranges::find(unique_a, g.a_v) == unique_a.end()) unique_a.push_back(g.a_v);
        if (std::ranges::find(unique_b, g.b_v) == unique_b.end()) unique_b.push_back(g.b_v);
        gemm_vs.push_back(g.v);
        if (g.b_transposed) any_b_transposed = true;
    }
    (void)epi_vals;

    // Path 1: Data-driven Tensor Core MMA from `target.atoms_of(AtomKind::Mma)`.
    // On SM75 (`target.atoms_of(Mma)` is empty) this naturally yields zero candidates without any SM check!
    auto mma_atoms = target.atoms_of(AtomKind::Mma);
    if (opts.gpu_f16 && !mma_atoms.empty()) {
        std::vector<const AtomSpec*> usable_mma;
        for (const auto* a : mma_atoms) {
            if (a->tile_shape.size() != 3 || a->tile_shape[2] != 16) continue;
            if (a->name.find("simt") != std::string_view::npos) continue;
            bool requires_ldm = a->in_contracts.size() >= 2
                             && a->in_contracts[1].space == OperandContract::Placement::Shared;
            if (requires_ldm && any_b_transposed) continue;
            if (!requires_ldm && !any_b_transposed) continue; // Prefer ldmatrix atoms when B is [k, n].
            usable_mma.push_back(a);
        }

        for (const auto* mma : usable_mma) {
            u64 tm = u64(mma->tile_shape[0]);
            u64 tn = u64(mma->tile_shape[1]);
            u64 tk = u64(mma->tile_shape[2]);
            if (M % tm != 0 || N % tn != 0 || K % tk != 0) continue;

            auto bm_list = tile_candidates_aligned(M, tm, {32, 48, 64, 96, 128, 256});
            auto bn_list = tile_candidates_aligned(N, tn, {32, 48, 64, 96, 128, 256});
            auto bk_list = tile_candidates_aligned(K, tk, {16, 32, 64});
            const u64 wm_list[] = {16, 32, 64};
            const u64 wn_list[] = {16, 32, 64};

            for (u64 BM : bm_list) {
                for (u64 BN : bn_list) {
                    if (BM * BN > 32768) continue; // Max 8 warps * 64x64 warp tile fits nt <= 256.
                    u64 b_inner = any_b_transposed ? K : N;
                    for (u64 BK : bk_list) {
                        bool any_warp = false;
                        for (u64 WM : wm_list) {
                            if (BM % WM != 0) continue;
                            for (u64 WN : wn_list) {
                                if (BN % WN != 0) continue;
                                u64 nt_try = 0;
                                if (!can_mma_tile(*mma, target, BM, BN, BK, WM, WN, nt_try)) continue;
                                if (nt_try < 64 || nt_try > 256) continue;
                                if (opts.gpu_threads > 0 && nt_try != opts.gpu_threads) continue;
                                u64 acc_r  = G * ((WM * WN) / 32);
                                u64 frag_r = (WM / 16) * 4 + (WN / 8) * 2;
                                u64 base_r = 48 + 12 * (G > 1 ? G - 1 : 0);
                                if (acc_r + frag_r + base_r <= target.max_regs_per_thread) {
                                    any_warp = true;
                                    break;
                                }
                            }
                            if (any_warp) break;
                        }
                        if (!any_warp) continue;

                        auto a_lay = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, K, BK, 0, 1,
                                                  false, BM);
                        u64 b_tile_rows = any_b_transposed ? BN : BK;
                        u64 b_tile_cols = any_b_transposed ? BK : BN;
                        auto b_lay = unify_layout(target, std::nullopt, mma->in_contracts[1], false, true, b_inner,
                                                  b_tile_cols, 0, 1, false, b_tile_rows);
                        bool is_ldm = mma->in_contracts[1].space == OperandContract::Placement::Shared;
                        bool a_swz  = a_lay.layout_id && lay::is_swizzle(*a_lay.layout_id);
                        bool b_swz  = b_lay.layout_id && lay::is_swizzle(*b_lay.layout_id);
                        if (is_ldm && (!a_swz || !b_swz)) continue;
                        u64 bc_conflict = combine_bank_conflicts({a_lay.smem_bank_conflicts, b_lay.smem_bank_conflicts});

                        for (u64 WM : wm_list) {
                            if (BM % WM != 0) continue;
                            for (u64 WN : wn_list) {
                                if (BN % WN != 0) continue;
                                u64 nt = 0;
                                if (!can_mma_tile(*mma, target, BM, BN, BK, WM, WN, nt)) continue;
                                if (nt < 64 || nt > 256) continue;
                                if (opts.gpu_threads > 0 && nt != opts.gpu_threads) continue;

                                u64 acc_regs  = G * ((WM * WN) / 32);
                                u64 frag_regs = unique_a.size() * (WM / 16) * 4 + unique_b.size() * (WN / 8) * 2;
                                bool has_fused_epilogue = false;
                                for (size_t ov : spec.outs)
                                    if (std::ranges::find(gemm_vs, ov) == gemm_vs.end()) has_fused_epilogue = true;
                                u64 base_regs = 48 + 12 * (G > 1 ? G - 1 : 0)
                                              + (G > 1 && has_fused_epilogue ? 28 : 0);

                                u64 max_k_steps = K / BK;
                                double a_fill_eff = fill16_thread_eff(nt, BM, BK);
                                double b_fill_eff = fill16_thread_eff(nt, b_tile_rows, b_tile_cols);
                                double ab_fill_eff
                                    = (double(unique_a.size() * BM * BK) * a_fill_eff
                                       + double(unique_b.size() * b_tile_rows * b_tile_cols) * b_fill_eff)
                                    / std::max(1.0, double(unique_a.size() * BM * BK
                                                           + unique_b.size() * b_tile_rows * b_tile_cols));
                                for (u64 st_req : {u64(2), u64(3), u64(4), u64(5)}) {
                                    if (st_req > max_k_steps && st_req > 2) continue;
                                    u64 eff_stages = std::max<u64>(1, std::min(st_req, max_k_steps));
                                    if (!check_async_ring_preflight(eff_stages, max_k_steps)) continue;
                                    u64 stage_smem_b = (unique_a.size() * BM * BK + unique_b.size() * BK * BN) * 2;
                                    u64 smem_est     = eff_stages * stage_smem_b;
                                    if (smem_est > target.max_smem_bytes) continue;
                                    // Match `sgpu.mim:o2_probe` exactly (single Atom-69 GEMM, K_g >= 2, M_t/N_t in 1..4,
                                    // spill guard excluding M_t*N_t >= 16 && K_g >= 4).
                                    u64 mt_o2     = WM / 16;
                                    u64 nt_o2     = WN / 16;
                                    u64 kg_o2     = BK / 16;
                                    bool o2_active = (G == 1 && mma->id == 69 && eff_stages >= 2 && kg_o2 >= 2
                                                      && mt_o2 >= 1 && mt_o2 <= 4 && nt_o2 >= 1 && nt_o2 <= 4
                                                      && mt_o2 * nt_o2 <= 16 && !(mt_o2 * nt_o2 >= 16 && kg_o2 >= 4));
                                    // Non-power-of-2 ring stages (`st=3,5`) emit `% st` modular stage indexing, and
                                    // non-power-of-2 global strides (`N`/`K`) emit multiply-add offsets instead of shifts,
                                    // keeping ~16 extra live registers across O2 k-group unrolling.
                                    bool non_pow2_st     = (eff_stages & (eff_stages - 1)) != 0;
                                    bool non_pow2_stride = ((N & (N - 1)) != 0) || ((K & (K - 1)) != 0);
                                    u64 cp_per_thr = ceil_div_u64(stage_smem_b, 16 * nt);
                                    u64 regs_est   = o2_active
                                                       ? (acc_regs + 8 * (mt_o2 + nt_o2) + 45 + 2 * cp_per_thr
                                                          + (kg_o2 > 2 ? 12 : 0) + (non_pow2_st ? 16 : 0)
                                                          + (non_pow2_stride ? 12 : 0))
                                                       : (acc_regs + frag_regs + base_regs + 4 * eff_stages
                                                          + (acc_regs >= 128
                                                                 ? (2 * cp_per_thr + (non_pow2_st ? 8 : 0)
                                                                    + (non_pow2_stride ? 8 : 0))
                                                                 : 0));
                                    if (regs_est > target.max_regs_per_thread) continue;

                                    std::vector<Tile> cta_tiles;
                                    for (auto d : gemms[0].batch_axes)
                                        cta_tiles.push_back(Tile{d, lit_sz(1)});
                                    cta_tiles.push_back(Tile{m_ax, lit_sz(BM)});
                                    cta_tiles.push_back(Tile{n_ax, lit_sz(BN)});

                                    std::vector<NodeP> pipe_stages;
                                    for (size_t av : unique_a)
                                        pipe_stages.push_back(mk_keep({av}, target.shared_mem, a_lay.layout_id,
                                                                      mk_fill_node(spec, target, av, a_lay.copy_atom_id)));
                                    for (size_t bv : unique_b)
                                        pipe_stages.push_back(mk_keep({bv}, target.shared_mem, b_lay.layout_id,
                                                                      mk_fill_node(spec, target, bv, b_lay.copy_atom_id)));
                                    for (size_t gv : gemm_vs)
                                        pipe_stages.push_back(
                                            mk_mma_warp(target, *mma, gv, m_ax, n_ax, k_ax, WM, WN));

                                    NodeP k_loop = (eff_stages >= 2)
                                                     ? mk_pipeline(k_ax, BK, eff_stages, std::move(pipe_stages))
                                                     : mk_over_seq({Tile{k_ax, lit_sz(BK)}},
                                                                   mk_block(std::move(pipe_stages)));

                                    std::vector<NodeP> body;
                                    body.push_back(mk_carry(gemm_vs, target.reg_mem, k_ax));
                                    body.push_back(std::move(k_loop));
                                    for (size_t ov : spec.outs)
                                        if (std::ranges::find(gemm_vs, ov) == gemm_vs.end())
                                            body.push_back(mk_atom(ATOM_SCALAR, ov));

                                    u64 grid       = B * ceil_div_u64(M, BM) * ceil_div_u64(N, BN);
                                    double g_a_b   = double(B * unique_a.size() * M * K * ceil_div_u64(N, BN)) * 2.0;
                                    double g_b_b   = double(B * unique_b.size() * K * N * ceil_div_u64(M, BM)) * 2.0;
                                    double g_o_b   = double(B * spec.outs.size() * M * N) * 2.0;
                                    double ideal_b = double(B * (unique_a.size() * M * K + unique_b.size() * K * N
                                                                 + spec.outs.size() * M * N))
                                                   * 2.0;

                                    GpuStageMetrics gm;
                                    gm.matrix_flops      = 2.0 * double(G * B * M * N * K);
                                    gm.ideal_hbm_bytes   = ideal_b;
                                    gm.cta_logical_bytes = g_a_b + g_b_b + g_o_b;
                                    gm.cta_phys_bytes    = gm.cta_logical_bytes; // 16B coalesced fill_16
                                    gm.working_set_bytes = ideal_b;
                                    gm.smem_bytes        = smem_est;
                                    gm.regs_per_thr      = regs_est;
                                    gm.nt                = nt;
                                    gm.grid_ctas         = grid;
                                    gm.warps_per_cta     = nt / target.warp_size;
                                    gm.k_steps           = max_k_steps;
                                    gm.pipe_stages       = eff_stages;
                                    gm.mma_tile_n        = tn;
                                    gm.warp_m              = WM;
                                    gm.warp_n              = WN;
                                    gm.elem_bytes          = 2;
                                    gm.bk_step             = BK;
                                    gm.stage_smem_bytes    = stage_smem_b;
                                    gm.o2_ring             = o2_active;
                                    gm.smem_bank_conflicts = double(bc_conflict);
                                    gm.fill_copy_eff       = ab_fill_eff;

                                    TargetCandidate cand;
                                    cand.sched               = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                                           mk_block(std::move(body)));
                                    cand.cost                = evaluate_gpu_stage(target, gm);
                                    cand.metrics             = gm;
                                    cand.nt                  = nt;
                                    cand.smem_bytes          = smem_est;
                                    cand.smem_bank_conflicts = bc_conflict;
                                    cand.bucket_key          = make_bucket(1, mma->id, false, smem_est);
                                    out.push_back(std::move(cand));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Path 2: SIMT Tiled GEMM — supports BOTH divisible and non-divisible `(M, N, K)`, SM75, FP32, and transposed B!
    u64 elem_b = opts.gpu_f16 ? 2 : 4;
    const u64 bm_list[] = {16, 32, 64, 128};
    const u64 bn_list[] = {16, 32, 64, 128};
    const u64 bk_list[] = {8, 16};
    const u64 tm_list[] = {2, 4, 8};
    const u64 tn_list[] = {2, 4, 8};

    auto r_tile = full_ranges(spec);
    for (u64 BM : bm_list) {
        if (BM > align_up(M, 16) && BM > 16) continue;
        for (u64 BN : bn_list) {
            if (BN > align_up(N, 16) && BN > 16) continue;
            for (u64 BK : bk_list) {
                if (BK > K && BK > 8) continue;
                u64 bk = std::min(BK, K);
                for (u64 TM : tm_list) {
                    if (BM % TM != 0) continue;
                    for (u64 TN : tn_list) {
                        if (BN % TN != 0) continue;
                        u64 nt = (BM / TM) * (BN / TN);
                        if (nt < target.warp_size || nt > 256 || nt % target.warp_size != 0) continue;
                        if (opts.gpu_threads > 0 && nt != opts.gpu_threads) continue;

                        bool even_k  = (K % bk == 0);
                        u64 stages   = (even_k && K / bk >= 2) ? 2 : 1;
                        if (!check_async_ring_preflight(stages, ceil_div_u64(K, bk))) continue;
                        u64 smem_est = stages * (unique_a.size() * BM * bk + unique_b.size() * bk * BN) * elem_b;
                        if (smem_est > target.max_smem_bytes) continue;
                        u64 regs_est = G * TM * TN + TM + TN + 28;
                        if (regs_est > target.max_regs_per_thread) continue;

                        std::vector<Tile> cta_tiles;
                        for (auto d : gemms[0].batch_axes)
                            cta_tiles.push_back(Tile{d, lit_sz(1)});
                        cta_tiles.push_back(Tile{m_ax, lit_sz(BM)});
                        cta_tiles.push_back(Tile{n_ax, lit_sz(BN)});

                        std::vector<NodeP> pipe_stages;
                        OperandContract simt_contract{OperandContract::Placement::Shared, {}, 1, 1};
                        u64 simt_bc = 1;
                        for (size_t av : unique_a) {
                            auto al = unify_layout(target, std::nullopt, simt_contract, false, opts.gpu_f16, K, bk, 0,
                                                   1, false, BM);
                            simt_bc = std::max(simt_bc, al.smem_bank_conflicts);
                            pipe_stages.push_back(mk_keep({av}, target.shared_mem, al.layout_id,
                                                          mk_fill_node(spec, target, av, ATOM_SCALAR)));
                        }
                        for (size_t bv : unique_b) {
                            auto bl = unify_layout(target, std::nullopt, simt_contract, false, opts.gpu_f16, N, BN,
                                                   spec.vals[bv].dims.size() - 1, TN, !any_b_transposed, bk);
                            simt_bc = std::max(simt_bc, bl.smem_bank_conflicts);
                            pipe_stages.push_back(mk_keep({bv}, target.shared_mem, bl.layout_id,
                                                          mk_fill_node(spec, target, bv, ATOM_SCALAR)));
                        }
                        for (size_t gv : gemm_vs)
                            pipe_stages.push_back(mk_lane_over(target, {Tile{m_ax, lit_sz(TM)}, Tile{n_ax, lit_sz(TN)}},
                                                               mk_pass(gv, k_ax, 1, ATOM_SCALAR)));

                        NodeP k_loop = (stages >= 2)
                                         ? mk_pipeline(k_ax, bk, stages, std::move(pipe_stages))
                                         : mk_over_seq({Tile{k_ax, lit_sz(bk)}}, mk_block(std::move(pipe_stages)));

                        std::vector<NodeP> body;
                        body.push_back(mk_carry(gemm_vs, target.reg_mem, k_ax));
                        body.push_back(std::move(k_loop));
                        for (size_t ov : spec.outs)
                            if (std::ranges::find(gemm_vs, ov) == gemm_vs.end())
                                body.push_back(mk_atom(ATOM_SCALAR, ov));

                        u64 grid     = B * ceil_div_u64(M, BM) * ceil_div_u64(N, BN);
                        u64 k_steps  = ceil_div_u64(K, bk);
                        r_tile[m_ax] = {0, Int(std::min(BM, M))};
                        r_tile[n_ax] = {0, Int(std::min(BN, N))};
                        r_tile[k_ax] = {0, Int(bk)};
                        for (auto d : gemms[0].batch_axes)
                            r_tile[d] = {0, 1};
                        auto [a_log, a_phys] = compute_inputs_sector_traffic(spec, gemms[0].v, unique_a, r_tile,
                                                                             grid * k_steps, elem_b, target.sector_bytes);
                        auto [b_log, b_phys] = compute_inputs_sector_traffic(spec, gemms[0].v, unique_b, r_tile,
                                                                             grid * k_steps, elem_b, target.sector_bytes);
                        double out_b   = double(B * spec.outs.size() * M * N * elem_b);
                        double ideal_b = double(B * (unique_a.size() * M * K + unique_b.size() * K * N
                                                     + spec.outs.size() * M * N)
                                                * elem_b);

                        GpuStageMetrics gm;
                        gm.scalar_flops      = 2.0 * double(G * B * M * N * K);
                        gm.ideal_hbm_bytes   = ideal_b;
                        gm.cta_logical_bytes = a_log + b_log + out_b;
                        gm.cta_phys_bytes    = a_phys + b_phys + out_b;
                        gm.working_set_bytes = ideal_b;
                        gm.smem_bytes        = smem_est;
                        gm.regs_per_thr      = regs_est;
                        gm.nt                = nt;
                        gm.grid_ctas         = grid;
                        gm.warps_per_cta     = nt / target.warp_size;
                        gm.k_steps           = k_steps;
                        gm.pipe_stages       = stages;
                        gm.reg_tile_m          = TM;
                        gm.reg_tile_n          = TN;
                        gm.elem_bytes          = elem_b;
                        gm.bk_step             = bk;
                        gm.smem_bank_conflicts = double(simt_bc);

                        TargetCandidate cand;
                        cand.sched               = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                               mk_block(std::move(body)));
                        cand.cost                = evaluate_gpu_stage(target, gm);
                        cand.metrics             = gm;
                        cand.nt                  = nt;
                        cand.smem_bytes          = smem_est;
                        cand.smem_bank_conflicts = simt_bc;
                        cand.bucket_key          = make_bucket(1, ATOM_SCALAR, false, smem_est);
                        out.push_back(std::move(cand));
                    }
                }
            }
        }
    }
}

void map_gpu_producer_consumer_chain(const Spec& spec,
                                     const Options& opts,
                                     const TargetSpec& target,
                                     const std::vector<size_t>& reds,
                                     std::vector<TargetCandidate>& out) {
    if (reds.size() != 2 || spec.outs.size() != 1) return;
    size_t r1 = reds[0], r2 = reds[1];

    // Case 1: Contraction1 -> [act] -> Contraction2 (e.g. NeRF / Dual-GEMM SMEM fusion).
    auto g1 = classify_contraction(spec, r1);
    auto g2 = classify_contraction(spec, r2);
    if (g1 && g2 && g1->batch_axes == g2->batch_axes && g1->m_axis == g2->m_axis && g1->n_axis == g2->k_axis
        && spec.vals[g1->a_v].input && spec.vals[g1->b_v].input && spec.vals[g2->b_v].input) {
        auto deps_a2 = topo_deps(spec, {g2->a_v});
        if (std::ranges::find(deps_a2, g1->v) != deps_a2.end()) {
            bool ok = true;
            std::vector<size_t> mid_chain, epi_chain;
            for (size_t v : deps_a2) {
                if (spec.vals[v].input || v == g1->v) continue;
                if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[g1->v].dims) ok = false;
                mid_chain.push_back(v);
            }
            size_t out_v = spec.outs[0];
            auto deps_out = topo_deps(spec, {out_v});
            if (std::ranges::find(deps_out, g2->v) == deps_out.end()) ok = false;
            for (size_t v : deps_out) {
                if (spec.vals[v].input || v == g1->v || v == g2->v) continue;
                if (std::ranges::find(mid_chain, v) != mid_chain.end()) continue;
                if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[g2->v].dims) ok = false;
                epi_chain.push_back(v);
            }
            const AtomSpec* mma = nullptr;
            for (const auto* a : target.atoms_of(AtomKind::Mma))
                if (a->tile_shape == std::vector<Int>{16, 16, 16} && a->in_contracts.size() >= 2
                    && a->in_contracts[1].space == OperandContract::Placement::Shared)
                    mma = a;

            if (ok && opts.gpu_f16 && mma && !g1->b_transposed && !g2->b_transposed) {
                u64 B = 1;
                for (auto d : g1->batch_axes)
                    B *= spec.ext[d];
                u64 M  = spec.ext[g1->m_axis];
                u64 K1 = spec.ext[g1->k_axis];
                u64 H  = spec.ext[g1->n_axis];
                u64 N2 = spec.ext[g2->n_axis];

                auto mid_lay = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, H, H, 0, 1, false,
                                            std::min<u64>(M, 64));
                if (M % 16 == 0 && K1 % 16 == 0 && H % 16 == 0 && N2 % 16 == 0
                    && mid_lay.layout_id && lay::is_swizzle(*mid_lay.layout_id)) {
                    for (u64 BM : tile_candidates_aligned(M, 16, {32, 64})) {
                        for (u64 BN2 : tile_candidates_aligned(N2, 16, {32, 64, 128})) {
                            auto b2_lay = unify_layout(target, std::nullopt, mma->in_contracts[1], false, true, N2,
                                                       BN2, 0, 1, false, std::min<u64>(H, 32));
                            if (!b2_lay.layout_id || !lay::is_swizzle(*b2_lay.layout_id)) continue;
                            u64 recompute = ceil_div_u64(N2, BN2);
                            if (recompute > 4) continue;
                            for (u64 BK1 : tile_candidates_aligned(K1, 16, {16, 32})) {
                                auto a1_lay = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, K1,
                                                           BK1, 0, 1, false, BM);
                                if (!a1_lay.layout_id || !lay::is_swizzle(*a1_lay.layout_id)) continue;
                                u64 BK2 = (H >= 32 && H % 32 == 0) ? 32 : 16;
                                u64 WM  = (BM >= 64) ? 32 : 16;
                                u64 WN1 = (H >= 64) ? 32 : 16;
                                u64 WN2 = (BN2 >= 64) ? 32 : 16;
                                u64 nt1 = 0, nt2 = 0;
                                if (!can_mma_tile(*mma, target, BM, H, BK1, WM, WN1, nt1)) continue;
                                if (!can_mma_tile(*mma, target, BM, BN2, BK2, WM, WN2, nt2)) continue;
                                if (nt1 != nt2 || nt1 > 256) continue;
                                if (opts.gpu_threads > 0 && nt1 != opts.gpu_threads) continue;
                                u64 st1 = (K1 / BK1 >= 2) ? 2 : 1;
                                u64 st2 = (H / BK2 >= 2) ? 2 : 1;
                                if (!check_async_ring_preflight(st1, K1 / BK1)) continue;
                                if (!check_async_ring_preflight(st2, H / BK2)) continue;

                                u64 pipe_smem = std::max(st1 * (BM * BK1 + BK1 * H) * 2, st2 * (BK2 * BN2) * 2);
                                u64 mid_smem  = BM * H * 2;
                                u64 smem_est  = mid_smem + pipe_smem;
                                u64 regs_est  = std::max(WM * WN1, WM * WN2) / 32 + 44;

                                // Solve joint SMEM-vs-GlobalSplit layout under hardware ResourceBudget.
                                port::LayoutGraph lg;
                                {
                                    port::LayoutNode pipe_node;
                                    pipe_node.id   = 0;
                                    pipe_node.name = "weights_pipe";
                                    pipe_node.candidates.push_back(port::LayoutCandidate{
                                        "swz_pipe",
                                        a1_lay.layout_term.value_or(port::LayoutTerm::row_major(port::Space::Shared, 0, 0, BM, BK1, 2)),
                                        /*node_cost=*/0, /*regs=*/regs_est, /*smem=*/pipe_smem, /*repl=*/1});
                                    pipe_node.pinned_candidate = 0;
                                    lg.nodes.push_back(std::move(pipe_node));

                                    port::LayoutNode mid_node;
                                    mid_node.id   = 1;
                                    mid_node.name = "hidden_H";
                                    mid_node.candidates.push_back(port::LayoutCandidate{
                                        "swz_smem",
                                        mid_lay.layout_term.value_or(port::LayoutTerm::row_major(port::Space::Shared, 0, 0, BM, H, 2)),
                                        /*node_cost=*/4, /*regs=*/regs_est, /*smem=*/mid_smem, /*repl=*/1});
                                    mid_node.candidates.push_back(port::LayoutCandidate{
                                        "global_split",
                                        port::LayoutTerm::row_major(port::Space::Global, 0, 0, BM, H, 2),
                                        /*node_cost=*/256, /*regs=*/regs_est, /*smem=*/0, /*repl=*/1});
                                    lg.nodes.push_back(std::move(mid_node));
                                    // `weights_pipe` and `hidden_H` are distinct logical values sharing CTA SMEM
                                    // budget (co-occupancy), NOT a value-copy transfer edge.
                                }
                                port::ResourceBudget budget{target.max_regs_per_thread, target.max_smem_bytes, 4};
                                ++g_lp_stats.graph_solves;
                                auto solved = port::solve_layout_graph(lg, budget);
                                if (!solved.has_value() || !solved->chosen.contains(1) || solved->chosen.at(1) != 0) {
                                    ++g_lp_stats.graph_solve_pruned;
                                    continue;
                                }

                                u64 bc_conflict = combine_bank_conflicts(
                                    {a1_lay.smem_bank_conflicts, mid_lay.smem_bank_conflicts, b2_lay.smem_bank_conflicts});

                                std::vector<NodeP> p1_pipe;
                                p1_pipe.push_back(mk_keep({g1->a_v}, target.shared_mem, a1_lay.layout_id,
                                                          mk_fill_node(spec, target, g1->a_v, a1_lay.copy_atom_id)));
                                p1_pipe.push_back(mk_keep({g1->b_v}, target.shared_mem, mid_lay.layout_id,
                                                          mk_fill_node(spec, target, g1->b_v, mid_lay.copy_atom_id)));
                                p1_pipe.push_back(mk_mma_warp(target, *mma, g1->v, g1->m_axis, g1->n_axis, g1->k_axis,
                                                              WM, WN1));

                                std::vector<NodeP> g1_body;
                                g1_body.push_back(mk_carry({g1->v}, target.reg_mem, g1->k_axis));
                                g1_body.push_back((K1 / BK1 >= 2)
                                                      ? mk_pipeline(g1->k_axis, BK1, 2, std::move(p1_pipe))
                                                      : mk_over_seq({Tile{g1->k_axis, lit_sz(BK1)}},
                                                                    mk_block(std::move(p1_pipe))));
                                if (!mid_chain.empty()) g1_body.push_back(mk_atom(ATOM_SCALAR, g2->a_v));
                                auto keep_mid
                                    = mk_keep({g2->a_v}, target.shared_mem, mid_lay.layout_id, mk_block(std::move(g1_body)));

                                std::vector<NodeP> p2_pipe;
                                p2_pipe.push_back(mk_keep({g2->b_v}, target.shared_mem, b2_lay.layout_id,
                                                          mk_fill_node(spec, target, g2->b_v, b2_lay.copy_atom_id)));
                                p2_pipe.push_back(mk_mma_warp(target, *mma, g2->v, g2->m_axis, g2->n_axis, g2->k_axis,
                                                              WM, WN2));

                                std::vector<NodeP> body;
                                body.push_back(std::move(keep_mid));
                                body.push_back(mk_carry({g2->v}, target.reg_mem, g2->k_axis));
                                body.push_back((H / BK2 >= 2)
                                                   ? mk_pipeline(g2->k_axis, BK2, 2, std::move(p2_pipe))
                                                   : mk_over_seq({Tile{g2->k_axis, lit_sz(BK2)}},
                                                                 mk_block(std::move(p2_pipe))));
                                if (!epi_chain.empty()) body.push_back(mk_atom(ATOM_SCALAR, out_v));

                                std::vector<Tile> cta_tiles;
                                for (auto d : g1->batch_axes)
                                    cta_tiles.push_back(Tile{d, lit_sz(1)});
                                cta_tiles.push_back(Tile{g1->m_axis, lit_sz(BM)});
                                cta_tiles.push_back(Tile{g2->n_axis, lit_sz(BN2)});

                                u64 grid     = B * ceil_div_u64(M, BM) * ceil_div_u64(N2, BN2);
                                double hbm_b = double(B * (recompute * M * K1 + K1 * H + H * N2 + M * N2)) * 2.0;

                                GpuStageMetrics gm;
                                gm.matrix_flops        = double(recompute) * 2.0 * double(B * M * K1 * H)
                                                       + 2.0 * double(B * M * H * N2);
                                gm.ideal_hbm_bytes     = double(B * (M * K1 + K1 * H + H * N2 + M * N2)) * 2.0;
                                gm.cta_logical_bytes   = hbm_b;
                                gm.cta_phys_bytes      = hbm_b;
                                gm.working_set_bytes   = double(B * (K1 * H + H * N2)) * 2.0;
                                gm.smem_bytes          = smem_est;
                                gm.regs_per_thr        = regs_est;
                                gm.nt                  = nt1;
                                gm.grid_ctas           = grid;
                                gm.warps_per_cta       = nt1 / target.warp_size;
                                gm.k_steps             = K1 / BK1 + H / BK2;
                                gm.pipe_stages         = 2;
                                gm.mma_tile_n          = 16;
                                gm.warp_m              = WM;
                                gm.warp_n              = WN2;
                                gm.elem_bytes          = 2;
                                gm.smem_bank_conflicts = double(bc_conflict);

                                TargetCandidate cand;
                                cand.sched               = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                                       mk_block(std::move(body)));
                                cand.cost                = evaluate_gpu_stage(target, gm);
                                cand.metrics             = gm;
                                cand.nt                  = nt1;
                                cand.smem_bytes          = smem_est;
                                cand.smem_bank_conflicts = bc_conflict;
                                cand.bucket_key          = make_bucket(1, mma->id, false, smem_est);
                                out.push_back(std::move(cand));
                            }
                        }
                    }
                }
            }
        }
    }

    // Case 1b: the same chain with the hidden block handed over in registers (the `G6` same-warp case).
    // The CTA streams over the hidden axis `h`: one warp accumulates a whole `WM x BH` block of `H`, which is
    // the `A` fragment of the second contraction, so no lane needs another warp's registers.
    // This is the structure of the register-resident FA2 path without the lift.
    if (g1 && g2 && g1->batch_axes == g2->batch_axes && g1->m_axis == g2->m_axis && g1->n_axis == g2->k_axis
        && spec.vals[g1->a_v].input && spec.vals[g1->b_v].input && spec.vals[g2->b_v].input && opts.gpu_f16
        && !g1->b_transposed && !g2->b_transposed) {
        auto deps_a2 = topo_deps(spec, {g2->a_v});
        bool ok      = std::ranges::find(deps_a2, g1->v) != deps_a2.end();
        std::vector<size_t> mid_chain, epi_chain;
        for (size_t v : deps_a2) {
            if (spec.vals[v].input || v == g1->v) continue;
            if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[g1->v].dims) ok = false;
            mid_chain.push_back(v);
        }
        size_t out_v  = spec.outs[0];
        auto deps_out = topo_deps(spec, {out_v});
        if (std::ranges::find(deps_out, g2->v) == deps_out.end()) ok = false;
        for (size_t v : deps_out) {
            if (spec.vals[v].input || v == g1->v || v == g2->v) continue;
            if (std::ranges::find(mid_chain, v) != mid_chain.end()) continue;
            if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[g2->v].dims) ok = false;
            epi_chain.push_back(v);
        }
        const AtomSpec* mma = nullptr;
        for (const auto* a : target.atoms_of(AtomKind::Mma))
            if (a->tile_shape == std::vector<Int>{16, 16, 16} && a->in_contracts.size() >= 2
                && a->in_contracts[0].space == OperandContract::Placement::RegOrShared)
                mma = a;
        u64 B = 1;
        if (g1)
            for (auto d : g1->batch_axes)
                B *= spec.ext[d];
        u64 M  = spec.ext[g1->m_axis];
        u64 K1 = spec.ext[g1->k_axis];
        u64 H  = spec.ext[g1->n_axis];
        u64 N2 = spec.ext[g2->n_axis];
        if (ok && mma && mid_chain.size() <= 1 && M % 16 == 0 && K1 % 16 == 0 && H % 16 == 0 && N2 % 16 == 0) {
            auto h_to_a = unify_layout(target, mma->out_frag, mma->in_contracts[0], true, true, H, H, 0, 1);
            auto x_lay  = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, K1, K1, 0, 1, false,
                                       std::min<u64>(M, 64));
            auto w2_lay = unify_layout(target, std::nullopt, mma->in_contracts[1], false, true, N2, N2, 0, 1, false,
                                       std::min<u64>(H, 64));
            if (h_to_a.space == HandoffSpace::RegFrag
                && x_lay.layout_id && lay::is_swizzle(*x_lay.layout_id)
                && w2_lay.layout_id && lay::is_swizzle(*w2_lay.layout_id)) {
                const u64 wm_list[] = {16, 32};
                for (u64 BR : tile_candidates_aligned(M, 16, {32, 64, 128}))
                    for (u64 BH : tile_candidates_aligned(H, 16, {16, 32, 64})) {
                        auto w1_lay = unify_layout(target, std::nullopt, mma->in_contracts[1], false, true, H, BH, 0,
                                                   1, false, K1);
                        if (!w1_lay.layout_id || !lay::is_swizzle(*w1_lay.layout_id)) continue;
                        for (u64 WM : wm_list) {
                            if (BR % WM != 0) continue;
                            u64 warps = BR / WM;
                            u64 nt    = warps * target.warp_size;
                            if (nt < 64 || nt > 256) continue;
                            if (opts.gpu_threads > 0 && nt != opts.gpu_threads) continue;
                            u64 stages   = (H / BH >= 2) ? 2 : 1;
                            if (!check_async_ring_preflight(stages, H / BH)) continue;
                            u64 smem_est = (BR * K1 + stages * (K1 * BH + BH * N2)) * 2;
                            u64 regs_est = (WM * N2) / 32 + (WM * BH) / 32 + 44;

                            // Solve G6 RegFrag vs SMEM vs GlobalSplit under ResourceBudget.
                            port::LayoutGraph lg;
                            {
                                port::LayoutNode g1_out;
                                g1_out.id   = 0;
                                g1_out.name = "g1_out_frag";
                                g1_out.candidates.push_back(port::LayoutCandidate{
                                    "mma_frag",
                                    port::LayoutTerm::mma_frag(0, 0, 0, 0, 0, 2),
                                    /*node_cost=*/0, /*regs=*/regs_est, /*smem=*/smem_est, /*repl=*/1});
                                g1_out.pinned_candidate = 0;
                                lg.nodes.push_back(std::move(g1_out));

                                port::LayoutNode g2_in;
                                g2_in.id   = 1;
                                g2_in.name = "g2_a_handoff";
                                g2_in.candidates.push_back(port::LayoutCandidate{
                                    "mma_frag",
                                    port::LayoutTerm::mma_frag(0, 0, 0, 0, 0, 2),
                                    /*node_cost=*/0, /*regs=*/regs_est, /*smem=*/0, /*repl=*/1});
                                g2_in.candidates.push_back(port::LayoutCandidate{
                                    "global_split",
                                    port::LayoutTerm::row_major(port::Space::Global, 0, 0, BR, BH, 2),
                                    /*node_cost=*/256, /*regs=*/regs_est, /*smem=*/0, /*repl=*/1});
                                lg.nodes.push_back(std::move(g2_in));
                                lg.edges.push_back(port::LayoutEdge{0, 1, /*scope_freq=*/ceil_div_u64(H, BH), std::nullopt});
                            }
                            port::ResourceBudget budget{target.max_regs_per_thread, target.max_smem_bytes, 4};
                            ++g_lp_stats.graph_solves;
                            auto solved = port::solve_layout_graph(lg, budget);
                            if (!solved.has_value() || !solved->chosen.contains(1) || solved->chosen.at(1) != 0) {
                                ++g_lp_stats.graph_solve_pruned;
                                continue;
                            }

                            u64 bc_conflict = combine_bank_conflicts(
                                {x_lay.smem_bank_conflicts, w1_lay.smem_bank_conflicts, w2_lay.smem_bank_conflicts});

                            std::vector<NodeP> pipe;
                            pipe.push_back(mk_keep({g1->b_v}, target.shared_mem, w1_lay.layout_id,
                                                   mk_fill_node(spec, target, g1->b_v, w1_lay.copy_atom_id)));
                            pipe.push_back(mk_keep({g2->b_v}, target.shared_mem, w2_lay.layout_id,
                                                   mk_fill_node(spec, target, g2->b_v, w2_lay.copy_atom_id)));
                            pipe.push_back(mk_carry({g1->v}, target.reg_mem, g1->k_axis));
                            pipe.push_back(
                                mk_mma_warp(target, *mma, g1->v, g1->m_axis, g1->n_axis, g1->k_axis, WM, BH, true));
                            if (!mid_chain.empty())
                                pipe.push_back(mk_keep({g2->a_v}, target.reg_mem, std::nullopt,
                                                       mk_atom(ATOM_SCALAR, g2->a_v)));
                            pipe.push_back(
                                mk_mma_warp(target, *mma, g2->v, g2->m_axis, g2->n_axis, g2->k_axis, WM, N2, true));

                            std::vector<NodeP> cta_body;
                            cta_body.push_back(mk_keep({g1->a_v}, target.shared_mem, x_lay.layout_id,
                                                       mk_fill_node(spec, target, g1->a_v, x_lay.copy_atom_id)));
                            cta_body.push_back(mk_carry({g2->v}, target.reg_mem, g2->k_axis));
                            cta_body.push_back(stages >= 2 ? mk_pipeline(g2->k_axis, BH, stages, std::move(pipe))
                                                           : mk_over_seq({Tile{g2->k_axis, lit_sz(BH)}},
                                                                         mk_block(std::move(pipe))));
                            if (!epi_chain.empty()) cta_body.push_back(mk_atom(ATOM_SCALAR, out_v));

                            std::vector<Tile> cta_tiles;
                            for (auto d : g1->batch_axes)
                                cta_tiles.push_back(Tile{d, lit_sz(1)});
                            cta_tiles.push_back(Tile{g1->m_axis, lit_sz(BR)});

                            u64 grid       = B * ceil_div_u64(M, BR);
                            double m_tiles = double(ceil_div_u64(M, BR));
                            double io_b    = double(B * M * (K1 + N2)) * 2.0;
                            double w_b     = double(B) * m_tiles * double(K1 * H + H * N2) * 2.0;

                            GpuStageMetrics gm;
                            gm.matrix_flops        = 2.0 * double(B * M * H) * double(K1 + N2);
                            gm.ideal_hbm_bytes     = io_b + double(B * (K1 * H + H * N2)) * 2.0;
                            gm.cta_logical_bytes   = io_b + w_b;
                            gm.cta_phys_bytes      = gm.cta_logical_bytes;
                            gm.working_set_bytes   = double(B * (K1 * H + H * N2)) * 2.0;
                            gm.smem_bytes          = smem_est;
                            gm.regs_per_thr        = regs_est;
                            gm.nt                  = nt;
                            gm.grid_ctas           = grid;
                            gm.warps_per_cta       = warps;
                            gm.k_steps             = ceil_div_u64(H, BH);
                            gm.pipe_stages         = stages;
                            gm.mma_tile_n          = 16;
                            gm.warp_m              = WM;
                            gm.warp_n              = BH;
                            gm.elem_bytes          = 2;
                            gm.smem_bank_conflicts = double(bc_conflict);

                            TargetCandidate cand;
                            cand.sched               = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                                   mk_block(std::move(cta_body)));
                            cand.cost                = evaluate_gpu_stage(target, gm);
                            cand.metrics             = gm;
                            cand.nt                  = nt;
                            cand.smem_bytes          = smem_est;
                            cand.smem_bank_conflicts = bc_conflict;
                            cand.bucket_key          = make_bucket(1, mma->id, true, smem_est);
                            out.push_back(std::move(cand));
                        }
                    }
            }
        }
    }

    // Case 2: Spatial Stencil/Reduction1 -> [act] -> Channel Contraction2 (e.g. DWConv->PWConv, supports non-divisible H/W!).
    const auto& dv = spec.vals[r1];
    const auto& pv = spec.vals[r2];
    if (pv.red.size() != 1 || pv.comb != COMB_SUM || pv.op != OP_MUL || pv.reads.size() != 2 || dv.dims.size() < 2
        || pv.dims.size() != dv.dims.size())
        return;
    size_t c_axis = pv.red[0];
    size_t n_axis = pv.dims.back();
    if (dv.dims.back() != c_axis) return;
    std::vector<size_t> spatial(dv.dims.begin(), dv.dims.end() - 1);
    for (size_t i = 0; i < spatial.size(); ++i)
        if (pv.dims[i] != spatial[i]) return;
    if (spatial.size() < 2) return;

    auto deps_set = [&](size_t root) {
        auto d = topo_deps(spec, {root});
        return std::set<size_t>(d.begin(), d.end());
    };
    size_t mid_v = spec.vals.size();
    if (deps_set(pv.reads[0].v).contains(r1) && spec.vals[pv.reads[1].v].input)
        mid_v = pv.reads[0].v;
    else if (deps_set(pv.reads[1].v).contains(r1) && spec.vals[pv.reads[0].v].input)
        mid_v = pv.reads[1].v;
    else
        return;
    if (spec.vals[mid_v].dims != dv.dims) return;

    std::vector<size_t> mid_chain, epi_chain;
    for (size_t v : topo_deps(spec, {mid_v})) {
        if (spec.vals[v].input || v == r1) continue;
        if (!spec.vals[v].red.empty() || spec.vals[v].dims != dv.dims) return;
        mid_chain.push_back(v);
    }
    size_t out_v = spec.outs[0];
    if (!deps_set(out_v).contains(r2)) return;
    for (size_t v : topo_deps(spec, {out_v})) {
        if (spec.vals[v].input || v == r1 || v == r2) continue;
        if (std::ranges::find(mid_chain, v) != mid_chain.end()) continue;
        if (!spec.vals[v].red.empty() || spec.vals[v].dims != pv.dims) return;
        epi_chain.push_back(v);
    }
    for (const auto& r : dv.reads)
        if (!spec.vals[r.v].input) return;

    size_t h_ax = spatial[spatial.size() - 2];
    size_t w_ax = spatial.back();
    u64 H = spec.ext[h_ax], W = spec.ext[w_ax], C = spec.ext[c_axis], N = spec.ext[n_axis];
    u64 outer_prod = 1;
    for (size_t i = 0; i + 2 < spatial.size(); ++i)
        outer_prod *= spec.ext[spatial[i]];
    u64 elem_b = opts.gpu_f16 ? 2 : 4;
    u64 dw_k   = 1;
    for (auto rd : dv.red)
        dw_k *= spec.ext[rd];

    // Supports BOTH divisible and non-divisible H/W/N!
    for (u64 BH : {u64(1), u64(2), u64(4)}) {
        if (BH > H && BH > 1) continue;
        u64 bh = std::min(BH, H);
        for (u64 BW : {u64(4), u64(7), u64(8), u64(14), u64(16)}) {
            if (BW > align_up(W, 4) && BW > 4) continue;
            u64 bw       = std::min(BW, W);
            u64 smem_est = bh * bw * C * elem_b;
            if (smem_est > target.max_smem_bytes || bh * bw * C > target.max_cta_threads) continue;

            for (u64 TW : {u64(1), u64(2), u64(4)}) {
                if (bw % TW != 0 && TW > 1) continue;
                for (u64 TN : {u64(1), u64(2), u64(4)}) {
                    if (N % TN != 0 && TN > 1) continue;
                    u64 cons_nt = bh * ceil_div_u64(bw, TW) * ceil_div_u64(N, TN);
                    if (cons_nt < target.warp_size || cons_nt > 256 || cons_nt % target.warp_size != 0) continue;
                    if (opts.gpu_threads > 0 && cons_nt != opts.gpu_threads) continue;

                    std::vector<Tile> cta_tiles;
                    for (size_t i = 0; i + 2 < spatial.size(); ++i)
                        cta_tiles.push_back(Tile{spatial[i], lit_sz(1)});
                    cta_tiles.push_back(Tile{h_ax, lit_sz(bh)});
                    cta_tiles.push_back(Tile{w_ax, lit_sz(bw)});

                    std::vector<NodeP> prod_body;
                    prod_body.push_back(mk_carry({r1}, target.reg_mem, dv.red[0]));
                    prod_body.push_back(mk_atom(ATOM_SCALAR, r1));
                    for (size_t mv : mid_chain)
                        prod_body.push_back(mk_atom(ATOM_SCALAR, mv));
                    auto keep_mid = mk_keep({mid_v}, target.shared_mem, std::nullopt,
                                            mk_lane_over(target,
                                                         {Tile{h_ax, lit_sz(1)}, Tile{w_ax, lit_sz(1)},
                                                          Tile{c_axis, lit_sz(1)}},
                                                         mk_block(std::move(prod_body))));

                    std::vector<NodeP> cons_body;
                    cons_body.push_back(mk_carry({r2}, target.reg_mem, c_axis));
                    cons_body.push_back(mk_pass(r2, c_axis, 1, ATOM_SCALAR));
                    for (size_t ev : epi_chain)
                        cons_body.push_back(mk_atom(ATOM_SCALAR, ev));
                    auto cons_lane = mk_lane_over(target,
                                                  {Tile{h_ax, lit_sz(1)}, Tile{w_ax, lit_sz(TW)}, Tile{n_axis, lit_sz(TN)}},
                                                  mk_block(std::move(cons_body)));

                    u64 grid             = outer_prod * ceil_div_u64(H, bh) * ceil_div_u64(W, bw);
                    double total_spatial = double(outer_prod * H * W);
                    double halo_factor   = (double(bh + 2) * double(bw + 2)) / double(bh * bw);
                    double ideal_b       = (total_spatial * double(C + N) + double(dw_k * C + C * N)) * double(elem_b);
                    double cta_b = (total_spatial * (double(C) * halo_factor + double(N)) + double(dw_k * C + C * N))
                                 * double(elem_b);

                    GpuStageMetrics gm;
                    gm.scalar_flops      = 2.0 * total_spatial * double(dw_k * C + C * N);
                    gm.ideal_hbm_bytes   = ideal_b;
                    gm.cta_logical_bytes = cta_b;
                    gm.cta_phys_bytes    = cta_b * (TN > 2 ? 1.15 : 1.0);
                    gm.working_set_bytes = total_spatial * double(C * elem_b);
                    gm.smem_bytes        = smem_est;
                    gm.regs_per_thr      = TW * TN * 2 + 24;
                    gm.nt                = cons_nt;
                    gm.grid_ctas         = grid;
                    gm.warps_per_cta     = cons_nt / target.warp_size;
                    gm.reg_tile_m        = TW;
                    gm.reg_tile_n        = TN;
                    gm.elem_bytes        = elem_b;

                    TargetCandidate cand;
                    cand.sched = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                             mk_block_of(std::move(keep_mid), std::move(cons_lane)));
                    cand.cost       = evaluate_gpu_stage(target, gm);
                    cand.metrics = gm;
                    cand.nt         = cons_nt;
                    cand.smem_bytes = smem_est;
                    cand.bucket_key = make_bucket(1, ATOM_SCALAR, false, smem_est);
                    out.push_back(std::move(cand));
                }
            }
        }
    }
}

// Generalized L-hop GPU contraction chain (L >= 3, e.g., 3-layer NeRF MLP: GEMM1 -> act -> GEMM2 -> act -> GEMM3).
// Driven by M3 `port::solve_layout_graph` under hardware `ResourceBudget`: fuses into 1 GPU stage when hidden
// dimensions fit on-chip in swizzled SMEM, and prunes cleanly to Layer-1 multi-stage split when oversized.
void map_gpu_multi_hop_contraction_chain(const Spec& spec,
                                         const Options& opts,
                                         const TargetSpec& target,
                                         const std::vector<size_t>& reds,
                                         std::vector<TargetCandidate>& out) {
    const size_t L = reds.size();
    if (L < 3 || spec.outs.size() != 1 || !opts.gpu_f16) return;

    std::vector<ContractionRole> gs;
    gs.reserve(L);
    for (size_t r : reds) {
        auto g = classify_contraction(spec, r);
        if (!g || g->b_transposed || !spec.vals[g->b_v].input) return;
        gs.push_back(*g);
    }
    if (!spec.vals[gs[0].a_v].input) return;
    for (size_t i = 1; i < L; ++i) {
        if (gs[i].batch_axes != gs[0].batch_axes || gs[i].m_axis != gs[0].m_axis) return;
        if (gs[i].k_axis != gs[i - 1].n_axis) return;
    }

    // Verify linear chain topology & collect intermediate pointwise chains and epilogue.
    std::set<size_t> all_claimed;
    for (const auto& g : gs)
        all_claimed.insert(g.v);

    std::vector<std::vector<size_t>> mid_chains(L - 1);
    for (size_t i = 0; i + 1 < L; ++i) {
        auto deps = topo_deps(spec, {gs[i + 1].a_v});
        if (std::ranges::find(deps, gs[i].v) == deps.end()) return;
        // Ensure no earlier reduction other than ancestors of gs[i].v leaks in, and intermediate nodes are pointwise.
        auto prev_deps = topo_deps(spec, {gs[i].v});
        std::set<size_t> prev_set(prev_deps.begin(), prev_deps.end());
        for (size_t v : deps) {
            if (spec.vals[v].input || prev_set.contains(v)) continue;
            if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[gs[i].v].dims) return;
            mid_chains[i].push_back(v);
            all_claimed.insert(v);
        }
    }

    size_t out_v = spec.outs[0];
    auto deps_out = topo_deps(spec, {out_v});
    if (std::ranges::find(deps_out, gs.back().v) == deps_out.end()) return;
    std::vector<size_t> epi_chain;
    for (size_t v : deps_out) {
        if (spec.vals[v].input || all_claimed.contains(v)) continue;
        if (!spec.vals[v].red.empty() || spec.vals[v].dims != spec.vals[gs.back().v].dims) return;
        epi_chain.push_back(v);
    }

    const AtomSpec* mma = nullptr;
    for (const auto* a : target.atoms_of(AtomKind::Mma))
        if (a->tile_shape == std::vector<Int>{16, 16, 16} && a->in_contracts.size() >= 2
            && a->in_contracts[1].space == OperandContract::Placement::Shared)
            mma = a;
    if (!mma) return;

    u64 B = 1;
    for (auto d : gs[0].batch_axes)
        B *= spec.ext[d];
    u64 M      = spec.ext[gs[0].m_axis];
    u64 K0     = spec.ext[gs[0].k_axis];
    u64 N_last = spec.ext[gs.back().n_axis];
    if (M % 16 != 0 || K0 % 16 != 0 || N_last % 16 != 0) return;

    std::vector<u64> Hs(L - 1);
    std::vector<LayoutDecision> mid_lays(L - 1);
    for (size_t i = 0; i + 1 < L; ++i) {
        Hs[i] = spec.ext[gs[i].n_axis];
        if (Hs[i] % 16 != 0) return;
        mid_lays[i] = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, Hs[i], Hs[i], 0, 1, false,
                                   std::min<u64>(M, 64));
        if (!mid_lays[i].layout_id || !lay::is_swizzle(*mid_lays[i].layout_id)) return;
    }

    bool emitted_any = false;
    for (u64 BM : tile_candidates_aligned(M, 16, {32, 64})) {
        for (u64 BN_last : tile_candidates_aligned(N_last, 16, {32, 64, 128})) {
            auto b_last_lay = unify_layout(target, std::nullopt, mma->in_contracts[1], false, true, N_last, BN_last, 0,
                                           1, false, std::min<u64>(Hs.back(), 32));
            if (!b_last_lay.layout_id || !lay::is_swizzle(*b_last_lay.layout_id)) continue;
            u64 recompute = ceil_div_u64(N_last, BN_last);
            if (recompute > 4) continue;

            for (u64 BK0 : tile_candidates_aligned(K0, 16, {16, 32})) {
                auto a0_lay = unify_layout(target, std::nullopt, mma->in_contracts[0], false, true, K0, BK0, 0, 1,
                                           false, BM);
                if (!a0_lay.layout_id || !lay::is_swizzle(*a0_lay.layout_id)) continue;

                u64 WM = (BM >= 64) ? 32 : 16;
                std::vector<u64> BKs(L), WNs(L), stages(L);
                BKs[0]    = BK0;
                stages[0] = (K0 / BK0 >= 2) ? 2 : 1;
                WNs[0]    = (Hs[0] >= 64) ? 32 : 16;

                u64 common_nt = 0;
                if (!can_mma_tile(*mma, target, BM, Hs[0], BKs[0], WM, WNs[0], common_nt)) continue;
                if (common_nt < 64 || common_nt > 256) continue;
                if (opts.gpu_threads > 0 && common_nt != opts.gpu_threads) continue;

                bool layers_ok = check_async_ring_preflight(stages[0], K0 / BKs[0]);
                for (size_t i = 1; i < L && layers_ok; ++i) {
                    u64 K_i    = Hs[i - 1];
                    u64 N_i    = (i + 1 < L) ? Hs[i] : BN_last;
                    BKs[i]     = (K_i >= 32 && K_i % 32 == 0) ? 32 : 16;
                    stages[i]  = (K_i / BKs[i] >= 2) ? 2 : 1;
                    WNs[i]     = (N_i >= 64) ? 32 : 16;
                    u64 nt_i   = 0;
                    if (!can_mma_tile(*mma, target, BM, N_i, BKs[i], WM, WNs[i], nt_i) || nt_i != common_nt) {
                        layers_ok = false;
                        break;
                    }
                    if (!check_async_ring_preflight(stages[i], K_i / BKs[i])) {
                        layers_ok = false;
                        break;
                    }
                }
                if (!layers_ok) continue;

                // Estimate exact peak live SMEM across sequential layers + per-thread register peak.
                u64 peak_pipe_smem = stages[0] * (BM * BKs[0] + BKs[0] * Hs[0]) * 2;
                u64 sum_mid_smem   = 0;
                u64 max_regs       = (WM * WNs[0]) / 32 + 44;
                for (size_t i = 0; i + 1 < L; ++i)
                    sum_mid_smem += BM * Hs[i] * 2;
                for (size_t i = 1; i < L; ++i) {
                    u64 N_i = (i + 1 < L) ? Hs[i] : BN_last;
                    peak_pipe_smem = std::max(peak_pipe_smem, stages[i] * (BKs[i] * N_i) * 2);
                    max_regs       = std::max(max_regs, (WM * WNs[i]) / 32 + 44);
                }
                u64 smem_est = sum_mid_smem + peak_pipe_smem;

                // Build multi-hop LayoutGraph & invoke M3 global solver under hardware ResourceBudget.
                port::LayoutGraph lg;
                {
                    port::LayoutNode pipe_node;
                    pipe_node.id   = 0;
                    pipe_node.name = "chain_weights_pipe";
                    pipe_node.candidates.push_back(port::LayoutCandidate{
                        "swz_pipe",
                        a0_lay.layout_term.value_or(port::LayoutTerm::row_major(port::Space::Shared, 0, 0, BM, BK0, 2)),
                        /*node_cost=*/0, /*regs=*/max_regs, /*smem=*/peak_pipe_smem, /*repl=*/1});
                    pipe_node.pinned_candidate = 0;
                    lg.nodes.push_back(std::move(pipe_node));

                    for (size_t i = 0; i + 1 < L; ++i) {
                        port::LayoutNode hnode;
                        hnode.id   = i + 1;
                        hnode.name = std::format("hidden_H{}", i);
                        hnode.candidates.push_back(port::LayoutCandidate{
                            "swz_smem",
                            mid_lays[i].layout_term.value_or(
                                port::LayoutTerm::row_major(port::Space::Shared, 0, 0, BM, Hs[i], 2)),
                            /*node_cost=*/4, /*regs=*/max_regs, /*smem=*/BM * Hs[i] * 2, /*repl=*/1});
                        hnode.candidates.push_back(port::LayoutCandidate{
                            "global_split",
                            port::LayoutTerm::row_major(port::Space::Global, 0, 0, BM, Hs[i], 2),
                            /*node_cost=*/256, /*regs=*/max_regs, /*smem=*/0, /*repl=*/1});
                        lg.nodes.push_back(std::move(hnode));
                        lg.edges.push_back(port::LayoutEdge{i, i + 1, /*scope_freq=*/recompute, std::nullopt});
                    }
                }

                port::ResourceBudget budget{target.max_regs_per_thread, target.max_smem_bytes, 4};
                ++g_lp_stats.graph_solves;
                auto solved = port::solve_layout_graph(lg, budget);
                bool all_on_chip = solved.has_value() && solved->chosen.size() == L;
                for (size_t i = 1; all_on_chip && i < L; ++i)
                    if (!solved->chosen.contains(i) || solved->chosen.at(i) != 0) all_on_chip = false;
                if (!all_on_chip) {
                    ++g_lp_stats.graph_solve_pruned;
                    continue;
                }

                u64 bc_conflict = std::max(a0_lay.smem_bank_conflicts, b_last_lay.smem_bank_conflicts);
                for (const auto& ml : mid_lays)
                    bc_conflict = std::max(bc_conflict, ml.smem_bank_conflicts);

                // Emit 1-stage fused L-hop schedule.
                std::vector<NodeP> body;
                for (size_t i = 0; i + 1 < L; ++i) {
                    std::vector<NodeP> pipe;
                    if (i == 0)
                        pipe.push_back(mk_keep({gs[0].a_v}, target.shared_mem, a0_lay.layout_id,
                                               mk_fill_node(spec, target, gs[0].a_v, a0_lay.copy_atom_id)));
                    pipe.push_back(mk_keep({gs[i].b_v}, target.shared_mem, mid_lays[i].layout_id,
                                           mk_fill_node(spec, target, gs[i].b_v, mid_lays[i].copy_atom_id)));
                    pipe.push_back(
                        mk_mma_warp(target, *mma, gs[i].v, gs[i].m_axis, gs[i].n_axis, gs[i].k_axis, WM, WNs[i]));

                    std::vector<NodeP> l_body;
                    l_body.push_back(mk_carry({gs[i].v}, target.reg_mem, gs[i].k_axis));
                    l_body.push_back((stages[i] >= 2)
                                         ? mk_pipeline(gs[i].k_axis, BKs[i], stages[i], std::move(pipe))
                                         : mk_over_seq({Tile{gs[i].k_axis, lit_sz(BKs[i])}},
                                                       mk_block(std::move(pipe))));
                    for (size_t mv : mid_chains[i])
                        l_body.push_back(mk_atom(ATOM_SCALAR, mv));
                    body.push_back(
                        mk_keep({gs[i + 1].a_v}, target.shared_mem, mid_lays[i].layout_id, mk_block(std::move(l_body))));
                }

                // Final layer L-1.
                {
                    const size_t last = L - 1;
                    std::vector<NodeP> pipe;
                    pipe.push_back(mk_keep({gs[last].b_v}, target.shared_mem, b_last_lay.layout_id,
                                           mk_fill_node(spec, target, gs[last].b_v, b_last_lay.copy_atom_id)));
                    pipe.push_back(mk_mma_warp(target, *mma, gs[last].v, gs[last].m_axis, gs[last].n_axis,
                                               gs[last].k_axis, WM, WNs[last]));
                    body.push_back(mk_carry({gs[last].v}, target.reg_mem, gs[last].k_axis));
                    body.push_back((stages[last] >= 2)
                                       ? mk_pipeline(gs[last].k_axis, BKs[last], stages[last], std::move(pipe))
                                       : mk_over_seq({Tile{gs[last].k_axis, lit_sz(BKs[last])}},
                                                     mk_block(std::move(pipe))));
                    for (size_t ev : epi_chain)
                        body.push_back(mk_atom(ATOM_SCALAR, ev));
                }

                std::vector<Tile> cta_tiles;
                for (auto d : gs[0].batch_axes)
                    cta_tiles.push_back(Tile{d, lit_sz(1)});
                cta_tiles.push_back(Tile{gs[0].m_axis, lit_sz(BM)});
                cta_tiles.push_back(Tile{gs.back().n_axis, lit_sz(BN_last)});

                u64 grid        = B * ceil_div_u64(M, BM) * ceil_div_u64(N_last, BN_last);
                double flops    = 0.0;
                double weight_b = 0.0;
                u64 total_k_steps = 0;
                for (size_t i = 0; i < L; ++i) {
                    u64 K_i = (i == 0) ? K0 : Hs[i - 1];
                    u64 N_i = (i + 1 < L) ? Hs[i] : N_last;
                    double mult = (i + 1 < L) ? double(recompute) : 1.0;
                    flops += mult * 2.0 * double(B * M * K_i * N_i);
                    weight_b += double(B * K_i * N_i) * 2.0;
                    total_k_steps += K_i / BKs[i];
                }
                double ideal_hbm = double(B * (M * K0 + M * N_last)) * 2.0 + weight_b;
                double cta_hbm   = double(B * (recompute * M * K0 + M * N_last)) * 2.0 + weight_b;

                GpuStageMetrics gm;
                gm.matrix_flops        = flops;
                gm.ideal_hbm_bytes     = ideal_hbm;
                gm.cta_logical_bytes   = cta_hbm;
                gm.cta_phys_bytes      = cta_hbm;
                gm.working_set_bytes   = weight_b;
                gm.smem_bytes          = smem_est;
                gm.regs_per_thr        = max_regs;
                gm.nt                  = common_nt;
                gm.grid_ctas           = grid;
                gm.warps_per_cta       = common_nt / target.warp_size;
                gm.k_steps             = total_k_steps;
                gm.pipe_stages         = 2;
                gm.mma_tile_n          = 16;
                gm.warp_m              = WM;
                gm.warp_n              = WNs.back();
                gm.elem_bytes          = 2;
                gm.smem_bank_conflicts = double(bc_conflict);

                TargetCandidate cand;
                cand.sched               = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                                                       mk_block(std::move(body)));
                cand.cost                = evaluate_gpu_stage(target, gm);
                cand.metrics             = gm;
                cand.nt                  = common_nt;
                cand.smem_bytes          = smem_est;
                cand.smem_bank_conflicts = bc_conflict;
                cand.bucket_key          = make_bucket(1, mma->id, false, smem_est);
                out.push_back(std::move(cand));
                emitted_any = true;
            }
        }
    }
    if (emitted_any) ++g_lp_stats.multi_hop_chains_fused;
}

void map_gpu_row_reduction(const Spec& spec,
                           const Options& opts,
                           const TargetSpec& target,
                           std::vector<TargetCandidate>& out) {
    std::set<size_t> red_axes;
    std::vector<size_t> reds;
    for (size_t v = 0; v < spec.vals.size(); ++v) {
        if (spec.vals[v].input || spec.vals[v].red.empty()) continue;
        if (spec.vals[v].red.size() != 1) return;
        // 2D matrix contractions are handled by the tiled contraction mapper, not 1D row-reduction.
        if (classify_contraction(spec, v)) return;
        red_axes.insert(spec.vals[v].red[0]);
        reds.push_back(v);
    }
    if (red_axes.size() != 1 || reds.empty()) return;
    size_t c_axis = *red_axes.begin();
    u64 C         = spec.ext[c_axis];

    const auto& out0 = spec.vals[spec.outs[0]];
    std::vector<size_t> row_axes;
    for (auto d : out0.dims)
        if (d != c_axis) row_axes.push_back(d);
    if (row_axes.empty()) return;

    u64 rows_total = 1;
    for (auto d : row_axes)
        rows_total *= spec.ext[d];
    size_t last_row = row_axes.back();
    u64 R           = spec.ext[last_row];

    auto users = build_users(spec);
    std::vector<size_t> shared_inputs;
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (spec.vals[v].input && users[v].size() >= 2 && has_axis(spec.vals[v].dims, c_axis)
            && has_axis(spec.vals[v].dims, last_row))
            shared_inputs.push_back(v);

    auto order              = topo_deps(spec, spec.outs);
    u64 elem_b              = opts.gpu_f16 ? 2 : 4;
    const AtomSpec* wred_32 = target.find_reduce_atom(32, /*from_frag=*/false);
    std::set<size_t> out_set(spec.outs.begin(), spec.outs.end());

    // Supports non-divisible R as well as divisible R!
    for (u64 BR : {u64(1), u64(2), u64(4), u64(8)}) {
        if (BR > R && BR > 1) continue;
        u64 br       = std::min(BR, R);
        u64 smem_est = shared_inputs.size() * br * C * elem_b;
        bool cache_x = !shared_inputs.empty() && smem_est <= std::max<u64>(target.l1_bytes, 32768);
        if (!cache_x) smem_est = 0;

        bool can_warp_red = opts.allow_split && wred_32 != nullptr && C % target.warp_size == 0;
        u64 nt = std::min<u64>(256, std::max<u64>(target.warp_size, br * std::min<u64>(C, target.warp_size)));
        if (nt % target.warp_size != 0) nt = align_up(nt, target.warp_size);
        if (opts.gpu_threads > 0) nt = opts.gpu_threads;

        std::vector<Tile> cta_tiles;
        for (size_t i = 0; i + 1 < row_axes.size(); ++i)
            cta_tiles.push_back(Tile{row_axes[i], lit_sz(1)});
        cta_tiles.push_back(Tile{last_row, lit_sz(br)});

        std::vector<NodeP> body;
        if (cache_x)
            for (size_t iv : shared_inputs)
                body.push_back(mk_keep({iv}, target.shared_mem, lay::Rows,
                                       mk_fill_node(spec, target, iv, ATOM_SCALAR)));

        for (size_t v : order) {
            const auto& val = spec.vals[v];
            if (val.input) continue;
            bool v_out = out_set.contains(v);
            if (!val.red.empty()) {
                NodeP red_node;
                if (can_warp_red && val.dims == row_axes) {
                    // `lower_collective_reduce` requires the Carry also when one chunk covers the row (`C == 32`).
                    auto chunk = mk_block_of(mk_carry({v}, target.reg_mem, c_axis),
                                             mk_over_seq({Tile{c_axis, lit_sz(target.warp_size)}},
                                                         mk_atom(wred_32->id, v)));
                    red_node = mk_warp_over(target, {Tile{last_row, lit_sz(1)}}, std::move(chunk));
                } else {
                    red_node = mk_lane_over(target, {Tile{last_row, lit_sz(1)}},
                                            mk_block_of(mk_carry({v}, target.reg_mem, c_axis),
                                                        mk_pass(v, c_axis, 1, ATOM_SCALAR)));
                }
                if (v_out)
                    body.push_back(std::move(red_node));
                else
                    body.push_back(mk_keep({v}, target.shared_mem, lay::Rows, std::move(red_node)));
            } else if (v_out) {
                std::vector<Tile> lt;
                if (has_axis(val.dims, last_row)) lt.push_back(Tile{last_row, lit_sz(1)});
                if (has_axis(val.dims, c_axis)) lt.push_back(Tile{c_axis, lit_sz(1)});
                if (lt.empty())
                    body.push_back(mk_atom(ATOM_SCALAR, v));
                else
                    body.push_back(mk_lane_over(target, std::move(lt), mk_atom(ATOM_SCALAR, v)));
            } else if (!users[v].empty() && has_axis(val.dims, last_row) && !has_axis(val.dims, c_axis)) {
                body.push_back(mk_keep({v}, target.shared_mem, lay::Rows,
                                       mk_lane_over(target, {Tile{last_row, lit_sz(1)}}, mk_atom(ATOM_SCALAR, v))));
            }
        }

        u64 grid     = ceil_div_u64(rows_total, br);
        double hbm_b = double(rows_total * C * elem_b) * (cache_x ? 2.0 : double(1 + reds.size()));

        GpuStageMetrics gm;
        gm.scalar_flops      = double(rows_total * C * (reds.size() + 2));
        gm.ideal_hbm_bytes   = double(rows_total * C * elem_b) * 2.0;
        gm.cta_logical_bytes = hbm_b;
        gm.cta_phys_bytes    = hbm_b;
        gm.working_set_bytes = double(rows_total * C * elem_b);
        gm.smem_bytes        = smem_est;
        gm.regs_per_thr      = 32;
        gm.nt                = nt;
        gm.grid_ctas         = grid;
        gm.warps_per_cta     = std::max<u64>(1, nt / target.warp_size);
        gm.elem_bytes        = elem_b;

        TargetCandidate cand;
        cand.sched      = mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads, mk_block(std::move(body)));
        cand.cost       = evaluate_gpu_stage(target, gm);
        cand.metrics = gm;
        cand.nt         = nt;
        cand.smem_bytes = smem_est;
        cand.bucket_key = make_bucket(1, can_warp_red ? wred_32->id : ATOM_SCALAR, false, smem_est);
        out.push_back(std::move(cand));
    }
}

void map_gpu_generic_fallback(const Spec& spec,
                              const Options& opts,
                              const TargetSpec& target,
                              std::vector<TargetCandidate>& out) {
    bool same_dims = true;
    const auto& d0 = spec.vals[spec.outs[0]].dims;
    for (size_t ov : spec.outs)
        if (spec.vals[ov].dims != d0) same_dims = false;

    auto make_stage_for = [&](const std::vector<size_t>& roots) -> NodeP {
        const auto& dims = spec.vals[roots[0]].dims;
        if (dims.empty()) {
            std::vector<NodeP> atoms;
            for (size_t r : roots)
                atoms.push_back(mk_atom(ATOM_SCALAR, r));
            return mk_block(std::move(atoms));
        }
        size_t inner = dims.back();
        u64 E        = spec.ext[inner];
        u64 tile_in  = std::max<u64>(1, std::min<u64>(E, opts.gpu_threads ? opts.gpu_threads : 128));
        if (E > tile_in) {
            for (u64 t : {u64(256), u64(128), u64(64), u64(32), u64(16), u64(8), u64(4), u64(2), u64(1)}) {
                if (opts.gpu_threads && t > opts.gpu_threads) continue;
                if (t <= E && E % t == 0) {
                    tile_in = t;
                    break;
                }
            }
        }
        std::vector<Tile> cta_tiles;
        for (size_t i = 0; i + 1 < dims.size(); ++i)
            cta_tiles.push_back(Tile{dims[i], lit_sz(1)});
        cta_tiles.push_back(Tile{inner, lit_sz(tile_in)});

        std::vector<NodeP> atoms;
        for (size_t r : roots) {
            const auto& val = spec.vals[r];
            if (!val.red.empty()) atoms.push_back(mk_carry({r}, target.reg_mem, val.red[0]));
            atoms.push_back(mk_atom(ATOM_SCALAR, r));
        }
        return mk_cta_over(target, std::move(cta_tiles), opts.gpu_threads,
                           mk_lane_over(target, {Tile{inner, lit_sz(1)}}, mk_block(std::move(atoms))));
    };

    std::vector<NodeP> stages;
    // Materialize any internal non-output reductions in topological order before final outputs
    // so the fallback is always valid for both `ir::verify` and `ir::replay`.
    auto live = reachable_from_outs(spec);
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (live[v] && !spec.vals[v].input && !spec.vals[v].red.empty() && !is_out(spec, v))
            stages.push_back(make_stage_for({v}));
    if (same_dims)
        stages.push_back(make_stage_for(spec.outs));
    else
        for (size_t ov : spec.outs)
            stages.push_back(make_stage_for({ov}));
    u64 num_stages = stages.size();

    // Estimate real physical sector bytes and scalar compute without artificial magic biases.
    u64 elem_b    = opts.gpu_f16 ? 2 : 4;
    auto full     = full_ranges(spec);
    double ops    = 0.0;
    double log_b  = 0.0;
    double phys_b = 0.0;
    u64 max_red_iters = 1;
    for (size_t v = 0; v < spec.vals.size(); ++v) {
        const auto& val = spec.vals[v];
        if (val.input) continue;
        u64 iters = 1;
        for (auto d : val.dims)
            iters *= spec.ext[d];
        u64 red_iters = 1;
        for (auto d : val.red) {
            iters *= spec.ext[d];
            red_iters *= spec.ext[d];
        }
        max_red_iters = std::max(max_red_iters, red_iters);
        ops += double(iters) * double(std::max<size_t>(1, val.reads.size()));
        for (const auto& acc : val.reads) {
            auto [lb, pb] = physical_access_bytes(spec, v, acc, full, elem_b, target.sector_bytes);
            // Without on-chip SMEM tiling, every `(dims, red)` iteration directly requests `acc` from memory.
            double amp = lb > 0 ? double(pb) / double(lb) : 1.0;
            double req = double(iters * elem_b);
            log_b += req;
            phys_b += req * amp;
        }
        if (is_out(spec, v)) {
            u64 sz = 1;
            for (auto d : val.dims)
                sz *= spec.ext[d];
            log_b += double(sz * elem_b);
            phys_b += double(sz * elem_b);
        }
    }

    u64 nt = opts.gpu_threads ? opts.gpu_threads : 128;
    GpuStageMetrics gm;
    gm.scalar_flops      = std::max(1.0, ops);
    gm.ideal_hbm_bytes   = std::max(1.0, log_b);
    gm.cta_logical_bytes = std::max(1.0, log_b);
    gm.cta_phys_bytes    = std::max(gm.cta_logical_bytes, phys_b);
    gm.working_set_bytes = log_b;
    gm.smem_bytes        = 0;
    gm.regs_per_thr      = 32;
    gm.nt                = nt;
    gm.grid_ctas         = std::max<u64>(1, ceil_div_u64(u64(std::max(1.0, ops / 128.0)), nt));
    gm.warps_per_cta     = std::max<u64>(1, nt / target.warp_size);
    gm.k_steps           = max_red_iters;
    gm.elem_bytes        = elem_b;

    TargetCandidate cand;
    cand.sched        = mk_block(std::move(stages));
    cand.cost         = evaluate_gpu_stage(target, gm);
    cand.metrics = gm;
    cand.cost.stages  = num_stages;
    cand.cost.est_ns += u64(std::llround(double(num_stages > 1 ? num_stages - 1 : 0) * target.launch_us * 1000.0));
    cand.nt           = nt;
    cand.smem_bytes   = 0;
    cand.bucket_key   = make_bucket(num_stages, ATOM_SCALAR, false, 0);
    out.push_back(std::move(cand));
}

// ===========================================================================
// CPU Mapping Rules (data-driven by TargetSpec: simd_lanes, num_vec_regs, L1/L2/L3).
// ===========================================================================

std::vector<std::pair<u64, u64>> cpu_reg_tiles(const TargetSpec& target, u64 M, u64 N) {
    std::vector<std::pair<u64, u64>> out;
    u64 W       = std::max<u64>(1, target.simd_lanes);
    u64 max_acc = target.num_vec_regs > 4 ? target.num_vec_regs - 4 : std::max<u64>(4, target.num_vec_regs);
    std::vector<u64> nrs;
    for (u64 mult : {2ULL, 1ULL, 3ULL}) {
        u64 nr = mult * W;
        if (nr <= 32 && (mult <= 2 || target.num_vec_regs >= 32)) nrs.push_back(nr);
    }
    if (N < W) nrs.push_back(std::max<u64>(1, N));
    for (u64 nr : nrs) {
        u64 nvecs = ceil_div_u64(nr, W);
        for (u64 mr : {6ULL, 8ULL, 4ULL, 12ULL, 2ULL, 1ULL}) {
            if (mr * nvecs > max_acc || mr * nvecs > 32) continue;
            if (mr > M && mr > 4) continue;
            if (nr > N * 2 && nr > W) continue;
            if (std::ranges::find(out, std::pair{mr, nr}) == out.end()) out.push_back({mr, nr});
        }
    }
    if (out.empty()) out.push_back({std::min<u64>(4, M), std::min<u64>(W, N)});
    return out;
}

std::vector<u64> cpu_kc_candidates(const TargetSpec& target, u64 K, u64 NR) {
    u64 l1_kc = (target.l1_bytes * 65 / 100) / (4 * std::max<u64>(1, NR));
    l1_kc     = std::max<u64>(32, (l1_kc / 32) * 32);
    std::vector<u64> out;
    auto add = [&](u64 kc) {
        kc = std::min(K, std::max<u64>(1, kc));
        if (std::ranges::find(out, kc) == out.end()) out.push_back(kc);
    };
    if (K <= 384) add(K);
    add(l1_kc);
    add(256);
    add(128);
    if (K > 512) add(512);
    return out;
}

NodeP mk_cpu_micro(size_t m, size_t n, u64 MR, u64 NR, NodeP body) {
    return mk_over_seq({{n, lit_sz(NR)}, {m, lit_sz(MR)}}, std::move(body));
}

NodeP wrap_seq_axes(const std::vector<size_t>& axes, NodeP body) {
    for (auto it = axes.rbegin(); it != axes.rend(); ++it)
        body = mk_over_seq({{*it, lit_sz(1)}}, std::move(body));
    return body;
}

void emit_cpu_epilogue(const TargetSpec& target, const EpilogueInfo& epi, std::vector<NodeP>& body) {
    for (auto kv : epi.keep_vals)
        body.push_back(mk_keep({kv}, target.shared_mem, std::nullopt, mk_atom(ATOM_STORE, kv)));
    for (auto rv : epi.roots)
        body.push_back(mk_atom(ATOM_STORE, rv));
}

/// Unified CPU contraction-group mapper: handles G >= 1 sibling contractions (GEMM, GeGLU G=2, QKV G=3, ...)
/// + optional pointwise epilogue OR row-reduction epilogue in one unified codepath!
void map_cpu_contraction_group(const Spec& spec,
                               const TargetSpec& target,
                               const std::vector<ContractionRole>& gemms,
                               const std::vector<bool>& live,
                               std::vector<TargetCandidate>& out) {
    if (gemms.empty()) return;
    for (const auto& g : gemms)
        if (!is_packable_operand(spec, g.a_v) || !is_packable_operand(spec, g.b_v)) return;

    std::vector<size_t> seeds;
    std::function<void(size_t)> add_pro = [&](size_t v) {
        if (spec.vals[v].input) return;
        seeds.push_back(v);
        for (const auto& a : spec.vals[v].reads)
            add_pro(a.v);
    };
    std::vector<size_t> unique_a, unique_b;
    std::map<size_t, size_t> a_m_pos_map, b_n_pos_map;
    for (const auto& g : gemms) {
        seeds.push_back(g.v);
        add_pro(g.a_v);
        add_pro(g.b_v);
        if (std::ranges::find(unique_a, g.a_v) == unique_a.end()) {
            unique_a.push_back(g.a_v);
            a_m_pos_map[g.a_v] = g.a_m_pos;
        }
        if (std::ranges::find(unique_b, g.b_v) == unique_b.end()) {
            unique_b.push_back(g.b_v);
            b_n_pos_map[g.b_v] = g.b_n_pos;
        }
    }

    const auto& g0 = gemms[0];
    EpilogueInfo epi;
    bool is_pure_or_epi = collect_pointwise_epilogue(spec, seeds, spec.vals[g0.v].dims, live, epi);

    // Check Contraction + Row-Reduction epilogue (e.g. mm_rowsum, mm_ln, mm_softmax) when G == 1.
    std::vector<size_t> row_epi_vals;
    bool is_row_red_epi = false;
    if (!is_pure_or_epi && gemms.size() == 1) {
        std::set<size_t> avail(seeds.begin(), seeds.end());
        for (size_t v = 0; v < spec.vals.size(); ++v)
            if (spec.vals[v].input) avail.insert(v);
        bool ok = true;
        for (size_t v = 0; v < spec.vals.size(); ++v) {
            if (!live[v] || avail.contains(v)) continue;
            const auto& val = spec.vals[v];
            for (const auto& a : val.reads) {
                std::vector<size_t> ax;
                if (!avail.contains(a.v) || !access_matches_axes(a, ax)) ok = false;
            }
            for (auto d : val.dims)
                if (!has_axis(spec.vals[g0.v].dims, d)) ok = false;
            for (auto d : val.red)
                if (d != g0.n_axis) ok = false;
            if (!ok) break;
            row_epi_vals.push_back(v);
            avail.insert(v);
        }
        if (ok && !row_epi_vals.empty()) {
            is_row_red_epi = true;
            for (size_t v = 0; v < spec.vals.size(); ++v)
                if (live[v] && !avail.contains(v)) is_row_red_epi = false;
        }
    }
    if (!is_pure_or_epi && !is_row_red_epi) return;

    u64 B_prod = 1;
    for (auto d : g0.batch_axes)
        B_prod *= spec.ext[d];
    u64 M       = spec.ext[g0.m_axis];
    u64 N       = spec.ext[g0.n_axis];
    u64 K       = spec.ext[g0.k_axis];
    u64 G       = gemms.size();
    bool has_epi = !epi.all_vals.empty();
    auto users   = build_users(spec);
    auto rtiles  = cpu_reg_tiles(target, M, N);

    // Branch 1: Contraction + Row-Reduction Epilogue (C kept in per-core L2, row reductions follow immediately).
    if (is_row_red_epi) {
        u64 C_row_bytes = N * 4;
        for (auto [MR, NR] : rtiles) {
            u64 max_mc = std::max<u64>(MR, (target.l2_bytes / 2) / std::max<u64>(1, C_row_bytes));
            max_mc     = std::max<u64>(MR, (max_mc / MR) * MR);
            std::vector<u64> mcs;
            for (u64 tmc : {MR * 4, MR * 8, MR * 12, max_mc}) {
                u64 mc = std::min(align_up(M, MR), std::max(MR, (tmc / MR) * MR));
                if (mc * C_row_bytes <= target.l2_bytes && std::ranges::find(mcs, mc) == mcs.end()) mcs.push_back(mc);
            }
            if (mcs.empty()) mcs.push_back(MR);
            for (u64 MC : mcs) {
                for (u64 KC : cpu_kc_candidates(target, K, NR)) {
                    bool pack_a = (M >= MR && K >= 8) || !spec.vals[g0.a_v].input;
                    bool pack_b = (N >= NR && K >= 8) || !spec.vals[g0.b_v].input;

                    std::vector<NodeP> par_body;
                    par_body.push_back(mk_carry({g0.v}, target.l2_mem, g0.k_axis));
                    {
                        std::vector<NodeP> k_body;
                        if (pack_b) {
                            auto lb = NR > 1 ? std::optional<u64>(lay::panel(g0.b_n_pos, NR)) : std::nullopt;
                            k_body.push_back(mk_keep({g0.b_v}, target.l2_mem, lb, mk_hole()));
                        }
                        if (pack_a) {
                            auto la = MR > 1 ? std::optional<u64>(lay::panel(g0.a_m_pos, MR)) : std::nullopt;
                            k_body.push_back(mk_keep({g0.a_v}, target.l2_mem, la, mk_hole()));
                        }
                        auto inner = mk_block_of(mk_carry({g0.v}, target.reg_mem, g0.k_axis),
                                                 mk_pass(g0.v, g0.k_axis, 1, ATOM_SCALAR));
                        k_body.push_back(mk_cpu_micro(g0.m_axis, g0.n_axis, MR, NR, std::move(inner)));
                        par_body.push_back(mk_over_seq({{g0.k_axis, lit_sz(KC)}}, mk_block(std::move(k_body))));
                    }
                    for (auto ev : row_epi_vals) {
                        const auto& eval = spec.vals[ev];
                        bool ev_out      = is_out(spec, ev);
                        if (!eval.red.empty()) {
                            auto step_n = mk_over_seq({{g0.n_axis, lit_sz(std::min<u64>(target.simd_lanes, N))}},
                                                      mk_atom(ATOM_STORE, ev));
                            if (ev_out)
                                par_body.push_back(
                                    mk_block_of(mk_carry({ev}, target.reg_mem, g0.n_axis), std::move(step_n)));
                            else
                                par_body.push_back(mk_keep({ev}, target.shared_mem, std::nullopt,
                                                           mk_block_of(mk_carry({ev}, target.reg_mem, g0.n_axis),
                                                                       std::move(step_n))));
                        } else if (ev_out) {
                            par_body.push_back(mk_over_seq({{g0.m_axis, lit_sz(1)}}, mk_atom(ATOM_STORE, ev)));
                        } else if (users[ev].size() >= 2) {
                            par_body.push_back(mk_keep({ev}, target.shared_mem, std::nullopt, mk_atom(ATOM_STORE, ev)));
                        }
                    }

                    std::vector<Tile> par_tiles;
                    for (auto bd : g0.batch_axes)
                        par_tiles.push_back({bd, lit_sz(1)});
                    par_tiles.push_back({g0.m_axis, lit_sz(MC)});
                    u64 tasks   = B_prod * ceil_div_u64(M, MC);
                    NodeP sched = (tasks > 1) ? mk_core_over(target, std::move(par_tiles), mk_block(std::move(par_body)))
                                              : mk_over_seq(std::move(par_tiles), mk_block(std::move(par_body)));

                    CpuStageMetrics cm;
                    cm.flops          = 2.0 * double(B_prod * M * N * K);
                    cm.epi_ops        = 4.0 * double(B_prod * M * N);
                    cm.dram_logical_b = double(B_prod * (M * K + K * N + M * N) * 4);
                    cm.dram_phys_b    = cm.dram_logical_b;
                    cm.pack_a_bytes   = pack_a ? double(B_prod * M * K * 4) : 0.0;
                    cm.pack_b_bytes   = pack_b ? double(B_prod * ceil_div_u64(M, MC) * K * N * 4) : 0.0;
                    cm.l1_work_bytes  = double(KC * NR * 4);
                    cm.l2_work_bytes  = double((MC * KC + MC * N + KC * N) * 4);
                    cm.scratch_cells  = MC * N + (pack_a ? MC * KC : 0) + (pack_b ? KC * N : 0);
                    cm.mr             = MR;
                    cm.nr             = NR;
                    cm.par_tasks      = tasks;
                    cm.barriers       = tasks > 1 ? 1 : 0;
                    cm.active_m       = M;
                    cm.active_n       = N;

                    TargetCandidate cand;
                    cand.sched      = std::move(sched);
                    cand.cost       = evaluate_cpu_stage(target, cm);
                    cand.bucket_key = make_bucket(1, ATOM_SCALAR, false, cm.scratch_cells * 4);
                    out.push_back(std::move(cand));
                }
            }
        }
        return;
    }

    // Branch 2: Unified G-way Contraction Group (G=1 GEMM, G=2 GeGLU, G=3 QKV, ...) + Optional Pointwise Epilogue.
    for (auto [MR, NR] : rtiles) {
        auto kcs = cpu_kc_candidates(target, K, NR);
        std::vector<u64> mcs;
        auto add_mc = [&](u64 raw) {
            u64 mc = std::min(align_up(M, MR), align_up(std::min(M, std::max(MR, raw)), MR));
            if (std::ranges::find(mcs, mc) == mcs.end()) mcs.push_back(mc);
        };
        for (u64 mult : {6ULL, 8ULL, 12ULL, 16ULL, 24ULL})
            add_mc(MR * mult);
        if (M / target.num_exec_units >= MR) add_mc(ceil_div_u64(M, target.num_exec_units));
        if (target.num_exec_units >= 4 && M / (target.num_exec_units / 2) >= MR)
            add_mc(ceil_div_u64(M, target.num_exec_units / 2));
        if (M <= 192) add_mc(M);

        std::vector<u64> ncs;
        auto add_nc = [&](u64 raw) {
            u64 nc = std::min(align_up(N, NR), align_up(std::min(N, std::max(NR, raw)), NR));
            if (std::ranges::find(ncs, nc) == ncs.end()) ncs.push_back(nc);
        };
        for (u64 mult : {4ULL, 8ULL, 16ULL, 32ULL})
            add_nc(NR * mult);
        if (N <= 512) add_nc(N);

        for (u64 KC : kcs) {
            for (u64 MC : mcs) {
                for (u64 NC : ncs) {
                    if (MC * KC * 4 + (has_epi ? G * MC * NC * 4 : 0) > target.l2_bytes * 2 && MC > MR * 4) continue;
                    bool pack_a = (M >= MR && N >= NR && K >= 8)
                               || std::ranges::any_of(unique_a, [&](size_t av) { return !spec.vals[av].input; });
                    bool pack_b = (M >= MR && N >= NR && K >= 8)
                               || std::ranges::any_of(unique_b, [&](size_t bv) { return !spec.vals[bv].input; });
                    u64 m_tiles = ceil_div_u64(M, MC);
                    u64 n_tiles = ceil_div_u64(N, NC);
                    u64 k_tiles = ceil_div_u64(K, KC);

                    // Structure A: 2D Parallel `(B..., m=MC, n=NC)` (works for ANY G >= 1 + fused epilogue).
                    if (!has_epi || G * MC * NC * 4 <= target.l2_bytes || K <= KC) {
                        u64 par_tasks = B_prod * m_tiles * n_tiles;
                        std::vector<NodeP> par_body;
                        u64 scratch_cells = 0;

                        if ((has_epi || G > 1) && K <= KC) {
                            // Single K-block: keep shared A & B panels in L2, fuse G contractions + epilogue in regs!
                            if (pack_a) {
                                for (size_t av : unique_a) {
                                    auto la = MR > 1 ? std::optional<u64>(lay::panel(a_m_pos_map[av], MR)) : std::nullopt;
                                    par_body.push_back(mk_keep({av}, target.l2_mem, la, mk_hole()));
                                    scratch_cells += MC * KC;
                                }
                            }
                            if (pack_b) {
                                for (size_t bv : unique_b) {
                                    auto lb = NR > 1 ? std::optional<u64>(lay::panel(b_n_pos_map[bv], NR)) : std::nullopt;
                                    par_body.push_back(mk_keep({bv}, target.l2_mem, lb, mk_hole()));
                                    scratch_cells += KC * NC;
                                }
                            }
                            std::vector<NodeP> micro_body;
                            for (const auto& g : gemms) {
                                micro_body.push_back(mk_carry({g.v}, target.reg_mem, g.k_axis));
                                micro_body.push_back(mk_pass(g.v, g.k_axis, 1, ATOM_SCALAR));
                            }
                            if (has_epi) emit_cpu_epilogue(target, epi, micro_body);
                            par_body.push_back(mk_cpu_micro(g0.m_axis, g0.n_axis, MR, NR, mk_block(std::move(micro_body))));
                        } else {
                            if (has_epi) {
                                for (const auto& g : gemms) {
                                    par_body.push_back(mk_carry({g.v}, target.l2_mem, g.k_axis));
                                    scratch_cells += MC * NC;
                                }
                            }
                            std::vector<NodeP> k_body;
                            // Pack shared A ONCE per K-block and reuse across all G contractions!
                            if (pack_a) {
                                for (size_t av : unique_a) {
                                    auto la = MR > 1 ? std::optional<u64>(lay::panel(a_m_pos_map[av], MR)) : std::nullopt;
                                    k_body.push_back(mk_keep({av}, target.l2_mem, la, mk_hole()));
                                    scratch_cells += MC * KC;
                                }
                            }
                            for (const auto& g : gemms) {
                                if (pack_b) {
                                    auto lb = NR > 1 ? std::optional<u64>(lay::panel(g.b_n_pos, NR)) : std::nullopt;
                                    k_body.push_back(mk_keep({g.b_v}, target.l2_mem, lb, mk_hole()));
                                }
                                auto mb = mk_block_of(mk_carry({g.v}, target.reg_mem, g.k_axis),
                                                      mk_pass(g.v, g.k_axis, 1, ATOM_SCALAR));
                                k_body.push_back(mk_cpu_micro(g.m_axis, g.n_axis, MR, NR, std::move(mb)));
                            }
                            if (pack_b) scratch_cells += KC * NC;
                            par_body.push_back(mk_over_seq({{g0.k_axis, lit_sz(KC)}}, mk_block(std::move(k_body))));
                            if (has_epi) {
                                std::vector<NodeP> eb;
                                emit_cpu_epilogue(target, epi, eb);
                                par_body.push_back(mk_cpu_micro(g0.m_axis, g0.n_axis, MR, NR, mk_block(std::move(eb))));
                            }
                        }

                        std::vector<Tile> par_tiles;
                        for (auto bd : g0.batch_axes)
                            par_tiles.push_back({bd, lit_sz(1)});
                        par_tiles.push_back({g0.m_axis, lit_sz(MC)});
                        par_tiles.push_back({g0.n_axis, lit_sz(NC)});
                        bool do_par = par_tasks > 1 && B_prod * M * N * K >= 8192;
                        NodeP sched = do_par ? mk_core_over(target, std::move(par_tiles), mk_block(std::move(par_body)))
                                             : mk_over_seq(std::move(par_tiles), mk_block(std::move(par_body)));

                        CpuStageMetrics cm;
                        cm.flops               = double(G) * 2.0 * double(B_prod * M * N * K);
                        cm.epi_ops             = has_epi ? double(B_prod * M * N) * (epi.has_transcend ? 8.0 : 1.0) : 0.0;
                        cm.dram_logical_b      = double(B_prod * (unique_a.size() * M * K + unique_b.size() * K * N
                                                                  + spec.outs.size() * M * N)
                                                        * 4);
                        cm.dram_phys_b         = cm.dram_logical_b;
                        cm.pack_a_bytes        = pack_a ? double(unique_a.size() * B_prod * n_tiles * M * K * 4) : 0.0;
                        cm.pack_b_bytes        = pack_b ? double(unique_b.size() * B_prod * m_tiles * K * N * 4) : 0.0;
                        cm.pack_b_parallel     = true;
                        cm.l1_work_bytes       = double(KC * NR * 4);
                        cm.l2_work_bytes       = double(scratch_cells * 4);
                        cm.scratch_cells       = scratch_cells;
                        cm.mr                  = MR;
                        cm.nr                  = NR;
                        cm.par_tasks           = do_par ? par_tasks : 1;
                        cm.barriers            = do_par ? 1 : 0;
                        cm.active_m            = M;
                        cm.active_n            = N;
                        cm.unpacked_a_conflict = !pack_a && K >= 64 && (K % 64 == 0);
                        cm.unpacked_b_conflict = !pack_b && N >= 64 && (N % 64 == 0);

                        TargetCandidate cand;
                        cand.sched      = std::move(sched);
                        cand.cost       = evaluate_cpu_stage(target, cm);
                        cand.bucket_key = make_bucket(1, ATOM_SCALAR, false, scratch_cells * 4);
                        out.push_back(std::move(cand));
                    }

                    // Structure B: Classic BLIS (L3 B-pack + par M) for pure single GEMM when M saturates cores.
                    if (G == 1 && !has_epi && B_prod * m_tiles >= std::min<u64>(target.num_exec_units, 4)) {
                        std::vector<NodeP> m_body;
                        if (pack_a) {
                            auto la = MR > 1 ? std::optional<u64>(lay::panel(g0.a_m_pos, MR)) : std::nullopt;
                            m_body.push_back(mk_keep({g0.a_v}, target.l2_mem, la, mk_hole()));
                        }
                        auto mb = mk_block_of(mk_carry({g0.v}, target.reg_mem, g0.k_axis),
                                              mk_pass(g0.v, g0.k_axis, 1, ATOM_SCALAR));
                        m_body.push_back(mk_cpu_micro(g0.m_axis, g0.n_axis, MR, NR, std::move(mb)));

                        bool do_par_m = B_prod * M * N * K >= 16384 && m_tiles > 1;
                        NodeP over_m  = do_par_m
                                          ? mk_core_over(target, {{g0.m_axis, lit_sz(MC)}}, mk_block(std::move(m_body)))
                                          : mk_over_seq({{g0.m_axis, lit_sz(MC)}}, mk_block(std::move(m_body)));
                        std::vector<NodeP> k_body;
                        if (pack_b) {
                            auto lb = NR > 1 ? std::optional<u64>(lay::panel(g0.b_n_pos, NR)) : std::nullopt;
                            k_body.push_back(mk_keep({g0.b_v}, target.l3_mem, lb, mk_hole()));
                        }
                        k_body.push_back(std::move(over_m));
                        NodeP over_n = mk_over_seq({{g0.n_axis, lit_sz(NC)}},
                                                   mk_over_seq({{g0.k_axis, lit_sz(KC)}}, mk_block(std::move(k_body))));
                        NodeP sched  = g0.batch_axes.empty()
                                         ? std::move(over_n)
                                         : (B_prod > 1 ? mk_core_over(target,
                                                                      [&] {
                                                                          std::vector<Tile> bt;
                                                                          for (auto d : g0.batch_axes)
                                                                              bt.push_back({d, lit_sz(1)});
                                                                          return bt;
                                                                      }(),
                                                                      std::move(over_n))
                                                       : wrap_seq_axes(g0.batch_axes, std::move(over_n)));

                        u64 scratch_cells      = (pack_b ? KC * NC : 0) + (pack_a ? MC * KC : 0);
                        CpuStageMetrics cm;
                        cm.flops               = 2.0 * double(B_prod * M * N * K);
                        cm.dram_logical_b      = double(B_prod * (M * K + K * N + M * N) * 4);
                        cm.dram_phys_b         = cm.dram_logical_b;
                        cm.pack_a_bytes        = pack_a ? double(B_prod * n_tiles * M * K * 4) : 0.0;
                        cm.pack_b_bytes        = pack_b ? double(B_prod * K * N * 4) : 0.0;
                        cm.pack_b_parallel     = false;
                        cm.l1_work_bytes       = double(KC * NR * 4);
                        cm.l2_work_bytes       = double(MC * KC * 4);
                        cm.scratch_cells       = scratch_cells;
                        cm.mr                  = MR;
                        cm.nr                  = NR;
                        cm.par_tasks           = do_par_m ? (B_prod * m_tiles) : 1;
                        cm.barriers            = do_par_m ? (n_tiles * k_tiles) : 0;
                        cm.active_m            = M;
                        cm.active_n            = N;
                        cm.unpacked_a_conflict = !pack_a && K >= 64 && (K % 64 == 0);
                        cm.unpacked_b_conflict = !pack_b && N >= 64 && (N % 64 == 0);

                        TargetCandidate cand;
                        cand.sched      = std::move(sched);
                        cand.cost       = evaluate_cpu_stage(target, cm);
                        cand.bucket_key = make_bucket(1, 1, false, scratch_cells * 4);
                        out.push_back(std::move(cand));
                    }
                }
            }
        }
    }

    // Also include a zero-panel minimal-scratch candidate (for tight `select(cells)` budgets).
    if (!has_epi && G == 1) {
        auto mb = mk_block_of(mk_carry({g0.v}, target.reg_mem, g0.k_axis), mk_pass(g0.v, g0.k_axis, 1, ATOM_SCALAR));
        std::vector<Tile> tiles;
        for (auto bd : g0.batch_axes)
            tiles.push_back({bd, lit_sz(1)});
        tiles.push_back({g0.m_axis, lit_sz(1)});
        tiles.push_back({g0.n_axis, lit_sz(1)});
        CpuStageMetrics cm;
        cm.flops          = 2.0 * double(B_prod * M * N * K);
        cm.dram_logical_b = double(B_prod * (M * K + K * N + M * N) * 4);
        cm.dram_phys_b    = cm.dram_logical_b * 2.0;
        cm.scratch_cells  = 1;
        cm.is_vectorized  = false;
        TargetCandidate cand;
        cand.sched      = mk_over_seq(std::move(tiles), std::move(mb));
        cand.cost       = evaluate_cpu_stage(target, cm);
        cand.bucket_key = make_bucket(1, ATOM_STORE, false, 0);
        out.push_back(std::move(cand));
    }
}

void map_cpu_online_softmax(const Spec& spec,
                            const Options& opts,
                            const TargetSpec& target,
                            const OnlineSoftmaxLift& lift,
                            std::vector<TargetCandidate>& out) {
    if (!opts.allow_lift || !lift.score_red || lift.o_vs.size() != 1) return;
    auto g1 = classify_contraction(spec, *lift.score_red);
    auto g2 = classify_contraction(spec, lift.o_vs[0]);
    if (!g1 || !g2 || g1->m_axis != g2->m_axis || g1->n_axis != g2->k_axis || g1->batch_axes != g2->batch_axes) return;

    auto live = reachable_from_outs(spec);
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (live[v] && !spec.vals[v].input && !lift.all_vals.contains(v)) return;

    size_t q_v    = g1->a_v;
    size_t k_v    = g1->b_v;
    size_t v_v    = lift.v_vs[0];
    size_t v_pos  = (g2->a_v == lift.p_v) ? g2->b_n_pos : g2->a_m_pos;
    u64 B_prod    = 1;
    for (auto d : g1->batch_axes)
        B_prod *= spec.ext[d];
    u64 M  = spec.ext[g1->m_axis];
    u64 KV = spec.ext[g1->n_axis];
    u64 DK = spec.ext[g1->k_axis];
    u64 DV = spec.ext[g2->n_axis];

    for (auto [MR, NR] : cpu_reg_tiles(target, M, std::min(KV, DV))) {
        std::vector<u64> bcs = {u64(32), u64(64), u64(128), u64(256)};
        if (KV < 32) bcs.push_back(KV);
        std::vector<u64> mcs;
        auto add_mc = [&](u64 raw) {
            u64 mc = std::min(align_up(M, MR), align_up(std::min(M, std::max(MR, raw)), MR));
            if (std::ranges::find(mcs, mc) == mcs.end()) mcs.push_back(mc);
        };
        for (u64 mult : {1ULL, 2ULL, 3ULL, 4ULL, 6ULL, 8ULL})
            add_mc(MR * mult);
        if (M / target.num_exec_units >= MR) add_mc(ceil_div_u64(M, target.num_exec_units));

        for (u64 BC : bcs) {
            u64 bc = std::min(KV, std::max(NR, align_up(BC, NR)));
            for (u64 MC : mcs) {
                if (MC * bc * 8 + MC * DV * 4 > target.l2_bytes && MC > MR * 2) continue;

                u64 state_mem = (MC * DV <= 512) ? target.reg_mem : target.l2_mem;
                std::vector<NodeP> kv_body;
                {
                    std::vector<NodeP> s_body;
                    if (bc >= NR && DK >= 8 && NR > 1)
                        s_body.push_back(mk_keep({k_v}, target.l2_mem, lay::panel(g1->b_n_pos, NR), mk_hole()));
                    std::vector<NodeP> micro_s;
                    micro_s.push_back(mk_carry({*lift.score_red}, target.reg_mem, g1->k_axis));
                    micro_s.push_back(mk_pass(*lift.score_red, g1->k_axis, 1, ATOM_SCALAR));
                    if (!lift.pre_chain.empty()) micro_s.push_back(mk_atom(ATOM_STORE, lift.score_in));
                    s_body.push_back(mk_cpu_micro(g1->m_axis, g1->n_axis, MR, NR, mk_block(std::move(micro_s))));
                    kv_body.push_back(mk_keep({lift.score_in}, target.l2_mem, std::nullopt, mk_block(std::move(s_body))));
                }
                kv_body.push_back(mk_carry({lift.mx_v, lift.l_v, g2->v}, state_mem, lift.j_axis));
                kv_body.push_back(mk_atom(ATOM_SCALAR, lift.mx_v));
                kv_body.push_back(mk_keep({lift.p_v}, target.l2_mem, std::nullopt, mk_hole()));
                kv_body.push_back(mk_atom(ATOM_SCALAR, lift.l_v));
                {
                    u64 NR2 = std::min(NR, align_up(DV, target.simd_lanes));
                    if (DV >= NR2 && bc >= 8 && NR2 > 1)
                        kv_body.push_back(mk_keep({v_v}, target.l2_mem, lay::panel(v_pos, NR2), mk_hole()));
                    kv_body.push_back(
                        mk_cpu_micro(g1->m_axis, g2->n_axis, MR, NR2, mk_pass(g2->v, lift.j_axis, 1, ATOM_SCALAR)));
                }

                std::vector<NodeP> par_body;
                if (M >= MR && DK >= 8 && MR > 1)
                    par_body.push_back(mk_keep({q_v}, target.l2_mem, lay::panel(g1->a_m_pos, MR), mk_hole()));
                par_body.push_back(mk_carry({lift.mx_v, lift.l_v, g2->v}, state_mem, lift.j_axis));
                par_body.push_back(mk_over_seq({{lift.j_axis, lit_sz(bc)}}, mk_block(std::move(kv_body))));
                for (size_t ov : spec.outs)
                    par_body.push_back(mk_atom(ATOM_STORE, ov));

                std::vector<Tile> par_tiles;
                for (auto bd : g1->batch_axes)
                    par_tiles.push_back({bd, lit_sz(1)});
                par_tiles.push_back({g1->m_axis, lit_sz(MC)});
                u64 par_tasks = B_prod * ceil_div_u64(M, MC);
                bool do_par   = par_tasks > 1 && B_prod * M * KV * (DK + DV) >= 32768;
                NodeP rows    = do_par ? mk_core_over(target, std::move(par_tiles), mk_block(std::move(par_body)))
                                       : mk_over_seq(std::move(par_tiles), mk_block(std::move(par_body)));
                NodeP sched   = mk_block_of(mk_lift({lift.mx_v, lift.l_v, g2->v}, LAW_ONLINE_SOFTMAX, lift.j_axis),
                                            std::move(rows));

                u64 m_tiles   = ceil_div_u64(M, MC);
                u64 kv_blocks = ceil_div_u64(KV, bc);
                u64 scratch   = MC * DK + 2 * MC * bc + bc * (DK + DV) + MC * DV;

                CpuStageMetrics cm;
                cm.flops          = 2.0 * double(B_prod * M * KV * (DK + DV));
                cm.epi_ops        = 10.0 * double(B_prod * M * KV) + 4.0 * double(B_prod * M * DV * kv_blocks);
                cm.dram_logical_b = double(B_prod * (M * DK + KV * DK + KV * DV + M * DV) * 4);
                cm.dram_phys_b    = cm.dram_logical_b;
                cm.pack_a_bytes   = double(B_prod * M * DK * 4);
                cm.pack_b_bytes   = double(B_prod * m_tiles * KV * (DK + DV) * 4);
                cm.l1_work_bytes  = double(bc * NR * 4);
                cm.l2_work_bytes  = double(scratch * 4);
                cm.scratch_cells  = scratch;
                cm.mr             = MR;
                cm.nr             = NR;
                cm.par_tasks      = do_par ? par_tasks : 1;
                cm.barriers       = do_par ? 1 : 0;
                cm.active_m       = M;
                cm.active_n       = std::min(KV, DV);
                if (state_mem != target.reg_mem) cm.extra_compute_us = double(B_prod * M * DV * kv_blocks * 8) / 1e6;

                TargetCandidate cand;
                cand.sched      = std::move(sched);
                cand.cost       = evaluate_cpu_stage(target, cm);
                cand.bucket_key = make_bucket(1, ATOM_SCALAR, true, scratch * 4);
                out.push_back(std::move(cand));
            }
        }
    }
}

void map_cpu_producer_consumer_chain(const Spec& spec,
                                     const TargetSpec& target,
                                     const std::vector<size_t>& reds,
                                     const std::vector<bool>& live,
                                     std::vector<TargetCandidate>& out) {
    if (reds.size() != 2 || spec.outs.size() != 1) return;
    size_t r1 = reds[0], r2 = reds[1];

    // Case 1: GEMM1 -> [act] -> GEMM2 fused in L2 panel layout!
    auto g1 = classify_contraction(spec, r1);
    auto g2 = classify_contraction(spec, r2);
    if (g1 && g2 && g1->m_axis == g2->m_axis && g1->n_axis == g2->k_axis && g1->batch_axes == g2->batch_axes
        && is_packable_operand(spec, g1->a_v) && is_packable_operand(spec, g1->b_v)
        && is_packable_operand(spec, g2->b_v)) {
        size_t mid = g2->a_v;
        std::vector<size_t> mid_chain;
        size_t cur = mid;
        bool chain_ok = !is_out(spec, g1->v) && !is_out(spec, mid);
        while (chain_ok && cur != g1->v) {
            if (!is_pure_pointwise(spec, cur) || spec.vals[cur].dims != spec.vals[g1->v].dims) {
                chain_ok = false;
                break;
            }
            mid_chain.push_back(cur);
            size_t next = SIZE_MAX;
            for (const auto& a : spec.vals[cur].reads)
                if (!spec.vals[a.v].input) {
                    if (next != SIZE_MAX) {
                        chain_ok = false;
                        break;
                    }
                    next = a.v;
                }
            if (next == SIZE_MAX) {
                chain_ok = false;
                break;
            }
            cur = next;
        }
        if (chain_ok) {
            std::vector<size_t> seeds = {g1->v, g2->v};
            for (auto v : mid_chain)
                seeds.push_back(v);
            EpilogueInfo epi;
            if (collect_pointwise_epilogue(spec, seeds, spec.vals[g2->v].dims, live, epi)) {
                u64 B_prod = 1;
                for (auto d : g1->batch_axes)
                    B_prod *= spec.ext[d];
                u64 M = spec.ext[g1->m_axis], K1 = spec.ext[g1->k_axis], H = spec.ext[g1->n_axis],
                    N2 = spec.ext[g2->n_axis];
                bool has_epi = !epi.all_vals.empty();

                for (auto [MR, NR] : cpu_reg_tiles(target, M, N2)) {
                    u64 NR1 = std::max<u64>(1, std::min(NR, align_up(H, target.simd_lanes)));
                    for (u64 nc2_cand : {align_up(N2, NR), std::min(align_up(N2, NR), NR * 16)}) {
                        u64 recompute = ceil_div_u64(N2, nc2_cand);
                        if (recompute > 2) continue;
                        for (u64 KC2 : cpu_kc_candidates(target, H, NR)) {
                            u64 KC1 = std::min(K1, u64(256));
                            for (u64 mc_mult : {4ULL, 8ULL, 12ULL}) {
                                u64 MC = align_up(std::min(M, MR * mc_mult), MR);
                                if (MC * KC2 * 4 > target.l2_bytes / 2 && MC > MR * 4) continue;

                                auto build_g1 = [&]() -> NodeP {
                                    std::vector<NodeP> g1_k;
                                    if (K1 >= 8 && H >= NR1 && NR1 > 1)
                                        g1_k.push_back(
                                            mk_keep({g1->b_v}, target.l2_mem, lay::panel(g1->b_n_pos, NR1), mk_hole()));
                                    if (K1 >= 8 && M >= MR && MR > 1)
                                        g1_k.push_back(
                                            mk_keep({g1->a_v}, target.l2_mem, lay::panel(g1->a_m_pos, MR), mk_hole()));
                                    if (K1 <= KC1) {
                                        std::vector<NodeP> m1_kids;
                                        m1_kids.push_back(mk_carry({g1->v}, target.reg_mem, g1->k_axis));
                                        m1_kids.push_back(mk_pass(g1->v, g1->k_axis, 1, ATOM_SCALAR));
                                        for (auto it = mid_chain.rbegin(); it != mid_chain.rend(); ++it)
                                            m1_kids.push_back(mk_atom(ATOM_STORE, *it));
                                        g1_k.push_back(
                                            mk_cpu_micro(g1->m_axis, g1->n_axis, MR, NR1, mk_block(std::move(m1_kids))));
                                        return mk_block(std::move(g1_k));
                                    }
                                    auto m1 = mk_block_of(mk_carry({g1->v}, target.reg_mem, g1->k_axis),
                                                          mk_pass(g1->v, g1->k_axis, 1, ATOM_SCALAR));
                                    g1_k.push_back(mk_cpu_micro(g1->m_axis, g1->n_axis, MR, NR1, std::move(m1)));
                                    std::vector<NodeP> top;
                                    top.push_back(mk_carry({g1->v}, target.l2_mem, g1->k_axis));
                                    top.push_back(mk_over_seq({{g1->k_axis, lit_sz(KC1)}}, mk_block(std::move(g1_k))));
                                    if (!mid_chain.empty()) {
                                        std::vector<NodeP> mk;
                                        for (auto it = mid_chain.rbegin(); it != mid_chain.rend(); ++it)
                                            mk.push_back(mk_atom(ATOM_STORE, *it));
                                        top.push_back(
                                            mk_cpu_micro(g1->m_axis, g1->n_axis, MR, NR1, mk_block(std::move(mk))));
                                    }
                                    return mk_block(std::move(top));
                                };

                                std::vector<NodeP> par_body;
                                if (has_epi) par_body.push_back(mk_carry({g2->v}, target.l2_mem, g2->k_axis));
                                std::vector<NodeP> k2_body;
                                if (N2 >= NR && H >= 8 && NR > 1)
                                    k2_body.push_back(
                                        mk_keep({g2->b_v}, target.l2_mem, lay::panel(g2->b_n_pos, NR), mk_hole()));
                                auto lmid = MR > 1 ? std::optional<u64>(lay::panel(g2->a_m_pos, MR)) : std::nullopt;
                                k2_body.push_back(mk_keep({mid}, target.l2_mem, lmid, build_g1()));
                                k2_body.push_back(
                                    mk_cpu_micro(g2->m_axis, g2->n_axis, MR, NR,
                                                 mk_block_of(mk_carry({g2->v}, target.reg_mem, g2->k_axis),
                                                             mk_pass(g2->v, g2->k_axis, 1, ATOM_SCALAR))));
                                par_body.push_back(mk_over_seq({{g2->k_axis, lit_sz(KC2)}}, mk_block(std::move(k2_body))));
                                if (has_epi) {
                                    std::vector<NodeP> eb;
                                    emit_cpu_epilogue(target, epi, eb);
                                    par_body.push_back(
                                        mk_cpu_micro(g2->m_axis, g2->n_axis, MR, NR, mk_block(std::move(eb))));
                                }

                                std::vector<Tile> par_tiles;
                                for (auto bd : g1->batch_axes)
                                    par_tiles.push_back({bd, lit_sz(1)});
                                par_tiles.push_back({g1->m_axis, lit_sz(MC)});
                                par_tiles.push_back({g2->n_axis, lit_sz(nc2_cand)});
                                u64 par_tasks = B_prod * ceil_div_u64(M, MC) * recompute;
                                NodeP sched   = (par_tasks > 1)
                                                  ? mk_core_over(target, std::move(par_tiles), mk_block(std::move(par_body)))
                                                  : mk_over_seq(std::move(par_tiles), mk_block(std::move(par_body)));

                                u64 m_tiles   = ceil_div_u64(M, MC);
                                u64 h_tiles   = ceil_div_u64(H, KC2);
                                u64 scratch   = MC * KC2 + KC2 * nc2_cand + MC * KC1 + KC1 * KC2;
                                double w_total_b = double(B_prod * (K1 * H + H * N2) * 4);
                                // Inside `Over(m=MC) -> Over(H, KC2)`, each M-tile repacks W1 & W2 and
                                // re-reads/repacks A[MC, K1] on every KC2 step (`h_tiles` times).
                                // When total per-core weight traffic exceeds shared L3, weight reloads hit DRAM.
                                double w_reloads = (double(m_tiles) * w_total_b > double(target.l3_bytes) * 0.5)
                                                     ? double(m_tiles) * 0.65
                                                     : 1.0;
                                double a_reloads = (double(B_prod * M * K1 * 4) > double(target.l3_bytes) * 0.5)
                                                     ? double(recompute * h_tiles) * 0.65
                                                     : double(recompute);

                                CpuStageMetrics cm;
                                cm.flops          = double(recompute) * 2.0 * double(B_prod * M * H * K1)
                                                  + 2.0 * double(B_prod * M * N2 * H);
                                cm.epi_ops        = (has_epi ? double(B_prod * M * N2) : 0.0)
                                                  + (!mid_chain.empty() ? double(recompute * B_prod * M * H) : 0.0);
                                cm.dram_logical_b = double(B_prod * M * K1 * 4) * a_reloads + w_total_b * w_reloads
                                                  + double(B_prod * M * N2 * 4);
                                cm.dram_phys_b    = cm.dram_logical_b;
                                cm.pack_a_bytes   = double(B_prod * recompute * h_tiles * M * K1 * 4);
                                cm.pack_b_bytes   = double(m_tiles) * w_total_b;
                                cm.l1_work_bytes  = double(KC2 * NR * 4);
                                cm.l2_work_bytes  = double(scratch * 4);
                                cm.scratch_cells  = scratch;
                                cm.mr             = MR;
                                cm.nr             = NR;
                                cm.par_tasks      = par_tasks;
                                cm.barriers       = par_tasks > 1 ? 1 : 0;
                                cm.active_m       = M;
                                cm.active_n       = N2;

                                TargetCandidate cand;
                                cand.sched      = std::move(sched);
                                cand.cost       = evaluate_cpu_stage(target, cm);
                                cand.bucket_key = make_bucket(1, ATOM_SCALAR, false, scratch * 4);
                                out.push_back(std::move(cand));
                            }
                        }
                    }
                }
            }
        }
    }

    // Case 2: Spatial Stencil/DWConv -> [act] -> PWConv -> [act] fused in per-core L2!
    size_t out_v = spec.outs[0];
    std::optional<size_t> pw_act;
    size_t pw_v = out_v;
    if (spec.vals[out_v].red.empty() && !spec.vals[out_v].input && spec.vals[out_v].reads.size() == 1) {
        pw_act = out_v;
        pw_v   = spec.vals[out_v].reads[0].v;
    }
    if (pw_v != r2) return;
    const auto& pv = spec.vals[pw_v];
    if (pv.red.size() != 1 || pv.comb != COMB_SUM || pv.reads.size() != 2
        || (pv.dims.size() != 3 && pv.dims.size() != 4))
        return;
    size_t ci_ax = pv.red[0];
    std::vector<size_t> ax0, ax1;
    if (!access_matches_axes(pv.reads[0], ax0) || !access_matches_axes(pv.reads[1], ax1)) return;
    size_t mid_v = pv.reads[0].v, pw_w = pv.reads[1].v;
    auto& mid_ax = ax0;
    auto& w_ax   = ax1;
    if (spec.vals[mid_v].input && !spec.vals[pw_w].input) {
        std::swap(mid_v, pw_w);
        std::swap(mid_ax, w_ax);
    }
    if (spec.vals[mid_v].input || !spec.vals[pw_w].input) return;

    std::optional<size_t> co_opt;
    std::vector<size_t> spatial;
    for (auto d : pv.dims) {
        if (has_axis(w_ax, d) && !has_axis(mid_ax, d))
            co_opt = d;
        else if (has_axis(mid_ax, d) && !has_axis(w_ax, d))
            spatial.push_back(d);
        else
            return;
    }
    if (!co_opt || (spatial.size() != 2 && spatial.size() != 3)) return;

    std::optional<size_t> dw_act;
    size_t dw_v = mid_v;
    if (spec.vals[mid_v].red.empty() && spec.vals[mid_v].reads.size() == 1) {
        dw_act = mid_v;
        dw_v   = spec.vals[mid_v].reads[0].v;
    }
    if (dw_v != r1) return;
    const auto& dv = spec.vals[dw_v];
    if (dv.red.size() != 2 || dv.comb != COMB_SUM || dv.reads.size() != 2 || dv.dims.size() != pv.dims.size()) return;
    auto co_pos = axis_pos(w_ax, *co_opt);
    if (!co_pos) return;

    std::optional<size_t> b_ax = (spatial.size() == 3) ? std::optional<size_t>(spatial[0]) : std::nullopt;
    size_t oh_ax               = spatial[spatial.size() - 2];
    size_t ow_ax               = spatial.back();
    u64 B = b_ax ? spec.ext[*b_ax] : 1, OH = spec.ext[oh_ax], OW = spec.ext[ow_ax];
    u64 CI = spec.ext[ci_ax], CO = spec.ext[*co_opt];
    u64 KH = spec.ext[dv.red[0]], KW = spec.ext[dv.red[1]];

    for (auto [MR, NR] : cpu_reg_tiles(target, OW, CO)) {
        for (u64 TH : {u64(1), u64(2), u64(4)}) {
            u64 th = std::min(OH, TH);
            for (u64 TW : {align_up(std::min(OW, MR * 4), MR), align_up(OW, MR)}) {
                u64 tw = std::min(align_up(OW, MR), std::max(MR, TW));
                if (th * tw * CI * 4 > target.l2_bytes / 2 && th > 1) continue;

                std::vector<NodeP> par_body;
                {
                    auto dw_core = mk_block_of(mk_carry({dw_v}, target.reg_mem, dv.red[0]),
                                               mk_over_seq({{dv.red[0], lit_sz(1)}, {dv.red[1], lit_sz(1)}},
                                                           mk_atom(ATOM_SCALAR, dw_v)));
                    std::vector<NodeP> dw_body;
                    dw_body.push_back(std::move(dw_core));
                    if (dw_act) dw_body.push_back(mk_atom(ATOM_STORE, *dw_act));
                    par_body.push_back(mk_keep({mid_v}, target.l2_mem, std::nullopt,
                                               mk_over_seq({{oh_ax, lit_sz(1)}, {ow_ax, lit_sz(1)}},
                                                           mk_block(std::move(dw_body)))));
                }
                if (CO >= NR && CI >= 8 && NR > 1)
                    par_body.push_back(mk_keep({pw_w}, target.l2_mem, lay::panel(*co_pos, NR), mk_hole()));
                {
                    std::vector<NodeP> pw_micro;
                    pw_micro.push_back(mk_carry({pw_v}, target.reg_mem, ci_ax));
                    pw_micro.push_back(mk_pass(pw_v, ci_ax, 1, ATOM_SCALAR));
                    if (pw_act) pw_micro.push_back(mk_atom(ATOM_STORE, *pw_act));
                    par_body.push_back(mk_over_seq({{oh_ax, lit_sz(1)}, {*co_opt, lit_sz(NR)}, {ow_ax, lit_sz(MR)}},
                                                   mk_block(std::move(pw_micro))));
                }

                std::vector<Tile> par_tiles;
                if (b_ax) par_tiles.push_back({*b_ax, lit_sz(1)});
                par_tiles.push_back({oh_ax, lit_sz(th)});
                par_tiles.push_back({ow_ax, lit_sz(tw)});
                u64 par_tasks = B * ceil_div_u64(OH, th) * ceil_div_u64(OW, tw);
                NodeP sched   = (par_tasks > 1)
                                  ? mk_core_over(target, std::move(par_tiles), mk_block(std::move(par_body)))
                                  : mk_over_seq(std::move(par_tiles), mk_block(std::move(par_body)));

                u64 scratch     = th * tw * CI + CI * CO;
                double dw_flops = 2.0 * double(B * OH * OW * CI * KH * KW);
                u64 active      = std::min(target.num_exec_units, std::max<u64>(1, par_tasks));

                CpuStageMetrics cm;
                cm.flops            = 2.0 * double(B * OH * OW * CI * CO);
                cm.extra_compute_us = dw_flops / (target.peak_scalar_tflops * 1e6 * 0.45 * double(active));
                cm.dram_logical_b   = double((B * OH * OW * (CI + CO) + CI * KH * KW + CI * CO) * 4);
                cm.dram_phys_b      = cm.dram_logical_b;
                cm.pack_b_bytes     = double(CI * CO * 4);
                cm.l1_work_bytes    = double(CI * NR * 4);
                cm.l2_work_bytes    = double(scratch * 4);
                cm.scratch_cells    = scratch;
                cm.mr               = MR;
                cm.nr               = NR;
                cm.par_tasks        = par_tasks;
                cm.barriers         = par_tasks > 1 ? 1 : 0;
                cm.active_m         = OW;
                cm.active_n         = CO;

                TargetCandidate cand;
                cand.sched      = std::move(sched);
                cand.cost       = evaluate_cpu_stage(target, cm);
                cand.bucket_key = make_bucket(1, ATOM_SCALAR, false, scratch * 4);
                out.push_back(std::move(cand));
            }
        }
    }
}

void atoms_below(const Node& n, std::set<size_t>& vs) {
    if (n.kind == Sched_ctor::Atom) vs.insert(n.vs.begin(), n.vs.end());
    for (auto& k : n.kids)
        atoms_below(*k, vs);
}

void needs_of(const Spec& spec, size_t v, const std::set<size_t>& made, std::set<size_t>& out) {
    for (auto& a : spec.vals[v].reads) {
        if (spec.vals[a.v].input) continue;
        if (made.contains(a.v))
            out.insert(a.v);
        else
            needs_of(spec, a.v, made, out);
    }
}

/// Stage candidates are assembled in output order; a stage must follow the stages that materialize what it reads.
void order_stages(const Spec& spec, Node& root) {
    if (root.kind != Sched_ctor::Block) return;
    for (auto& k : root.kids)
        if (k->kind == Sched_ctor::Carry || k->kind == Sched_ctor::Lift || k->kind == Sched_ctor::Split) return;
    size_t n = root.kids.size();
    std::set<size_t> made;
    atoms_below(root, made);
    std::vector<std::set<size_t>> own(n), need(n);
    for (size_t i = 0; i != n; ++i) {
        atoms_below(*root.kids[i], own[i]);
        for (auto v : own[i])
            needs_of(spec, v, made, need[i]);
        std::erase_if(need[i], [&](size_t u) { return own[i].contains(u); });
    }
    std::vector<size_t> order;
    std::vector<bool> placed(n, false);
    while (order.size() != n) {
        size_t next = n;
        for (size_t i = 0; i != n && next == n; ++i) {
            if (placed[i]) continue;
            bool ready = true;
            for (size_t j = 0; j != n && ready; ++j)
                if (!placed[j] && j != i && std::ranges::any_of(need[i], [&](size_t u) { return own[j].contains(u); }))
                    ready = false;
            if (ready) next = i;
        }
        if (next == n) return;
        placed[next] = true;
        order.push_back(next);
    }
    std::vector<NodeP> kids;
    for (auto i : order)
        kids.push_back(std::move(root.kids[i]));
    root.kids = std::move(kids);
}

/// A parallel tile that does not split `v` makes every tile write the same cells, unless a `Keep` inside it holds `v`.
void check_par_writes(const Spec& spec, const Node& n, std::vector<const Node*>& scopes) {
    if (n.kind == Sched_ctor::Atom) {
        for (auto v : n.vs)
            for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
                if ((*it)->kind == Sched_ctor::Keep) {
                    if (std::ranges::contains((*it)->vs, v)) break;
                    continue;
                }
                for (auto& t : (*it)->tiles)
                    if (t.ts.kind == Size_ctor::Lit && t.ts.n < spec.ext[t.d]
                        && !std::ranges::contains(spec.vals[v].dims, t.d))
                        throw Violation{std::format("two tiles of a `par` over write v{}", v)};
            }
        return;
    }
    bool scope = n.kind == Sched_ctor::Keep || (n.kind == Sched_ctor::Over && n.par);
    if (scope) scopes.push_back(&n);
    for (auto& k : n.kids)
        check_par_writes(spec, *k, scopes);
    if (scope) scopes.pop_back();
}

} // namespace

// ===========================================================================
// Public API Implementations
// ===========================================================================

NodeP clone_node(const Node& n) {
    auto out        = std::make_unique<Node>();
    out->kind       = n.kind;
    out->vs         = n.vs;
    out->tiles      = n.tiles;
    out->par        = n.par;
    out->at         = n.at;
    out->at_n       = n.at_n;
    out->par_units  = n.par_units;
    out->order      = n.order;
    out->order_d    = n.order_d;
    out->group      = n.group;
    out->axis       = n.axis;
    out->has_axis   = n.has_axis;
    out->law        = n.law;
    out->atom       = n.atom;
    out->mem        = n.mem;
    out->lay        = n.lay;
    out->slide      = n.slide;
    out->pre        = n.pre;
    out->u          = n.u;
    out->cuts       = n.cuts;
    out->ts         = n.ts;
    out->depth      = n.depth;
    out->roles      = n.roles;
    out->tree_merge = n.tree_merge;
    out->kids.reserve(n.kids.size());
    for (const auto& k : n.kids)
        out->kids.push_back(k ? clone_node(*k) : nullptr);
    return out;
}

SubSpec extract_subspec(const Spec& spec, const std::set<size_t>& stage_vals, const std::vector<size_t>& stage_outs) {
    SubSpec sub;
    std::map<size_t, size_t> val_map, ax_map;
    auto map_ax = [&](size_t d) {
        if (auto it = ax_map.find(d); it != ax_map.end()) return it->second;
        size_t nd = sub.orig_ax.size();
        ax_map[d] = nd;
        sub.orig_ax.push_back(d);
        sub.spec.ext.push_back(spec.ext[d]);
        return nd;
    };

    std::set<size_t> ext_inputs;
    for (size_t v = 0; v < spec.vals.size(); ++v) {
        if (!stage_vals.contains(v)) continue;
        for (const auto& r : spec.vals[v].reads)
            if (!stage_vals.contains(r.v)) ext_inputs.insert(r.v);
    }
    std::vector<size_t> needed(ext_inputs.begin(), ext_inputs.end());
    for (size_t v = 0; v < spec.vals.size(); ++v)
        if (stage_vals.contains(v)) needed.push_back(v);

    for (size_t ov : needed) {
        size_t nv   = sub.orig_val.size();
        val_map[ov] = nv;
        sub.orig_val.push_back(ov);
        const auto& v = spec.vals[ov];
        Val sv;
        for (auto d : v.dims)
            sv.dims.push_back(map_ax(d));
        if (ext_inputs.contains(ov) || v.input) {
            sv.input = true;
        } else {
            sv.input = false;
            sv.op    = v.op;
            sv.comb  = v.comb;
            sv.fn    = v.fn;
            for (auto r : v.red)
                sv.red.push_back(map_ax(r));
            for (const auto& acc : v.reads) {
                Access sa;
                sa.v   = val_map.at(acc.v);
                sa.off = acc.off;
                sa.pad = acc.pad;
                for (const auto& cut : acc.idx) {
                    Cut sc;
                    sc.shift = cut.shift;
                    sc.den   = cut.den;
                    for (const auto& t : cut.terms)
                        sc.terms.push_back(Term{map_ax(t.d), t.c});
                    sa.idx.push_back(std::move(sc));
                }
                sv.reads.push_back(std::move(sa));
            }
        }
        sub.spec.vals.push_back(std::move(sv));
    }
    for (size_t o : stage_outs)
        sub.spec.outs.push_back(val_map.at(o));
    return sub;
}

NodeP remap_node(const Node& n, const std::vector<size_t>& orig_val, const std::vector<size_t>& orig_ax) {
    auto out        = std::make_unique<Node>();
    out->kind       = n.kind;
    out->par        = n.par;
    out->at         = n.at;
    out->at_n       = n.at_n;
    out->par_units  = n.par_units;
    out->order      = n.order;
    out->order_d    = orig_ax.empty() ? n.order_d : orig_ax[n.order_d];
    out->group      = n.group;
    out->has_axis   = n.has_axis;
    out->axis       = (n.has_axis || n.kind == Sched_ctor::Pipeline || n.kind == Sched_ctor::Carry
                       || n.kind == Sched_ctor::Split || n.kind == Sched_ctor::Peel)
                        ? orig_ax[n.axis]
                        : n.axis;
    out->law        = n.law;
    out->atom       = n.atom;
    out->mem        = n.mem;
    out->lay        = n.lay;
    out->slide      = n.slide ? std::optional<u64>(orig_ax[*n.slide]) : std::nullopt;
    out->pre        = n.pre;
    out->u          = n.u;
    out->ts         = n.ts;
    out->depth      = n.depth;
    out->roles      = n.roles;
    out->tree_merge = n.tree_merge;
    for (size_t v : n.vs)
        out->vs.push_back(orig_val[v]);
    for (const auto& t : n.tiles)
        out->tiles.push_back(Tile{orig_ax[t.d], t.ts});
    for (const auto& k : n.kids)
        out->kids.push_back(k ? remap_node(*k, orig_val, orig_ax) : nullptr);
    return out;
}

std::vector<bool> reachable_from_outs(const Spec& spec) {
    std::vector<bool> live(spec.vals.size(), false);
    std::vector<size_t> stk = spec.outs;
    while (!stk.empty()) {
        auto v = stk.back();
        stk.pop_back();
        if (live[v]) continue;
        live[v] = true;
        for (const auto& a : spec.vals[v].reads)
            if (!live[a.v]) stk.push_back(a.v);
    }
    return live;
}

std::vector<std::vector<size_t>> build_users(const Spec& spec) {
    std::vector<std::vector<size_t>> users(spec.vals.size());
    for (size_t v = 0; v < spec.vals.size(); ++v) {
        std::set<size_t> seen;
        for (const auto& r : spec.vals[v].reads)
            if (seen.insert(r.v).second) users[r.v].push_back(v);
    }
    return users;
}

std::vector<size_t> topo_deps(const Spec& spec, const std::vector<size_t>& roots) {
    std::vector<bool> vis(spec.vals.size(), false);
    std::vector<size_t> order;
    auto dfs = [&](auto&& self, size_t v) -> void {
        if (vis[v]) return;
        vis[v] = true;
        for (const auto& r : spec.vals[v].reads)
            self(self, r.v);
        order.push_back(v);
    };
    for (size_t r : roots)
        dfs(dfs, r);
    return order;
}

bool is_direct_read_epilogue(const Spec& spec,
                             const std::set<size_t>& anchor_set,
                             const std::vector<size_t>& spatial_dims,
                             const std::vector<size_t>& epi_vals) {
    std::set<size_t> same_layout = anchor_set;
    for (size_t v : epi_vals) {
        const auto& val = spec.vals[v];
        if (val.input || !val.red.empty() || val.dims != spatial_dims) return false;
        for (const auto& r : val.reads) {
            if (r.pad) return false;
            if (same_layout.contains(r.v)) {
                if (!is_identity_access(r, spatial_dims)) return false;
            } else {
                const auto& rv = spec.vals[r.v];
                if (!rv.input || r.idx.size() != rv.dims.size()) return false;
                for (const auto& c : r.idx) {
                    size_t d = 0;
                    if (!is_direct_axis(c, d) || !has_axis(spatial_dims, d)) return false;
                }
            }
        }
        same_layout.insert(v);
    }
    return true;
}

std::optional<ContractionRole> classify_contraction(const Spec& spec, size_t v) {
    const auto& val = spec.vals[v];
    if (val.input || val.red.size() != 1 || val.comb != COMB_SUM || val.reads.size() != 2 || val.dims.size() < 2)
        return std::nullopt;
    if (val.fn ? !is_product(val.fn) : val.op != OP_MUL) return std::nullopt;
    size_t k = val.red[0];

    std::vector<size_t> ax0, ax1;
    if (!access_matches_axes(val.reads[0], ax0) || !access_matches_axes(val.reads[1], ax1)) return std::nullopt;
    if (!has_axis(ax0, k) || !has_axis(ax1, k)) return std::nullopt;

    std::vector<size_t> only0, only1, both;
    for (auto d : val.dims) {
        bool in0 = has_axis(ax0, d);
        bool in1 = has_axis(ax1, d);
        if (in0 && in1)
            both.push_back(d);
        else if (in0)
            only0.push_back(d);
        else if (in1)
            only1.push_back(d);
        else
            return std::nullopt;
    }
    if (only0.size() != 1 || only1.size() != 1) return std::nullopt;

    ContractionRole role;
    role.v          = v;
    role.k_axis     = k;
    role.batch_axes = std::move(both);

    auto pos0 = *axis_pos(val.dims, only0[0]);
    auto pos1 = *axis_pos(val.dims, only1[0]);
    if (pos1 > pos0) {
        role.a_v    = val.reads[0].v;
        role.b_v    = val.reads[1].v;
        role.m_axis = only0[0];
        role.n_axis = only1[0];
    } else {
        role.a_v    = val.reads[1].v;
        role.b_v    = val.reads[0].v;
        role.m_axis = only1[0];
        role.n_axis = only0[0];
        std::swap(ax0, ax1);
    }

    auto am = axis_pos(ax0, role.m_axis);
    auto bn = axis_pos(ax1, role.n_axis);
    if (!am || !bn) return std::nullopt;
    role.a_m_pos      = *am;
    role.b_n_pos      = *bn;
    role.a_k_inner    = !ax0.empty() && ax0.back() == k;
    role.b_n_inner    = !ax1.empty() && ax1.back() == role.n_axis;
    role.b_transposed = !role.b_n_inner && (!ax1.empty() && ax1.back() == k);
    return role;
}

std::vector<OnlineSoftmaxLift> discover_online_softmax_lifts(const Spec& spec, const std::vector<bool>& live) {
    std::vector<OnlineSoftmaxLift> out;
    auto users = build_users(spec);

    for (size_t p_v = 0; p_v < spec.vals.size(); ++p_v) {
        if (!live[p_v]) continue;
        const auto& p = spec.vals[p_v];
        if (p.input || !p.red.empty() || p.op != OP_EXP_SUB || p.reads.size() != 2) continue;

        size_t score_in = p.reads[0].v;
        size_t mx_v     = p.reads[1].v;
        const auto& mx  = spec.vals[mx_v];
        if (!live[mx_v] || mx.input || mx.comb != COMB_MAX || mx.op != OP_ID || mx.red.size() != 1
            || mx.reads.size() != 1 || mx.reads[0].v != score_in)
            continue;
        size_t j_axis = mx.red[0];

        // Locate `l = sum_j(p)` and optional `o_k = sum_j(p * V_k)` consumers of `p`.
        std::optional<size_t> l_opt;
        std::vector<size_t> o_vs, v_vs;
        for (size_t u : users[p_v]) {
            if (!live[u]) continue;
            const auto& uv = spec.vals[u];
            if (uv.red.size() != 1 || uv.red[0] != j_axis || uv.comb != COMB_SUM) continue;
            if (uv.op == OP_ID && uv.reads.size() == 1 && uv.reads[0].v == p_v) {
                l_opt = u;
            } else if (uv.op == OP_MUL && uv.reads.size() == 2) {
                size_t other = (uv.reads[0].v == p_v) ? uv.reads[1].v : uv.reads[0].v;
                o_vs.push_back(u);
                v_vs.push_back(other);
            }
        }
        if (!l_opt) continue;
        size_t l_v = *l_opt;

        // Locate `div(o_k, l)` (or `div(p, l)` for pure softmax) consumers of `l`.
        std::vector<size_t> norm_outs;
        for (size_t u : users[l_v]) {
            if (!live[u]) continue;
            const auto& uv = spec.vals[u];
            if (!uv.red.empty() || uv.op != OP_DIV || uv.reads.size() != 2 || uv.reads[1].v != l_v) continue;
            size_t num = uv.reads[0].v;
            if (std::ranges::find(o_vs, num) != o_vs.end() || (o_vs.empty() && num == p_v))
                norm_outs.push_back(u);
        }
        if (norm_outs.empty()) continue;

        OnlineSoftmaxLift lift;
        lift.score_in  = score_in;
        lift.mx_v      = mx_v;
        lift.p_v       = p_v;
        lift.l_v       = l_v;
        lift.o_vs      = std::move(o_vs);
        lift.v_vs      = std::move(v_vs);
        lift.norm_outs = std::move(norm_outs);
        lift.j_axis    = j_axis;

        // Trace `score_in` upstream through optional pointwise pre-chain (e.g. scale / bias / mask) to a contraction.
        std::vector<size_t> pre_rev;
        size_t cur = score_in;
        while (!spec.vals[cur].input) {
            if (classify_contraction(spec, cur)) {
                lift.score_red = cur;
                break;
            }
            if (!spec.vals[cur].red.empty()) break;
            pre_rev.push_back(cur);
            size_t next = SIZE_MAX;
            for (const auto& r : spec.vals[cur].reads)
                if (!spec.vals[r.v].input) {
                    if (next != SIZE_MAX) {
                        next = SIZE_MAX;
                        break;
                    }
                    next = r.v;
                }
            if (next == SIZE_MAX) break;
            cur = next;
        }
        if (lift.score_red) {
            for (auto it = pre_rev.rbegin(); it != pre_rev.rend(); ++it)
                lift.pre_chain.push_back(*it);
        } else {
            lift.pre_chain.clear();
        }

        // Collect all compute values belonging to this local lifted subgraph.
        if (lift.score_red) lift.all_vals.insert(*lift.score_red);
        for (size_t v : lift.pre_chain)
            lift.all_vals.insert(v);
        lift.all_vals.insert(mx_v);
        lift.all_vals.insert(p_v);
        lift.all_vals.insert(l_v);
        for (size_t v : lift.o_vs)
            lift.all_vals.insert(v);
        for (size_t v : lift.norm_outs)
            lift.all_vals.insert(v);

        // Absorb direct-read pointwise epilogue ops downstream of `norm_outs` (e.g., residual add / bias / act).
        if (lift.norm_outs.size() == 1) {
            const auto& out_dims = spec.vals[lift.norm_outs[0]].dims;
            bool changed         = true;
            while (changed) {
                changed = false;
                for (size_t v = 0; v < spec.vals.size(); ++v) {
                    if (!live[v] || spec.vals[v].input || lift.all_vals.contains(v) || !spec.vals[v].red.empty())
                        continue;
                    if (spec.vals[v].dims != out_dims) continue;
                    bool touches = false, ok = true;
                    for (const auto& r : spec.vals[v].reads) {
                        if (lift.all_vals.contains(r.v)) {
                            touches = true;
                            if (!is_identity_access(r, out_dims)) ok = false;
                        } else if (!spec.vals[r.v].input) {
                            ok = false;
                        }
                    }
                    if (touches && ok) {
                        lift.epi_chain.push_back(v);
                        lift.all_vals.insert(v);
                        changed = true;
                    }
                }
            }
        }
        out.push_back(std::move(lift));
    }
    return out;
}

void reset_layout_port_stats() { g_lp_stats = {}; }

LayoutPortSearchStats get_layout_port_stats() { return g_lp_stats; }

LayoutDecision unify_layout(const TargetSpec& target,
                            const std::optional<FragLayout>& prod_frag,
                            const OperandContract& cons_contract,
                            bool direct_identity,
                            bool is_f16,
                            u64 inner_extent,
                            u64 tile_cols,
                            u64 panel_axis_pos,
                            u64 panel_w,
                            bool is_simt_b,
                            u64 tile_rows) {
    LayoutDecision d;
    using P = OperandContract::Placement;

    // Bottom-up fragment unification: when producer's output fragment matches consumer's input fragment contract
    // on an identity read, keep directly in registers with zero SMEM/L2 round-trip!
    if (prod_frag && direct_identity && (cons_contract.space == P::Reg || cons_contract.space == P::RegOrShared)
        && (cons_contract.reg_frag.empty() || *prod_frag == cons_contract.reg_frag)) {
        d.space         = HandoffSpace::RegFrag;
        d.mem_level     = target.reg_mem;
        d.transfer_kind = port::TransferKind::Zero;
        d.layout_term   = port::LayoutTerm::mma_frag(0, 0, 0, 0, 0, is_f16 ? 2 : 4);
        return d;
    }

    d.space     = HandoffSpace::OnChipMem;
    d.mem_level = target.is_gpu ? target.shared_mem : target.l2_mem;

    if (target.is_gpu) {
        d.transfer_kind = port::TransferKind::SmemStage;
        const u64 elem_b = is_f16 ? 2 : 4;
        // Choose copy atom from `target.atoms` based on alignment contracts.
        const AtomSpec* async_copy = target.find_copy_atom(/*prefer_async=*/true);
        u64 elem_align             = is_f16 ? 8 : 4;
        if (async_copy && async_copy->is_async && !async_copy->in_contracts.empty()) {
            u64 req_align = std::max<u64>(elem_align, u64(async_copy->in_contracts[0].align_elems));
            if (is_f16 && tile_cols >= req_align && inner_extent >= req_align && inner_extent % req_align == 0
                && tile_cols % req_align == 0) {
                d.copy_atom_id = async_copy->id;
            }
        }

        // M2 Two-Stage SMEM Layout Synthesis: solve port stride intersection + optimal Swizzle(B, M, S).
        u64 synth_rows = std::clamp<u64>(tile_rows > 0 ? tile_rows : 32, 8, 64);
        if (synth_rows % 8 != 0) synth_rows = align_up(synth_rows, 8);
        u64 write_elems = (d.copy_atom_id != ATOM_SCALAR) ? (16 / elem_b) : 1;
        u64 read_elems  = u64(std::max<Int>(1, cons_contract.align_elems));
        std::vector<port::PortStrideReq> reqs{
            port::PortStrideReq{/*axis=*/1, /*vec_elems=*/write_elems, /*elem_bytes=*/elem_b},
            port::PortStrideReq{/*axis=*/1, /*vec_elems=*/read_elems, /*elem_bytes=*/elem_b},
        };
        auto synth = port::synthesize_smem_layout(port::Space::Shared, 0, 0, synth_rows, tile_cols, elem_b, reqs);
        if (synth) {
            ++g_lp_stats.smem_syntheses;
            if (synth->max_bank_conflicts < synth->unswizzled_bank_conflicts)
                ++g_lp_stats.smem_conflicts_eliminated;
            d.layout_term                    = synth->layout;
            d.smem_bank_conflicts            = synth->max_bank_conflicts;
            d.smem_unswizzled_bank_conflicts = synth->unswizzled_bank_conflicts;
        }

        // Encode synthesized SMEM layout into Schedule IR layout tag.
        if (is_f16 && tile_cols >= 16 && synth && synth->swizzle_b > 0) {
            // Preserve legacy `lay::Swizzle` tag on power-of-two widths for full compatibility with existing tests,
            // and emit parameterized `lay::swizzle_bms(B, M_elems, S)` on non-power-of-two widths (e.g. 48, 96)!
            if (std::has_single_bit(tile_cols)) {
                d.layout_id = lay::Swizzle;
            } else {
                u64 m_elems = (synth->swizzle_m > 0) ? (synth->swizzle_m - 1) : 3;
                d.layout_id = lay::swizzle_bms(synth->swizzle_b, m_elems, synth->swizzle_s);
            }
        } else if (is_simt_b && panel_w > 1 && std::has_single_bit(panel_w)) {
            d.layout_id = lay::comb(panel_axis_pos, panel_w);
        } else {
            d.layout_id = lay::Rows;
        }

        // Single layout truth: derive `d.layout_term` and `d.smem_bank_conflicts` strictly from the emitted
        // `d.layout_id` so the verified witness, cost model, and lowered schedule never diverge.
        if (d.layout_id) {
            auto emitted = port::from_legacy_lay(*d.layout_id, port::Space::Shared, 0, 0, synth_rows, tile_cols, elem_b,
                                                 16 / elem_b);
            if (emitted) {
                d.layout_term = *emitted;
                u64 bc_col    = port::measure_smem_bank_conflicts(*emitted, synth_rows, tile_cols, 0, elem_b);
                u64 bc_row    = port::measure_smem_bank_conflicts(*emitted, synth_rows, tile_cols, 1, elem_b);
                d.smem_bank_conflicts = std::max(bc_col, bc_row);
            }
        }
    } else {
        if (panel_w > 1) d.layout_id = lay::panel(panel_axis_pos, panel_w);
    }
    return d;
}

std::vector<TargetCandidate> map_region_to_target(const Spec& spec,
                                                  const Options& opts,
                                                  const TargetSpec& target,
                                                  const std::optional<OnlineSoftmaxLift>& lift_hint) {
    std::vector<TargetCandidate> cands;
    auto live = reachable_from_outs(spec);

    // 1. Online-softmax lifted region (if hint provided or discovered locally covering the region).
    if (opts.allow_lift) {
        if (lift_hint) {
            if (target.is_gpu)
                map_gpu_online_softmax(spec, opts, target, *lift_hint, cands);
            else
                map_cpu_online_softmax(spec, opts, target, *lift_hint, cands);
        } else {
            for (const auto& lift : discover_online_softmax_lifts(spec, live)) {
                if (target.is_gpu)
                    map_gpu_online_softmax(spec, opts, target, lift, cands);
                else
                    map_cpu_online_softmax(spec, opts, target, lift, cands);
            }
        }
    }

    // 2. Collect all live reductions & classify contractions.
    std::vector<size_t> reds;
    std::vector<ContractionRole> contractions;
    for (size_t v = 0; v < spec.vals.size(); ++v) {
        if (!live[v] || spec.vals[v].input || spec.vals[v].red.empty()) continue;
        reds.push_back(v);
        if (auto cr = classify_contraction(spec, v)) contractions.push_back(*cr);
    }

    // 3. Check if all live reductions form a G-way shared-tile contraction group (G >= 1: GEMM, GeGLU, QKV, ...).
    if (!contractions.empty() && contractions.size() == reds.size()) {
        bool all_same_domain = true;
        bool all_inputs      = true;
        for (const auto& g : contractions) {
            if (g.batch_axes != contractions[0].batch_axes || g.m_axis != contractions[0].m_axis
                || g.n_axis != contractions[0].n_axis || g.k_axis != contractions[0].k_axis)
                all_same_domain = false;
            if (!spec.vals[g.a_v].input || !spec.vals[g.b_v].input) all_inputs = false;
        }
        if (all_same_domain) {
            if (target.is_gpu && all_inputs) {
                std::set<size_t> gset;
                for (const auto& g : contractions)
                    gset.insert(g.v);
                std::vector<size_t> spatial = contractions[0].batch_axes;
                spatial.push_back(contractions[0].m_axis);
                spatial.push_back(contractions[0].n_axis);
                std::vector<size_t> epi_vals;
                for (size_t v = 0; v < spec.vals.size(); ++v)
                    if (live[v] && !spec.vals[v].input && !gset.contains(v)) epi_vals.push_back(v);
                if (is_direct_read_epilogue(spec, gset, spatial, epi_vals))
                    map_gpu_contraction_group(spec, opts, target, contractions, epi_vals, cands);
            } else if (!target.is_gpu) {
                map_cpu_contraction_group(spec, target, contractions, live, cands);
            }
        }
    }

    // 4. Check CPU single-contraction + row-reduction epilogue (where `reds.size() > contractions.size()`).
    if (!target.is_gpu && contractions.size() == 1 && reds.size() > 1)
        map_cpu_contraction_group(spec, target, contractions, live, cands);

    // 5. Producer-consumer on-chip chains: 2-reduction (GEMM1->GEMM2 / DWConv->PWConv) and L >= 3 contraction chains
    //    (e.g. 3-layer NeRF MLP) solved via M3 `solve_layout_graph` under hardware `ResourceBudget`.
    if (reds.size() == 2) {
        if (target.is_gpu)
            map_gpu_producer_consumer_chain(spec, opts, target, reds, cands);
        else
            map_cpu_producer_consumer_chain(spec, target, reds, live, cands);
    } else if (reds.size() >= 3 && target.is_gpu) {
        map_gpu_multi_hop_contraction_chain(spec, opts, target, reds, cands);
    }

    // 6. GPU row-reduction / softmax / layernorm + always-valid zero-SMEM coalesced fallback.
    if (target.is_gpu) {
        map_gpu_row_reduction(spec, opts, target, cands);
        map_gpu_generic_fallback(spec, opts, target, cands);
    }
    return cands;
}

bool verify_target_candidate(const Spec& spec, const Options& opts, const TargetSpec& target, TargetCandidate& cand) {
    try {
        order_stages(spec, *cand.sched);
        std::vector<const Node*> scopes;
        check_par_writes(spec, *cand.sched, scopes);
        u64 work = 0;
        for (auto& val : spec.vals) {
            if (val.input) continue;
            u64 n = 1;
            for (auto& ds : {val.dims, val.red})
                for (auto d : ds)
                    n = n > (u64(1) << 40) / std::max<u64>(1, spec.ext[d]) ? u64(1) << 40 : n * spec.ext[d];
            work += n;
        }
        // The reference interpreter is the only complete check, but it visits every point.
        if (work <= (u64(1) << 21)) replay(spec, *cand.sched, {});
        u64 lanes    = target.is_gpu ? 1 : std::max<u64>(1, target.simd_lanes);
        auto lowered = ir::lower(spec, *cand.sched, {}, {}, lanes, !target.is_gpu, target);
        u64 elem_b   = (target.is_gpu && opts.gpu_f16) ? 2 : 4;
        if (target.is_gpu) {
            u64 smem_b = ir::plan_smem(lowered, target);
            if (smem_b > target.max_smem_bytes) return false;
            u64 req_nt = ir::required_nt(lowered);
            if (opts.gpu_threads > 0 && req_nt > opts.gpu_threads) return false;
            if (req_nt > target.max_cta_threads) return false;
            ir::verify(lowered, target, opts.gpu_threads);
            cand.smem_bytes = smem_b;
            if (req_nt > cand.nt) cand.nt = req_nt;
            // Price again from what was lowered: the estimate so far used the mapper's guess of both.
            u64 decl = ir::declared_nt(lowered, target);
            u64 nt   = opts.gpu_threads > 0 ? opts.gpu_threads : decl > 0 ? decl : req_nt > 0 ? req_nt : cand.nt;
            if (cand.metrics && (cand.metrics->smem_bytes != smem_b || cand.metrics->nt != nt)) {
                auto gm          = *cand.metrics;
                u64 launches     = cand.cost.stages;
                u64 old_estimate = evaluate_gpu_stage(target, gm).est_ns;
                gm.smem_bytes    = smem_b;
                gm.nt            = nt;
                gm.warps_per_cta = std::max<u64>(1, nt / std::max<u64>(1, target.warp_size));
                auto priced      = evaluate_gpu_stage(target, gm);
                // Keep what the mapper added on top of the stage estimate (launches of further stages).
                u64 extra         = cand.cost.est_ns > old_estimate ? cand.cost.est_ns - old_estimate : 0;
                cand.cost         = priced;
                cand.cost.stages  = launches;
                cand.cost.est_ns += extra;
                cand.metrics      = gm;
            }
            cand.nt        = nt;
            cand.cost.peak = ceil_div_u64(smem_b, elem_b);
        } else {
            // Update CPU cost.peak with the REAL lowered on-chip scratch cell count (never fake 0!).
            cand.cost.peak = lowered_scratch_cells(lowered, target, elem_b);
        }
        return true;
    } catch (const Violation& v) {
        if (std::getenv("MIM_FUSION_DEBUG"))
            std::fprintf(stderr, "[target_map] REJECTED (%s stages=%llu): %s\n", std::string(target.name).c_str(),
                         (unsigned long long)cand.cost.stages, v.what.c_str());
        return false;
    }
}

Result finalize_target_frontier(const Spec& spec,
                                const Options& opts,
                                const TargetSpec& target,
                                std::vector<TargetCandidate>& cands) {
    Result res;
    res.states      = cands.size();
    res.transitions = cands.size();
    if (cands.empty()) return res;

    // Sort all candidates by analytical latency (`est_ns`, then physical traffic).
    std::ranges::stable_sort(cands, [](const TargetCandidate& a, const TargetCandidate& b) {
        return a.cost < b.cost;
    });

    size_t k_limit = std::max<size_t>(1, opts.top_k);
    std::vector<TargetCandidate> verified;
    std::vector<bool> tried(cands.size(), false);
    std::map<u64, size_t> per_bucket_verified;
    size_t max_verify_attempts = std::max<size_t>(k_limit * 4, 32);
    size_t attempts            = 0;

    auto try_idx = [&](size_t idx) -> bool {
        if (tried[idx]) return false;
        tried[idx] = true;
        ++attempts;
        if (!verify_target_candidate(spec, opts, target, cands[idx])) {
            ++res.pruned;
            return false;
        }
        per_bucket_verified[cands[idx].bucket_key]++;
        verified.push_back(std::move(cands[idx]));
        return true;
    };

    // Pass 1: Verify the globally fastest candidate first, plus up to 2 per structural bucket for diversity.
    for (size_t i = 0; i < cands.size() && verified.size() < k_limit && attempts < max_verify_attempts; ++i) {
        if (!verified.empty() && per_bucket_verified[cands[i].bucket_key] >= 2) continue;
        try_idx(i);
    }

    // Pass 2: Fill remaining top-k slots from next fastest candidates across any bucket.
    for (size_t i = 0; i < cands.size() && verified.size() < k_limit && attempts < max_verify_attempts; ++i)
        try_idx(i);

    // Pass 3: Always ensure a minimal-scratch fallback (e.g. peak == 0) is verified if not already present,
    // so callers with tight `select(cells)` budgets always find a valid plan.
    u64 min_peak_seen = std::numeric_limits<u64>::max();
    for (const auto& v : verified)
        min_peak_seen = std::min(min_peak_seen, v.cost.peak);
    if (min_peak_seen > 0) {
        std::vector<size_t> by_peak;
        for (size_t i = 0; i < cands.size(); ++i)
            if (!tried[i] && cands[i].cost.peak < min_peak_seen) by_peak.push_back(i);
        std::ranges::stable_sort(by_peak, [&](size_t a, size_t b) {
            return std::tie(cands[a].cost.peak, cands[a].cost.est_ns)
                 < std::tie(cands[b].cost.peak, cands[b].cost.est_ns);
        });
        size_t fb_attempts = 0;
        for (size_t idx : by_peak) {
            if (++fb_attempts > 4) break;
            if (try_idx(idx)) {
                min_peak_seen = std::min(min_peak_seen, verified.back().cost.peak);
                if (min_peak_seen == 0) break;
            }
        }
    }

    std::ranges::stable_sort(verified, [](const TargetCandidate& a, const TargetCandidate& b) {
        return a.cost < b.cost;
    });

    // Deduplicate identical `(est_ns, peak, stages, bucket_key)` plans to keep the top-k frontier crisp.
    std::vector<TargetCandidate> unique_verified;
    for (auto& c : verified) {
        bool dup = std::ranges::any_of(unique_verified, [&](const TargetCandidate& u) {
            return u.cost.est_ns == c.cost.est_ns && u.cost.peak == c.cost.peak && u.cost.stages == c.cost.stages
                && u.bucket_key == c.bucket_key;
        });
        if (!dup) unique_verified.push_back(std::move(c));
    }

    for (auto& c : unique_verified) {
        if (std::getenv("MIM_FUSION_DEBUG"))
            std::fprintf(stderr, "[target_map] VERIFIED (%s stages=%llu est_us=%.2f peak=%llu traffic=%llu)\n",
                         std::string(target.name).c_str(), (unsigned long long)c.cost.stages,
                         double(c.cost.est_ns) / 1000.0, (unsigned long long)c.cost.peak,
                         (unsigned long long)c.cost.traffic);
        Plan p;
        p.cost            = c.cost;
        p.target_schedule = std::shared_ptr<const Node>(std::move(c.sched));
        res.plans.push_back(std::move(p));
    }
    return res;
}

NodeP try_parallelize_cpu_plan(const Spec& spec, const Plan& plan, const TargetSpec& target) {
    auto root = plan.schedule();
    if (!root || root->kind != Sched_ctor::Block) return nullptr;

    bool any_par = false;
    for (size_t si = 0; si < plan.stages.size() && si < root->kids.size(); ++si) {
        const auto& st = plan.stages[si];
        auto& kid      = root->kids[si];
        if (st.roots.empty()) continue;
        size_t r0 = st.roots[0];
        u64 work  = 1;
        for (auto d : spec.vals[r0].dims)
            work *= spec.ext[d];
        for (auto d : spec.vals[r0].red)
            work *= spec.ext[d];
        if (work < 16384) continue;

        std::optional<size_t> par_ax;
        for (auto d : spec.vals[r0].dims) {
            if (spec.ext[d] < 4) continue;
            bool shared = true;
            for (auto rv : st.roots)
                if (!has_axis(spec.vals[rv].dims, d)) shared = false;
            if (shared && (!st.tile || st.tile->d != d)) {
                par_ax = d;
                break;
            }
        }
        if (!par_ax) continue;
        u64 ext   = spec.ext[*par_ax];
        u64 chunk = std::max<u64>(1, ceil_div_u64(ext, target.num_exec_units * 4));
        if (ceil_div_u64(ext, chunk) < 2) continue;

        if (kid->kind == Sched_ctor::Over && !kid->tiles.empty() && kid->tiles[0].d == *par_ax) {
            kid->par         = true;
            kid->at          = target.cta_level;
            kid->at_n        = 1;
            kid->par_units   = auto_sz();
            kid->tiles[0].ts = lit_sz(chunk);
            any_par          = true;
        } else {
            kid     = mk_core_over(target, {{*par_ax, lit_sz(chunk)}}, std::move(kid));
            any_par = true;
        }
    }
    return any_par ? std::move(root) : nullptr;
}

} // namespace mim::plug::sched::ir::fusion
