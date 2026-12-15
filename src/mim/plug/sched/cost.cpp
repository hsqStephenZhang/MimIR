#include "mim/plug/sched/cost.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace mim::plug::sched::ir::fusion {

Occupancy compute_occupancy(const TargetSpec& target, u64 nt, u64 smem_bytes, u64 regs_per_thr, u64 grid_ctas) {
    if (!target.is_gpu || nt == 0 || nt > target.max_cta_threads || smem_bytes > target.max_smem_bytes
        || regs_per_thr > target.max_regs_per_thread)
        return {0, 0, 0.0};
    u64 warp_sz    = std::max<u64>(1, target.warp_size);
    u64 cta_warps  = ceil_div_u64(nt, warp_sz);
    // NVIDIA SMs partition register files across 4 SMSPs (16384 regs/SMSP) in 256-reg/warp (8 reg/thread) chunks:
    // a CTA with W > 4 warps places ceil(W/4) warps on its busiest SMSP (e.g. W=6 consumes 8 warps' per-SMSP budget).
    u64 smsp_warps = (cta_warps > 4) ? (4 * ceil_div_u64(cta_warps, 4)) : cta_warps;
    u64 reg_gran   = ceil_div_u64(regs_per_thr, 8) * 8;
    u64 by_thr     = target.max_threads_per_unit / nt;
    u64 by_smem    = smem_bytes ? (target.max_smem_bytes / smem_bytes) : target.max_ctas_per_unit;
    u64 by_regs = regs_per_thr ? (target.max_regs_per_cta / (smsp_warps * warp_sz * reg_gran)) : target.max_ctas_per_unit;
    u64 ctas    = std::min({target.max_ctas_per_unit, by_thr, by_smem, by_regs});
    if (ctas == 0) return {0, 0, 0.0};
    u64 cap    = std::max<u64>(1, target.num_exec_units) * ctas;
    u64 work   = std::max<u64>(1, grid_ctas);
    u64 waves  = ceil_div_u64(work, cap);
    double eff = double(work) / double(waves * cap);
    return {ctas, waves, eff};
}

std::pair<u64, u64> physical_access_bytes(const Spec& spec,
                                          size_t consumer_v,
                                          const Access& access,
                                          const Ranges& tile_ranges,
                                          u64 elem_bytes,
                                          u64 sector_bytes) {
    if (elem_bytes == 0) elem_bytes = 4;
    if (sector_bytes == 0) sector_bytes = 32;

    const auto& cv = spec.vals[consumer_v];
    // Total logical elements iterated in this tile for `consumer_v` (over its own dims and reductions).
    u64 total_iters = 1;
    for (auto d : cv.dims)
        total_iters *= u64(std::max<Int>(0, tile_ranges[d].size()));
    for (auto d : cv.red)
        total_iters *= u64(std::max<Int>(0, tile_ranges[d].size()));
    if (total_iters == 0) return {0, 0};

    // Scalar or 0-D source: single element broadcast -> 1 sector.
    if (access.idx.empty()) return {elem_bytes, sector_bytes};

    // Collect source footprint per coordinate axis to compute unique accessed box and inner contiguity.
    // `coord_spans` is the extent of the bounding box per source coordinate; `coord_uniq` bounds the distinct
    // coordinates actually visited (a strided `X[2*i]` over 32 iterations spans 63 cells but touches 32).
    std::vector<u64> coord_spans(access.idx.size(), 1);
    std::vector<u64> coord_uniq(access.idx.size(), 1);
    Int inner_lo = 0;
    for (size_t i = 0; i < access.idx.size(); ++i) {
        const auto& cut = access.idx[i];
        Int lo = Int(cut.shift), hi = Int(cut.shift);
        u64 visits = 1;
        for (const auto& t : cut.terms) {
            Int rlo = tile_ranges[t.d].lo;
            Int rhi = std::max(rlo, tile_ranges[t.d].hi - 1);
            lo += Int(t.c) * rlo;
            hi += Int(t.c) * rhi;
            if (t.c != 0) visits *= u64(std::max<Int>(1, tile_ranges[t.d].size()));
        }
        Int den        = std::max<Int>(1, Int(cut.den));
        Int span_elems = (hi / den) - (lo / den) + 1;
        coord_spans[i] = u64(std::max<Int>(1, span_elems));
        coord_uniq[i]  = std::min(coord_spans[i], visits);
        if (i + 1 == access.idx.size()) inner_lo = lo / den;
    }
    // Sectors a run of `bytes` touches when it starts `inner_lo` elements into a row whose base is sector-aligned.
    // A run that starts 4 bytes into a 32-byte sector and is 32 bytes long touches two sectors, not one.
    u64 lead_bytes  = (u64(std::max<Int>(0, inner_lo)) * elem_bytes) % sector_bytes;
    auto run_sector = [&](u64 bytes) { return ceil_div_u64(lead_bytes + bytes, sector_bytes); };

    // Identify the innermost varying axis of the consumer (last non-unit axis in `dims`, or `red` if all dims are 1).
    std::optional<size_t> inner_iter_ax;
    for (auto it = cv.dims.rbegin(); it != cv.dims.rend(); ++it)
        if (tile_ranges[*it].size() > 1) {
            inner_iter_ax = *it;
            break;
        }
    if (!inner_iter_ax) {
        for (auto it = cv.red.rbegin(); it != cv.red.rend(); ++it)
            if (tile_ranges[*it].size() > 1) {
                inner_iter_ax = *it;
                break;
            }
    }

    // Unique logical footprint elements in the source box.
    u64 unique_elems = 1;
    for (u64 sp : coord_uniq)
        unique_elems *= sp;
    u64 logical_b = unique_elems * elem_bytes;

    // Inspect how the consumer's innermost varying axis maps onto the source tensor's innermost coordinate.
    const auto& last_cut = access.idx.back();
    u64 outer_lines      = 1;
    for (size_t i = 0; i + 1 < coord_uniq.size(); ++i)
        outer_lines *= coord_uniq[i];

    // Check if the innermost coordinate varies with stride `c` along `inner_iter_ax`.
    Int inner_coeff = 0;
    if (inner_iter_ax && last_cut.den == 1) {
        for (const auto& t : last_cut.terms)
            if (t.d == *inner_iter_ax) inner_coeff += Int(t.c);
    }

    // Check if `inner_iter_ax` instead varies an OUTER source coordinate (strided / transposed column read!).
    bool varies_outer_coord = false;
    if (inner_iter_ax) {
        for (size_t i = 0; i + 1 < access.idx.size(); ++i)
            for (const auto& t : access.idx[i].terms)
                if (t.d == *inner_iter_ax && t.c != 0) varies_outer_coord = true;
    }

    u64 phys_b = 0;
    if (inner_coeff == 1 && !varies_outer_coord) {
        // Coalesced unit-stride access along innermost source dimension:
        // each contiguous run touches `ceil(run * elem_bytes / sector_bytes)` sectors.
        u64 run_bytes = coord_spans.back() * elem_bytes;
        phys_b        = outer_lines * run_sector(run_bytes) * sector_bytes;
    } else if (inner_coeff > 1 && !varies_outer_coord) {
        // Strided access along innermost dimension (e.g. `X[2*i]`):
        // if stride < sector, packed into span sectors; otherwise every element triggers a distinct sector.
        u64 stride_b = u64(inner_coeff) * elem_bytes;
        if (stride_b >= sector_bytes) {
            u64 steps = inner_iter_ax ? u64(tile_ranges[*inner_iter_ax].size()) : coord_spans.back();
            phys_b    = outer_lines * steps * sector_bytes;
        } else {
            u64 span_bytes = coord_spans.back() * elem_bytes;
            phys_b         = outer_lines * run_sector(span_bytes) * sector_bytes;
        }
    } else if (varies_outer_coord && inner_coeff == 0) {
        // Transposed / column-major access on row-major storage:
        // adjacent SIMD lanes or warp threads hit distinct rows separated by row stride -> 1 sector per lane/row!
        u64 inner_run_elems = coord_spans.back();
        phys_b              = outer_lines * inner_run_elems * sector_bytes;
    } else {
        // Broadcast or general affine access: bill each distinct row rounded up to sector granularity.
        u64 row_bytes = coord_spans.back() * elem_bytes;
        phys_b        = outer_lines * ceil_div_u64(row_bytes, sector_bytes) * sector_bytes;
    }
    return {logical_b, std::max(logical_b, phys_b)};
}

namespace {

u64 cpu_scope_peak(const Prog& prog, const std::vector<Stmt>& stmts, u64 cur_live) {
    u64 peak = cur_live;
    for (const auto& st : stmts) {
        if (st.k == StK::For) {
            u64 added = 0;
            for (size_t b : st.allocs)
                if (b < prog.bufs.size() && !prog.bufs[b].param)
                    added += u64(std::max<Int>(0, prog.bufs[b].cells));
            peak = std::max(peak, cur_live + added);
            peak = std::max(peak, cpu_scope_peak(prog, st.body, cur_live + added));
        } else if (st.k == StK::When || st.k == StK::Atom) {
            peak = std::max(peak, cpu_scope_peak(prog, st.body, cur_live));
        }
    }
    return peak;
}

} // namespace

u64 lowered_scratch_cells(const Prog& prog, const TargetSpec& target, u64 elem_bytes) {
    if (target.is_gpu) {
        u64 smem_b = peak_smem_bytes(prog, target);
        return ceil_div_u64(smem_b, std::max<u64>(1, elem_bytes));
    }
    // Top-level `prog.allocs` hold inter-stage global DRAM tensors (accounted in `traffic`);
    // on-chip scratch (`peak`) counts loop-scoped local buffers (L1/L2/L3 panels, carries, keeps).
    return cpu_scope_peak(prog, prog.body, 0);
}

Cost evaluate_gpu_stage(const TargetSpec& target, const GpuStageMetrics& m) {
    auto occ = compute_occupancy(target, m.nt, m.smem_bytes, m.regs_per_thr, m.grid_ctas);
    if (occ.ctas_per_sm == 0) {
        return Cost{u64(std::max(1.0, m.matrix_flops + m.scalar_flops + m.sfu_flops)),
                    u64(m.cta_logical_bytes),
                    ceil_div_u64(m.smem_bytes, std::max<u64>(1, m.elem_bytes)),
                    1,
                    std::numeric_limits<u64>::max() / 4,
                    u64(m.cta_phys_bytes)};
    }

    double phys_b  = std::max(m.cta_logical_bytes, m.cta_phys_bytes);
    double ideal_b = std::max(m.ideal_hbm_bytes, 1.0);

    // Exact straggler-SM load balance, resident occupancy, and Ampere/Hopper 4-SMSP warp saturation.
    // When `grid` CTAs run across `S` SMs, the busiest SM executes `ceil(grid / S)` CTAs and at most
    // `active_ctas = min(ctas_per_sm, ceil(grid / S))` concurrently.
    u64 num_sms      = std::max<u64>(1, target.num_exec_units);
    u64 work_ctas    = std::max<u64>(1, m.grid_ctas);
    u64 max_per_sm   = ceil_div_u64(work_ctas, num_sms);
    u64 active_ctas  = std::min(occ.ctas_per_sm, max_per_sm);
    double sm_bal    = double(work_ctas) / double(num_sms * max_per_sm);
    // Never add a constant floor when `grid < S` (idle SMs do zero work); mild 0.08 tail-overlap only for multi-wave.
    double wave_fac  = (work_ctas < num_sms) ? sm_bal : (0.08 + 0.92 * sm_bal);

    // L2 cache residency model parameterized strictly by `target.l2_bytes` and `target.l2_gbps`.
    // Each SM has a finite L2 port (~l2_gbps / num_sms); the busiest SM transfers `max_per_sm * (phys_b / work_ctas)`
    // bytes, so aggregate L2 throughput scales with `wave_fac` (generalizing `active_sms / num_sms` to tail waves).
    double l2_cap    = std::max(1.0, double(target.l2_bytes));
    double ws_ratio  = m.working_set_bytes / l2_cap;
    double l2_miss   = (ws_ratio <= 0.75) ? 0.10 : (ws_ratio <= 1.25 ? 0.30 : 0.65);
    double eff_hbm   = (1.0 - l2_miss) * std::min(ideal_b, phys_b) + l2_miss * phys_b;
    double hbm_us    = eff_hbm / (std::max(1.0, target.dram_gbps) * 1e3);
    double eff_l2_bw = std::max(1.0, target.l2_gbps) * wave_fac;
    double l2_us     = phys_b / (eff_l2_bw * 1e3);
    // Global->SMEM copy thread utilization (mirrors `sgpu.mim:run`'s `nt % (cols/8) == 0` distribution guard).
    double fill_eff  = std::clamp(m.fill_copy_eff, 0.05, 1.0);
    double mem_us    = std::max(hbm_us, l2_us) / fill_eff;

    double warps_sm  = double(active_ctas * std::max<u64>(1, m.warps_per_cta));
    // When SMEM/register footprint limits residency to 1 CTA/SM (`occ.ctas_per_sm == 1`) on a multi-wave or long
    // K-reduction loop (`max_per_sm >= 2 || k_steps >= 16`), every `bar.sync` and `cp.async.wait_group` drains all
    // 4 SMSPs on that SM with no second CTA to overlap (measured ~22-24% slowdown on SM80 at equal 8 warps/SM).
    bool smem_barrier_throttled
        = (m.k_steps > 1 && m.smem_bytes > 0 && occ.ctas_per_sm == 1 && (max_per_sm >= 2 || m.k_steps >= 16));
    double sync_eff             = (active_ctas >= 3)     ? 1.00
                                : (active_ctas == 2)     ? 0.99
                                : smem_barrier_throttled ? ((m.pipe_stages >= 3 && m.warps_per_cta >= 8) ? 0.78 : 0.74)
                                                         : ((m.pipe_stages >= 3 && m.warps_per_cta >= 8) ? 0.93 : 0.86);
    u64 w_cta       = std::max<u64>(1, m.warps_per_cta);
    double smsp_bal = (w_cta > 4) ? (double(w_cta) / double(4 * ceil_div_u64(w_cta, 4))) : 1.0;
    double sched_eff = (0.85 + 0.15 * std::min(1.0, double(w_cta) / 4.0)) * (0.35 + 0.65 * smsp_bal);
    // Each SM has 4 SMSPs (4 Tensor Core pipes): up to 4 warps/SM scales linearly with active SMSPs,
    // and 4..16 warps/SM (1..4 warps/SMSP) progressively hides HMMA/LDSM/L2 latency (0.78 -> 0.90 -> 0.96 -> 1.00).
    double smsp_frac = std::min(1.0, warps_sm / 4.0);
    double ilp_hide  = (warps_sm >= 16.0) ? 1.00
                     : (warps_sm >= 12.0) ? (0.96 + 0.04 * (warps_sm - 12.0) / 4.0)
                     : (warps_sm >= 8.0)  ? (0.90 + 0.06 * (warps_sm - 8.0) / 4.0)
                                          : (0.78 + 0.12 * std::max(0.0, (warps_sm - 4.0) / 4.0));
    double warp_eff  = smsp_frac * ilp_hide;
    double hide_eff  = warp_eff * sync_eff * sched_eff;
    double eff_util  = std::max(0.01, hide_eff * wave_fac);

    // First-principles async pipeline stall model derived from SM clock, L2 latency, and per-SM fill bandwidth:
    //   avail_clk = (S - 1 - (o2_ring ? 1/K_g : 0)) * t_step_clk
    //   land_clk  = eff_lat + (active_ctas * stage_bytes) / (eff_fill_bw * fill_eff)
    // When `land_clk > avail_clk`, the async ring stalls by `land_clk / avail_clk` on every K-step.
    double pipe_stall  = 1.0;
    double prologue_us = 0.0;
    double stage_b     = (m.stage_smem_bytes > 0)
                           ? double(m.stage_smem_bytes)
                           : ((m.pipe_stages > 0 && m.smem_bytes > 0) ? double(m.smem_bytes) / double(m.pipe_stages) : 0.0);
    if (m.k_steps > 1) {
        if (m.smem_bytes == 0) {
            // Un-tiled K-loop issues global/L2 loads on every reduction step with no SMEM staging or prefetch ring.
            pipe_stall = 1.40;
        } else if (m.pipe_stages <= 1) {
            pipe_stall = 1.25;
        } else if (m.matrix_flops > 0.0 && target.peak_matrix_tflops > 0.0 && stage_b > 0.0 && target.sm_clock_ghz > 0.0) {
            double step_flops_cta = m.matrix_flops / std::max(1.0, double(work_ctas) * double(m.k_steps));
            double mma_fpc_sm     = (target.peak_matrix_tflops * 1000.0) / (double(num_sms) * target.sm_clock_ghz);
            double t_step_clk     = std::max(1.0, double(active_ctas) * step_flops_cta / std::max(1.0, mma_fpc_sm));
            double kg             = std::max(1.0, double(std::max<u64>(16, m.bk_step)) / 16.0);
            double avail_stages   = std::max(0.5, double(m.pipe_stages - 1) - (m.o2_ring ? (1.0 / kg) : 0.0));
            double avail_clk      = avail_stages * t_step_clk;
            double eff_lat        = target.l2_lat_clk * (1.0 + 0.55 * l2_miss);
            double dram_b_per_clk = target.dram_gbps / (double(num_sms) * target.sm_clock_ghz);
            double eff_bw         = (1.0 - l2_miss) * target.fill_bw_b_per_clk
                                  + l2_miss * std::min(target.fill_bw_b_per_clk, dram_b_per_clk);
            double land_clk       = eff_lat + (double(active_ctas) * stage_b) / std::max(1.0, eff_bw * fill_eff);
            pipe_stall            = (land_clk > avail_clk) ? (land_clk / avail_clk) : 1.0;
            // First-stage cold prologue before k=0 MMA can begin (scaled by waves on the busiest SM).
            double waves_sm       = std::ceil(double(max_per_sm) / std::max(1.0, double(active_ctas)));
            prologue_us           = waves_sm * (land_clk / (target.sm_clock_ghz * 1e3));
        } else {
            pipe_stall = (m.pipe_stages >= 4) ? 1.00 : (m.pipe_stages == 3 ? 1.03 : 1.11);
        }
    }

    // Occupancy drops from register usage are already modeled in `compute_occupancy` (including 8-reg/thr SMSP
    // allocation granularity); only guard the brink of the hard 255 spill cliff (>248 regs/thr).
    double reg_pen  = (m.regs_per_thr > 248) ? (1.0 + 0.015 * double(m.regs_per_thr - 248)) : 1.00;
    double smem_pen = (target.l1_bytes > 0 && m.smem_bytes > target.l1_bytes && occ.ctas_per_sm < 2) ? 1.04 : 1.00;

    // Matrix (Tensor Core) pipe time.
    double tc_us = 0.0;
    if (m.matrix_flops > 0.0 && target.peak_matrix_tflops > 0.0) {
        // LDSM:HMMA instruction balance per warp tile; CUTLASS O2 fragment double-buffering overlaps ldmatrix with MMA.
        double atom_ldsm  = (m.mma_tile_n >= 16) ? 0.55 : 1.00;
        double ldsm_ratio = (m.warp_m > 0 && m.warp_n > 0)
                              ? atom_ldsm * (16.0 / double(m.warp_m) + 16.0 / double(m.warp_n))
                              : 1.0;
        double tc_to_simt = target.peak_matrix_tflops / std::max(1.0, target.peak_scalar_tflops);
        double ldsm_w     = std::clamp(0.45 + 0.055 * tc_to_simt, 0.65, 1.40) * (m.o2_ring ? 0.70 : 1.0);
        double bank_pen   = 1.0 + 0.18 * std::max(0.0, m.smem_bank_conflicts - 1.0);
        double ldsm_pen   = (1.0 + ldsm_w * 0.25 * ldsm_ratio) * bank_pen;
        double bk_pen     = (m.bk_step > 0 && m.bk_step <= 16) ? 1.10 : 1.00;
        tc_us = (m.matrix_flops / (target.peak_matrix_tflops * 1e6)) * ldsm_pen * bk_pen * reg_pen * smem_pen
              * pipe_stall / std::max(0.01, eff_util);
    }

    // SIMT scalar/ALU pipe time (with per-thread register blocking arithmetic intensity factor).
    double simt_us = 0.0;
    if (m.scalar_flops > 0.0) {
        double ai_pen = 1.0 + 0.55 * (1.0 / double(std::max<u64>(1, m.reg_tile_m))
                                      + 1.0 / double(std::max<u64>(1, m.reg_tile_n)));
        if (m.smem_bytes > 0 && m.smem_bank_conflicts > 1.0)
            ai_pen *= (1.0 + 0.12 * (m.smem_bank_conflicts - 1.0));
        simt_us = (m.scalar_flops / (std::max(0.1, target.peak_scalar_tflops) * 1e6)) * ai_pen * reg_pen * pipe_stall
                / std::max(0.01, eff_util);
    }

    // SFU / softmax / rescaling pipe time (runs concurrently with TC when both active, partial overlap).
    double sfu_us = 0.0;
    if (m.sfu_flops > 0.0) {
        sfu_us = (m.sfu_flops / (std::max(0.1, target.peak_scalar_tflops) * 1e6)) * reg_pen / std::max(0.01, eff_util);
    }

    // Multi-pipe overlap: max pipe + partial serialization of concurrent pipes (09 §5.2).
    double main_comp = std::max(tc_us, simt_us) + 0.5 * std::min(tc_us, simt_us);
    double comp_us   = main_comp + (tc_us > 0.0 ? 0.65 * sfu_us : sfu_us);

    // Per-k-step CTA barrier + loop-control overhead on the busiest SM (wait stalls are modeled by `pipe_stall`).
    // Under CUTLASS O2 (`o2_ring`), `wait_group` + `bar.sync` overlap with the final k-group's MMAs.
    double per_step_sync_us = m.o2_ring ? 0.015 : 0.030;
    double sync_us          = (m.k_steps > 1 && m.smem_bytes > 0)
                                ? (double(m.k_steps) * double(max_per_sm) * per_step_sync_us)
                                      / std::max(1.0, double(active_ctas) * 0.75)
                                : 0.0;

    double total_us
        = target.launch_us + std::max(mem_us, comp_us) + 0.20 * std::min(mem_us, comp_us) + sync_us + prologue_us;
    u64 total_ops   = u64(std::max<long long>(1, std::llround(m.matrix_flops + m.scalar_flops + m.sfu_flops)));
    u64 est_ns      = u64(std::max<long long>(1, std::llround(total_us * 1000.0)));

    Cost c;
    c.steps        = total_ops;
    c.traffic      = u64(std::llround(m.cta_logical_bytes));
    c.phys_traffic = u64(std::llround(phys_b));
    c.peak         = ceil_div_u64(m.smem_bytes, std::max<u64>(1, m.elem_bytes));
    c.stages       = 1;
    c.est_ns       = est_ns;
    return c;
}

Cost evaluate_cpu_stage(const TargetSpec& target, const CpuStageMetrics& m) {
    u64 cores       = std::max<u64>(1, target.num_exec_units);
    u64 tasks       = std::max<u64>(1, m.par_tasks);
    u64 active      = std::min(cores, tasks);
    double wave_eff = double(tasks) / double(ceil_div_u64(tasks, active) * active);
    // Oversubscription smooths heterogeneous core (P+E) imbalance under OpenMP scheduling.
    double oversub  = double(tasks) / double(active);
    double dyn_bal  = (tasks <= 1) ? 1.0 : std::min(1.0, 0.70 + 0.15 * oversub);

    u64 W           = std::max<u64>(1, target.simd_lanes);
    u64 nr          = std::max<u64>(1, m.nr);
    u64 mr          = std::max<u64>(1, m.mr);
    u64 nvecs       = ceil_div_u64(nr, W);
    u64 acc_regs    = mr * nvecs;

    double reg_eff = 1.0 / double(W);
    if (m.is_vectorized && W > 1) {
        double vec_eff         = double(std::min(m.active_n, nr)) / double(nvecs * W);
        double vloads_per_vfma = 1.0 / double(nvecs) + 1.0 / double(mr);
        double load_eff        = std::min(1.0, 0.85 / vloads_per_vfma);
        double lat_target      = target.num_vec_regs >= 32 ? 16.0 : 12.0;
        double lat_eff         = std::min(1.0, 0.65 + 0.35 * double(acc_regs) / lat_target);
        double tail_m          = double(m.active_m) / double(ceil_div_u64(m.active_m, mr) * mr);
        double tail_n          = double(m.active_n) / double(ceil_div_u64(m.active_n, nr) * nr);
        double tail_eff        = 0.80 + 0.20 * tail_m * tail_n;
        reg_eff                = std::max(0.10, vec_eff * load_eff * lat_eff * tail_eff);
    } else if (!m.is_vectorized && W > 1) {
        // Scalar non-vectorized loop uses 1 of W SIMD lanes and suffers unblocked load pressure.
        reg_eff = 0.5 / double(W);
    }

    // Soft L1d / L2 residency penalties (09 §5.2: soft capacity enters cost, never validity).
    double l1_cap = std::max(1.0, double(target.l1_bytes));
    double l2_cap = std::max(1.0, double(target.l2_bytes));
    double l1_pen = (m.l1_work_bytes <= l1_cap * 0.75) ? 1.0 : (1.0 + 0.25 * (m.l1_work_bytes / l1_cap - 0.75));
    double l2_pen = (m.l2_work_bytes <= l2_cap * 0.85) ? 1.0 : (1.0 + 0.35 * (m.l2_work_bytes / l2_cap - 0.85));

    double conflict_pen = 1.0;
    if (m.unpacked_b_conflict) conflict_pen *= 1.35;
    if (m.unpacked_a_conflict) conflict_pen *= 1.18;

    double core_gflops = target.peak_scalar_tflops * 1e3; // TFLOPS -> GFLOPS
    double eff_gflops  = std::max(1.0, core_gflops * double(active) * wave_eff * dyn_bal * reg_eff
                                           / (l1_pen * l2_pen * conflict_pen));
    double comp_us     = m.flops / (eff_gflops * 1e3);
    double epi_us      = m.epi_ops / (std::max(1.0, core_gflops * 0.5 * double(active)) * 1e3);

    double pack_us = 0.0;
    if (m.pack_a_bytes > 0.0)
        pack_us += m.pack_a_bytes / (std::max(1.0, target.l2_gbps * double(active) * 0.45) * 1e3);
    if (m.pack_b_bytes > 0.0) {
        double bw = m.pack_b_parallel ? (target.l2_gbps * double(active) * 0.45) : (target.l2_gbps * 0.55);
        pack_us += m.pack_b_bytes / (std::max(1.0, bw) * 1e3);
    }

    double phys_dram = std::max(m.dram_logical_b, m.dram_phys_b);
    double mem_us    = phys_dram / (std::max(1.0, target.dram_gbps) * 1e3);
    double omp_us    = (tasks > 1) ? double(m.barriers) * target.launch_us : 0.0;

    double compute_total = comp_us + pack_us + epi_us + m.extra_compute_us;
    double total_us      = omp_us + std::max(mem_us, compute_total) + 0.15 * std::min(mem_us, compute_total);

    Cost c;
    c.steps        = u64(std::max<long long>(1, std::llround(m.flops + m.epi_ops)));
    c.traffic      = u64(std::llround(m.dram_logical_b));
    c.phys_traffic = u64(std::llround(phys_dram));
    c.peak         = m.scratch_cells;
    c.stages       = 1;
    c.est_ns       = u64(std::max<long long>(1, std::llround(total_us * 1000.0)));
    return c;
}

Cost combine_stage_costs(const Cost& a, const Cost& b, const TargetSpec& target, u64 inter_stage_bytes) {
    Cost out;
    out.steps        = a.steps + b.steps;
    out.traffic      = a.traffic + b.traffic + inter_stage_bytes;
    out.phys_traffic = a.phys_traffic + b.phys_traffic + inter_stage_bytes;
    out.peak         = std::max(a.peak, b.peak);
    out.stages       = a.stages + b.stages;
    u64 inter_ns     = inter_stage_bytes
                         ? u64(std::llround(double(inter_stage_bytes) / std::max(1.0, target.dram_gbps)))
                         : 0;
    out.est_ns       = a.est_ns + b.est_ns + inter_ns;
    return out;
}

} // namespace mim::plug::sched::ir::fusion
