#include <algorithm>
#include <format>
#include <limits>
#include <numeric>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "mim/plug/sched/math_spec.h"
#include "mim/plug/sched/prog.h"

namespace mim::plug::sched::ir {

namespace {

Int floor_div(Int a, Int b) { return a / b - (a % b != 0 && (a < 0) != (b < 0)); }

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

bool same_cta(const Team& a, const Team& b) { return a.cta_lo == b.cta_lo && a.cta_hi == b.cta_hi; }

bool has_gpu_launch(const std::vector<Stmt>& ss, const TargetSpec& target) {
    for (const auto& s : ss) {
        if (s.k == StK::For && (s.at == target.cta_level || s.at == target.thread_level || s.nt > 0)) return true;
        if (has_gpu_launch(s.body, target)) return true;
    }
    return false;
}

struct Machine {
    static constexpr Int unbounded = Int(1) << 40;

    enum class Space { Global, Shared, Reg };
    struct CellSync {
        u64 w_epoch = 0, r_epoch = 0, async_epoch = 0;
        Team w_team{}, r_team{};
        bool r_multi     = false;
        bool r_multi_cta = false;
    };

    const Prog& prog;
    const TargetSpec& target;
    bool structural = false;
    u64 override_nt = 0;
    std::vector<Int> vars;
    std::vector<std::vector<double>> bufs;
    std::vector<Space> space                = std::vector<Space>(prog.bufs.size(), Space::Global);
    std::vector<std::vector<Team>> held     = std::vector<std::vector<Team>>(prog.bufs.size());
    std::vector<std::vector<CellSync>> sync = std::vector<std::vector<CellSync>>(prog.bufs.size());
    std::vector<std::unordered_map<Int, CellSync>> global_sync =
        std::vector<std::unordered_map<Int, CellSync>>(prog.bufs.size());
    double dummy_cell = 0.0;
    Team team{};
    Int cta_nt  = 0;
    u64 epoch   = 1;
    bool kernel = false, atom = false, in_async = false, in_thread = false, calm = false, tail = false;
    /// The element moves of the wide copy atom being executed: (source buffer, source cell, destination buffer,
    /// destination cell), in program order.
    struct Move {
        size_t src, dst;
        Int from, to;
    };
    std::vector<Move>* window = nullptr;

    /// A wide copy atom is emitted as ONE transfer of `tile` consecutive elements from the address of its first
    /// element move (`sgpu.mim`, `fill_at`).  Its scalar body means the same only if, in this very invocation, it
    /// moves exactly that window: `tile` elements, cell `j` of the window to cell `j`, both ends aligned.  A layout
    /// may be a perfectly good bijection and still fail this, e.g. panels narrower than the transfer.
    void check_copy_window(const AtomSpec& spec, const std::vector<Move>& moves) const {
        if (moves.empty()) return; // Nothing is moved, so nothing is emitted for this invocation's body.
        Int tile = 1;
        for (auto d : spec.tile_shape)
            tile *= d;
        Int align = spec.in_contracts.empty() ? 1 : std::max<Int>(1, spec.in_contracts[0].align_elems);
        auto fail = [&](std::string why) {
            throw Violation{std::format("`{}` moves {} consecutive elements at once, but its body {}", spec.name, tile,
                                        why)};
        };
        if (Int(moves.size()) != tile) fail(std::format("moves {} elements", moves.size()));
        auto& m0 = moves.front();
        if (m0.from % align != 0 || m0.to % align != 0)
            fail(std::format("starts at cell {} of buffer {} and cell {} of buffer {}, not both multiples of {}",
                             m0.from, m0.src, m0.to, m0.dst, align));
        for (Int j = 0; j != tile; ++j) {
            auto& m = moves[j];
            if (m.src != m0.src || m.dst != m0.dst || m.from != m0.from + j || m.to != m0.to + j)
                fail(std::format("moves element {} from cell {} of buffer {} to cell {} of buffer {}, where the "
                                 "transfer moves cell {} to cell {}",
                                 j, m.from, m.src, m.to, m.dst, m0.from + j, m0.to + j));
        }
    }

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
        if (s.k != StK::For || s.at != target.thread_level || s.at_n == 0) return false;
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

    Team memory_actor(size_t buf, Int i) const {
        if (atom && prog.bufs[buf].execs > 1) return accessor(buf, i);
        if (in_thread) return team;
        return {team.cta_lo, team.cta_hi, 0, 1};
    }

    void check_shared_sync(size_t buf, Int i, const Team& t, bool read, bool write) {
        auto& c = sync[buf][size_t(i)];
        if (read) {
            if (c.async_epoch == epoch)
                throw Violation{std::format("{} read shared cell {} of buffer {} with pending async copy (missing wait/barrier)",
                                            show(t), i, buf)};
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
            if (c.async_epoch == epoch)
                throw Violation{std::format("{} overwrote shared cell {} of buffer {} while async copy is still pending",
                                            show(t), i, buf)};
            if (c.r_epoch == epoch && (c.r_multi || !same_team(t, c.r_team)))
                throw Violation{std::format("{} overwrote shared cell {} of buffer {} read by {} without a barrier",
                                            show(t), i, buf, show(c.r_team))};
            if (c.w_epoch == epoch && !same_team(t, c.w_team))
                throw Violation{std::format("{} wrote shared cell {} of buffer {} also written by {} without a barrier",
                                            show(t), i, buf, show(c.w_team))};
            c.w_epoch = epoch;
            c.w_team  = t;
            if (in_async) c.async_epoch = epoch;
        }
    }

    void check_global_sync(size_t buf, Int i, const Team& t, bool read, bool write) {
        auto& c = global_sync[buf][i];
        if (read) {
            if (c.w_epoch != 0) {
                if (!same_cta(t, c.w_team))
                    throw Violation{std::format("{} read global cell {} of buffer {} written by {} in the same kernel",
                                                show(t), i, buf, show(c.w_team))};
                if (c.w_epoch == epoch && !t.within(c.w_team))
                    throw Violation{std::format("{} read global cell {} of buffer {} written by {} without a barrier",
                                                show(t), i, buf, show(c.w_team))};
            }
            if (c.r_epoch == 0) {
                c.r_epoch     = epoch;
                c.r_team      = t;
                c.r_multi     = false;
                c.r_multi_cta = false;
            } else {
                if (!same_cta(t, c.r_team)) c.r_multi_cta = true;
                if (c.r_epoch != epoch) {
                    c.r_epoch = epoch;
                    c.r_team  = t;
                    c.r_multi = false;
                } else if (!same_team(t, c.r_team)) {
                    c.r_multi = true;
                }
            }
        }
        if (write) {
            if (c.w_epoch != 0) {
                if (!same_cta(t, c.w_team))
                    throw Violation{
                        std::format("{} wrote global cell {} of buffer {} also written by {} in the same kernel",
                                    show(t), i, buf, show(c.w_team))};
                if (c.w_epoch == epoch && !same_team(t, c.w_team))
                    throw Violation{
                        std::format("{} wrote global cell {} of buffer {} also written by {} without a barrier",
                                    show(t), i, buf, show(c.w_team))};
            }
            if (c.r_epoch != 0) {
                if (c.r_multi_cta || !same_cta(t, c.r_team))
                    throw Violation{
                        std::format("{} overwrote global cell {} of buffer {} read by {} in the same kernel", show(t),
                                    i, buf, show(c.r_team))};
                if (c.r_epoch == epoch && (c.r_multi || !same_team(t, c.r_team)))
                    throw Violation{
                        std::format("{} overwrote global cell {} of buffer {} read by {} without a barrier", show(t), i,
                                    buf, show(c.r_team))};
            }
            c.w_epoch = epoch;
            c.w_team  = t;
        }
    }

    double& at(size_t buf, const Ex& idx, bool read = true, bool write = false) {
        auto i = ex(idx);
        if (prog.bufs[buf].repl > 1) {
            if (team.lo < 0 || team.hi - team.lo != 1)
                throw Violation{std::format("replicated register buffer {} accessed outside a lane team", buf)};
            i += (team.lo % prog.bufs[buf].repl) * prog.bufs[buf].own;
        }
        Int cap = prog.bufs[buf].cells;
        if (i < 0 || i >= cap)
            throw Violation{std::format("the loop program accesses buffer {} at {} of {}", buf, i, cap)};
        if (prog.bufs[buf].own != 0 || space[buf] == Space::Reg) {
            auto t = accessor(buf, i);
            if (kernel && cta_nt > 0 && prog.bufs[buf].own > 0 && prog.bufs[buf].execs == 0
                && prog.bufs[buf].cells > cta_nt * prog.bufs[buf].own) {
                if (t.lo < 0 || t.hi - t.lo != 1 || (i / prog.bufs[buf].own) % cta_nt != t.lo)
                    throw Violation{std::format("{} accessed striped register cell {} of buffer {} (expected thread {})",
                                                show(t), i, buf, (i / prog.bufs[buf].own) % cta_nt)};
            }
            auto& h = held[buf][size_t(i)];
            if (read && !t.within(h))
                throw Violation{
                    std::format("{} read register cell {} of buffer {}, which {} hold", show(t), i, buf, show(h))};
            if (write) h = t;
        } else if (kernel && space[buf] == Space::Shared) {
            check_shared_sync(buf, i, memory_actor(buf, i), read, write);
        } else if (kernel && space[buf] == Space::Global) {
            check_global_sync(buf, i, memory_actor(buf, i), read, write);
        }
        return structural ? dummy_cell : bufs[buf][size_t(i)];
    }

    double sc(const Sc& s) {
        if (structural) {
            switch (s->k) {
                case ScK::Load: (void)at(s->buf, s->idx); return 0.0;
                case ScK::Guard:
                case ScK::Comb:
                case ScK::Op:
                    for (const auto& a : s->args)
                        sc(a);
                    return 0.0;
                case ScK::Ident:
                case ScK::Count: return 0.0;
            }
            return 0.0;
        }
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
            if (kernel && cta_nt > 0 && info.own > 0) {
                if (info.execs > 1 && info.cells > cta_nt * info.own)
                    throw Violation{std::format("buffer {} needs {} executors of {} cells, exceeding CTA's {} threads", b,
                                                (info.cells + info.own - 1) / info.own, info.own, cta_nt)};
                if (info.execs == 0 && info.cells > cta_nt * info.own && info.cells % (cta_nt * info.own) != 0)
                    throw Violation{std::format(
                        "lane-dealt buffer {} ({} tiles of {}) cannot stripe evenly across {} threads", b,
                        info.cells / info.own, info.own, cta_nt)};
            }
            if (!structural) bufs[b].assign(size_t(info.cells), std::numeric_limits<double>::quiet_NaN());
            if (space[b] == Space::Reg) held[b].assign(size_t(info.cells), Team{});
            if (space[b] == Space::Shared) sync[b].assign(size_t(info.cells), CellSync{});
            if (space[b] == Space::Global) global_sync[b].clear();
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
        if (f.at == target.cta_level) std::tie(t.cta_lo, t.cta_hi) = share(f, k, t.cta_lo, t.cta_hi);
        if (f.at == target.thread_level)
            std::tie(t.lo, t.hi) = share(f, k, std::max<Int>(0, t.lo), t.lo < 0 ? unbounded : t.hi);
        return t;
    }

    /// Execute a cooperative sub-team reduction described by `AtomSpec` (e.g., 4-lane quad reduction).
    void run_replicated_reduce(const Stmt& s, const AtomSpec& spec) {
        run(s.body);
        const auto& b = prog.bufs[s.buf];
        Int team_u    = Int(spec.units);
        Int group     = spec.reduce_group;
        if (team.lo < 0 || team.hi - team.lo != team_u || b.repl != spec.out_frag.repl || b.own <= 0 || group <= 0
            || team_u % group != 0)
            throw Violation{std::format("`{}` requires a {}-thread team and a {}-replicated register carry", spec.name,
                                        team_u, spec.out_frag.repl)};
        Int n_groups = team_u / group;
        for (Int r = 0; r != n_groups; ++r) {
            for (Int ri = 0; ri != b.own; ++ri) {
                double acc = structural ? 0.0 : bufs[s.buf][size_t((team.lo + group * r) * b.own + ri)];
                if (!structural)
                    for (Int c = 1; c != group; ++c)
                        acc = combine(s.comb, acc, bufs[s.buf][size_t((team.lo + group * r + c) * b.own + ri)]);
                for (Int c = 0; c != group; ++c) {
                    Int lane        = team.lo + group * r + c;
                    size_t sl       = size_t(lane * b.own + ri);
                    if (!structural) bufs[s.buf][sl] = acc;
                    held[s.buf][sl] = {team.cta_lo, team.cta_hi, lane, lane + 1};
                }
            }
        }
    }

    /// Select iteration indices `k` to verify in structural mode: bounded window + boundary step, or full range.
    static std::vector<Int> structural_steps(Int n, Int window) {
        std::vector<Int> ks;
        if (n <= window + 1) {
            ks.reserve(size_t(n));
            for (Int k = 0; k < n; ++k)
                ks.push_back(k);
        } else {
            ks.reserve(size_t(window + 1));
            for (Int k = 0; k < window; ++k)
                ks.push_back(k);
            ks.push_back(n - 1);
        }
        return ks;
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
                    bool enters_thr  = kernel && !in_thread && s.at == target.thread_level && s.at_n > 0;
                    bool is_pipeline = kernel && !in_thread && s.at == 0 && s.ahead >= 2;
                    size_t nf        = 0;
                    if (is_pipeline)
                        while (nf < s.body.size() && is_shared_fill(s.body[nf]))
                            ++nf;
                    if (nf == 0) is_pipeline = false;

                    u64 resolved_nt = s.nt;
                    if (launch && override_nt > 0) {
                        if (override_nt > target.max_cta_threads)
                            throw Violation{std::format("CTA launch requests {} threads (must be in 1..{})",
                                                        override_nt, target.max_cta_threads)};
                        if (s.nt > 0 && s.nt != override_nt)
                            throw Violation{std::format("CTA launch requests {} threads where schedule declares {}",
                                                        override_nt, s.nt)};
                        resolved_nt = override_nt;
                    }
                    if (launch)
                        for (auto& gm : global_sync)
                            gm.clear();

                    Int lo = ex(s.lo), hi = ex(s.hi);
                    Int trips = hi > lo ? (hi - lo + s.step - 1) / s.step : 0;
                    std::vector<Int> ks;
                    if (structural && trips > 0 && !window) { // A wide copy's window is checked whole, never sampled.
                        if (launch || (kernel && s.at == target.cta_level))
                            ks = structural_steps(trips, 3);
                        else if (kernel && s.at == 0 && s.at_n == 0 && !atom)
                            ks = structural_steps(trips, 3);
                        else if (atom && s.at == 0 && s.at_n == 0 && s.body.size() == 1 && s.body[0].k == StK::Store)
                            ks = structural_steps(trips, 2);
                    }
                    auto run_iter = [&](Int k) {
                        vars[s.var] = lo + k * s.step;
                        if (launch) {
                            kernel     = true;
                            cta_nt     = Int(resolved_nt);
                            auto below = fanout(s.body, target.cta_level, 1);
                            team       = {k * below, (k + 1) * below, 0,
                                          resolved_nt > 0 ? Int(resolved_nt) : unbounded};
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
                    };
                    if (!ks.empty()) {
                        for (Int k : ks)
                            run_iter(k);
                    } else {
                        for (Int k = 0; k < trips; ++k)
                            run_iter(k);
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
                    if (launch) {
                        kernel = false;
                        for (auto& gm : global_sync)
                            gm.clear();
                    }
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
                    if (!structural) std::ranges::fill(bufs[s.buf], identity(s.comb));
                    if (space[s.buf] == Space::Reg) std::ranges::fill(held[s.buf], Team{});
                    if (space[s.buf] == Space::Shared) std::ranges::fill(sync[s.buf], CellSync{});
                    if (space[s.buf] == Space::Global) global_sync[s.buf].clear();
                    bool next_sh_init = !is_last && ss[idx + 1].k == StK::Init && ss[idx + 1].buf != s.buf
                                     && space[ss[idx + 1].buf] == Space::Shared;
                    if (kernel && !in_thread && space[s.buf] == Space::Shared && !next_sh_init) barrier();
                    break;
                }
                case StK::Atom: {
                    const auto* spec = target.find_atom(s.at);
                    if (spec && spec->kind == AtomKind::CollectiveReduce && !spec->out_frag.empty()) {
                        run_replicated_reduce(s, *spec);
                        break;
                    }
                    auto saved       = std::exchange(atom, true);
                    auto saved_async = std::exchange(in_async, spec && spec->is_async);
                    // Only the asynchronous copy is emitted as one wide transfer; its SIMT fallback runs the body.
                    bool wide = spec && spec->kind == AtomKind::Copy && spec->is_async;
                    std::vector<Move> moves;
                    auto saved_window = std::exchange(window, wide ? &moves : nullptr);
                    run(s.body);
                    window   = saved_window;
                    in_async = saved_async;
                    atom     = saved;
                    if (wide) check_copy_window(*spec, moves);
                    break;
                }
                case StK::Store: {
                    if (window) {
                        if (s.acc || s.val->k != ScK::Load)
                            throw Violation{"a wide copy atom may only move elements unchanged"};
                        window->push_back({s.val->buf, s.buf, ex(s.val->idx), ex(s.idx)});
                    }
                    auto x    = sc(s.val);
                    auto& dst = at(s.buf, s.idx, s.acc, true);
                    if (!structural) dst = s.acc ? combine(s.comb, dst, x) : x;
                    if (kernel && !in_thread && space[s.buf] == Space::Shared) barrier();
                    break;
                }
                case StK::Sync: barrier(); break;
            }
        }
    }
};

size_t count_stmts(const std::vector<Stmt>& ss) {
    size_t n = ss.size();
    for (const auto& s : ss)
        n += count_stmts(s.body);
    return n;
}

// --- Connected-component SMEM lifetime reuse & capacity analysis (single source of truth with sgpu.mim) ---

u64 align16(u64 x) { return (x + 15) / 16 * 16; }

bool ex_eq_ir(const Ex& a, const Ex& b) {
    if (a == b) return true;
    if (!a || !b || a->k != b->k || a->c != b->c) return false;
    return ex_eq_ir(a->a, b->a) && ex_eq_ir(a->b, b->b);
}

void sc_collect_reads(const Sc& s, std::unordered_set<size_t>& out) {
    if (!s) return;
    if (s->k == ScK::Load) out.insert(s->buf);
    for (const auto& a : s->args)
        sc_collect_reads(a, out);
}

void stmt_collect_touches(const Stmt& s, std::unordered_set<size_t>& out) {
    switch (s.k) {
        case StK::Init: out.insert(s.buf); break;
        case StK::Store:
            out.insert(s.buf);
            sc_collect_reads(s.val, out);
            break;
        case StK::For:
        case StK::When:
        case StK::Atom:
            for (const auto& sub : s.body)
                stmt_collect_touches(sub, out);
            break;
        case StK::Sync: break;
    }
}

bool is_f16_tc_mma_id(u64 id, const TargetSpec& target) {
    const auto* a = target.find_atom(id);
    return a && a->kind == AtomKind::Mma && (a->id == 66 || a->id == 68 || a->id == 69);
}

bool stmts_reads_buf(size_t buf, const std::vector<Stmt>& ss) {
    for (const auto& s : ss) {
        if (s.k == StK::Store) {
            std::unordered_set<size_t> rd;
            sc_collect_reads(s.val, rd);
            if (rd.contains(buf)) return true;
        }
        if (stmts_reads_buf(buf, s.body)) return true;
    }
    return false;
}

bool mma_read_buf(size_t buf, const std::vector<Stmt>& ss, const TargetSpec& target) {
    for (const auto& s : ss) {
        if (s.k == StK::Atom && is_f16_tc_mma_id(s.at, target) && stmts_reads_buf(buf, s.body)) return true;
        if (mma_read_buf(buf, s.body, target)) return true;
    }
    return false;
}

bool stmts_stores_buf(size_t buf, const std::vector<Stmt>& ss) {
    for (const auto& s : ss) {
        if (s.k == StK::Store && s.buf == buf) return true;
        if (stmts_stores_buf(buf, s.body)) return true;
    }
    return false;
}

bool is_async_fill_stmt(const Stmt& s, const std::unordered_set<size_t>& smem_set, const TargetSpec& target) {
    if (s.k != StK::For || s.at != target.thread_level || s.at_n == 0) return false;
    bool found_async = false, found_smem_store = false;
    auto walk = [&](auto& self, const std::vector<Stmt>& body, bool in_async) -> void {
        for (const auto& st : body) {
            if (st.k == StK::Atom) {
                const auto* a = target.find_atom(st.at);
                bool a_async  = in_async || (a && a->is_async);
                if (a && a->is_async) found_async = true;
                self(self, st.body, a_async);
            } else if (st.k == StK::Store) {
                if (in_async && smem_set.contains(st.buf)) found_smem_store = true;
            } else if (!st.body.empty()) {
                self(self, st.body, in_async);
            }
        }
    };
    walk(walk, s.body, false);
    return found_async && found_smem_store;
}

size_t async_fills_count(const std::vector<Stmt>& ss,
                         const std::unordered_set<size_t>& smem_set,
                         const TargetSpec& target) {
    size_t n = 0;
    for (const auto& s : ss) {
        if (!is_async_fill_stmt(s, smem_set, target)) break;
        ++n;
    }
    return n;
}

bool is_plain_copy_body(const std::vector<Stmt>& ss, const std::unordered_set<size_t>& smem_set) {
    if (ss.size() != 1) return false;
    const auto& s = ss[0];
    if (s.k == StK::For) return is_plain_copy_body(s.body, smem_set);
    if (s.k == StK::Atom) return is_plain_copy_body(s.body, smem_set);
    if (s.k == StK::Store) return smem_set.contains(s.buf) && s.val && s.val->k == ScK::Load;
    return false;
}

size_t plain_fills_count(const std::vector<Stmt>& ss,
                         const std::unordered_set<size_t>& smem_set,
                         const TargetSpec& target) {
    size_t n = 0;
    for (const auto& s : ss) {
        if (s.k != StK::For || s.at != target.thread_level || s.at_n == 0 || !is_plain_copy_body(s.body, smem_set))
            break;
        ++n;
        if (n == 2) break;
    }
    return n;
}

u64 ring_depth_buf(size_t buf,
                   const std::vector<Stmt>& ss,
                   const std::unordered_set<size_t>& smem_set,
                   const TargetSpec& target) {
    u64 best = 1;
    for (const auto& s : ss) {
        if (s.k == StK::For && s.at_n == 0 && s.ahead >= 2) {
            size_t na = async_fills_count(s.body, smem_set, target);
            if (na > 0) {
                for (size_t i = 0; i != na; ++i)
                    if (stmts_stores_buf(buf, s.body[i].body)) best = std::max(best, s.ahead);
            }
        }
        if (!s.body.empty()) best = std::max(best, ring_depth_buf(buf, s.body, smem_set, target));
    }
    return best;
}

bool is_twin_buf(size_t buf,
                 const std::vector<Stmt>& ss,
                 const std::unordered_set<size_t>& smem_set,
                 const TargetSpec& target) {
    for (const auto& s : ss) {
        if (s.k == StK::For && s.at_n == 0 && s.ahead >= 2 && async_fills_count(s.body, smem_set, target) == 0) {
            size_t nf = plain_fills_count(s.body, smem_set, target);
            for (size_t i = 0; i != nf; ++i)
                if (stmts_stores_buf(buf, s.body[i].body)) return true;
        }
        if (!s.body.empty() && is_twin_buf(buf, s.body, smem_set, target)) return true;
    }
    return false;
}

bool ends_with_cta_barrier(const std::vector<Stmt>& ss,
                           size_t idx,
                           const std::unordered_set<size_t>& smem_set,
                           const TargetSpec& target) {
    const auto& s = ss[idx];
    switch (s.k) {
        case StK::Sync: return true;
        case StK::Init:
            if (!smem_set.contains(s.buf)) return false;
            return idx + 1 == ss.size() || !(ss[idx + 1].k == StK::Init && smem_set.contains(ss[idx + 1].buf));
        case StK::For:
            if (s.at == target.thread_level && s.at_n > 0) return !s.no_sync;
            if (!s.par && s.at_n == 0 && s.ahead >= 2) return true;
            if (!s.par && s.at_n == 0 && s.ahead < 2 && !s.body.empty())
                return ends_with_cta_barrier(s.body, s.body.size() - 1, smem_set, target);
            return false;
        case StK::Atom:
            return !s.body.empty() && ends_with_cta_barrier(s.body, s.body.size() - 1, smem_set, target);
        case StK::When:
        case StK::Store: return false;
    }
    return false;
}

bool is_inplace_handoff(size_t src, size_t dst, const Stmt& root) {
    bool ok        = true;
    bool saw_store = false;
    auto check_sc  = [&](auto& self, const Sc& sc, const Ex& dst_idx, bool allow_src_same) -> void {
        if (!sc || !ok) return;
        if (sc->k == ScK::Load) {
            if (sc->buf == dst) {
                ok = false;
                return;
            }
            if (sc->buf == src) {
                if (!allow_src_same || !ex_eq_ir(sc->idx, dst_idx)) ok = false;
                return;
            }
        }
        for (const auto& a : sc->args)
            self(self, a, dst_idx, allow_src_same);
    };
    auto walk = [&](auto& self, const Stmt& s) -> void {
        if (!ok) return;
        switch (s.k) {
            case StK::Init:
                if (s.buf == src || s.buf == dst) ok = false;
                break;
            case StK::Store:
                if (s.buf == src) {
                    ok = false;
                } else if (s.buf == dst) {
                    if (s.acc) {
                        ok = false;
                        return;
                    }
                    saw_store = true;
                    check_sc(check_sc, s.val, s.idx, true);
                } else {
                    check_sc(check_sc, s.val, nullptr, false);
                }
                break;
            case StK::Atom:
                if (s.at != 0) {
                    std::unordered_set<size_t> t;
                    stmt_collect_touches(s, t);
                    if (t.contains(src) || t.contains(dst)) {
                        ok = false;
                        return;
                    }
                }
                for (const auto& sub : s.body)
                    self(self, sub);
                break;
            case StK::For:
            case StK::When:
                for (const auto& sub : s.body)
                    self(self, sub);
                break;
            case StK::Sync: break;
        }
    };
    walk(walk, root);
    return ok && saw_store;
}

struct SmemBufInfo {
    size_t buf        = 0;
    u64 elem_bytes    = 4;
    u64 depth         = 1;
    u64 aligned_bytes = 0;
    bool twin         = false;
};

bool buffers_disjoint_in(const SmemBufInfo& a,
                         const SmemBufInfo& b,
                         const Prog& prog,
                         const std::vector<Stmt>& ss,
                         const std::unordered_set<size_t>& smem_set,
                         const TargetSpec& target) {
    if (a.twin || b.twin) return false;
    size_t fa = ss.size(), la = 0, fb = ss.size(), lb = 0;
    for (size_t i = 0; i != ss.size(); ++i) {
        std::unordered_set<size_t> t;
        stmt_collect_touches(ss[i], t);
        if (t.contains(a.buf)) {
            fa = std::min(fa, i);
            la = i;
        }
        if (t.contains(b.buf)) {
            fb = std::min(fb, i);
            lb = i;
        }
    }
    if (fa == ss.size() || fb == ss.size()) return true;
    auto has_bar_between = [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i)
            if (ends_with_cta_barrier(ss, i, smem_set, target)) return true;
        return false;
    };
    if (la < fb && has_bar_between(la, fb)) return true;
    if (lb < fa && has_bar_between(lb, fa)) return true;
    if (la == fb && a.depth == 1 && b.depth == 1 && a.elem_bytes == b.elem_bytes
        && prog.bufs[b.buf].cells <= prog.bufs[a.buf].cells && (fa == la || has_bar_between(fa, la))
        && is_inplace_handoff(a.buf, b.buf, ss[la]))
        return true;
    if (lb == fa && a.depth == 1 && b.depth == 1 && a.elem_bytes == b.elem_bytes
        && prog.bufs[a.buf].cells <= prog.bufs[b.buf].cells && (fb == lb || has_bar_between(fb, lb))
        && is_inplace_handoff(b.buf, a.buf, ss[lb]))
        return true;
    if (fa == la && fb == lb && fa == fb) {
        const auto& sub = ss[fa];
        bool inner_cta  = sub.k == StK::For && sub.at == target.cta_level && sub.at_n > 0;
        bool seq_cta    = sub.k == StK::For && !sub.par && sub.at_n == 0 && sub.ahead < 2 && !sub.body.empty()
                       && ends_with_cta_barrier(sub.body, sub.body.size() - 1, smem_set, target);
        if (inner_cta || seq_cta) return buffers_disjoint_in(a, b, prog, sub.body, smem_set, target);
    }
    return false;
}

u64 plan_cta_scope_smem(Prog& prog,
                        std::vector<size_t>& allocs,
                        const std::vector<Stmt>& body,
                        const TargetSpec& target,
                        bool mutate) {
    std::vector<SmemBufInfo> infos;
    std::unordered_set<size_t> smem_set;
    for (auto b : allocs)
        if (prog.bufs[b].own == 0) smem_set.insert(b);
    if (smem_set.empty()) return 0;

    for (auto b : allocs) {
        if (!smem_set.contains(b)) continue;
        SmemBufInfo info;
        info.buf           = b;
        info.elem_bytes    = mma_read_buf(b, body, target) ? 2 : 4;
        info.depth         = ring_depth_buf(b, body, smem_set, target);
        info.twin          = is_twin_buf(b, body, smem_set, target);
        info.aligned_bytes = align16(info.depth * u64(std::max<Int>(1, prog.bufs[b].cells)) * info.elem_bytes);
        infos.push_back(info);
    }

    size_t n = infos.size();
    std::vector<std::vector<bool>> interferes(n, std::vector<bool>(n, false));
    for (size_t i = 0; i != n; ++i)
        for (size_t j = i + 1; j != n; ++j)
            if (!buffers_disjoint_in(infos[i], infos[j], prog, body, smem_set, target))
                interferes[i][j] = interferes[j][i] = true;

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return infos[a].aligned_bytes > infos[b].aligned_bytes; });

    std::vector<u64> off(n, 0);
    std::vector<bool> placed(n, false);
    for (auto idx : order) {
        std::vector<std::pair<u64, u64>> busy;
        for (size_t j = 0; j != n; ++j)
            if (placed[j] && interferes[idx][j]) busy.emplace_back(off[j], off[j] + infos[j].aligned_bytes);
        std::ranges::sort(busy);
        u64 cand = 0;
        for (auto [lo, hi] : busy) {
            if (cand + infos[idx].aligned_bytes <= lo) break;
            if (hi > cand) cand = align16(hi);
        }
        off[idx]    = cand;
        placed[idx] = true;
    }

    std::vector<bool> vis(n, false);
    u64 total_smem = 0;
    std::unordered_set<size_t> leaders_to_front;
    for (size_t i = 0; i != n; ++i) {
        if (vis[i]) continue;
        std::vector<size_t> comp;
        std::vector<size_t> stk{i};
        vis[i] = true;
        while (!stk.empty()) {
            auto u = stk.back();
            stk.pop_back();
            comp.push_back(u);
            for (size_t v = 0; v != n; ++v) {
                if (vis[v]) continue;
                bool ov = off[u] < off[v] + infos[v].aligned_bytes && off[v] < off[u] + infos[u].aligned_bytes;
                if (ov) {
                    vis[v] = true;
                    stk.push_back(v);
                }
            }
        }
        u64 min_off = std::numeric_limits<u64>::max(), max_end = 0;
        for (auto u : comp) {
            min_off = std::min(min_off, off[u]);
            max_end = std::max(max_end, off[u] + infos[u].aligned_bytes);
        }
        u64 comp_bytes = align16(max_end - min_off);
        total_smem += comp_bytes;
        for (auto u : comp)
            if (infos[u].twin) total_smem += infos[u].aligned_bytes;

        if (!mutate) continue;
        if (comp.size() == 1) {
            auto b                   = infos[comp[0]].buf;
            prog.bufs[b].smem_leader = b;
            prog.bufs[b].smem_off    = 0;
            prog.bufs[b].smem_bytes  = 0;
        } else {
            size_t leader_idx = comp[0];
            for (auto u : comp)
                if (off[u] == min_off) {
                    leader_idx = u;
                    break;
                }
            size_t leader_buf = infos[leader_idx].buf;
            leaders_to_front.insert(leader_buf);
            for (auto u : comp) {
                auto b                   = infos[u].buf;
                prog.bufs[b].smem_leader = leader_buf;
                prog.bufs[b].smem_off    = Int(off[u] - min_off);
                prog.bufs[b].smem_bytes  = (u == leader_idx) ? Int(comp_bytes) : 0;
            }
        }
    }
    if (mutate && !leaders_to_front.empty())
        std::stable_partition(allocs.begin(), allocs.end(), [&](size_t b) { return leaders_to_front.contains(b); });
    return total_smem;
}

u64 walk_plan_smem(Prog& prog,
                   std::vector<Stmt>& ss,
                   const TargetSpec& target,
                   bool in_cta,
                   bool in_thread,
                   bool mutate) {
    u64 peak = 0;
    for (auto& s : ss) {
        if (s.k == StK::For) {
            bool is_cta    = s.par && s.at == target.cta_level && s.at_n > 0;
            bool is_thread = s.at == target.thread_level && s.at_n > 0;
            bool next_cta  = in_cta || is_cta;
            bool next_thr  = in_thread || is_thread;
            u64 here       = 0;
            if (next_cta && !next_thr && !s.allocs.empty())
                here = plan_cta_scope_smem(prog, s.allocs, s.body, target, mutate);
            u64 inner = walk_plan_smem(prog, s.body, target, next_cta, next_thr, mutate);
            peak      = std::max(peak, here + inner);
        } else if (!s.body.empty()) {
            peak = std::max(peak, walk_plan_smem(prog, s.body, target, in_cta, in_thread, mutate));
        }
    }
    return peak;
}

u64 per_thread_reg_slots(u64 nt, Int cells, Int own) {
    if (own <= 0 || cells <= 0) return 0;
    u64 tiles = u64(cells / own);
    u64 per   = nt > 0 ? (tiles + nt - 1) / nt : tiles;
    return per * u64(own);
}

u64 peak_reg_slots_in(const Prog& prog, const std::vector<Stmt>& ss, u64 nt, const TargetSpec& target, bool in_thread) {
    u64 best = 0;
    for (const auto& s : ss) {
        if (s.k == StK::For) {
            bool next_thr = in_thread || (s.at == target.thread_level && s.at_n > 0);
            u64 here      = 0;
            for (auto b : s.allocs) {
                const auto& info = prog.bufs[b];
                if (info.own > 0)
                    here += per_thread_reg_slots(nt, info.cells, info.own);
                else if (next_thr)
                    here += u64(std::max<Int>(0, info.cells));
            }
            here += peak_reg_slots_in(prog, s.body, nt, target, next_thr);
            best = std::max(best, here);
        } else if (!s.body.empty()) {
            best = std::max(best, peak_reg_slots_in(prog, s.body, nt, target, in_thread));
        }
    }
    return best;
}

bool has_gpu_thread_or_atom(const std::vector<Stmt>& ss, const TargetSpec& target) {
    for (const auto& s : ss) {
        if (s.k == StK::For && (s.at == target.thread_level || s.nt > 0 || s.ahead >= 2)) return true;
        if (s.k == StK::Atom && target.is_collective(s.at)) return true;
        if (has_gpu_thread_or_atom(s.body, target)) return true;
    }
    return false;
}

bool is_gpu_prog(const Prog& prog, const TargetSpec& target) {
    if (!has_gpu_launch(prog.body, target)) return false;
    if (has_gpu_thread_or_atom(prog.body, target)) return true;
    for (const auto& b : prog.bufs)
        if (b.own > 0) return true;
    return false;
}

void check_cta_resources(const Prog& prog, const TargetSpec& target, u64 override_nt) {
    if (!is_gpu_prog(prog, target)) return;
    u64 smem = peak_smem_bytes(prog, target);
    if (smem > target.max_smem_bytes)
        throw Violation{std::format("CTA kernel requires {} bytes of shared memory, exceeding `{}` limit of {} bytes",
                                    smem, target.name, target.max_smem_bytes)};
    u64 nt = override_nt ? override_nt : declared_nt(prog, target);
    if (nt == 0) nt = required_nt(prog);
    if (nt > 0) {
        u64 regs = peak_reg_slots_in(prog, prog.body, nt, target, false);
        if (regs > target.max_regs_per_thread)
            throw Violation{
                std::format("CTA kernel requires {} register cells per thread, exceeding `{}` limit of {}", regs,
                            target.name, target.max_regs_per_thread)};
        if (regs * nt > target.max_regs_per_cta)
            throw Violation{std::format(
                "CTA kernel requires {} register cells per CTA ({} per thread x {} threads), exceeding `{}` limit of {}",
                regs * nt, regs, nt, target.name, target.max_regs_per_cta)};
    }
}

void find_declared_nt(const std::vector<Stmt>& ss, const TargetSpec& target, u64& out) {
    for (const auto& s : ss) {
        if (s.k == StK::For && s.par && s.at == target.cta_level && s.nt > 0) {
            if (out > 0 && out != s.nt)
                throw Violation{std::format("conflicting CTA thread counts {} and {} in one program", out, s.nt)};
            out = s.nt;
        }
        find_declared_nt(s.body, target, out);
    }
}

} // namespace

std::vector<std::vector<double>>
run(const Spec& spec, const Prog& prog, const std::vector<std::vector<double>>& vals, const TargetSpec& target) {
    if (has_gpu_launch(prog.body, target)) check_cta_resources(prog, target, 0);
    Machine m{prog, target, false, 0, std::vector<Int>(prog.vars), std::vector<std::vector<double>>(prog.bufs.size())};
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

namespace {

/// The placement `plan_smem` left in `prog` must keep apart every two shared buffers of a CTA scope that the
/// planner itself does not consider disjoint in time. `Machine` tracks buffers by id, so without this a wrong
/// offset is invisible to `verify`.
void check_smem_layout(const Prog& prog,
                       const std::vector<Stmt>& ss,
                       const TargetSpec& target,
                       bool in_cta,
                       bool in_thread) {
    for (const auto& s : ss) {
        if (s.k != StK::For) {
            if (!s.body.empty()) check_smem_layout(prog, s.body, target, in_cta, in_thread);
            continue;
        }
        bool next_cta = in_cta || (s.par && s.at == target.cta_level && s.at_n > 0);
        bool next_thr = in_thread || (s.at == target.thread_level && s.at_n > 0);
        if (next_cta && !next_thr && !s.allocs.empty()) {
            std::unordered_set<size_t> smem_set;
            for (auto b : s.allocs)
                if (prog.bufs[b].own == 0) smem_set.insert(b);
            std::vector<SmemBufInfo> infos;
            for (auto b : s.allocs) {
                if (!smem_set.contains(b)) continue;
                SmemBufInfo info;
                info.buf           = b;
                info.elem_bytes    = mma_read_buf(b, s.body, target) ? 2 : 4;
                info.depth         = ring_depth_buf(b, s.body, smem_set, target);
                info.twin          = is_twin_buf(b, s.body, smem_set, target);
                info.aligned_bytes = align16(info.depth * u64(std::max<Int>(1, prog.bufs[b].cells)) * info.elem_bytes);
                infos.push_back(info);
            }
            for (size_t i = 0; i != infos.size(); ++i)
                for (size_t j = i + 1; j != infos.size(); ++j) {
                    const auto &a = prog.bufs[infos[i].buf], &b = prog.bufs[infos[j].buf];
                    if (a.smem_leader != b.smem_leader) continue;
                    u64 a0 = u64(a.smem_off), b0 = u64(b.smem_off);
                    if (a0 + infos[i].aligned_bytes <= b0 || b0 + infos[j].aligned_bytes <= a0) continue;
                    if (!buffers_disjoint_in(infos[i], infos[j], prog, s.body, smem_set, target))
                        throw Violation{std::format("shared buffers b{} and b{} overlap in the arena of b{} while both are live",
                                                    infos[i].buf, infos[j].buf, a.smem_leader)};
                }
        }
        check_smem_layout(prog, s.body, target, next_cta, next_thr);
    }
}

} // namespace

void verify(const Prog& prog, const TargetSpec& target, u64 override_nt) {
    if (!has_gpu_launch(prog.body, target)) return;
    check_cta_resources(prog, target, override_nt);
    check_smem_layout(prog, prog.body, target, false, false);
    Machine m{prog, target, true, override_nt, std::vector<Int>(prog.vars), {}};
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (prog.bufs[b].own > 0) m.held[b].assign(size_t(prog.bufs[b].cells), Team{});
    m.alloc(prog.allocs);
    m.run(prog.body);
}

u64 plan_smem(Prog& prog, const TargetSpec& target) {
    for (size_t b = 0; b != prog.bufs.size(); ++b) {
        prog.bufs[b].smem_leader = b;
        prog.bufs[b].smem_off    = 0;
        prog.bufs[b].smem_bytes  = 0;
    }
    return walk_plan_smem(prog, prog.body, target, false, false, true);
}

u64 peak_smem_bytes(const Prog& prog, const TargetSpec& target) {
    Prog copy = prog;
    return walk_plan_smem(copy, copy.body, target, false, false, false);
}

u64 declared_nt(const Prog& prog, const TargetSpec& target) {
    u64 nt = 0;
    find_declared_nt(prog.body, target, nt);
    return nt;
}

namespace {

void collect_rings(const Prog& prog,
                   const std::vector<Stmt>& ss,
                   const TargetSpec& target,
                   bool in_cta,
                   bool in_thread,
                   std::unordered_set<size_t> smem_set,
                   std::unordered_map<size_t, u64> elem_bytes,
                   std::vector<RingSkeleton>& out) {
    for (const auto& s : ss) {
        if (s.k != StK::For) {
            if (!s.body.empty()) collect_rings(prog, s.body, target, in_cta, in_thread, smem_set, elem_bytes, out);
            continue;
        }
        bool next_cta = in_cta || (s.par && s.at == target.cta_level && s.at_n > 0);
        bool next_thr = in_thread || (s.at == target.thread_level && s.at_n > 0);
        auto set      = smem_set;
        auto elem     = elem_bytes;
        // The same scopes `plan_cta_scope_smem` plans, with the element width it assumes.
        if (next_cta && !next_thr)
            for (auto b : s.allocs)
                if (prog.bufs[b].own == 0) {
                    set.insert(b);
                    elem[b] = mma_read_buf(b, s.body, target) ? 2 : 4;
                }
        if (s.at_n == 0 && s.ahead >= 2) {
            size_t na   = async_fills_count(s.body, set, target);
            bool twin   = na == 0;
            if (twin) na = plain_fills_count(s.body, set, target);
            if (na > 0) {
                RingSkeleton ring;
                ring.twin  = twin;
                ring.ahead = s.ahead;
                if (s.lo && s.hi && s.lo->k == ExK::Const && s.hi->k == ExK::Const && s.step > 0)
                    ring.trips = u64(std::max<Int>(0, (s.hi->c - s.lo->c + s.step - 1) / s.step));
                for (auto b : set) {
                    RingSlot slot{b, prog.bufs[b].smem_leader, u64(prog.bufs[b].smem_off),
                                  u64(std::max<Int>(1, prog.bufs[b].cells)) * elem[b]};
                    bool filled = false;
                    for (size_t i = 0; i != na; ++i)
                        filled |= stmts_stores_buf(b, s.body[i].body);
                    if (filled)
                        ring.fills.push_back(slot);
                    else if (stmts_reads_buf(b, s.body) || stmts_stores_buf(b, s.body))
                        ring.others.push_back(slot);
                }
                auto by_buf = [](const RingSlot& a, const RingSlot& b) { return a.buf < b.buf; };
                std::ranges::sort(ring.fills, by_buf);
                std::ranges::sort(ring.others, by_buf);
                out.push_back(std::move(ring));
            }
        }
        collect_rings(prog, s.body, target, next_cta, next_thr, std::move(set), std::move(elem), out);
    }
}

} // namespace

namespace {

void collect_scopes(const Prog& prog,
                    const std::vector<Stmt>& ss,
                    const TargetSpec& target,
                    bool in_cta,
                    bool in_thread,
                    std::vector<SmemScope>& out) {
    for (const auto& s : ss) {
        if (s.k != StK::For) {
            if (!s.body.empty()) collect_scopes(prog, s.body, target, in_cta, in_thread, out);
            continue;
        }
        bool next_cta = in_cta || (s.par && s.at == target.cta_level && s.at_n > 0);
        bool next_thr = in_thread || (s.at == target.thread_level && s.at_n > 0);
        if (next_cta && !next_thr && !s.allocs.empty()) {
            std::unordered_set<size_t> smem_set;
            for (auto b : s.allocs)
                if (prog.bufs[b].own == 0) smem_set.insert(b);
            SmemScope scope;
            // The timeline `plan_cta_scope_smem` reasons over: it looks inside an inner CTA loop and inside a
            // sequential loop whose body ends with a barrier (`buffers_disjoint_in`).
            std::vector<const Stmt*> line;
            auto flatten = [&](auto& self, const std::vector<Stmt>& body) -> void {
                for (const auto& sub : body) {
                    bool inner_cta = sub.k == StK::For && sub.at == target.cta_level && sub.at_n > 0;
                    bool seq_cta   = sub.k == StK::For && !sub.par && sub.at_n == 0 && sub.ahead < 2 && !sub.body.empty()
                                  && ends_with_cta_barrier(sub.body, sub.body.size() - 1, smem_set, target);
                    if (inner_cta || seq_cta)
                        self(self, sub.body);
                    else
                        line.push_back(&sub);
                }
            };
            flatten(flatten, s.body);
            scope.stmts = line.size();
            // Arena sizes, then one base per arena in the order of the leaders.
            std::map<size_t, u64> arena;
            auto bytes_of = [&](size_t b) {
                u64 elem  = mma_read_buf(b, s.body, target) ? 2 : 4;
                u64 depth = ring_depth_buf(b, s.body, smem_set, target);
                return align16(depth * u64(std::max<Int>(1, prog.bufs[b].cells)) * elem);
            };
            for (auto b : s.allocs)
                if (smem_set.contains(b)) {
                    auto& a = arena[prog.bufs[b].smem_leader];
                    a       = std::max(a, u64(prog.bufs[b].smem_off) + bytes_of(b));
                }
            std::map<size_t, u64> base;
            for (auto [leader, bytes] : arena) {
                base[leader] = scope.planned;
                scope.planned += align16(bytes);
            }
            for (auto b : s.allocs) {
                if (!smem_set.contains(b)) continue;
                SmemScopeBuf sb{b, base[prog.bufs[b].smem_leader] + u64(prog.bufs[b].smem_off), bytes_of(b), line.size(), 0};
                for (size_t i = 0; i != line.size(); ++i) {
                    std::unordered_set<size_t> t;
                    stmt_collect_touches(*line[i], t);
                    if (t.contains(b)) {
                        sb.first = std::min(sb.first, i);
                        sb.last  = i;
                    }
                }
                if (sb.first != line.size()) scope.bufs.push_back(sb);
            }
            if (!scope.bufs.empty()) out.push_back(std::move(scope));
        }
        collect_scopes(prog, s.body, target, next_cta, next_thr, out);
    }
}

} // namespace

std::vector<SmemScope> smem_scopes(const Prog& prog, const TargetSpec& target) {
    std::vector<SmemScope> out;
    collect_scopes(prog, prog.body, target, false, false, out);
    return out;
}

namespace {

void collect_scratch(const Prog& prog, const std::vector<size_t>& allocs, const std::vector<Stmt>& body,
                     std::vector<SmemScope>& out) {
    if (!allocs.empty()) {
        SmemScope scope;
        scope.stmts = body.size();
        for (auto b : allocs) {
            SmemScopeBuf sb{b, scope.planned, u64(std::max<Int>(1, prog.bufs[b].cells)) * 4, body.size(), 0};
            scope.planned += sb.bytes;
            for (size_t i = 0; i != body.size(); ++i) {
                std::unordered_set<size_t> t;
                stmt_collect_touches(body[i], t);
                if (t.contains(b)) {
                    sb.first = std::min(sb.first, i);
                    sb.last  = i;
                }
            }
            if (sb.first != body.size()) scope.bufs.push_back(sb);
        }
        if (!scope.bufs.empty()) out.push_back(std::move(scope));
    }
    for (const auto& s : body) {
        if (s.k == StK::For)
            collect_scratch(prog, s.allocs, s.body, out);
        else if (!s.body.empty())
            collect_scratch(prog, {}, s.body, out);
    }
}

} // namespace

std::vector<SmemScope> scratch_scopes(const Prog& prog) {
    std::vector<SmemScope> out;
    collect_scratch(prog, prog.allocs, prog.body, out);
    return out;
}

std::vector<RingSkeleton> ring_skeletons(const Prog& prog, const TargetSpec& target) {
    std::vector<RingSkeleton> out;
    collect_rings(prog, prog.body, target, false, false, {}, {}, out);
    return out;
}

u64 required_nt(const Prog& prog) {
    u64 need = 0;
    for (const auto& b : prog.bufs)
        if (b.own > 0 && b.execs > 1) need = std::max(need, u64((b.cells + b.own - 1) / b.own));
    return need;
}

size_t count(const Prog& prog) { return count_stmts(prog.body); }

} // namespace mim::plug::sched::ir
