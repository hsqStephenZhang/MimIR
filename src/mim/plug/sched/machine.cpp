#include <algorithm>
#include <format>
#include <limits>
#include <ranges>
#include <unordered_map>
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
                    if (structural && trips > 0) {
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
                    run(s.body);
                    in_async = saved_async;
                    atom     = saved;
                    break;
                }
                case StK::Store: {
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

void verify(const Prog& prog, const TargetSpec& target, u64 override_nt) {
    if (!has_gpu_launch(prog.body, target)) return;
    Machine m{prog, target, true, override_nt, std::vector<Int>(prog.vars), {}};
    for (size_t b = 0; b != prog.bufs.size(); ++b)
        if (prog.bufs[b].own > 0) m.held[b].assign(size_t(prog.bufs[b].cells), Team{});
    m.alloc(prog.allocs);
    m.run(prog.body);
}

u64 declared_nt(const Prog& prog, const TargetSpec& target) {
    u64 nt = 0;
    find_declared_nt(prog.body, target, nt);
    return nt;
}

u64 required_nt(const Prog& prog) {
    u64 need = 0;
    for (const auto& b : prog.bufs)
        if (b.own > 0 && b.execs > 1) need = std::max(need, u64((b.cells + b.own - 1) / b.own));
    return need;
}

size_t count(const Prog& prog) { return count_stmts(prog.body); }

} // namespace mim::plug::sched::ir
