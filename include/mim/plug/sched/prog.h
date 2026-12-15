#pragma once

#include <memory>
#include <span>

#include "mim/plug/sched/elab.h"
#include "mim/plug/sched/target.h"

/// L, first half: a schedule lowered to a deterministic loop program over flat buffers.
/// It is what the reference semantics does on every tile, with the tiles as loops.
namespace mim::plug::sched::ir {

enum class ExK { Const, Var, Add, Sub, Mul, Div, Mod, Min, Max, Xor };

/// An index expression; `Mul`, `Div` and `Mod` take `c` as their right operand.
struct ExNode;
using Ex = std::shared_ptr<const ExNode>;
struct ExNode {
    ExK k = ExK::Const;
    Int c = 0;
    Ex a, b;
};

enum class ScK { Load, Op, Comb, Ident, Guard, Count };

/// A scalar: a cell of a buffer, an operator of the specification, a combiner, or a combiner's identity.
struct ScNode;
using Sc = std::shared_ptr<const ScNode>;
struct ScNode {
    ScK k      = ScK::Ident;
    u64 op     = 0;
    size_t buf = 0;
    Ex idx;
    std::vector<Sc> args;
    const Def* fn = nullptr;
};

enum class StK { For, When, Init, Store, Atom, Sync };

/// - `For`: `var` from `lo` below `hi` in steps of `step`; a parallel one owns the buffers `allocs`.
///   With `at_n` units at `at`, its steps are dealt out among teams of `at_n` units: each step goes to a team of its own as long as the units suffice.
///   A step takes as many teams as the loops at the head of its body that share the same `at` and `at_n` have steps.
/// - `When`: `body` if `lo < hi`.
/// - `Init`: all cells of `buf` become the identity of `comb`.
/// - `Store`: `buf[idx] = val`, or `comb(buf[idx], val)` if `acc`.
/// - `Atom`: `body`, which the target's atom `at` computes at once.
struct Stmt {
    StK k      = StK::Store;
    size_t var = 0;
    Ex lo, hi;
    Int step = 1;
    bool par = false, vec = false;
    /// The depth of the pipeline the loop is, if it is one.
    u64 ahead = 0;
    u64 at = 0, at_n = 0;
    /// Explicit thread count per CTA if declared on a CTA launch `For` (`0` means `auto`).
    u64 nt = 0;
    /// When true, a thread-distributed `For` omits the trailing CTA barrier (verified by `Machine`).
    bool no_sync = false;
    std::vector<size_t> allocs;
    std::vector<Stmt> body;
    size_t buf = 0;
    u64 comb   = 0;
    bool acc   = false;
    Ex idx;
    Sc val;
};

/// A buffer of `cells` cells; `param` is the value of the specification it is passed in for, if any.
struct Buf {
    Int cells = 0;
    std::optional<size_t> param;
    /// The cells one executor of the parallel loops inside the buffer's scope owns, if the buffer is dealt out among them.
    /// Such a buffer lives in registers: only the threads that last wrote a cell hold it.
    Int own = 0;
    /// Within a collective atom, cell `c` belongs to thread `c / own mod execs` of the team that runs the atom.
    Int execs = 0;
    /// Number of lane replicas per logical cell when a row register buffer is replicated across a fragment quad (`4` for `quad_reduce_4`).
    Int repl = 1;
    /// Connected-component SMEM arena plan (computed by `plan_smem`):
    /// - `smem_leader`: buffer id owning the shared `mem.slot` (equals own buffer id when leader or unshared).
    /// - `smem_off`: 16-byte-aligned byte offset inside `smem_leader`'s shared slot (`0` on leader/unshared).
    /// - `smem_bytes`: total 16-byte-aligned byte size of `smem_leader`'s shared slot (`0` when unshared).
    size_t smem_leader = 0;
    Int smem_off       = 0;
    Int smem_bytes     = 0;
};

struct Prog {
    std::vector<Buf> bufs;
    size_t vars = 0;
    std::vector<size_t> allocs;
    std::vector<Stmt> body;
};

double apply(u64 op, const std::vector<double>& r);
/// Evaluates the operator function `fn` of a `Call`; only arithmetic that the reference interpreter knows.
double call(const Def* fn, const std::vector<double>& r);
double identity(u64 comb);
double combine(u64 comb, double a, double b);

/// The loop program of `root`; `choice` picks the alternative of each `Either` (the first without an entry).
/// Launch orders other than `Lex` lower to `Lex`: an order is a bijection on the tiles and does not change the result.
/// A readable listing of `p` for debugging (`-X sched:dump=1`).
std::string dump(const Prog& p);

/// `hi − lo`, folded where the two differ by a constant.
Ex span(const Ex& lo, const Ex& hi);
Prog lower(const Spec& spec,
           const Node& root,
           std::span<const u64> holes,
           const std::map<const Node*, size_t>& choice = {},
           u64 lanes                                   = 8,
           bool collapse_par                           = false,
           const TargetSpec& target                    = sm80_target());

/// Runs `prog` with `vals[v]` as the buffer of every input `v`; @returns the buffers of all parameters by value id.
std::vector<std::vector<double>> run(const Spec& spec,
                                     const Prog& prog,
                                     const std::vector<std::vector<double>>& vals,
                                     const TargetSpec& target = sm80_target());

/// Fast structural verification of `prog` for pre-emit safety: validates register ownership, CTA thread counts,
/// SMEM & Global RAW/WAR/WAW synchronization, and cross-CTA global write disjointness on bounded grid windows
/// without evaluating floating-point scalar operations.
void verify(const Prog& prog, const TargetSpec& target = sm80_target(), u64 override_nt = 0);

/// Returns the explicit CTA thread count declared in `prog` (`0` if `auto` or no GPU kernel launch).
u64 declared_nt(const Prog& prog, const TargetSpec& target = sm80_target());

/// One shared-memory buffer as the emitter addresses it: `bytes` from `off` in the arena of `leader`.
struct RingSlot {
    size_t buf = 0, leader = 0;
    u64 off = 0, bytes = 0;
};

/// The `cp.async` ring `sgpu.mim` emits for one pipelined loop (`prefetch_ring`), after `plan_smem`:
/// `ahead` slots of `bytes` each per filled buffer, tile `t` in slot `t % ahead`.
/// `others` are the remaining shared buffers the loop touches, which the ring must not overwrite.
struct RingSkeleton {
    /// Whether the fills are synchronous stores into twin buffers (`prefetch2`) instead of `cp.async` copies.
    bool twin = false;
    u64 ahead = 0;
    /// The trip count if it is a constant.
    std::optional<u64> trips;
    std::vector<RingSlot> fills, others;
};

/// One shared buffer of a CTA scope after `plan_smem`: its bytes at `off` (scope-absolute, the arenas laid out one
/// after another) and the first and last statement of the scope that touches it.
struct SmemScopeBuf {
    size_t buf = 0;
    u64 off = 0, bytes = 0;
    size_t first = 0, last = 0;
};

/// The shared buffers of one CTA scope, for measuring what a boundary between two of its statements has to record.
struct SmemScope {
    size_t stmts = 0;
    u64 planned  = 0;
    std::vector<SmemScopeBuf> bufs;
};

std::vector<SmemScope> smem_scopes(const Prog& prog, const TargetSpec& target = sm80_target());

/// The same for a CPU program: the scratch buffers each loop owns, over the statements of its body.
/// The CPU back end gives every buffer its own allocation, so `off` is the running sum in allocation order.
std::vector<SmemScope> scratch_scopes(const Prog& prog);

/// The rings of `prog`, for a check of the emitted protocol that is independent of `verify`.
std::vector<RingSkeleton> ring_skeletons(const Prog& prog, const TargetSpec& target = sm80_target());

/// Returns the minimum CTA thread count required by all register-distributed buffers in `prog` (`0` if none).
u64 required_nt(const Prog& prog);

/// Computes connected-component SMEM lifetime reuse offsets for all CTA kernels in `prog`, updating
/// `buf.smem_leader`, `buf.smem_off`, and `buf.smem_bytes` (and ordering leaders before followers in `allocs`).
/// @returns the maximum packed SMEM bytes required by any CTA kernel in `prog`.
u64 plan_smem(Prog& prog, const TargetSpec& target = sm80_target());

/// Computes the peak packed SMEM bytes across all CTA kernels in `prog` without mutating `prog`.
u64 peak_smem_bytes(const Prog& prog, const TargetSpec& target = sm80_target());

/// The number of statements of `prog`.
size_t count(const Prog& prog);

} // namespace mim::plug::sched::ir
