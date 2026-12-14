#pragma once

#include <compare>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include "mim/plug/sched/elab.h"
#include "mim/plug/sched/target.h"

namespace mim::plug::sched::ir::fusion {

/// Unified logical + physical cost vector (09 §5.2).
/// - In target-agnostic logical mode (`est_ns == 0`), ordering uses `(steps, traffic, peak, stages)`.
/// - In target-aware physical mode (`est_ns > 0`), `steps` retains real compute op count, `traffic` retains logical
///   bytes, `phys_traffic` accounts for 32B/64B sector/cache-line amplification, `peak` is real on-chip scratch
///   cells enforced by `Result::select(cells)`, and `est_ns` is the analytical wall-clock latency in nanoseconds.
struct Cost {
    u64 steps        = 0;
    u64 traffic      = 0;
    u64 peak         = 0;
    u64 stages       = 0;
    u64 est_ns       = 0;
    u64 phys_traffic = 0;

    bool operator==(const Cost&) const = default;

    /// A physically priced cost (`est_ns > 0`).
    bool priced() const { return est_ns > 0; }

    /// A strict weak order: every priced cost precedes every unpriced one, and each class uses its own key.
    /// Choosing the key by the pair instead (the physical key only when both are priced) is not transitive.
    std::strong_ordering operator<=>(const Cost& o) const {
        if (priced() != o.priced()) return priced() ? std::strong_ordering::less : std::strong_ordering::greater;
        if (priced())
            return std::tie(est_ns, phys_traffic, steps, traffic, peak, stages)
               <=> std::tie(o.est_ns, o.phys_traffic, o.steps, o.traffic, o.peak, o.stages);
        return std::tie(steps, traffic, peak, stages, phys_traffic)
           <=> std::tie(o.steps, o.traffic, o.peak, o.stages, o.phys_traffic);
    }
};

struct Stage {
    std::vector<size_t> roots;
    std::vector<size_t> keeps;
    std::optional<Tile> tile;
    std::optional<Tile> chunk;
    u64 split = 1;
    std::vector<Tile> keep_splits{}; // One optional reduction tile per Keep, width zero means unsplit.
    std::vector<Tile> outer_tiles{}; // Unit outer parallel tiles emitted before `tile` to keep local buffers small.
};

struct Plan {
    std::vector<Stage> stages;
    Cost cost;
    bool tree_merge = false;
    /// Target-lowered schedule tree when produced by the unified target mapper (Layer 2/3).
    std::shared_ptr<const Node> target_schedule{};

    NodeP schedule() const;
};

struct Result {
    std::vector<Plan> plans;
    size_t transitions = 0;
    size_t pruned      = 0;
    size_t states      = 0;
    bool truncated     = false;

    const Plan& select(u64 cells) const&;
    const Plan& select(u64) const&& = delete;
};

struct Options {
    std::vector<u64> widths{1, 2};
    bool prune    = true;
    size_t budget = 100000;
    // Opt in to physical variants after logical Pareto pruning. Splitting changes FP reduction order.
    u64 simd         = 0;
    bool try_tree    = false;
    bool allow_split = false;
    bool revised     = false;
    bool fallback    = false;
    // Target-aware search options.
    bool gpu         = false;
    u64 gpu_sm       = 86;
    bool gpu_f16     = false;
    u64 gpu_threads  = 0;
    bool allow_lift  = false;
    bool cpu_layout  = false;
    u64 cpu_cores    = 8;
    // Maximum number of diverse verified top-k schedules retained on the target frontier.
    size_t top_k     = 16;
    // Optional explicit TargetSpec override (otherwise derived from `gpu`/`gpu_sm`/`simd`/`cpu_cores`).
    std::optional<TargetSpec> target{};
};

Result search(const Spec&, const Options& = {});

} // namespace mim::plug::sched::ir::fusion
