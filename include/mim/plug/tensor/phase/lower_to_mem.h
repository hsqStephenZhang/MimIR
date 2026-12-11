#pragma once

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include <mim/def.h>
#include <mim/lam.h>
#include <mim/phase.h>

#include "mim/plug/tensor/phase/group.h"
#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor::phase {

/// Bufferizes nominal Tensor types and operations onto the shared buffer layer.
/// The following mem.add_mem phase threads the emitted memory operands.
class LowerToMem : public RWPhase {
public:
    using RWPhase::RWPhase;

    /// A scope of map-reduces that `tensor.run_scope` runs along one axis in tiles: what LowerToMem decided, before it
    /// becomes data.
    struct ScopePlan {
        /// A row of an access map as a sum of loops with literal coefficients, if it is one.
        struct Row {
            bool linear = true;
            fe::Vector<std::pair<u64, u64>> terms; ///< `(loop, coefficient)`.
            u64 lit = 0;
        };
        struct Node {
            const App* app;
            u64 nis, ro, rn;
            fe::Vector<u64> ext;   ///< The extents of its loops.
            fe::Vector<u64> loops; ///< The loop that writes each coordinate of its output.
            bool plain = true, contraction = false, reassoc = false, temp = false;
            PeCpu cpu     = {};
            PeGeneric gen = {};
            fe::Vector<fe::Vector<Row>> rows;           ///< The rows of each input's map.
            fe::Vector<std::optional<size_t>> in;       ///< The node that each input reads, if any.
            fe::Vector<std::pair<size_t, u64>> readers; ///< The inputs `(node, input)` that read it.
            fe::Vector<bool> axial;                     ///< Whether each loop runs along the axis.
            fe::Vector<bool> tie;                       ///< Whether each loop is tied to the axis's tiles.
            fe::Vector<bool> col;                       ///< Whether each loop runs along the inner axis.
            bool inner
                = false;  ///< A temporary that holds a tile of the inner axis, written and read in one pass over it.
            u64 slot = 0; ///< The pass over the inner axis it runs in.
        };
        fe::Vector<Node> nodes; ///< In topological order.
        fe::Vector<size_t> pos; ///< Where each node runs in a tile.
        u64 extent = 0, ts = 0;
        u64 extent1 = 0, ts1 = 0; ///< The inner axis, which every node runs along in a loop of its own, if any.
    };

private:
    /// A producer staged in a consumer, with the facts of its `tensor.Tile`.
    struct Staged {
        const Def* prod;
        bool contraction;
        u64 work;
        size_t member = 0; ///< Its member of group_.
        /// Its member of levels_members_ if it is a map-reduce staged as data, and its element type.
        std::optional<size_t> levels = {};
        const Def* T                 = nullptr;
        bool shared                  = false; ///< It reads the box of a staged sibling in place.
    };
    /// A map-reduce staged in the consumer whose slots are being decided, which a later producer of that consumer may
    /// share: the old input, how it is staged, its slot, and the map the consumer reads it through.
    struct Sibling {
        const Def* input;
        Staged staged;
        u64 slot;
        const Def* map;
    };
    /// What a producer of a consumer needs to share a staged sibling: the siblings staged in that consumer before it,
    /// the consumer's loops `Rn` and its map to the producer's output, the producer's output rank and, for each of its
    /// loops, the output dimension it indexes, the producer's slot, and where to record that it shares one.
    struct ShareCtx {
        std::vector<Sibling> siblings;
        const Def* Rn;
        const Def* map;
        u64 ro;
        std::vector<u64> inv;
        u64 slot;
        std::vector<std::pair<u64, u64>>* edges;
    };

    void start() override;
    void validate();
    bool is_tensor_type(const Def*) const;
    bool mentions_tensor(const Def*) const;
    bool is_tensor_fn(Lam*) const;

    const Def* rewrite(const Def*) override;
    const Def* rewrite_mut_Lam(Lam*) override;
    const Def* rewrite_imm_Nom(const Nom*) override;
    const Def* rewrite_imm_Name(const Name*) override;
    const Def* rewrite_imm_Struc(const Struc*) override;
    const Def* rewrite_imm_App(const App*) override;
    const Def* rewrite_imm_Extract(const Extract*) override;
    const Def* buf_of(const Def*);

    const Def* lower_from_array(const App*);
    const Def* uncurry(Lam*);
    const Def* lower_get(const App*);
    const Def* lower_set(const App*);
    const Def* lower_splat(const App*);
    const Def* lower_generate(const App*);
    const Def* lower_broadcast(const App*);
    /// A row-major reshape reads a whole buffer in its own order, so it re-views it instead of copying it.
    const Def* lower_view(const App*);
    const Def* lower_map_reduce(const App*);
    /// The map-reduce @p app run with the map-reduces around it as one `tensor.run_scope`, under `-X tensor:scope=1`.
    const Def* lower_scope(const App* app);
    /// Why @p plan is no valid scope, if it is not.
    std::optional<std::string> scope_check(const ScopePlan& plan);
    /// The scope around @p app, with the map-reduces that read an input of a node too if @p siblings, or why there is
    /// none.
    std::expected<ScopePlan, std::string> plan_scope(const App* app, bool siblings, DefSet skip = {});
    /// The old Def%s the body of curr_mut() reaches, through the element functions it lowers in place.
    const DefSet& scope_body();
    /// Whether @p def, closures included, uses a value of tensor type.
    bool reads_tensor(const Def* def) const;
    ScopePlan tile_scope(const App* app, ScopePlan plan);
    const Def* emit_scope(const App* app, const ScopePlan& plan);
    const Def* lower_pe_cpu(const App*);
    const Def* lower_pe_generic(const App*);
    /// The memory and the output @p dst once the shared function that got @p m wrote it.
    const Def* held(const Def* m, const Def* dst);
    /// The lowered inputs of the epilogue of @p app.
    const Def* epilogue_inputs(const App* app);
    /// The epilogue of the old map-reduce @p app for `tensor.run_levels_post`: the `post` a leaf may run, the
    /// `tensor.levels_epilogue` over a tile, and whether the former applies.
    std::array<const Def*, 3> epilogue(const App* app, const Def* post_is);
    /// The result of the old map-reduce @p app whose accumulators `run_levels` left in @p out, with its epilogue
    /// applied.
    const Def* apply_post(const App* app, const Def* m, const Def* out);
    /// The slots of the `run_levels_with` call for the old contraction @p app: `(xs, Sis, prods, fuse, cheap)`, where
    /// a producer of one input becomes its `tensor.Prod` instead of a buffer.
    /// `fuse#i` is `0` for a buffer, `1` for a producer without a contraction, and `2` for a contraction, and `cheap`
    /// is the `tensor.stage_cheap` of the slots.
    std::array<const Def*, 5> pe_slots(const App* app,
                                       const Def* Rn,
                                       const Def* Ris,
                                       const Def* Sis,
                                       const Def* Tis,
                                       const Def* maps,
                                       const Def* a,
                                       bool may_fuse);
    /// The slots of the `run_levels_with` call for the old map-reduce @p app that is no contraction, as pe_slots().
    std::array<const Def*, 5>
    generic_slots(const App* app, const Def* Rn, const Def* Ris, const Def* Sis, const Def* Tis, const Def* maps);
    /// The slots of pe_slots() and generic_slots() with the producers @p staged.
    std::array<const Def*, 5> slots(const App* app,
                                    u64 nis,
                                    const Def* Rn,
                                    const Def* Ris,
                                    const Def* Sis,
                                    const Def* Tis,
                                    const Def* maps,
                                    std::span<const std::optional<Staged>> staged,
                                    std::span<const std::pair<u64, u64>> edges = {});
    /// The levels of `-X tensor:cpu-levels=<sizes>/<sizes>/…` for a contraction over @p rn loops, or `nullptr`, and
    /// their number, since one level is no tuple of levels.
    std::pair<const Def*, u64> cpu_levels(u64 rn);
    /// Whether `tensor.fuse_shared` stages a producer with the given facts, given how many consumers read @p input.
    bool shares(const Def* input, bool contraction, u64 work, bool linear);
    /// Whether `tensor.fuse_policy` stages a producer of @p work in a consumer that is a contraction over @p rows rows
    /// if @p into.
    bool wants(bool into, u64 work, u64 rows);
    /// Whether the axiom that the old App @p app applies has an annex `<axiom>_tile`.
    bool tileable(const App* app);
    /// The `tensor.Tile` of the old axiom App @p input by its annex `<axiom>_tile`, if the axiom has one.
    const Def* tile_of(const App* input);
    /// The producer for the old input @p input of a slot read through @p map, if it is staged in a consumer that is a
    /// contraction over @p rows rows if @p into.
    std::optional<Staged>
    fuse_producer(const Def* input, const Def* map, const Def* Rn, const Def* r, bool into, u64 rows = 0);
    /// @p old_def lowered on its own, outside the consumer being lowered.
    const Def* whole(const Def* old_def);
    /// Whether the consumers of the map-reduce @p app read it from its tiles rather than have it staged in theirs.
    bool pushes(const App* app);
    /// What reads the finished tiles of the map-reduce @p app, or `nullptr`, and the results it fills with their
    /// consumers.
    std::pair<const Def*, fe::Vector<std::pair<const App*, const Def*>>> sinks_of(const App* app);
    std::array<const Def*, 3> no_epilogue(const Def* To, const Def* Ro, const Def* So);
    const Def* no_drain(const Def* To, const Def* Ro, const Def* So);
    /// Records the results in @p sunk as filled once the memory @p m holds them.
    void fill(const fe::Vector<std::pair<const App*, const Def*>>& sunk, const Def* m);
    /// The result of @p app if the lowering of one of its inputs filled it.
    const Def* drained(const App* app);
    const Def* lower_pad(const App*);
    const Def* lower_concat(const App*);
    const Def* lower_gather(const App*);
    const Def* lower_scatter(const App*);
    const Def* lower_scan(const App*);
    /// Lowers up front the ops that the open element functions of @p body reference but do not depend on.
    /// An element function has no continuation to chain their memory or a scan's loop in front of.
    void lower_element_refs(const Def* body);
    const Def* splat_buffer(const Def*, const Def*);

    /// A `⊥: mem.M 0` placeholder consumed by emitted buffer operations; AddMem replaces it with the
    /// scheduler-placed current memory.
    /// Shared by every op whose result is a pure function of its value operands, so that genuinely equal
    /// ops still collapse into one (e.g. a weight literal materialized at many sites).
    const Def* bot_mem();

    /// A *fresh* `mem.M 0` for one emitted buffer/btensor operation: the var of a newly minted continuation
    /// `con fresh_mem(mem: mem.M 0)` that receives its memory once LowerToMem::wrap_fresh_mem has chained it
    /// in front of the enclosing lam's body.
    /// Required by every op that allocates a buffer it then writes into, for two independent reasons:
    /// 1. Immutable Def%s are hash-consed, so two `buffer.alloc`s agreeing on `(r, s, T)` and sharing one
    ///    placeholder collapse into a single allocation - two distinct tensors would alias one buffer.
    /// 2. AddMem is a memoizing Rewriter, so two operations sharing one argument tuple
    ///    `(⊥: mem.M 0, …)` - which happens whenever they differ only in their curried callee - are threaded
    ///    from the *same* current memory, and the resulting parallel mem chains collapse in `cps.conv`.
    /// Mutables are never hash-consed, so the continuations' vars are distinct by construction - no
    /// distinguishing tag required.
    const Def* fresh_mem();

    /// Chains the LowerToMem::pending_ continuations in front of the freshly rewritten @p body:
    /// yields `mem.fresh (0, k₁)` with `k₁ ↦ mem.fresh (0, k₂)`, …, and the last one carries @p body.
    /// AddMem resolves each request by jumping to the continuation with the scheduler-placed current memory,
    /// and the `tt` filter beta-reduces the continuations away again as soon as that happens.
    const Def* wrap_fresh_mem(const Def* body);

    flags_t tensor_key_ = 0;
    /// The results of the map-reduces a scope computed, the map-reduces lowered so far, and those no scope runs.
    DefMap<const Def*> scoped_;
    DefSet claimed_;
    DefSet scope_tried_;
    std::optional<DefSet> scope_body_;
    DefMap<fe::Vector<const App*>> readers_; ///< The map-reduces that read each tensor.
    LamSet shape_poly_;
    bool tensors_seen_ = false;
    /// The fresh-memory continuations minted while the current lam's body is being rewritten.
    fe::Vector<Lam*> pending_;
    /// The pending_ continuations that receive the result of a call rather than a fresh memory, with that call.
    LamMap<const Def*> calls_;
    /// Per-lam memo for the ops that consume a fresh memory (see LowerToMem::rewrite).
    DefMap<const Def*> fresh_memo_;
    /// Per Axm, whether it has an annex `<axiom>_tile`.
    DefMap<bool> tileable_;
    /// How many old Def%s use each old Def; a producer used once can be fused into its consumer.
    DefMap<u64> uses_;
    /// The map-reduces that read each old map-reduce.
    DefMap<fe::Vector<const App*>> consumers_;
    /// Per-lam: a consumer's memory and result that the lowering of its producer filled.
    DefMap<const Def*> drained_;
    /// The contractions lowered so far that others may share, by their old callee, with the function of their tiled
    /// loops.
    fe::Vector<std::pair<const Def*, Lam*>> shared_;
    /// The plain inputs of the fused producers of the consumer being lowered, and how deep the producers nest.
    /// Only a fused producer reads them, within its consumer's loops, where `mem.add_mem` would compute them for each
    /// tile.
    DefVec anchors_;
    size_t fuse_depth_ = 0;
    /// The map-reduces staged as data in the consumer being lowered, the members of its `tensor.LevelsGroup`: a slot
    /// filled by member `j` is `tensor.prod_by j`.
    DefVec levels_members_;
    /// The siblings staged so far in the consumer whose slots are being decided, the slot being decided, the pairs
    /// `(reader, sibling)` of its slots, and the context of the producer whose slots are being decided.
    std::vector<Sibling> siblings_;
    u64 cur_slot_                            = 0;
    std::vector<std::pair<u64, u64>>* edges_ = nullptr;
    std::optional<ShareCtx> share_ctx_;
    /// The old inputs of the consumer whose slots are being decided by generic_slots(), its loops and its maps to them.
    DefVec cur_inputs_;
    const Def* cur_Rn_   = nullptr;
    const Def* cur_maps_ = nullptr;
    /// Whether share_sibling() lets the producer of slot @p k read @p input, staged in slot @p slot, in place.
    bool sibling_reads_in_place(const Def* input, u64 slot, u64 k);
    /// The producer that reads @p input through @p map in place from the box a `Stage` of the consumer around it holds,
    /// if @p input is a sibling staged there and that box covers what the producer reads.
    std::optional<Staged> share_sibling(const Def* input, const Def* map, const Def* Rn, const Def* r);
    /// The `tensor.LevelsGroup` of levels_members_.
    const Def* levels_group();
    /// The groups for `-X tensor:groups=<file>`, the one of the root operation being lowered, and its member whose
    /// slots are being decided.
    std::unique_ptr<Groups> groups_;
    Groups::Group* group_ = nullptr;
    size_t member_        = 0;
    /// A new member of group_ for the old operation @p old_def, or 0 without a group.
    size_t
    group_member(const Def* old_def, std::string_view family, const Def* loops, u64 ro, u64 rn, bool contraction);
    /// Lets member @p member of group_ read the old tensor @p input, which a buffer holds, through @p map.
    void group_read(size_t member, const Def* input, const Def* map, u64 r);
    /// A fresh memory after one read of each of the anchors_, so they are computed where the consumer is.
    const Def* anchored_mem();
    /// A fresh memory after one read of each computed buffer among the operands @p args (old @p old_args), so that an
    /// allocation on it is not hoisted above them and lives only while the op runs.
    const Def* mem_after(const Def* old_args, const Def* args);
    /// Whether the loops that read @p old_def, a tensor operand, could end up computing it.
    bool floats(const Def* old_def);
};

} // namespace mim::plug::tensor::phase
