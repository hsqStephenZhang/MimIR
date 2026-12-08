#pragma once

#include <string_view>

#include <fe/vector.h>

#include <mim/phase.h>

namespace mim::plug::gpu::phase {

/// Lowers `btensor.map_reduce_post` and `btensor.pad` to kernel launches.
///
/// A buffer stays on the device between the kernels that read it if nothing else may write or keep it and those kernels
/// sit on one memory chain: the first one uploads it or its producing kernel leaves it there, and the last one frees
/// it. A kernel copies its result to the host only if the host reads it.
class LowerMapReduce : public RWPhase {
public:
    using Super = RWPhase;
    using RWPhase::RWPhase;

private:
    /// How the old world uses one buffer.
    struct Uses {
        fe::Vector<const App*> kernels; ///< The kernels that read it.
        fe::Vector<const App*> writers; ///< The operations that take it as their destination.
        bool host   = false;            ///< A host operation reads it.
        bool opaque = false;            ///< Anything else may read, write or keep it.
    };

    /// Where an operation sits on its memory chain.
    struct Pos {
        const Def* root;
        size_t depth;
    };

    /// The host side of one launch.
    struct Site {
        const Def* mem;
        DefVec dptrs;          ///< One per operand, then the output.
        fe::Vector<bool> owns; ///< Whether the launch frees the corresponding pointer.
        fe::Vector<nat_t> pitch; ///< The bytes between an operand's device rows if they lie apart, or `0`.
        bool download;
    };

    /// Skips the whole phase if the program already contains an explicit `gpu.init`.
    // TODO: consider different solution to gpu.init vs gpu.auto_init problem
    void start() final;
    bool analyze() final;
    const Def* rewrite_imm_App(const App*) final;

    const Def* lower_map_reduce_post(const App*);
    const Def* lower_rows(const App*);
    const Def* lower_attn(const App*);
    const Def* lower_pad(const App*);
    const Def* lower_concat(const App*);

    /// Why the old @p app stays on the host; empty if it becomes a kernel.
    static std::string_view keeps_on_host(const App* app);
    void escape(const Def*);
    void fold_rows();
    void fold_attn();
    Pos position(const App*);
    /// Puts the operands @p bufs of the old @p app and an output of type @p out_ty on the device.
    /// A resident buffer that only @p app reads is uploaded with rows `pitch` bytes apart where @p pitched names
    /// `{rows, row_bytes, pitch}` for it.
    Site enter(const App* app, const Def* mem, Defs bufs, const Def* out_ty, std::span<const std::array<nat_t, 3>> pitched = {});

    DefSet kernels_;
    fe::Vector<std::pair<DefVec, Lam*>> tree_kernels_;
    DefMap<Uses> uses_;
    DefMap<Pos> pos_;
    DefMap<const App*> next_;
    DefSet forked_;
    DefMap<const App*> last_; ///< Buffer that stays on the device ↦ the kernel that frees it.
    DefSet download_;
    DefSet unallocated_; ///< `buffer.alloc`s whose buffer the host never touches.
    DefMap<const Def*> mirrors_;
    /// Elementwise kernel ↦ the row reductions and maps, in order, that it computes itself.
    DefMap<fe::Vector<const App*>> rows_;
    DefSet folded_; ///< The members of `rows_` and `attn_`, which launch nothing.
    /// The operations of a softmax attention that the kernel of its second contraction computes itself.
    struct Attn {
        const App* qk;
        const App* max;
        const App* sum;
        const App* cells;
    };
    DefMap<Attn> attn_;
    fe::Vector<std::string> resident_; ///< Name prefixes of the parameters that `-X gpu:resident` keeps on the device.
    bool resident(const Def* buf) const;
};

} // namespace mim::plug::gpu::phase
