#include "mim/plug/gpu/gpu.h"

#include <mim/config.h>
#include <mim/driver.h>
#include <mim/phase.h>
#include <mim/plugin.h>

#include <mim/plug/mem/mem.h>

#include "mim/plug/gpu/phase/lower_map_reduce.h"
#include "mim/plug/gpu/phase/mem_checks.h"
#include "mim/plug/gpu/phase/remove_double_syncs.h"
#include "mim/plug/gpu/phase/split_apply.h"

using namespace mim;
using namespace mim::plug;

static void reg_phases(Flags2Phases& phases) {
    MIM_REPL(phases, gpu::check_addr_spaces_repl, {
        auto global_as = Lit::as(world().annex<gpu::addr_space_global>());
        auto shared_as = Lit::as(world().annex<gpu::addr_space_shared>());
        auto const_as  = Lit::as(world().annex<gpu::addr_space_const>());
        auto local_as  = Lit::as(world().annex<gpu::addr_space_local>());
        if (auto malloc = Axm::isa<mem::malloc>(def)) {
            auto addr_space = Lit::as(malloc->decurry()->arg(2, 1));
            if (addr_space == shared_as || addr_space == const_as || addr_space == local_as)
                malloc->blame("`mem.malloc` cannot be used in address space {}", addr_space).bail();
        } else if (auto free = Axm::isa<mem::free>(def)) {
            auto addr_space = Lit::as(free->decurry()->arg(2, 1));
            if (addr_space == shared_as || addr_space == const_as || addr_space == local_as)
                free->blame("`mem.free` cannot be used in address space {}", addr_space).bail();
        } else if (auto mslot = Axm::isa<mem::mslot>(def)) {
            auto addr_space = Lit::as(mslot->decurry()->arg(2, 1));
            if (addr_space == global_as || addr_space == const_as)
                mslot->blame("`mem.mslot` cannot be used in address space {}", addr_space).bail();
        } else if (auto store = Axm::isa<mem::store>(def)) {
            auto addr_space = Lit::as(store->decurry()->arg(2, 1));
            if (addr_space == const_as)
                store->blame("`mem.store` cannot be used in address space {}", addr_space).bail();
        }
        return {};
    });

    MIM_REPL(phases, gpu::host_malloc2gpualloc_repl, {
        auto global_as = Lit::as(world().annex<gpu::addr_space_global>());
        if (auto malloc = Axm::isa<mem::malloc>(def)) {
            auto [type, addr_space] = malloc->decurry()->args<2>();
            if (Lit::as(addr_space) == global_as) {
                auto [mem, _] = malloc->args<2>();
                World& w      = type->world();
                return w.app(w.app(w.annex<gpu::alloc>(gpu::alloc::block), type), mem);
            }
        } else if (auto free = Axm::isa<mem::free>(def)) {
            auto [type, addr_space] = free->decurry()->args<2>();
            if (Lit::as(addr_space) == global_as) {
                auto [mem, ptr] = free->args<2>();
                World& w        = type->world();
                return w.app(w.app(w.annex<gpu::free>(gpu::free::block), type), {mem, ptr});
            }
        }
        return {};
    });

    // clang-format off
    Phase::hook<gpu::mem_checks,                gpu::phase::MemChecks        >(phases);
    Phase::hook<gpu::remove_double_syncs,       gpu::phase::RemoveDoubleSyncs>(phases);
    Phase::hook<gpu::split_apply,               gpu::phase::SplitApply       >(phases);
    Phase::hook<gpu::lower_btensor_map_reduce,  gpu::phase::LowerMapReduce   >(phases);
    // clang-format on
}

// clang-format off
static constexpr PluginArg known_args[] = {
    {"pe-tree=<n>", "With `1`, a reduction over its last loop that writes a cell per output loop runs through `gpu.simt_reduce_tree` instead of `gpu.simt_cell_tree`; with `2`, a permuted SIMT contraction of fewer than 16 rows is tiled through `gpu.simt_run` instead of running a work-item per cell (default `0`)."},
    {"resident=<names>", "Keep the device copy of every parameter of an external function whose name starts with one of the comma-separated `names` for the whole process: uploaded at the first call, never freed, and assumed not to change on the host."},
    {"reduce-cells=<n>", "A reduction of at least `n` cells runs one thread per cell instead of a block per cell reducing in parallel (`8192` by default)."},
    {"rows=<n>", "With `0`, an elementwise kernel reads the row reductions of its loops (softmax, layer norm) from their own kernels' buffers instead of computing them itself (`1` by default)."},
    {"attn=<n>", "With `1` and `-X gpu:tf32=1`, a softmax attention `softmax (score (Q · Kᵀ)) · V` runs as one FlashAttention-style kernel on TF32 Tensor Cores; `0` keeps its four kernels (`1` by default)."},
    {"attn-bm=<n>", "Query rows per work-group of that kernel, 16 per warp (default `64`)."},
    {"attn-bn=<n>", "Keys per shared tile of that kernel (default `64`)."},
    {"attn-stages=<n>", "Shared tiles of keys and values in flight in that kernel (default `2`)."},
    {"row-warps=<n>", "Rows per work-group of such a kernel when a warp owns a row (default `4`)."},
    {"row-regs=<n>", "Elements of its rows that each work-item of such a kernel keeps in registers so that it reads them once (default `64`)."},
    {"pe-window=<n>", "With `1`, a contraction with several reduction loops (a direct convolution) runs through `gpu.simt_run` with a tree that stages the window of its inputs in shared memory, `gpu:bc` steps of the first reduction loop at a time (`0` by default: an experiment, slower than the flattened form)."},
    {"pe-simt=<n>", "Lower static GPU contractions through the compositional SIMT PE combinators (`1` on by default, `0` to fall back to the 1-thread-per-output kernel)."},
    {"cell-items=<n>", "Work-items per work-group of a kernel that computes one output cell per work-item (default `256`; at 40 registers per work-item, work-groups of 1024 leave half of an SM idle)."},
    {"bm=<n>", "Override GPU block row tile BM (`0` uses automatic selection)."},
    {"split-k=<n>", "Split the K tiles of a 4-wide SIMT contraction without epilogue across `n` work-groups that add into the output (default: as many as fill the SMs)."},
    {"sms=<n>", "Streaming multiprocessors of the target GPU, which the automatic SIMT tile selection fills in whole waves and a persistent kernel spreads its work-groups over (default `132`, an H200)."},
    {"persistent=<n>", "Run the Hopper wgmma kernel persistently, as many work-groups as the SMs hold taking its tiles in rounds (`1`), or one work-group per tile (`0`); default: persistently if it has more tiles than the SMs hold at once ; a kernel without a producer warp runs rounds only of whole turns of its ring."},
    {"swizzle=<n>", "Number the Hopper wgmma kernel's tiles down columns of `n` tile rows (default `8`, or what one round of a persistent kernel fills)."},
    {"ws=<n>", "Give the Hopper wgmma kernel a producer warp that issues the TMA copies (`1`; default `0`)."},
    {"bn=<n>", "Override GPU block column tile BN (`0` uses automatic selection)."},
    {"bk=<n>", "Override GPU shared-memory reduction tile BK (`0` uses automatic selection)."},
    {"tm=<n>", "Override GPU thread register row tile TM (`0` uses automatic selection)."},
    {"tn=<n>", "Override GPU thread register column tile TN (`0` uses automatic selection)."},
    {"pad=<n>", "Shared-memory row padding elements for bank-conflict avoidance (default `1`)."},
    {"dbuf=<n>", "Enable register-prefetch shared-memory double buffering on vectorized contractions (`1` on by default, `0` off)."},
    {"pe-tc=<n>", "Lower static F16/BF16 GPU contractions through Tensor Core mma.sync + cp.async PE combinators (`1` on by default, `0` off)."},
    {"tc-stages=<n>", "Override Tensor Core cp.async pipeline stages (`0` uses automatic selection)."},
    {"pe-wgmma=<n>", "Lower large static F16/BF16 GPU contractions through Hopper TMA + mbarrier + wgmma PE combinators (`1` on by default, `0` off)."},
    {"wgmma-stages=<n>", "Override Hopper TMA + wgmma pipeline stages (`0` uses automatic selection)."},
    {"pitch=<n>", "Lay out the rows of a wgmma operand at an aligned pitch: `0` never, `1` resident operands, and per-call copies where the reads saved outweigh the copy (default), `2` always."},
    {"pitch-align=<n>", "Override the byte multiple a wgmma operand's pitch is aligned to (default `128`)."},
};
// clang-format on

MIM_PLUGIN_ENTRY(gpu) {
    plugin.register_phases = reg_phases;
    plugin.args            = known_args;
    plugin.num_args        = std::size(known_args);
}
