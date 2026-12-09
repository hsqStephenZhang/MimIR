#include "mim/plug/tensor/tensor.h"

#include <mim/plugin.h>

#include "mim/plug/tensor/phase/fuse.h"
#include "mim/plug/tensor/phase/lower.h"
#include "mim/plug/tensor/phase/lower_map_reduce.h"
#include "mim/plug/tensor/phase/lower_to_mem.h"
#include "mim/plug/tensor/phase/reassoc.h"

using namespace mim;
using namespace mim::plug;

namespace mim::plug::tensor {
static void reg_phases(Flags2Phases& phases) {
    Phase::hook<reassoc, phase::Reassoc>(phases);
    Phase::hook<lower_tensor, phase::Lower>(phases);
    Phase::hook<lower_map_reduce, phase::LowerMapReduce>(phases);
    Phase::hook<fuse_tensor, phase::Fuse>(phases);
    Phase::hook<lower_to_mem, phase::LowerToMem>(phases);
}
} // namespace mim::plug::tensor

// clang-format off
static constexpr PluginArg known_args[] = {
    {"reassoc-max=<n>", "Longest matrix chain whose `Catalan(n − 1)` bracketings `tensor.reassoc` enumerates and, failing one that provably wins for every extent, dispatches over at run time (default `4`; below `3` switches the dispatch off)."},
    {"vec-width=<n>", "Vector lanes the target's registers hold (`1`, `4`, `8` or `16`, default `8`). It caps the block of independent accumulators a vectorized loop body jams into its registers, and `tensor.reassoc` charges each product's vector loop in units of it; `1` means no lane-sized blocking and plain multiplication counts. See `tensor.vec_width`."},
    {"pe-cpu=<n>", "Lower CPU contractions and convolutions through the compositional `SchedTree` + `run_levels` PE interpreter (`1` on by default, `0` to fall back to `dot_schedule` / `conv_schedule`)."},
    {"group-registers=<n>", "Vector registers the CPU contraction blocks may use (default: `btensor:vregs`)."},
    {"group-cache=<n>", "Target cache budget in bytes for automatic CPU contraction block selection (default `262144`)."},
    {"cpu-mr=<n>", "Override CPU micro-kernel row tile MR (`0` uses target default)."},
    {"cpu-nr=<n>", "Override CPU micro-kernel column tile NR (`0` uses target default)."},
    {"cpu-mc=<n>", "Override CPU cache block MC (`0` uses target default)."},
    {"cpu-nc=<n>", "Override CPU outer cache block NC (`0` uses target default)."},
    {"cpu-kc=<n>", "Override CPU reduction cache block KC (`0` uses target default)."},
    {"cpu-order=<n>", "CPU BLIS loop order: `0` outer N / pack B then MC / pack A (default), `1` outer M / pack A then MC-on-N / pack B."},
    {"cpu-dyn-k=<n>", "`1` gives the CPU `K` loop a run-time tail (`tensor.sched_seq`), which halves the code of a shape whose `K` leaves one at 1–3% speed; `0` peels it statically (default `1`)."},
    {"cpu-levels=<s>", "Tile with these levels instead of the BLIS tree, like an IREE `lowering_config`: one comma-separated tile size per loop (0 keeps it whole), levels separated by `/`, outermost first."},
    {"pe-generic=<n>", "Also lower a static map-reduce that is not a contraction (elementwise, reductions) through `run_levels`, with `generic_tree` or `cpu-levels` (default `1`; `0` keeps the plain loop nest)."},
    {"pe-fuse=<n>", "Stage a map-reduce, or any producer whose axiom has a `<axiom>_tile` annex (gather, constant pad, concat), that produces an input of a `run_levels` map-reduce inside its consumer, band by band where `tensor.stage_cheap` allows it: `1` where `tensor.fuse_policy` says so (default), `2` wherever the mechanism can, `0` never."},
    {"pe-drain=<n>", "With `pe-fuse`, hand the finished tiles of a map-reduce with several consumers to those that read each of its coordinates along a distinct loop with a literal factor and offset (default `0`, which stages or computes them on their own)."},
    {"pe-sibling=<n>", "With `pe-fuse`, let a producer staged in a consumer read in place the box of another producer that a `Stage` of the same consumer around it holds (default `1`), or `0` to stage or materialise it again."},
    {"groups=<file>", "Write what `tensor.lower_to_mem` stages in each root operation it tiles to `<file>` (`-` for stdout): its members with their loops, its slots (external, or internal by a member), the maps they are read through, and per staging its site in the tree, storage, static bounds, trip count and the co-live bytes. The compiled program stays the same."},
    {"cpu-pack-b=<n>", "Whether the CPU tiling packs `B`: `0` decides by the number of rows and the size of `B` (default), `1` always, `2` never."},
    {"cpu-pack-a=<n>", "Where the CPU tiling packs `A`: `0` once outside the loops before `M` that only `B` reads when there are any, else per cache block (default), `1` always once outside every loop, `2` always per cache block."},
    {"pe-view=<n>", "Lower a row-major reshape of a whole buffer to a view of that buffer (default `1`), or `0` to a copy."},
    {"cpu-laps=<n>", "Whether the CPU tiling stages a fused slot outside the loops before `M` over which its boxes overlap, per `tensor.stage_laps`: `0` where that rule says so (default), `1` never."},
    {"cpu-short=<n>", "Whether the CPU tiling splits a static last loop shorter than one vector into power-of-two pieces, per `tensor.cpu_leaf`: `0` where that rule says so (default), `1` never."},
    {"cpu-epi=<n>", "How an epilogue mapped in the leaf runs, per `tensor.epilogue_vdim`: `0` as a vector loop along the last output loop (default), `1` as a scalar nest."},
    {"gpu-epilogue=<n>", "With the `gpu` plugin loaded, `1` fuses a trailing elementwise map into the epilogue of a map-reduce that reads a window (a convolution), or of a contraction with less than a wave of output tiles over a long K, as on the CPU; the default `0` gives it a kernel of its own, so that the contraction may split K."},
    {"cpu-conv=<n>", "How the CPU lowers a convolution through `run_levels`: `1` as a direct convolution over `(n, oh, co, ow | ci, kh, kw)`, `2` as an implicit im2col contraction, `3` as one over the flattened pixels, which a GPU contraction kernel tiles (default with the `gpu` plugin), `0` picks the direct form for a unit-stride window on rows of at least 32 (default)."},
};
// clang-format on

MIM_PLUGIN_ENTRY(tensor) {
    plugin.register_normalizers = tensor::register_normalizers;
    plugin.register_phases      = tensor::reg_phases;
    plugin.args                 = known_args;
    plugin.num_args             = std::size(known_args);
}
