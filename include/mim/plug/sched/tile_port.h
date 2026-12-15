#pragma once

#include <array>
#include <expected>
#include <functional>
#include <string>
#include <vector>

#include "mim/plug/sched/prog.h"

/// Layouts derived from the slot relation of a tile matrix atom (50 §2, §3), and the witness that a program meets them.
namespace mim::plug::sched::ir {

/// The logical `(m, n, k)` offset that slot `(r, j)` of `port` holds.
std::array<Int, 3> slot_coord(const TilePort& port, Int r, Int j);

/// One tile load or store realizes a port: the slot `(r, j)` is the element `base + r * stride + j`.
struct TileBind {
    Int base = 0, stride = 0;
};

/// The first slot whose element breaks the two-dimensional window.
struct TileConflict {
    Int r = 0, j = 0;
    Int want = 0, got = 0;

    std::string str() const;
};

/// Checks every slot of `port` against `cell`, the element that holds a logical `(m, n, k)` offset.
std::expected<TileBind, TileConflict> bind_tile(const TilePort& port,
                                                const std::function<Int(std::array<Int, 3>)>& cell);

/// The layout of a buffer whose dimension `i` is logical axis `axes[i]` and every tile of which binds `port`.
u64 derive_lay(const TilePort& port, std::span<const MmaAxis> axes);
/// `derive_lay` for a buffer the schedule materializes: each tile is contiguous, and when the micro tiles reuse
/// `block` cells of the pair axis out of `pair_ext`, that axis is cut into blocks of `block` outermost.
u64 buffer_lay(const TilePort& port, std::span<const MmaAxis> axes, Int pair_ext, Int block);

/// Pads the axes of the tile atoms in `root` to whole tiles: a tile atom reads each input it pads through a zero-padded
/// copy, which `derive_tile_ports` then materializes in the port's layout, and each padded output is copied back to
/// its own extents.
/// @returns one line per padded axis.
std::vector<std::string> pad_tile_tails(Spec& spec, Node& root, const TargetSpec& target);

/// What the derivation did for one operand of one tile atom.
struct PortNote {
    size_t val = 0;
    char role  = 'A';
    /// `direct`, `keep`, `producer`, `kept` (a `keep` of the schedule already has a layout), or `prepacked`.
    std::string action;
    u64 lay = 0;
    /// How often the materialization runs and how many bytes it writes each time.
    Int runs = 0, bytes = 0;
    std::string why;
};

/// For each operand of a tile atom in `root` that its source cannot feed, materializes it in the derived layout where
/// that costs the fewest bytes within `target.l2_bytes`; a `keep` without layout takes the derived one.
std::vector<PortNote> derive_tile_ports(const Spec& spec, Node& root, const TargetSpec& target);

/// How the operands of the tile atoms of one accumulator block share the tile registers.
struct TilePlan {
    Int accs = 0, a = 0, b = 0;
    /// Whether all operands of one K step stay loaded; otherwise each atom loads its own.
    bool resident = true;
};

/// Throws a `Violation` unless every tile atom of `prog` binds its ports and fits `target.num_tiles`.
std::vector<TilePlan> check_tile_atoms(const Prog& prog, const TargetSpec& target);

} // namespace mim::plug::sched::ir
