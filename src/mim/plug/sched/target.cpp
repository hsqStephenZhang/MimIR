#include "mim/plug/sched/target.h"

#include <algorithm>

namespace mim::plug::sched::ir {

const AtomSpec* TargetSpec::find_atom(u64 id) const {
    auto it = std::ranges::find(atoms, id, &AtomSpec::id);
    return it == atoms.end() ? nullptr : &*it;
}

const TargetSpec& sm80_target() {
    static const TargetSpec spec = [] {
        TargetSpec t;
        t.name            = "sm80";
        t.cta_level       = 1;
        t.thread_level    = 2;
        t.warp_size       = 32;
        t.max_cta_threads     = 1024;
        t.max_smem_bytes      = 166912; // 163 KiB opt-in dynamic SMEM on Ampere SM80
        t.max_regs_per_thread = 255;
        t.max_regs_per_cta    = 65536;
        t.reg_mem             = 0;
        t.shared_mem          = 1;

        // Ampere m16n8k* warp fragment: lane `l` owns rows `l/4, l/4+8` and cols `2*(l%4), 2*(l%4)+1`.
        const FragLayout mma_frag{{{8, 1}, {8, 2}}, 1};
        // Quad-replicated row fragment: lane `l` owns rows `l/4, l/4+8`, replicated across the 4 lanes of each quad.
        const FragLayout quad_row_frag{{{8, 1}}, 4};

        using P = OperandContract::Placement;
        const OperandContract any_op{P::Any, {}, 1, 1};
        // `ldmatrix.b16` loads 8 contiguous F16 elements (16 bytes) per lane from CTA-shared memory.
        const OperandContract smem_ldm_b{P::Shared, {}, 8, 8};
        const OperandContract reg_or_smem_a{P::RegOrShared, mma_frag, 8, 8};
        const OperandContract reg_mma_in{P::Reg, mma_frag, 1, 1};
        const OperandContract copy_16b_in{P::Any, {}, 8, 8};

        t.atoms = {
            // 0..3: scalar / SIMT elementwise & CPU-portable atom placeholders (`vfmadd231ps`..`vmovups_store`)
            {0, "scalar", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
            {1, "scalar_broadcast", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
            {2, "scalar_load", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
            {3, "scalar_store", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
            // 64: mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
            {64, "mma_m16n8k8_tf32", AtomKind::Mma, 2, 32, {16, 8, 8}, mma_frag, {any_op, any_op}, 0, {1, 1}, false},
            // 65: SIMT reference of m16n8k8
            {65, "mma_m16n8k8_simt", AtomKind::Mma, 2, 32, {16, 8, 8}, mma_frag, {any_op, any_op}, 0, {1, 1}, false},
            // 66: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (direct scalar pair loads)
            {66, "mma_m16n8k16_f16", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {any_op, any_op}, 0, {1, 1}, false},
            // 67: SIMT reference of m16n8k16
            {67, "mma_m16n8k16_simt", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {any_op, any_op}, 0, {1, 1}, false},
            // 68: mma.sync.aligned.m16n8k16 with ldmatrix.x4 (or register MMA fragment) for A, ldmatrix.x2.trans for B
            {68, "mma_m16n8k16_ldm", AtomKind::Mma, 2, 32, {16, 8, 16}, mma_frag, {reg_or_smem_a, smem_ldm_b}, 0,
             {1, 1}, false},
            // 69: paired mma.m16n8k16 (16x16x16) with ldmatrix.x4 (or reg fragment) for A, single ldmatrix.x4.trans for B
            {69, "mma_m16n16k16_ldm", AtomKind::Mma, 2, 32, {16, 16, 16}, mma_frag, {reg_or_smem_a, smem_ldm_b}, 0,
             {1, 1}, false},
            // 72: cp.async.cg.shared.global 16B asynchronous copy (requires commit/wait visibility)
            {72, "fill_16", AtomKind::Copy, 2, 1, {1, 8}, {}, {copy_16b_in}, 0, {1, 1}, true},
            // 73: synchronous SIMT fallback for 16B copy
            {73, "fill_16_simt", AtomKind::Copy, 2, 1, {1, 8}, {}, {any_op}, 0, {1, 1}, false},
            // 74: warp-wide butterfly reduction of 32 elements into an unpartitioned shared accumulator
            {74, "warp_reduce_32", AtomKind::CollectiveReduce, 2, 32, {}, {}, {any_op}, 32, {1, 1}, false},
            // 75: 4-lane quad butterfly reduction of an MMA-fragment register buffer into a quad-replicated row carry
            {75, "quad_reduce_4", AtomKind::CollectiveReduce, 2, 32, {}, quad_row_frag, {reg_mma_in}, 4, {8, 2}, false},
        };
        return t;
    }();
    return spec;
}

} // namespace mim::plug::sched::ir
