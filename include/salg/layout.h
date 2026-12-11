#pragma once

#include <cstdint>

#include <optional>
#include <string>
#include <vector>

/// A2, the layout algebra of design 09 §3.5 and §3.7: an outer affine split of the logical dimensions, then a linear
/// map over 𝔽₂. The 𝔽₂ part follows Triton's linear layouts (arXiv 2505.23819) but admits any matrix, including
/// non-monomial ones, rank-deficient broadcasts and sub-byte bits.
namespace salg::layout {

using Bits = uint64_t;

/// A named group of consecutive bits, such as the `reg`, `lane` or `warp` bits of a fragment, or the bits of a
/// coordinate.
struct Dim {
    std::string name;
    unsigned bits                                  = 0;
    friend bool operator==(const Dim&, const Dim&) = default;
};

/// A linear map from the input bits to the output bits; `basis[i]` is the image of input bit `i`.
/// Input and output bits are numbered through their dimensions in order, at most 64 of each.
struct Linear {
    std::vector<Dim> ins, outs;
    std::vector<Bits> basis;

    static Linear identity(const std::vector<Dim>& dims);
    unsigned in_bits() const;
    unsigned out_bits() const;
    Bits apply(Bits x) const;
    unsigned rank() const;
    bool injective() const { return rank() == in_bits(); }
    bool surjective() const { return rank() == out_bits(); }
    /// A basis of the kernel: the input bits that copies of one element differ in.
    std::vector<Bits> kernel() const;
    /// A right inverse `R` with `apply(R.apply(y)) == y`, choosing zero for the free input bits.
    std::optional<Linear> right_inverse() const;
    /// Whether every input bit maps to at most one output bit and no two to the same one (Triton's Def. 4.10).
    bool monomial() const;
};

/// `outer ∘ inner`; the outputs of `inner` must be the inputs of `outer`.
Linear compose(const Linear& outer, const Linear& inner);

/// One logical dimension cut into contiguous parts before the 𝔽₂ map, such as `rd = 96` split into halves of 48, and
/// padded to `stride`.
struct Split {
    unsigned dim = 0;
    std::vector<unsigned> parts;
    unsigned stride = 0;
};

struct Layout {
    std::vector<Split> outer;
    Linear inner;
};

/// How many shuffles, selects and shared-memory round trips a conversion or reduction takes; what the cost model reads.
struct Plan {
    unsigned shuffles = 0, selects = 0, smem_rounds = 0, barriers = 0;
};

/// The conversion between two fragment layouts of one value by Triton's `Swap` method (P3).
Plan convert(const Linear& from, const Linear& to);
/// The reduction of `layout` along output dimension `dim`, folding the kernel of the projection onto the other
/// dimensions (P3).
Plan reduce(const Linear& layout, unsigned dim);
/// The shared-memory swizzle that minimizes bank conflicts under maximal vectorization (Triton's `GenericSwizzling`,
/// P3).
Linear swizzle(const Linear& store, const Linear& load, unsigned bank_bits);

} // namespace salg::layout
