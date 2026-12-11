#include "salg/layout.h"

#include <bit>
#include <numeric>
#include <stdexcept>

namespace salg::layout {

namespace {
unsigned total(const std::vector<Dim>& dims) {
    return std::accumulate(dims.begin(), dims.end(), 0u, [](unsigned n, const Dim& d) { return n + d.bits; });
}

// Gaussian elimination; `pivots[i]` is a reduced row and `combos[i]` the input bits that sum to it.
struct Echelon {
    std::vector<Bits> pivots, combos;
    std::vector<Bits> kernel;

    explicit Echelon(const std::vector<Bits>& basis) {
        for (size_t i = 0; i < basis.size(); ++i) {
            Bits v = basis[i], c = Bits(1) << i;
            for (size_t j = 0; j < pivots.size(); ++j)
                if (v & std::bit_floor(pivots[j])) v ^= pivots[j], c ^= combos[j];
            if (v == 0) {
                kernel.push_back(c);
            } else {
                pivots.push_back(v);
                combos.push_back(c);
            }
        }
    }
};
} // namespace

Linear Linear::identity(const std::vector<Dim>& dims) {
    Linear l{dims, dims, {}};
    for (unsigned i = 0, n = total(dims); i < n; ++i)
        l.basis.push_back(Bits(1) << i);
    return l;
}

unsigned Linear::in_bits() const { return total(ins); }
unsigned Linear::out_bits() const { return total(outs); }

Bits Linear::apply(Bits x) const {
    Bits y = 0;
    for (unsigned i = 0; i < basis.size(); ++i)
        if (x >> i & 1) y ^= basis[i];
    return y;
}

unsigned Linear::rank() const { return Echelon(basis).pivots.size(); }
std::vector<Bits> Linear::kernel() const { return Echelon(basis).kernel; }

std::optional<Linear> Linear::right_inverse() const {
    if (!surjective()) return std::nullopt;
    Echelon e(basis);
    Linear r{outs, ins, std::vector<Bits>(out_bits(), 0)};
    for (unsigned o = 0; o < out_bits(); ++o) {
        Bits v = Bits(1) << o, c = 0;
        for (size_t j = 0; j < e.pivots.size(); ++j)
            if (v & std::bit_floor(e.pivots[j])) v ^= e.pivots[j], c ^= e.combos[j];
        r.basis[o] = c;
    }
    return r;
}

bool Linear::monomial() const {
    Bits used = 0;
    for (auto b : basis) {
        if (std::popcount(b) > 1 || (used & b)) return false;
        used |= b;
    }
    return true;
}

Linear compose(const Linear& outer, const Linear& inner) {
    if (inner.outs != outer.ins) throw std::invalid_argument("salg::layout::compose: dimensions differ");
    Linear l{inner.ins, outer.outs, {}};
    for (auto b : inner.basis)
        l.basis.push_back(outer.apply(b));
    return l;
}

Plan convert(const Linear&, const Linear&) {
    throw std::logic_error("salg::layout::convert: Triton's Swap method (P3)");
}
Plan reduce(const Linear&, unsigned) { throw std::logic_error("salg::layout::reduce: Triton's reduction (P3)"); }
Linear swizzle(const Linear&, const Linear&, unsigned) {
    throw std::logic_error("salg::layout::swizzle: Triton's GenericSwizzling (P3)");
}

} // namespace salg::layout
