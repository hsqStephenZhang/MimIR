#include "salg/foot.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace salg::foot {

bool Box::empty() const {
    return std::ranges::any_of(dims, [](const Interval& i) { return i.empty(); });
}

Int Box::volume() const {
    Int v = 1;
    for (const auto& i : dims)
        v *= i.size();
    return v;
}

Affine Affine::projection(size_t cols, const std::vector<size_t>& dims) {
    Affine f{dims.size(), cols, std::vector<Int>(dims.size() * cols, 0), std::vector<Int>(dims.size(), 0)};
    for (size_t r = 0; r < dims.size(); ++r)
        f.a[r * cols + dims[r]] = 1;
    return f;
}

std::vector<Int> Affine::apply(const std::vector<Int>& x) const {
    std::vector<Int> y = b;
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            y[r] += coef(r, c) * x[c];
    return y;
}

Box image(const Affine& f, const Box& box) {
    Box out{std::vector<Interval>(f.rows)};
    if (box.empty()) return out;
    for (size_t r = 0; r < f.rows; ++r) {
        Int lo = f.b[r], hi = f.b[r];
        for (size_t c = 0; c < f.cols; ++c) {
            Int x = f.coef(r, c) * box.dims[c].lo, y = f.coef(r, c) * (box.dims[c].hi - 1);
            lo += std::min(x, y);
            hi += std::max(x, y);
        }
        out.dims[r] = {lo, hi + 1};
    }
    return out;
}

bool contains(const Box& outer, const Box& inner) {
    if (inner.empty()) return true;
    for (size_t d = 0; d < inner.rank(); ++d)
        if (inner.dims[d].lo < outer.dims[d].lo || outer.dims[d].hi < inner.dims[d].hi) return false;
    return true;
}

std::optional<Box> meet(const Box& x, const Box& y) {
    Box m{std::vector<Interval>(x.rank())};
    for (size_t d = 0; d < x.rank(); ++d)
        m.dims[d] = {std::max(x.dims[d].lo, y.dims[d].lo), std::min(x.dims[d].hi, y.dims[d].hi)};
    if (m.empty()) return std::nullopt;
    return m;
}

bool disjoint(const Box& x, const Box& y) { return !meet(x, y); }

Box hull(const Box& x, const Box& y) {
    if (x.empty()) return y;
    if (y.empty()) return x;
    Box h{std::vector<Interval>(x.rank())};
    for (size_t d = 0; d < x.rank(); ++d)
        h.dims[d] = {std::min(x.dims[d].lo, y.dims[d].lo), std::max(x.dims[d].hi, y.dims[d].hi)};
    return h;
}

bool injective_on(const Affine& f, const Box& box) {
    static constexpr Int enumerable = Int(1) << 16;
    if (box.empty()) return true;
    if (box.volume() > enumerable)
        throw std::logic_error("salg::foot::injective_on: needs a Presburger procedure (P1)");
    std::set<std::vector<Int>> seen;
    std::vector<Int> x(box.rank());
    for (size_t d = 0; d < box.rank(); ++d)
        x[d] = box.dims[d].lo;
    while (true) {
        if (!seen.insert(f.apply(x)).second) return false;
        size_t d = 0;
        for (; d < box.rank(); ++d) {
            if (++x[d] < box.dims[d].hi) break;
            x[d] = box.dims[d].lo;
        }
        if (d == box.rank()) return true;
    }
}

} // namespace salg::foot
