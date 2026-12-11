#include "salg/foot.h"

#include <cstdlib>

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

Interval image_div(const Affine& f, const Box& box, Int den) {
    auto num = image(f, box).dims[0];
    if (num.empty()) return {0, 0};
    auto floor_div = [den](Int x) { return x >= 0 ? x / den : -((-x + den - 1) / den); };
    return {floor_div(num.lo), floor_div(num.hi - 1) + 1};
}

namespace {
using Vec = std::vector<Int>;

// A basis of the integer kernel of `f`'s matrix by fraction-free column reduction (Hermite form of the transpose).
std::vector<Vec> integer_kernel(const Affine& f) {
    size_t n = f.cols;
    // Columns of [A; I]: reducing the A part to echelon form leaves the kernel in the I part of the zeroed columns.
    std::vector<Vec> cols(n, Vec(f.rows + n, 0));
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = 0; r < f.rows; ++r)
            cols[c][r] = f.coef(r, c);
        cols[c][f.rows + c] = 1;
    }
    size_t piv = 0;
    for (size_t r = 0; r < f.rows && piv < n; ++r) {
        while (true) {
            size_t best = n;
            for (size_t c = piv; c < n; ++c)
                if (cols[c][r] != 0 && (best == n || std::abs(cols[c][r]) < std::abs(cols[best][r]))) best = c;
            if (best == n) break;
            std::swap(cols[piv], cols[best]);
            bool done = true;
            for (size_t c = piv + 1; c < n; ++c) {
                if (cols[c][r] == 0) continue;
                Int q = cols[c][r] / cols[piv][r];
                for (size_t k = 0; k < cols[c].size(); ++k)
                    cols[c][k] -= q * cols[piv][k];
                if (cols[c][r] != 0) done = false;
            }
            if (done) {
                ++piv;
                break;
            }
        }
    }
    std::vector<Vec> ker;
    for (size_t c = piv; c < n; ++c)
        ker.emplace_back(cols[c].begin() + f.rows, cols[c].end());
    return ker;
}

bool fits(const Vec& d, const Box& box) {
    bool nonzero = false;
    for (size_t i = 0; i < d.size(); ++i) {
        if (std::abs(d[i]) >= box.dims[i].size()) return false;
        nonzero |= d[i] != 0;
    }
    return nonzero;
}
} // namespace

bool injective_on(const Affine& f, const Box& box) {
    if (box.empty()) return true;
    auto ker = integer_kernel(f);
    if (ker.empty()) return true;
    // A kernel vector d with |d_i| < extent_i makes x and x + d collide; search its combinations with small
    // coefficients.
    static constexpr Int span = 3;
    std::vector<Int> k(ker.size(), -span);
    while (true) {
        Vec d(f.cols, 0);
        for (size_t j = 0; j < ker.size(); ++j)
            for (size_t i = 0; i < f.cols; ++i)
                d[i] += k[j] * ker[j][i];
        if (fits(d, box)) return false;
        size_t j = 0;
        for (; j < k.size(); ++j) {
            if (++k[j] <= span) break;
            k[j] = -span;
        }
        if (j == k.size()) break;
    }
    if (ker.size() == 1) return true;
    static constexpr Int enumerable = Int(1) << 16;
    if (box.volume() > enumerable)
        throw std::logic_error("salg::foot::injective_on: kernel of rank > 1 over a large box");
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

std::vector<Interval> peel(Interval range, std::vector<Int> cuts) {
    std::ranges::sort(cuts);
    std::vector<Interval> segs;
    Int lo = range.lo;
    for (Int c : cuts) {
        c = std::clamp(c, range.lo, range.hi);
        if (c > lo) segs.push_back({lo, c});
        lo = std::max(lo, c);
    }
    if (range.hi > lo) segs.push_back({lo, range.hi});
    return segs;
}

} // namespace salg::foot
