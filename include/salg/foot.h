#pragma once

#include <cstdint>

#include <optional>
#include <vector>

/// A1, the footprint algebra of design 09 §6.9: accesses, boxes, images, containment and disjointness.
namespace salg::foot {

using Int = int64_t;

/// The half-open interval `[lo, hi)`; empty when `hi <= lo`.
struct Interval {
    Int lo = 0, hi = 0;

    bool empty() const { return hi <= lo; }
    Int size() const { return empty() ? 0 : hi - lo; }
    friend bool operator==(const Interval&, const Interval&) = default;
};

struct Box {
    std::vector<Interval> dims;

    size_t rank() const { return dims.size(); }
    bool empty() const;
    Int volume() const;
    friend bool operator==(const Box&, const Box&) = default;
};

/// `y = A x + b` from `cols` loop coordinates to `rows` coordinates, `A` row-major.
struct Affine {
    size_t rows = 0, cols = 0;
    std::vector<Int> a;
    std::vector<Int> b;

    static Affine projection(size_t cols, const std::vector<size_t>& dims);
    Int coef(size_t r, size_t c) const { return a[r * cols + c]; }
    std::vector<Int> apply(const std::vector<Int>& x) const;
};

/// What an access does to the cells it touches; a contribution is one part of a reduction that is merged later (09 §3.3
/// (b)).
enum class Effect { Read, Write, Contribute };

struct Access {
    Affine map;
    Effect effect = Effect::Read;
};

/// The smallest box holding the image of `box` under `f`; exact for each coordinate of an affine map.
Box image(const Affine& f, const Box& box);
bool contains(const Box& outer, const Box& inner);
bool disjoint(const Box& x, const Box& y);
Box hull(const Box& x, const Box& y);
std::optional<Box> meet(const Box& x, const Box& y);

/// The image of `box` under `⌊f / den⌋` for a one-row `f` with non-negative coefficients, as an index reads it.
Interval image_div(const Affine& f, const Box& box, Int den);

/// Whether `f` maps the cells of `box` to pairwise distinct cells; the obligation of an ordinary write under `par`.
/// Decided through the integer kernel of `f`: exactly when no nonzero kernel vector fits into the differences of `box`.
bool injective_on(const Affine& f, const Box& box);

/// The consecutive non-empty segments of `range` that the points `cuts` delimit, as `split axis at bounds` runs them.
std::vector<Interval> peel(Interval range, std::vector<Int> cuts);

} // namespace salg::foot
