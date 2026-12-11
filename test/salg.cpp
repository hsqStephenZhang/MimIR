#include <stdexcept>

#include <doctest/doctest.h>
#include <salg/event.h>
#include <salg/foot.h>
#include <salg/law.h>
#include <salg/layout.h>

using namespace salg;

TEST_CASE("salg::foot: image of a strided affine map") {
    // (i, j) -> (2i + 1, j) over [0, 4) x [3, 5)
    foot::Affine f{2, 2, {2, 0, 0, 1}, {1, 0}};
    foot::Box box{{{0, 4}, {3, 5}}};
    CHECK(foot::image(f, box) == foot::Box{{{1, 8}, {3, 5}}});
    CHECK(foot::image(foot::Affine::projection(2, {1}), box) == foot::Box{{{3, 5}}});
}

TEST_CASE("salg::foot: containment, disjointness, hull and meet") {
    foot::Box x{{{0, 4}, {0, 4}}}, y{{{2, 6}, {1, 3}}}, z{{{4, 8}, {0, 4}}};
    CHECK(foot::contains(x, foot::Box{{{1, 3}, {0, 4}}}));
    CHECK_FALSE(foot::contains(x, y));
    CHECK(foot::disjoint(x, z));
    CHECK_FALSE(foot::disjoint(x, y));
    CHECK(foot::hull(x, z) == foot::Box{{{0, 8}, {0, 4}}});
    CHECK(*foot::meet(x, y) == foot::Box{{{2, 4}, {1, 3}}});
    CHECK(foot::Box{{{0, 4}, {2, 2}}}.volume() == 0);
}

TEST_CASE("salg::foot: injectivity of writes") {
    foot::Box box{{{0, 4}, {0, 4}}};
    CHECK(foot::injective_on(foot::Affine{1, 2, {4, 1}, {0}}, box));
    CHECK_FALSE(foot::injective_on(foot::Affine{1, 2, {1, 1}, {0}}, box));
    CHECK_FALSE(foot::injective_on(foot::Affine{1, 2, {1, 1}, {0}}, foot::Box{{{0, 1024}, {0, 1024}}}));
    // A row-major index `4i + j` is injective as long as `j` stays below the row length, however many rows there are.
    CHECK(foot::injective_on(foot::Affine{1, 2, {4, 1}, {0}}, foot::Box{{{0, 1 << 20}, {0, 4}}}));
    CHECK_FALSE(foot::injective_on(foot::Affine{1, 2, {4, 1}, {0}}, foot::Box{{{0, 1 << 20}, {0, 5}}}));
    // Two output coordinates `(i + j, i - j)` stay injective; their sum alone does not.
    CHECK(foot::injective_on(foot::Affine{2, 2, {1, 1, 1, -1}, {0, 0}}, box));
}

TEST_CASE("salg::foot: peeling an axis at affine bounds") {
    CHECK(foot::peel({0, 16}, {4, 8}) == std::vector<foot::Interval>{{0, 4}, {4, 8}, {8, 16}});
    CHECK(foot::peel({0, 16}, {20, -3, 8}) == std::vector<foot::Interval>{{0, 8}, {8, 16}});
    CHECK(foot::peel({4, 8}, {4, 4}) == std::vector<foot::Interval>{{4, 8}});
    // ⌊(2i + j) / 4⌋ over i ∈ [0, 4), j ∈ [0, 3)
    CHECK(foot::image_div(foot::Affine{1, 2, {2, 1}, {0}}, foot::Box{{{0, 4}, {0, 3}}}, 4) == foot::Interval{0, 3});
}

TEST_CASE("salg::layout: a lane permutation outside Triton's monomial layouts") {
    // FA3's permute_Aregs_fp8 maps quad lane x to {0, 3, 1, 2}[x].
    layout::Linear p{{{"lane", 2}}, {{"lane", 2}}, {0b11, 0b01}};
    CHECK(p.apply(1) == 3);
    CHECK(p.apply(2) == 1);
    CHECK(p.apply(3) == 2);
    CHECK(p.injective());
    CHECK_FALSE(p.monomial());
    auto r = p.right_inverse();
    REQUIRE(r);
    for (layout::Bits x = 0; x < 4; ++x)
        CHECK(layout::compose(p, *r).apply(x) == x);
}

TEST_CASE("salg::layout: broadcasts have a kernel and a right inverse") {
    // Two lanes hold copies of each element: lane bit 1 maps to nothing.
    layout::Linear b{{{"reg", 1}, {"lane", 1}}, {{"col", 1}}, {0b1, 0}};
    CHECK(b.rank() == 1);
    CHECK_FALSE(b.injective());
    CHECK(b.kernel() == std::vector<layout::Bits>{0b10});
    CHECK(b.monomial());
    auto r = b.right_inverse();
    REQUIRE(r);
    CHECK(b.apply(r->apply(1)) == 1);
    CHECK_THROWS_AS(layout::compose(b, b), std::invalid_argument);
    CHECK_THROWS_AS(layout::convert(b, b), std::logic_error);
}

TEST_CASE("salg::event: deadlock is a cycle, reuse needs ordered lifetimes") {
    event::Graph g;
    auto w  = g.add({event::Kind::Complete, 0, 0});
    auto r  = g.add({event::Kind::Complete, 1, 0});
    auto w2 = g.add({event::Kind::Complete, 0, 1});
    g.order(w, r);
    g.order(r, w2);
    CHECK(g.topo());
    CHECK(event::disjoint(g, {w, {r}}, {w2, {}}));
    CHECK_FALSE(event::disjoint(g, {w, {w2}}, {r, {}}));
    g.order(w2, w);
    CHECK_FALSE(g.topo());
}

TEST_CASE("salg::law: contracts name laws of the library") {
    std::vector<std::string> names;
    for (const auto& l : law::library())
        names.push_back(l.name);
    CHECK(names
          == std::vector<std::string>{"reassoc(+)", "reassoc(max)", "fma", "online_softmax", "welford",
                                      "flash_decoding_merge", "matmul_assoc", "linear_attn_chunk_scan", "split_lanes",
                                      "distrib"});
    auto softmax = law::find("online_softmax");
    REQUIRE(softmax);
    CHECK_FALSE(softmax->premises.empty());
    law::Contract c{{"reassoc(+)", "online_softmax", "magic"}, {"+"}};
    CHECK(c.allows("online_softmax"));
    CHECK_FALSE(c.allows("welford"));
    CHECK(c.allows_atomic("+"));
    CHECK(c.unknown() == std::vector<std::string>{"magic"});
}
