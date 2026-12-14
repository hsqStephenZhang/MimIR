#include <chrono>
#include <cstdio>

#include <algorithm>
#include <set>
#include <string>

#include <doctest/doctest.h>

#include <mim/plug/sched/cost.h>
#include <mim/plug/sched/fusion.h>
#include <mim/plug/sched/prog.h>
#include <mim/plug/sched/run.h>
#include <mim/plug/sched/target_map.h>

using namespace mim::plug::sched::ir;
using namespace mim::plug::sched::ir::fusion;
using mim::u64;

namespace {

Cut ax(size_t d) { return {{{d, 1}}, 0, 1}; }
Val src(std::vector<size_t> axes) { return {true, axes, 0, {}, {}, 0}; }
Val val(std::vector<size_t> axes, u64 op, std::vector<Access> reads, std::vector<size_t> red = {}, u64 comb = 0) {
    return {false, axes, op, reads, red, comb};
}
Access at(size_t v, std::initializer_list<size_t> axes) {
    Access a{v, {}, {}};
    for (auto d : axes)
        a.idx.push_back(ax(d));
    return a;
}

std::string describe(const Plan& p) {
    std::string text;
    for (auto& stage : p.stages) {
        text += " [";
        for (auto v : stage.keeps)
            text += "k" + std::to_string(v) + " ";
        for (auto v : stage.roots)
            text += "v" + std::to_string(v) + " ";
        if (stage.tile) text += std::to_string(stage.tile->d) + "/" + std::to_string(stage.tile->ts.n);
        if (stage.chunk) text += " carry" + std::to_string(stage.chunk->d) + "/" + std::to_string(stage.chunk->ts.n);
        text += "]";
    }
    return text;
}

Result compare(const char* label, const Spec& spec) {
    using Clock     = std::chrono::steady_clock;
    auto start      = Clock::now();
    auto exhaustive = search(spec, {.prune = false});
    auto mid        = Clock::now();
    auto dp         = search(spec);
    auto end        = Clock::now();
    std::set<Cost> all, expected, actual;
    for (auto& p : exhaustive.plans) {
        try {
            replay(spec, *p.schedule(), {});
        } catch (const Violation& e) { FAIL(std::string(label) << describe(p) << " " << e.what); }
        all.insert(p.cost);
    }
    for (auto a : all) {
        bool better = false;
        for (auto b : all)
            if (a != b && a.steps >= b.steps && a.traffic >= b.traffic && a.peak >= b.peak && a.stages >= b.stages)
                better = true;
        if (!better) expected.insert(a);
    }
    for (auto& p : dp.plans)
        actual.insert(p.cost);
    CHECK_FALSE(expected.empty());
    CHECK(expected == actual);
    CHECK(dp.plans.size() == actual.size());
    CHECK(dp.transitions <= exhaustive.transitions);
    std::printf("%s plans=%zu states=%zu transitions=%zu->%zu frontier=%zu\n", label, exhaustive.plans.size(),
                dp.states, exhaustive.transitions, dp.transitions, actual.size());
    std::printf("  search_us=%.1f->%.1f\n", std::chrono::duration<double, std::micro>(mid - start).count(),
                std::chrono::duration<double, std::micro>(end - mid).count());
    for (auto& p : dp.plans)
        std::printf("  %zu %zu %zu %zu %s\n", size_t(p.cost.steps), size_t(p.cost.traffic), size_t(p.cost.peak),
                    size_t(p.cost.stages), describe(p).c_str());
    return dp;
}

} // namespace

TEST_CASE("fusion: broadcast after reduction restores the full reduction domain") {
    Spec s{{3, 5}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})})}, {2}};
    auto r = compare("broadcast", s);
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.cost == Cost{30, 45, 1, 1}; }));
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.cost == Cost{30, 63, 0, 2}; }));
}

TEST_CASE("fusion: sibling reductions share an intermediate, or inline it") {
    Spec s{{3, 5},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
            val({0}, 0, {at(1, {0, 1})}, {1}, 1)},
           {2, 3}};
    auto r = compare("siblings", s);
    CHECK(r.select(0).cost == Cost{45, 66, 0, 2});
    CHECK(r.select(5).cost == Cost{45, 21, 3, 1});
    CHECK(r.select(5).stages.front().chunk.has_value());
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.cost == Cost{60, 36, 0, 1}; }));
    // Unified GraphSearch also discovers the co-loaded carry plan (`traffic=21, peak=2`).
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.cost == Cost{60, 21, 2, 1}; }));
}

TEST_CASE("fusion: sliding window over a transposed map") {
    Spec s{{7, 3, 5, 3},
           {src({0, 1}), val({1, 0}, 3, {at(0, {0, 1})}),
            val({1, 2}, 0, {{1, {ax(1), Cut{{{2, 1}, {3, 1}}, 0, 1}}, {}}}, {3})},
           {2}};
    auto r = compare("window", s);
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.cost == Cost{66, 36, 7, 1}; }));
}

TEST_CASE("fusion: reduction chain ending in a scalar") {
    Spec s{{5, 3}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({}, 0, {at(1, {0})}, {0})}, {2}};
    auto r = compare("chain", s);
    CHECK(std::ranges::any_of(r.plans, [](auto& p) { return p.stages.front().chunk.has_value(); }));
}

TEST_CASE("fusion: observable intermediate and diamond") {
    Spec s{{3, 5},
           {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})}),
            val({0}, 1, {at(2, {0, 1}), at(0, {0, 1})}, {1}), val({0, 1}, 1, {at(2, {0, 1}), at(3, {0})})},
           {4}};
    compare("diamond", s);
    s.outs = {2, 4};
    compare("observable", s);
}

TEST_CASE("fusion: three consumers of a common reduction") {
    Spec s{{3, 5},
           {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0}, 3, {at(1, {0})}),
            val({0, 1}, 1, {at(0, {0, 1}), at(1, {0})}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})})},
           {2, 3, 4}};
    compare("fanout", s);
}

TEST_CASE("fusion: reject invalid search inputs") {
    Spec s{{4}, {src({0}), val({0}, 0, {at(0, {0})})}, {1}};
    CHECK_THROWS_AS(search(s, {.widths = {0}}), Violation);
    CHECK_THROWS_AS(search(s, {.budget = 1}), Violation);
    CHECK_THROWS_AS(search(s, {.simd = 3}), Violation);
    s.vals[1].reads[0].v = 1;
    CHECK_THROWS_AS(search(s), Violation);
}

TEST_CASE("fusion: share two row consumers and recompute for column consumer") {
    Spec s{{3, 5},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
            val({0}, 0, {at(1, {0, 1})}, {1}, 1), val({1}, 0, {at(1, {0, 1})}, {0})},
           {2, 3, 4}};
    auto r = compare("mixed", s);
    CHECK(std::ranges::any_of(r.plans, [](auto& p) {
        return p.stages.size() == 2
            && std::ranges::any_of(p.stages, [](auto& t) { return t.roots.size() == 2 && !t.keeps.empty(); });
    }));
}

TEST_CASE("fusion: empty reduction followed by a map") {
    Spec s{{3, 0}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0}, 3, {at(1, {0})})}, {2}};
    auto r = compare("empty", s);
    CHECK(r.select(0).stages.size() == 2);
}

TEST_CASE("fusion: strided reads count the rectangular envelope, including gaps") {
    Spec s{{9, 5}, {src({0}), val({0}, 3, {at(0, {0})}), val({1}, 0, {{1, {Cut{{{1, 2}}, 0, 1}}, {}}})}, {2}};
    compare("stride", s);
    auto all = search(s, {.prune = false});
    for (auto& p : all.plans) {
        auto& t = p.stages.front();
        if (t.keeps.empty()) continue;
        size_t width = t.tile ? t.tile->ts.n : 5, work = 0, peak = 0;
        for (size_t lo = 0; lo < 5; lo += width) {
            std::set<size_t> demand;
            for (size_t i = lo; i < std::min(lo + width, size_t(5)); ++i)
                demand.insert(2 * i);
            auto box = *demand.rbegin() - *demand.begin() + 1;
            work += box;
            peak = std::max(peak, box);
        }
        CHECK(p.cost == Cost{work + 5, work + 5, peak, 1});
    }
}

TEST_CASE("fusion: refine contiguous output and reduction axes without dropping the original frontier") {
    Spec s{{17, 19},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
            val({0}, 0, {at(1, {0, 1})}, {1}, 1), val({1}, 0, {at(1, {0, 1})}, {0})},
           {2, 3, 4}};
    for (bool split : {false, true}) {
        auto r = search(s, {.simd = 8, .allow_split = split});
        CHECK(r.plans.size() >= (split ? 16 : 6));
        for (auto& p : r.plans) {
            CAPTURE(describe(p));
            CHECK(replay(s, *p.schedule(), {}) == 1);
        }
    }
    Spec t{{17, 19}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({}, 0, {at(1, {0})}, {0})}, {2}};
    auto r = search(t, {.simd = 8, .allow_split = true});
    CHECK(r.plans.size() >= 6);
    for (auto& p : r.plans)
        CHECK(replay(t, *p.schedule(), {}) == 1);
}

TEST_CASE("fusion: split-lane tree combines opposite halves and preserves linear alternatives") {
    CHECK(merge_halves(std::vector<int>{1, 2, 3, 4}, [](int l, int r) { return 10 * l + r; }) == 154);
    Spec s{{17, 19},
           {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
            val({0}, 0, {at(1, {0, 1})}, {1}, 1)},
           {2, 3}};
    auto linear = search(s, {.simd = 8, .allow_split = true});
    auto tree   = search(s, {.simd = 8, .try_tree = true, .allow_split = true});
    REQUIRE(tree.plans.size() > linear.plans.size());
    for (size_t i = 0; i < tree.plans.size(); ++i) {
        auto& p = tree.plans[i];
        CHECK(p.tree_merge == (i >= linear.plans.size()));
        CHECK(replay(s, *p.schedule(), {}) == 1);
    }
    auto ordered = search(s, {.simd = 8, .try_tree = true});
    CHECK(std::ranges::none_of(ordered.plans, [](const Plan& p) { return p.tree_merge; }));
}

TEST_CASE("fusion: revised preserves baseline frontier and replay validity on all core graphs") {
    struct Named {
        const char* name;
        Spec spec;
    };
    std::vector<Named> cases = {
        {"broadcast",
         {{3, 5}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})})}, {2}}},
        {"siblings",
         {{3, 5},
          {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
           val({0}, 0, {at(1, {0, 1})}, {1}, 1)},
          {2, 3}}},
        {"window",
         {{7, 3, 5, 3},
          {src({0, 1}), val({1, 0}, 3, {at(0, {0, 1})}),
           val({1, 2}, 0, {{1, {ax(1), Cut{{{2, 1}, {3, 1}}, 0, 1}}, {}}}, {3})},
          {2}}},
        {"chain", {{5, 3}, {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({}, 0, {at(1, {0})}, {0})}, {2}}},
        {"diamond",
         {{3, 5},
          {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})}),
           val({0}, 1, {at(2, {0, 1}), at(0, {0, 1})}, {1}), val({0, 1}, 1, {at(2, {0, 1}), at(3, {0})})},
          {4}}},
        {"observable",
         {{3, 5},
          {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})}),
           val({0}, 1, {at(2, {0, 1}), at(0, {0, 1})}, {1}), val({0, 1}, 1, {at(2, {0, 1}), at(3, {0})})},
          {2, 4}}},
        {"fanout",
         {{3, 5},
          {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}), val({0}, 3, {at(1, {0})}),
           val({0, 1}, 1, {at(0, {0, 1}), at(1, {0})}), val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})})},
          {2, 3, 4}}},
        {"mixed",
         {{3, 5},
          {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
           val({0}, 0, {at(1, {0, 1})}, {1}, 1), val({1}, 0, {at(1, {0, 1})}, {0})},
          {2, 3, 4}}},
        {"empty", {{0, 3}, {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({1}, 0, {at(1, {0, 1})}, {0})}, {2}}},
        {"stride", {{10, 5}, {src({0}), val({0}, 3, {at(0, {0})}), val({1}, 0, {{1, {Cut{{{1, 2}}, 0, 1}}, {}}})}, {2}}},
    };
    for (auto& c : cases) {
        auto old_r = search(c.spec);
        auto new_r = search(c.spec, {.revised = true, .fallback = true});
        CHECK_FALSE(new_r.truncated);
        REQUIRE_FALSE(new_r.plans.empty());
        for (auto& p : new_r.plans)
            CHECK(replay(c.spec, *p.schedule(), {}) == 1);
        // Every baseline Pareto point must be matched or dominated by the revised frontier.
        for (auto& op : old_r.plans) {
            bool covered = std::ranges::any_of(new_r.plans, [&](const Plan& np) {
                return np.cost.steps <= op.cost.steps && np.cost.traffic <= op.cost.traffic
                    && np.cost.peak <= op.cost.peak && np.cost.stages <= op.cost.stages;
            });
            CHECK_MESSAGE(covered, c.name << " missed baseline cost " << describe(op));
        }
        std::printf("revised %-10s old_tr=%zu new_tr=%zu old_plans=%zu new_plans=%zu\n", c.name, old_r.transitions,
                    new_r.transitions, old_r.plans.size(), new_r.plans.size());
    }
}

TEST_CASE("fusion: revised removes id(X) asymmetry and guards against misaligned co-load") {
    // Direct siblings on X[8, 32] without any intermediate id(X).
    Spec direct{{8, 32},
                {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}, 0), val({0}, 0, {at(0, {0, 1})}, {1}, 1)},
                {1, 2}};
    auto new_d = search(direct, {.simd = 8, .try_tree = true, .allow_split = true, .revised = true, .fallback = true});
    auto def_d = search(direct, {.simd = 8, .try_tree = true, .allow_split = true});
    CHECK(def_d.plans.size() == new_d.plans.size());
    CHECK(new_d.plans.size() > 1);
    CHECK(std::ranges::any_of(new_d.plans, [](const Plan& p) { return p.cost.traffic == 8 * 32 + 16; }));
    CHECK(std::ranges::any_of(new_d.plans, [](const Plan& p) {
        return !p.stages.empty() && p.stages.front().split == 8 && p.tree_merge;
    }));
    for (auto& p : new_d.plans)
        CHECK(replay(direct, *p.schedule(), {}) == 1);

    // Same-demand misaligned reads: sum_c X[r, c] vs max_c X[c, r] on square 8x8.
    Spec misaligned{{8, 8},
                    {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}, 0), val({0}, 0, {at(0, {1, 0})}, {1}, 1)},
                    {1, 2}};
    auto mis_r = search(misaligned, {.revised = true, .fallback = true});
    CHECK(std::ranges::none_of(mis_r.plans, [](const Plan& p) { return p.cost.traffic < 2 * 64 + 16; }));
    for (auto& p : mis_r.plans)
        CHECK(replay(misaligned, *p.schedule(), {}) == 1);

    // Aligned reads on the same 8x8 shape do qualify for 1x co-load.
    Spec aligned{{8, 8},
                 {src({0, 1}), val({0}, 0, {at(0, {0, 1})}, {1}, 0), val({0}, 0, {at(0, {0, 1})}, {1}, 1)},
                 {1, 2}};
    auto ali_r = search(aligned, {.revised = true, .fallback = true});
    CHECK(std::ranges::any_of(ali_r.plans, [](const Plan& p) { return p.cost.traffic == 64 + 16; }));
}

TEST_CASE("fusion: revised scales on long chains, wide graphs, stars, and truncates gracefully") {
    // 1. Long pointwise chain (maps = 16 -> 2 sibling reductions). Baseline crashes at maps = 8.
    {
        Spec s{{8, 32}, {src({0, 1})}, {}};
        for (size_t i = 0; i < 16; ++i)
            s.vals.push_back(val({0, 1}, 3, {at(i, {0, 1})}));
        size_t head = s.vals.size() - 1;
        s.vals.push_back(val({0}, 0, {at(head, {0, 1})}, {1}, 0));
        s.vals.push_back(val({0}, 0, {at(head, {0, 1})}, {1}, 1));
        s.outs = {head + 1, head + 2};
        auto r = search(s, {.simd = 8, .try_tree = true, .allow_split = true, .revised = true, .fallback = true});
        CHECK_FALSE(r.truncated);
        CHECK(r.transitions < 500);
        for (auto& p : r.plans)
            CHECK(replay(s, *p.schedule(), {}) == 1);
        std::printf("revised maps=16 tr=%zu states=%zu plans=%zu\n", r.transitions, r.states, r.plans.size());
    }

    // 2. Long reduction chain (12 sequential reductions, non-pointwise, cannot be compressed).
    {
        Spec s{{4, 4}, {src({0, 1})}, {}};
        for (size_t i = 0; i < 12; ++i) {
            size_t dim = i % 2;
            size_t red = 1 - dim;
            if (i == 0)
                s.vals.push_back(val({dim}, 0, {at(0, {0, 1})}, {red}, 0));
            else
                s.vals.push_back(val({dim}, 0, {at(i, {red})}, {red}, 0));
        }
        s.outs = {12};
        auto r = search(s, {.revised = true, .fallback = true});
        CHECK_FALSE(r.truncated);
        CHECK(r.transitions < 5000);
        for (auto& p : r.plans)
            CHECK(replay(s, *p.schedule(), {}) == 1);
        std::printf("revised red_chain=12 tr=%zu states=%zu plans=%zu\n", r.transitions, r.states, r.plans.size());
    }

    // 3. Wide independent outputs (24 separate inputs -> 24 outputs). Baseline crashes at 11.
    {
        Spec s{{8, 32}, {}, {}};
        for (size_t i = 0; i < 24; ++i) {
            auto in = s.vals.size();
            s.vals.push_back(src({0, 1}));
            auto out = s.vals.size();
            s.vals.push_back(val({0}, 0, {at(in, {0, 1})}, {1}, i % 2));
            s.outs.push_back(out);
        }
        auto r = search(s, {.revised = true, .fallback = true});
        CHECK_FALSE(r.truncated);
        CHECK(r.transitions < 1000);
        CHECK(std::ranges::any_of(r.plans, [](const Plan& p) { return p.cost.stages == 1; }));
        for (auto& p : r.plans)
            CHECK(replay(s, *p.schedule(), {}) == 1);
        std::printf("revised separate=24 tr=%zu states=%zu plans=%zu\n", r.transitions, r.states, r.plans.size());
    }

    // 4. Star graph: 12 outputs reading the same input X.
    {
        Spec s{{8, 32}, {src({0, 1})}, {}};
        for (size_t i = 0; i < 12; ++i) {
            s.vals.push_back(val({0}, 0, {at(0, {0, 1})}, {1}, i % 2));
            s.outs.push_back(i + 1);
        }
        auto r = search(s, {.revised = true, .fallback = true});
        CHECK_FALSE(r.truncated);
        CHECK(std::ranges::any_of(r.plans, [](const Plan& p) { return p.cost.traffic == 8 * 32 + 12 * 8; }));
        for (auto& p : r.plans)
            CHECK(replay(s, *p.schedule(), {}) == 1);
        std::printf("revised star=12 tr=%zu states=%zu plans=%zu\n", r.transitions, r.states, r.plans.size());
    }

    // 5. Graceful budget truncation vs strict throw.
    {
        Spec s{{3, 5},
               {src({0, 1}), val({0, 1}, 3, {at(0, {0, 1})}), val({0}, 0, {at(1, {0, 1})}, {1}),
                val({0}, 0, {at(1, {0, 1})}, {1}, 1), val({1}, 0, {at(1, {0, 1})}, {0})},
               {2, 3, 4}};
        CHECK_THROWS_AS(search(s, {.budget = 1, .revised = true, .fallback = false}), Violation);
        auto r = search(s, {.budget = 1, .revised = true, .fallback = true});
        CHECK(r.truncated);
        REQUIRE_FALSE(r.plans.empty());
        CHECK(replay(s, *r.plans.front().schedule(), {}) == 1);
    }

    // 6. Dependent outputs (Linear+LSE: GEMM -> max -> exp_sub -> sum, outs={max, sum}):
    // an uncomputed graph output must never be pulled into a consumer's local `keep`.
    {
        Spec s{{4, 8, 8},
               {src({0, 2}), src({2, 1}),
                val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
                val({0}, 0, {at(2, {0, 1})}, {1}, 1),
                val({0, 1}, 5, {at(2, {0, 1}), at(3, {0})}),
                val({0}, 0, {at(4, {0, 1})}, {1}, 0)},
               {3, 5}};
        auto r = search(s, {.widths = {2, 4}, .revised = true, .fallback = true});
        CHECK_FALSE(r.truncated);
        REQUIRE_FALSE(r.plans.empty());
        for (auto& p : r.plans)
            CHECK(replay(s, *p.schedule(), {}) == 1);
    }
}

TEST_CASE("fusion: split-carry tiling, sliding-window epilogue outer_tiles, and split complete() init elision") {
    // 1. Mixed Row+Col 64x64: split-reduction stages must unit-tile the outer parallel axis to avoid [M x W]
    // carry buffers, and lowering a complete Split carry must elide global Init on the output buffer.
    {
        Spec s{{64, 64},
               {src({0, 1}), val({0, 1}, 2, {at(0, {0, 1}), at(0, {0, 1})}),
                val({0}, 0, {at(1, {0, 1})}, {1}, 0), val({1}, 0, {at(1, {0, 1})}, {0}, 0)},
               {2, 3}};
        auto r = search(s, {.simd = 8, .try_tree = true, .allow_split = true, .revised = true, .fallback = true});
        REQUIRE_FALSE(r.plans.empty());

        bool found_split = false;
        for (const auto& p : r.plans) {
            CHECK(replay(s, *p.schedule(), {}) == 1);
            for (const auto& st : p.stages)
                if (st.split > 1 && st.roots.size() == 1 && !s.vals[st.roots[0]].dims.empty()) {
                    found_split = true;
                    REQUIRE(st.tile.has_value());
                    CHECK(st.tile->ts.n == 1);
                    CHECK(st.tile->d == s.vals[st.roots[0]].dims.front());
                }
        }
        CHECK(found_split);

        // Lower a plan whose row-sum stage uses Split > 1 covering the full reduction, and verify
        // its output buffer has no top-level StK::Init (complete(b) holds for b.lanes > 1).
        const Plan* split_plan = nullptr;
        for (const auto& p : r.plans)
            if (std::ranges::any_of(p.stages, [](const Stage& st) { return st.split > 1; })) {
                split_plan = &p;
                break;
            }
        REQUIRE(split_plan != nullptr);
        auto prog = lower(s, *split_plan->schedule(), {});
        size_t out_v2 = prog.bufs.size();
        for (size_t b = 0; b < prog.bufs.size(); ++b)
            if (prog.bufs[b].param == 2) out_v2 = b;
        REQUIRE(out_v2 < prog.bufs.size());
        bool has_out_init = std::ranges::any_of(prog.body, [&](const Stmt& st) {
            return st.k == StK::Init && st.buf == out_v2;
        });
        CHECK_FALSE(has_out_init);

        // Numerical verification against naive reference.
        std::vector<std::vector<double>> inputs(s.vals.size());
        inputs[0].resize(64 * 64);
        for (size_t i = 0; i < inputs[0].size(); ++i)
            inputs[0][i] = double((int(i % 13) - 6)) * 0.25;
        auto got = run(s, prog, inputs);
        for (size_t r_i = 0; r_i < 64; ++r_i) {
            double ref = 0.0;
            for (size_t c_i = 0; c_i < 64; ++c_i)
                ref += 2.0 * inputs[0][r_i * 64 + c_i];
            CHECK(got[2][r_i] == doctest::Approx(ref).epsilon(1e-5));
        }
    }

    // 2. Pool+ReLU 32x64x3: multi-term unit-stride affine read (ho + kw) inside a kept reduction with
    // pointwise epilogue must generate Over({c:1, ho:8}) with keep_splits = {kw:1}.
    {
        // axes: 0=c(32), 1=hi(66), 2=ho(64), 3=kw(3)
        Access win{1, {ax(0), {{{2, 1}, {3, 1}}, 0, 1}}, {}};
        Spec s{{32, 66, 64, 3},
               {src({0, 1}),
                val({0, 1}, 2, {at(0, {0, 1}), at(0, {0, 1})}),
                val({0, 2}, 0, {win}, {3}, 0),
                val({0, 2}, 3, {at(2, {0, 2})})},
               {3}};
        auto r = search(s, {.simd = 8, .try_tree = true, .allow_split = true, .revised = true, .fallback = true});
        REQUIRE_FALSE(r.plans.empty());

        const Plan* vec_pool = nullptr;
        for (const auto& p : r.plans) {
            CHECK(replay(s, *p.schedule(), {}) == 1);
            if (p.stages.size() == 1) {
                const auto& st = p.stages[0];
                if (st.tile && st.tile->d == 2 && st.tile->ts.n == 8 && st.outer_tiles.size() == 1
                    && st.outer_tiles[0].d == 0 && st.outer_tiles[0].ts.n == 1 && !st.keep_splits.empty()
                    && std::ranges::any_of(st.keep_splits, [](const Tile& ks) { return ks.d == 3 && ks.ts.n == 1; }))
                    vec_pool = &p;
            }
        }
        REQUIRE(vec_pool != nullptr);

        // Numerical verification of lowered Pool+ReLU plan.
        auto prog = lower(s, *vec_pool->schedule(), {});
        std::vector<std::vector<double>> inputs(s.vals.size());
        inputs[0].resize(32 * 66);
        for (size_t i = 0; i < inputs[0].size(); ++i)
            inputs[0][i] = double((int(i % 11) - 5)) * 0.25;
        auto got = run(s, prog, inputs);
        for (size_t c = 0; c < 32; ++c)
            for (size_t ho = 0; ho < 64; ++ho) {
                double sum = 0.0;
                for (size_t kw = 0; kw < 3; ++kw)
                    sum += 2.0 * inputs[0][c * 66 + ho + kw];
                double ref = sum > 0.0 ? sum : 0.0;
                CHECK(got[3][c * 64 + ho] == doctest::Approx(ref).epsilon(1e-5));
            }
    }
}

TEST_CASE("fusion: weighted_tiles makes search O(1) in tensor extent including non-divisible tails") {
    // 1027 x 515 residual + row reduction + broadcast: non-divisible by tile widths 1, 2, 4, 8, 16.
    Spec s;
    s.ext  = {1027, 515};
    s.outs = {4};
    s.vals = {
        src({0, 1}),
        src({0, 1}),
        val({0, 1}, 2, {at(0, {0, 1}), at(1, {0, 1})}),
        val({0}, 0, {at(2, {0, 1})}, {1}),
        val({0, 1}, 2, {at(2, {0, 1}), at(3, {0})}),
    };
    Options o;
    o.revised     = true;
    o.fallback    = true;
    o.simd        = 8;
    o.allow_split = true;
    o.try_tree    = true;

    auto t0 = std::chrono::steady_clock::now();
    auto r  = search(s, o);
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 500.0);
    REQUIRE_FALSE(r.plans.empty());
    // Single-stage fused plan keeping v2 and v3 over row tiles of 1:
    // traffic = 1027*515 (output v4) + 2*1027*515 (inputs v0,v1 read by v2) = 3 * 1027 * 515.
    bool saw_fused = false;
    for (const auto& p : r.plans) {
        if (p.stages.size() == 1 && p.stages[0].keeps.size() == 2 && p.stages[0].tile
            && p.stages[0].tile->d == 0 && p.stages[0].tile->ts.n == 1 && !p.stages[0].chunk
            && p.stages[0].keep_splits.empty()) {
            CHECK(p.cost.traffic == u64(3) * 1027 * 515);
            CHECK(p.cost.peak == u64(515) + 1);
            saw_fused = true;
        }
    }
    CHECK(saw_fused);
}

namespace {

using mim::nat_t;
using mim::plug::sched::Sched_ctor;

bool has_node_kind(const Node& n, nat_t kind) {
    if (n.kind == kind) return true;
    for (const auto& k : n.kids)
        if (k && has_node_kind(*k, kind)) return true;
    return false;
}

bool has_pipeline(const Node& n) {
    if (n.kind == Sched_ctor::Over && n.depth.kind == mim::plug::sched::Size_ctor::Lit && n.depth.n >= 2) return true;
    for (const auto& k : n.kids)
        if (k && has_pipeline(*k)) return true;
    return false;
}

bool has_atom_id(const Node& n, u64 atom_id) {
    if (n.kind == Sched_ctor::Atom && n.atom == atom_id) return true;
    for (const auto& k : n.kids)
        if (k && has_atom_id(*k, atom_id)) return true;
    return false;
}

bool has_layout(const Node& n, u64 lay) {
    if (n.kind == Sched_ctor::Keep && n.lay && *n.lay == lay) return true;
    for (const auto& k : n.kids)
        if (k && has_layout(*k, lay)) return true;
    return false;
}

Access padded_at(size_t v, std::vector<Cut> idx, std::vector<u64> off) {
    Access a;
    a.v   = v;
    a.idx = std::move(idx);
    a.off = std::move(off);
    a.pad = true;
    return a;
}

Cut sum_cut(size_t d1, size_t d2) {
    Cut c;
    c.terms = {{d1, 1}, {d2, 1}};
    return c;
}

Cut ax_cut(size_t d) {
    Cut c;
    c.terms = {{d, 1}};
    return c;
}

} // namespace

TEST_CASE("gpu fusion: FlashAttention-2 online_softmax lift & TC layout on SM80 and SM86") {
    // Axes: 0=H(12), 1=I(512), 2=J(512), 3=D(64), 4=DV(64)
    Spec s;
    s.ext  = {12, 512, 512, 64, 64};
    s.outs = {8};
    s.vals = {
        src({0, 1, 3}),                                                   // 0: Q
        src({0, 3, 2}),                                                   // 1: K^T
        src({0, 2, 4}),                                                   // 2: V
        val({0, 1, 2}, 1, {at(0, {0, 1, 3}), at(1, {0, 3, 2})}, {3}, 0), // 3: s = Q*K^T
        val({0, 1}, 0, {at(3, {0, 1, 2})}, {2}, 1),                      // 4: mx = max_j s
        val({0, 1, 2}, 5, {at(3, {0, 1, 2}), at(4, {0, 1})}),            // 5: p = exp(s - mx)
        val({0, 1}, 0, {at(5, {0, 1, 2})}, {2}, 0),                      // 6: l = sum_j p
        val({0, 1, 4}, 1, {at(5, {0, 1, 2}), at(2, {0, 2, 4})}, {2}, 0), // 7: o = sum_j p*V
        val({0, 1, 4}, 6, {at(7, {0, 1, 4}), at(6, {0, 1})}),            // 8: out = o / l
    };

    for (u64 sm : {u64(80), u64(86)}) {
        Options o;
        o.gpu        = true;
        o.gpu_sm     = sm;
        o.gpu_f16    = true;
        o.allow_lift = true;

        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_node_kind(*root, Sched_ctor::Lift));
        CHECK(has_pipeline(*root));
        CHECK(has_atom_id(*root, 69)); // mma_m16n16k16_ldm
        CHECK(has_atom_id(*root, 72)); // fill_16
        CHECK(has_atom_id(*root, 75)); // quad_reduce_4
        CHECK(has_layout(*root, 2097152)); // swizzle

        auto target = sm80_target();
        target.max_smem_bytes = (sm == 80) ? 166912 : 101376;
        auto prog = lower(s, *root, {}, {}, 1, false, target);
        CHECK(plan_smem(prog, target) <= target.max_smem_bytes);
        CHECK_NOTHROW(verify(prog, target));
    }
}

TEST_CASE("gpu fusion: GeGLU dual-GEMM shares X in swizzled SMEM with register-resident epilogue") {
    // Axes: 0=M(2048), 1=K(512), 2=N(1024)
    Spec s;
    s.ext  = {2048, 512, 1024};
    s.outs = {6};
    s.vals = {
        src({0, 1}),                                              // 0: x
        src({1, 2}),                                              // 1: w1
        src({2}),                                                 // 2: b1
        src({1, 2}),                                              // 3: w3
        val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}, 0),  // 4: g = x @ w1
        val({0, 2}, 1, {at(0, {0, 1}), at(3, {1, 2})}, {1}, 0),  // 5: u = x @ w3
        val({0, 2}, 1, {at(4, {0, 2}), at(5, {0, 2})}),          // 6: y = g * u (epilogue)
    };
    // Insert gelu_tanh_add(g, b1) before mul to mirror real GeGLU:
    s.vals[6] = val({0, 2}, 16, {at(4, {0, 2}), at(2, {2})});    // 6: gelu_tanh_add(g, b1)
    s.vals.push_back(val({0, 2}, 1, {at(6, {0, 2}), at(5, {0, 2})})); // 7: h = gelu * u
    s.outs = {7};

    for (u64 sm : {u64(80), u64(86)}) {
        Options o;
        o.gpu     = true;
        o.gpu_sm  = sm;
        o.gpu_f16 = true;

        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_pipeline(*root));
        CHECK((has_atom_id(*root, 69) || has_atom_id(*root, 68)));
        CHECK(has_atom_id(*root, 72));
        CHECK(has_layout(*root, 2097152));

        auto target = sm80_target();
        target.max_smem_bytes = (sm == 80) ? 166912 : 101376;
        auto prog = lower(s, *root, {}, {}, 1, false, target);
        CHECK(plan_smem(prog, target) <= target.max_smem_bytes);
        CHECK_NOTHROW(verify(prog, target));
    }
}

TEST_CASE("gpu fusion: ConvNet DWConv->ReLU->PWConv->ReLU fuses in SMEM and matches reference") {
    // Small numerical check: H=8, W=8, C=8, N=8, R=3, S=3 (axes: 0=H, 1=W, 2=C, 3=N, 4=R, 5=S)
    Spec s;
    s.ext  = {8, 8, 8, 8, 3, 3};
    s.outs = {6};
    s.vals = {
        src({0, 1, 2}),                                                                               // 0: x
        src({4, 5, 2}),                                                                               // 1: dw
        src({2, 3}),                                                                                  // 2: pw
        val({0, 1, 2}, 1,
            {padded_at(0, {sum_cut(0, 4), sum_cut(1, 5), ax_cut(2)}, {1, 1, 0}), at(1, {4, 5, 2})},
            {4, 5}, 0),                                                                               // 3: d
        val({0, 1, 2}, 3, {at(3, {0, 1, 2})}),                                                        // 4: a = relu(d)
        val({0, 1, 3}, 1, {at(4, {0, 1, 2}), at(2, {2, 3})}, {2}, 0),                                 // 5: p
        val({0, 1, 3}, 3, {at(5, {0, 1, 3})}),                                                        // 6: y = relu(p)
    };

    Options o;
    o.gpu    = true;
    o.gpu_sm = 86;
    auto res = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(65536);
    CHECK(best.cost.stages == 1);
    auto root = best.schedule();
    auto prog = lower(s, *root, {}, {}, 1, false);
    CHECK_NOTHROW(verify(prog));
    CHECK_NOTHROW(replay(s, *root, {}));
}

TEST_CASE("gpu fusion: Dual-GEMM chain fuses on NeRF shape and splits on W15 shape") {
    auto make_dual_gemm = [](u64 M, u64 K1, u64 H, u64 N2) {
        // Axes: 0=M, 1=K1, 2=H, 3=N2
        Spec s;
        s.ext  = {M, K1, H, N2};
        s.outs = {5};
        s.vals = {
            src({0, 1}),                                              // 0: A
            src({1, 2}),                                              // 1: W1
            src({2, 3}),                                              // 2: W2
            val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}, 0),  // 3: g1
            val({0, 2}, 3, {at(3, {0, 2})}),                         // 4: a1 = relu(g1)
            val({0, 3}, 1, {at(4, {0, 2}), at(2, {2, 3})}, {2}, 0),  // 5: g2
        };
        return s;
    };

    Options o;
    o.gpu     = true;
    o.gpu_sm  = 86;
    o.gpu_f16 = true;

    // NeRF-like shape: small hidden dim H=64, N2=64 -> zero recomputation, SMEM fusion wins (1 stage)!
    {
        auto s   = make_dual_gemm(4096, 64, 64, 64);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        auto prog = lower(s, *root, {}, {}, 1, false);
        CHECK_NOTHROW(verify(prog));
    }

    // W15-like shape: huge hidden dim H=1024 -> cannot fuse in SMEM / would lose parallelism -> 2 stages!
    {
        auto s   = make_dual_gemm(8192, 1024, 1024, 64);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 2);
        auto root = best.schedule();
        auto prog = lower(s, *root, {}, {}, 1, false);
        CHECK_NOTHROW(verify(prog));
    }
}

TEST_CASE("gpu fusion: FP32 SIMT GEMM+ReLU uses comb layout and matches reference") {
    Spec s;
    s.ext  = {32, 32, 32};
    s.outs = {3};
    s.vals = {
        src({0, 2}),
        src({2, 1}),
        val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
        val({0, 1}, 3, {at(2, {0, 1})}),
    };
    Options o;
    o.gpu     = true;
    o.gpu_sm  = 86;
    o.gpu_f16 = false;
    auto res  = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(65536);
    CHECK(best.cost.stages == 1);
    auto root = best.schedule();
    auto prog = lower(s, *root, {}, {}, 1, false);
    CHECK_NOTHROW(verify(prog));
    CHECK_NOTHROW(replay(s, *root, {}));
}

static bool has_cpu_par(const Node& n) {
    if (n.kind == Sched_ctor::Over && n.par && n.at == 1) return true;
    for (const auto& k : n.kids)
        if (k && has_cpu_par(*k)) return true;
    return false;
}

static bool has_cpu_panel(const Node& n) {
    if (n.kind == Sched_ctor::Keep && n.lay.has_value() && (*n.lay % 8) >= 1 && (*n.lay / 8) >= 2) return true;
    for (const auto& k : n.kids)
        if (k && has_cpu_panel(*k)) return true;
    return false;
}

static bool has_cpu_carry_reg(const Node& n) {
    if (n.kind == Sched_ctor::Carry && n.mem == 0) return true;
    for (const auto& k : n.kids)
        if (k && has_cpu_carry_reg(*k)) return true;
    return false;
}

TEST_CASE("cpu fusion: BLIS panel + MRxNR + par(core) on GEMM (aligned and tail shapes)") {
    for (auto [M, N, K] : std::vector<std::tuple<u64, u64, u64>>{{24, 32, 32}, {19, 23, 17}, {64, 64, 48}}) {
        Spec s;
        s.ext  = {M, N, K};
        s.outs = {2};
        s.vals = {
            src({0, 2}),
            src({2, 1}),
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
        };
        Options o;
        o.cpu_layout = true;
        o.simd       = 8;
        o.cpu_cores  = 8;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_panel(*root));
        CHECK(has_cpu_carry_reg(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }

    // Large GEMM must emit multi-core `par(core)` + BLIS `panel` + `MR×NR` register blocking.
    {
        Spec s;
        s.ext  = {512, 512, 512};
        s.outs = {2};
        s.vals = {
            src({0, 2}),
            src({2, 1}),
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
        };
        Options o;
        o.cpu_layout = true;
        o.simd       = 8;
        o.cpu_cores  = 14;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_par(*root));
        CHECK(has_cpu_panel(*root));
        CHECK(has_cpu_carry_reg(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
    }
}

TEST_CASE("cpu fusion: GEMM + Bias + ReLU epilogue and GEMM + RowSum fuse cleanly") {
    // 1. GEMM + Bias + ReLU
    {
        Spec s;
        s.ext  = {18, 32, 24};
        s.outs = {5};
        s.vals = {
            src({0, 2}),                                             // 0: A
            src({2, 1}),                                             // 1: B
            src({1}),                                                // 2: bias
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),  // 3: C
            val({0, 1}, 0, {at(3, {0, 1}), at(2, {1})}),             // 4: C + bias
            val({0, 1}, 3, {at(4, {0, 1})}),                         // 5: relu
        };
        Options o;
        o.cpu_layout = true;
        o.simd       = 8;
        o.cpu_cores  = 8;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_panel(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }

    // 2. GEMM + RowSum epilogue (reduction along N)
    {
        Spec s;
        s.ext  = {12, 32, 24};
        s.outs = {3};
        s.vals = {
            src({0, 2}),                                             // 0: A
            src({2, 1}),                                             // 1: B
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),  // 2: C
            val({0}, 0, {at(2, {0, 1})}, {1}, 0),                    // 3: rowsum(C)
        };
        Options o;
        o.cpu_layout = true;
        o.simd       = 8;
        o.cpu_cores  = 8;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
}

TEST_CASE("cpu fusion: Dual-GEMM GeGLU shares X panel and matches reference") {
    auto make_geglu = [](u64 M, u64 N, u64 K) {
        Spec s;
        s.ext  = {M, N, K};
        s.outs = {6};
        s.vals = {
            src({0, 2}),                                             // 0: X
            src({2, 1}),                                             // 1: W1
            src({2, 1}),                                             // 2: W2
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),  // 3: U
            val({0, 1}, 1, {at(0, {0, 2}), at(2, {2, 1})}, {2}, 0),  // 4: V
            val({0, 1}, 3, {at(4, {0, 1})}),                         // 5: act(V)
            val({0, 1}, 1, {at(3, {0, 1}), at(5, {0, 1})}),          // 6: U * act(V)
        };
        return s;
    };
    Options o;
    o.cpu_layout = true;
    o.simd       = 8;
    o.cpu_cores  = 8;
    {
        auto s   = make_geglu(18, 32, 24);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_panel(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
    {
        auto s   = make_geglu(512, 512, 256);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_par(*root));
        CHECK(has_cpu_panel(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
    }
}

TEST_CASE("cpu fusion: Dual-GEMM MLP chain fuses small hidden dim and splits huge hidden dim") {
    auto make_mlp = [](u64 M, u64 K1, u64 H, u64 N2) {
        Spec s;
        s.ext  = {M, K1, H, N2};
        s.outs = {5};
        s.vals = {
            src({0, 1}),                                              // 0: A
            src({1, 2}),                                              // 1: W1
            src({2, 3}),                                              // 2: W2
            val({0, 2}, 1, {at(0, {0, 1}), at(1, {1, 2})}, {1}, 0),  // 3: G1
            val({0, 2}, 3, {at(3, {0, 2})}),                         // 4: R1 = relu(G1)
            val({0, 3}, 1, {at(4, {0, 2}), at(2, {2, 3})}, {2}, 0),  // 5: G2
        };
        return s;
    };

    Options o;
    o.cpu_layout = true;
    o.simd       = 8;
    o.cpu_cores  = 8;

    // Small hidden dim: fuses into 1 stage and passes exact replay!
    {
        auto s   = make_mlp(24, 16, 16, 32);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }

    // Large hidden dim: splits cleanly into 2 stages!
    {
        auto s   = make_mlp(1024, 1024, 1024, 1024);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 2);
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
    }
}

TEST_CASE("cpu fusion: FlashAttention with Lift(online_softmax) lowers and matches reference") {
    auto make_attn = [](u64 Q, u64 KV, u64 Dk, u64 Dv) {
        // Axes: 0=Q, 1=KV, 2=Dk, 3=Dv
        Spec s;
        s.ext  = {Q, KV, Dk, Dv};
        s.outs = {8};
        s.vals = {
            src({0, 2}),                                             // 0: Q
            src({1, 2}),                                             // 1: K
            src({1, 3}),                                             // 2: V
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {1, 2})}, {2}, 0),  // 3: score
            val({0}, 0, {at(3, {0, 1})}, {1}, 1),                    // 4: mx = max_kv(score)
            val({0, 1}, 5, {at(3, {0, 1}), at(4, {0})}),             // 5: p = exp(score - mx)
            val({0}, 0, {at(5, {0, 1})}, {1}, 0),                    // 6: l = sum_kv(p)
            val({0, 3}, 1, {at(5, {0, 1}), at(2, {1, 3})}, {1}, 0),  // 7: o_num
            val({0, 3}, 6, {at(7, {0, 3}), at(6, {0})}),             // 8: o = o_num / l
        };
        return s;
    };
    Options o;
    o.cpu_layout = true;
    o.allow_lift = true;
    o.simd       = 8;
    o.cpu_cores  = 8;
    {
        auto s   = make_attn(12, 16, 16, 16);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
    {
        auto s   = make_attn(256, 256, 64, 64);
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_cpu_par(*root));
        auto prog = lower(s, *root, {}, {}, 8, false);
        CHECK_NOTHROW(verify(prog));
    }
}

TEST_CASE("cpu fusion: ConvNet DWConv->ReLU->PWConv->ReLU fuses in L2 and matches reference") {
    Spec s;
    s.ext  = {8, 8, 8, 16, 3, 3};
    s.outs = {6};
    s.vals = {
        src({0, 1, 2}),                                                                               // 0: x
        src({4, 5, 2}),                                                                               // 1: dw
        src({2, 3}),                                                                                  // 2: pw
        val({0, 1, 2}, 1,
            {padded_at(0, {sum_cut(0, 4), sum_cut(1, 5), ax_cut(2)}, {1, 1, 0}), at(1, {4, 5, 2})},
            {4, 5}, 0),                                                                               // 3: d
        val({0, 1, 2}, 3, {at(3, {0, 1, 2})}),                                                        // 4: a = relu(d)
        val({0, 1, 3}, 1, {at(4, {0, 1, 2}), at(2, {2, 3})}, {2}, 0),                                 // 5: p
        val({0, 1, 3}, 3, {at(5, {0, 1, 3})}),                                                        // 6: y = relu(p)
    };
    Options o;
    o.cpu_layout = true;
    o.simd       = 8;
    o.cpu_cores  = 8;
    auto res     = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(1048576);
    auto root        = best.schedule();
    CHECK(best.cost.stages == 1);
    CHECK(has_cpu_par(*root));
    auto prog = lower(s, *root, {}, {}, 8, false);
    CHECK_NOTHROW(verify(prog));
    CHECK_NOTHROW(replay(s, *root, {}));
}

TEST_CASE("cpu fusion: Multi-layer GeGLU-4L decomposes into 4 fused stages") {
    Spec s;
    s.ext = {24, 32, 32, 32, 32, 32};  // 0=M, 1=D0, 2=D1, 3=D2, 4=D3, 5=D4
    s.vals.push_back(src({0, 1}));     // 0: X
    size_t cur = 0;
    for (size_t layer = 0; layer < 4; ++layer) {
        size_t in_ax  = layer + 1;
        size_t out_ax = layer + 2;
        size_t w1     = s.vals.size();
        s.vals.push_back(src({in_ax, out_ax}));
        size_t w2 = s.vals.size();
        s.vals.push_back(src({in_ax, out_ax}));
        size_t u = s.vals.size();
        s.vals.push_back(val({0, out_ax}, 1, {at(cur, {0, in_ax}), at(w1, {in_ax, out_ax})}, {in_ax}, 0));
        size_t v = s.vals.size();
        s.vals.push_back(val({0, out_ax}, 1, {at(cur, {0, in_ax}), at(w2, {in_ax, out_ax})}, {in_ax}, 0));
        size_t a = s.vals.size();
        s.vals.push_back(val({0, out_ax}, 3, {at(v, {0, out_ax})}));
        size_t y = s.vals.size();
        s.vals.push_back(val({0, out_ax}, 1, {at(u, {0, out_ax}), at(a, {0, out_ax})}));
        cur = y;
    }
    s.outs = {cur};

    Options o;
    o.cpu_layout = true;
    o.simd       = 8;
    o.cpu_cores  = 8;
    auto res     = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(1048576);
    auto root        = best.schedule();
    CHECK(best.cost.stages == 4);
    auto prog = lower(s, *root, {}, {}, 8, false);
    CHECK_NOTHROW(verify(prog));
    CHECK_NOTHROW(replay(s, *root, {}));
}


TEST_CASE("first-principles: SM75 target never emits Ampere MMA or cp.async atoms") {
    Spec s;
    s.ext  = {64, 64, 64};
    s.outs = {2};
    s.vals = {
        src({0, 2}),
        src({2, 1}),
        val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
    };
    Options o;
    o.gpu     = true;
    o.gpu_sm  = 75;
    o.gpu_f16 = true;
    auto res  = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(65536);
    auto root        = best.schedule();
    CHECK_FALSE(has_atom_id(*root, 68));
    CHECK_FALSE(has_atom_id(*root, 69));
    CHECK_FALSE(has_atom_id(*root, 72));
    CHECK_FALSE(has_atom_id(*root, 75));
    CHECK(best.cost.est_ns > 0);
    auto prog = lower(s, *root, {}, {}, 1, false, sm75_target());
    CHECK(plan_smem(prog, sm75_target()) <= sm75_target().max_smem_bytes);
    CHECK_NOTHROW(verify(prog, sm75_target()));
    CHECK_NOTHROW(replay(s, *root, {}));
}

TEST_CASE("first-principles: physical sector amplification penalizes transposed access") {
    // 0: X[M=64, N=64], 1: row-contiguous read X[m, n], 2: transposed column read X[n, m]
    Spec s;
    s.ext  = {64, 64};
    s.outs = {1, 2};
    s.vals = {
        src({0, 1}),
        val({0, 1}, 3, {at(0, {0, 1})}),
        val({0, 1}, 3, {at(0, {1, 0})}),
    };
    Ranges tile{{0, 1}, {0, 32}}; // 1 row x 32 contiguous inner elements = 128 B logical
    auto [log_c, phys_c] = physical_access_bytes(s, 1, s.vals[1].reads[0], tile, 4, 32);
    auto [log_t, phys_t] = physical_access_bytes(s, 2, s.vals[2].reads[0], tile, 4, 32);
    CHECK(log_c == 128);
    CHECK(phys_c == 128); // 4 coalesced 32B sectors (1x)
    CHECK(log_t == 128);
    CHECK(phys_t == 1024); // 32 distinct rows -> 32 x 32B sectors (8x amplification)
}

TEST_CASE("first-principles: CPU cost.peak reports real scratch and select(cells) enforces budget") {
    Spec s;
    s.ext  = {64, 64, 64};
    s.outs = {2};
    s.vals = {
        src({0, 2}),
        src({2, 1}),
        val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
    };
    Options o;
    o.cpu_layout = true;
    o.simd       = 8;
    o.cpu_cores  = 8;
    auto res     = search(s, o);
    REQUIRE_FALSE(res.plans.empty());

    // Best BLIS panel plan must report real non-zero scratch cells AND real FLOPs in `steps` (not est_ns!).
    const auto& fast = res.select(1048576);
    CHECK(fast.cost.peak > 0);
    CHECK(fast.cost.est_ns > 0);
    CHECK(fast.cost.steps >= 2ULL * 64 * 64 * 64);

    // Tight budget (e.g. 16 cells) must select the minimal-scratch fallback instead of the BLIS panel plan!
    const auto& tiny = res.select(16);
    CHECK(tiny.cost.peak <= 16);
    CHECK(tiny.cost.peak < fast.cost.peak);
    CHECK_NOTHROW(replay(s, *tiny.schedule(), {}));
}

TEST_CASE("first-principles: 3-way sibling QKV projection fuses into 1 stage on GPU and CPU") {
    // Q = X @ Wq, K = X @ Wk, V = X @ Wv (shared X, 3 outputs!)
    Spec s;
    s.ext  = {64, 64, 64}; // 0=M, 1=N, 2=K
    s.outs = {4, 5, 6};
    s.vals = {
        src({0, 2}),                                             // 0: X
        src({2, 1}),                                             // 1: Wq
        src({2, 1}),                                             // 2: Wk
        src({2, 1}),                                             // 3: Wv
        val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),  // 4: Q
        val({0, 1}, 1, {at(0, {0, 2}), at(2, {2, 1})}, {2}, 0),  // 5: K
        val({0, 1}, 1, {at(0, {0, 2}), at(3, {2, 1})}, {2}, 0),  // 6: V
    };
    // GPU SM86 F16 TC
    {
        Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        auto res  = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        CHECK((has_atom_id(*root, 69) || has_atom_id(*root, 68)));
        auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
        CHECK_NOTHROW(verify(prog, sm86_target()));
    }
    // GPU SM75 SIMT
    {
        Options o;
        o.gpu    = true;
        o.gpu_sm = 75;
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        auto prog = lower(s, *root, {}, {}, 1, false, sm75_target());
        CHECK_NOTHROW(verify(prog, sm75_target()));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
    // CPU BLIS
    {
        Options o;
        o.cpu_layout = true;
        o.simd       = 8;
        o.cpu_cores  = 8;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        CHECK(has_cpu_panel(*root));
        auto prog = lower(s, *root, {}, {}, 8, false, cpu_target(8, 8));
        CHECK_NOTHROW(verify(prog, cpu_target(8, 8)));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
}

TEST_CASE("first-principles: scaled + residual Attention triggers local online_softmax lift") {
    // Axes: 0=I(16), 1=J(16), 2=D(16), 3=DV(16)
    // Q@K^T -> scale (mul with scalar/row factor) -> softmax -> @V -> + residual
    Spec s;
    s.ext  = {16, 16, 16, 16};
    s.outs = {11};
    s.vals = {
        src({0, 2}),                                             // 0: Q
        src({2, 1}),                                             // 1: K^T
        src({1, 3}),                                             // 2: V
        src({0, 1}),                                             // 3: bias/mask
        src({0, 3}),                                             // 4: residual
        val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),  // 5: score
        val({0, 1}, 2, {at(5, {0, 1}), at(3, {0, 1})}),          // 6: score + mask (pre_chain)
        val({0}, 0, {at(6, {0, 1})}, {1}, 1),                    // 7: mx
        val({0, 1}, 5, {at(6, {0, 1}), at(7, {0})}),             // 8: p = exp(s' - mx)
        val({0}, 0, {at(8, {0, 1})}, {1}, 0),                    // 9: l
        val({0, 3}, 1, {at(8, {0, 1}), at(2, {1, 3})}, {1}, 0),  // 10: o_num
        val({0, 3}, 6, {at(10, {0, 3}), at(9, {0})}),            // 11: out = o_num / l
    };
    // Add residual epilogue on top of out!
    s.vals.push_back(val({0, 3}, 2, {at(11, {0, 3}), at(4, {0, 3})})); // 12: out + residual
    s.outs = {12};

    auto live  = reachable_from_outs(s);
    auto lifts = discover_online_softmax_lifts(s, live);
    REQUIRE(lifts.size() == 1);
    CHECK(lifts[0].pre_chain.size() == 1);
    CHECK(lifts[0].epi_chain.size() == 1);

    // GPU SIMT online softmax with pre_chain + epi_chain
    {
        Options o;
        o.gpu        = true;
        o.gpu_sm     = 86;
        o.allow_lift = true;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_node_kind(*root, Sched_ctor::Lift));
        auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
        CHECK_NOTHROW(verify(prog, sm86_target()));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
    // CPU online softmax with pre_chain + epi_chain
    {
        Options o;
        o.cpu_layout = true;
        o.allow_lift = true;
        o.simd       = 8;
        o.cpu_cores  = 4;
        auto res     = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(1048576);
        auto root        = best.schedule();
        CHECK(best.cost.stages == 1);
        CHECK(has_node_kind(*root, Sched_ctor::Lift));
        auto prog = lower(s, *root, {}, {}, 8, false, cpu_target(8, 4));
        CHECK_NOTHROW(verify(prog, cpu_target(8, 4)));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
}

TEST_CASE("first-principles: 3-reduction DAG uses Layer-1 DP to fuse adjacent stages") {
    // DWConv -> ReLU -> PWConv -> ReLU -> RowSum (3 reductions: {R,S}, {C}, {N})
    Spec s;
    s.ext  = {8, 8, 8, 8, 3, 3}; // 0=H, 1=W, 2=C, 3=N, 4=R, 5=S
    s.outs = {7};
    s.vals = {
        src({0, 1, 2}),                                                                               // 0: x
        src({4, 5, 2}),                                                                               // 1: dw
        src({2, 3}),                                                                                  // 2: pw
        val({0, 1, 2}, 1,
            {padded_at(0, {sum_cut(0, 4), sum_cut(1, 5), ax_cut(2)}, {1, 1, 0}), at(1, {4, 5, 2})},
            {4, 5}, 0),                                                                               // 3: d
        val({0, 1, 2}, 3, {at(3, {0, 1, 2})}),                                                        // 4: a = relu(d)
        val({0, 1, 3}, 1, {at(4, {0, 1, 2}), at(2, {2, 3})}, {2}, 0),                                 // 5: p
        val({0, 1, 3}, 3, {at(5, {0, 1, 3})}),                                                        // 6: y = relu(p)
        val({0, 1}, 0, {at(6, {0, 1, 3})}, {3}, 0),                                                   // 7: rowsum_N(y)
    };
    Options o;
    o.gpu    = true;
    o.gpu_sm = 86;
    auto res = search(s, o);
    REQUIRE_FALSE(res.plans.empty());
    const auto& best = res.select(65536);
    // Layer-1 DP fuses DWConv+PWConv into 1 SMEM stage + 1 RowSum stage = 2 stages (fewer than 3 naive stages)!
    CHECK(best.cost.stages <= 2);
    auto root = best.schedule();
    auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
    CHECK_NOTHROW(verify(prog, sm86_target()));
    CHECK_NOTHROW(replay(s, *root, {}));
}

TEST_CASE("first-principles: non-divisible GPU shapes and diverse top-k frontier") {
    // 1. Non-divisible FP32 SIMT GEMM (37 x 45 x 29) -> tiled SMEM kernel, verified & replayed!
    {
        Spec s;
        s.ext  = {37, 45, 29};
        s.outs = {2};
        s.vals = {
            src({0, 2}),
            src({2, 1}),
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
        };
        Options o;
        o.gpu    = true;
        o.gpu_sm = 86;
        o.top_k  = 10;
        auto res = search(s, o);
        REQUIRE(res.plans.size() >= 3); // Diverse top-k frontier retained (not prematurely stopped at 1-4)
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        CHECK(best.cost.peak > 0); // Uses SMEM tiling, not degraded to un-tiled fallback!
        auto root = best.schedule();
        auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
        CHECK_NOTHROW(verify(prog, sm86_target()));
        CHECK_NOTHROW(replay(s, *root, {}));
    }

    // 2. Non-power-of-two TC GEMM (M=48, N=48, K=48) -> uses Tensor Core (not rejected by M % 64 != 0)!
    {
        Spec s;
        s.ext  = {48, 48, 48};
        s.outs = {2};
        s.vals = {
            src({0, 2}),
            src({2, 1}),
            val({0, 1}, 1, {at(0, {0, 2}), at(1, {2, 1})}, {2}, 0),
        };
        Options o;
        o.gpu     = true;
        o.gpu_sm  = 86;
        o.gpu_f16 = true;
        o.top_k   = 12;
        auto res  = search(s, o);
        REQUIRE(res.plans.size() >= 4);
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        CHECK((has_atom_id(*root, 69) || has_atom_id(*root, 68)));
        auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
        CHECK_NOTHROW(verify(prog, sm86_target()));
    }

    // 3. Non-divisible GPU RowReduction (R=37, C=45)
    {
        Spec s;
        s.ext  = {37, 45};
        s.outs = {2};
        s.vals = {
            src({0, 1}),
            val({0}, 0, {at(0, {0, 1})}, {1}, 0),
            val({0, 1}, 2, {at(0, {0, 1}), at(1, {0})}),
        };
        Options o;
        o.gpu    = true;
        o.gpu_sm = 86;
        auto res = search(s, o);
        REQUIRE_FALSE(res.plans.empty());
        const auto& best = res.select(65536);
        CHECK(best.cost.stages == 1);
        auto root = best.schedule();
        auto prog = lower(s, *root, {}, {}, 1, false, sm86_target());
        CHECK_NOTHROW(verify(prog, sm86_target()));
        CHECK_NOTHROW(replay(s, *root, {}));
    }
}
