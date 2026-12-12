#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>

#include <doctest/doctest.h>

#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/ast/parser.h>

#include <mim/plug/math/math.h>
#include <mim/plug/sched/math_spec.h>
#include <mim/plug/sched/run.h>

using namespace mim::plug::sched::ir;
namespace sched = mim::plug::sched;
using mim::nat_t;
using mim::u64;

namespace {

Size lit(u64 n) { return {sched::Size_ctor::Lit, n, n}; }
Size hole(u64 h) { return {sched::Size_ctor::Hole, h, h}; }
Cut ax(size_t d) { return {{{d, 1}}, 0, 1}; }

NodeP node(nat_t kind) {
    auto n  = std::make_unique<Node>();
    n->kind = kind;
    return n;
}

NodeP atom(size_t v) {
    auto n = node(sched::Sched_ctor::Atom);
    n->vs  = {v};
    return n;
}

NodeP carry(size_t v, size_t axis) {
    auto n  = node(sched::Sched_ctor::Carry);
    n->vs   = {v};
    n->axis = axis;
    return n;
}

NodeP split(size_t axis, u64 lanes) {
    auto n  = node(sched::Sched_ctor::Split);
    n->axis = axis;
    n->u    = lit(lanes);
    return n;
}

NodeP over(std::vector<Tile> tiles, NodeP body, bool par = false) {
    auto n   = node(sched::Sched_ctor::Over);
    n->tiles = std::move(tiles);
    n->par   = par;
    n->kids.push_back(std::move(body));
    return n;
}

NodeP keep(std::vector<size_t> vs, NodeP body) {
    auto n = node(sched::Sched_ctor::Keep);
    n->vs  = std::move(vs);
    n->mem = 0;
    n->kids.push_back(std::move(body));
    return n;
}

template<class... Ns>
NodeP block(Ns... ns) {
    auto n = node(sched::Sched_ctor::Block);
    (n->kids.push_back(std::move(ns)), ...);
    return n;
}

NodeP either(NodeP a, NodeP b) {
    auto n = node(sched::Sched_ctor::Either);
    n->kids.push_back(std::move(a));
    n->kids.push_back(std::move(b));
    return n;
}

Val input(std::vector<size_t> dims) { return {true, std::move(dims), 0, {}, {}, 0}; }
Val compute(std::vector<size_t> dims, u64 op, std::vector<Access> reads, std::vector<size_t> red = {}, u64 comb = 0) {
    return {false, std::move(dims), op, std::move(reads), std::move(red), comb};
}

// c[m, n] = Σ_k a[m, k]·b[k, n] over the axes (m, n, k).
Spec gemm(u64 M, u64 N, u64 K) {
    return {{M, N, K},
            {input({0, 2}), input({2, 1}), compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2})},
            {2}};
}

// The register tile accumulates `c` over `k` in `carry` with `lanes` lanes.
NodeP micro(u64 mr, u64 nr, u64 lanes) {
    auto steps = over({{2, lit(1)}}, atom(2));
    auto body
        = lanes > 1 ? block(split(2, lanes), carry(2, 2), std::move(steps)) : block(carry(2, 2), std::move(steps));
    return over({{1, lit(nr)}, {0, lit(mr)}}, std::move(body));
}

std::string rejection(const Spec& spec, const Node& root, std::vector<u64> holes = {}) {
    try {
        replay(spec, root, holes);
    } catch (const Violation& v) { return v.what; }
    return {};
}

Ranges full(const Spec& spec) {
    Ranges r;
    for (auto e : spec.ext)
        r.push_back({0, salg::foot::Int(e)});
    return r;
}

} // namespace

TEST_CASE("sched E: facts count contributions and inline only unscheduled pointwise values") {
    // y = relu(c) is read by nothing and computed by nothing; c is computed.
    auto spec = gemm(3, 4, 5);
    spec.vals.push_back(compute({0, 1}, 3, {{2, {ax(0), ax(1)}}}));
    auto root = atom(2);
    auto f    = facts(spec, *root);
    CHECK(f.need == std::vector<u64>{1, 1, 5, 1});
    CHECK(f.inlined == std::vector<bool>{false, false, false, true});
    CHECK(f.effect[2] == salg::foot::Effect::Contribute);
    CHECK(f.effect[3] == salg::foot::Effect::Write);

    // Only the chosen alternative of an `either` counts.
    auto e = either(atom(3), atom(2));
    std::map<const Node*, size_t> left{{e.get(), 0}}, right{{e.get(), 1}};
    CHECK(!facts(spec, *e, &left).inlined[3]);
    CHECK(facts(spec, *e, &right).inlined[3]);
}

TEST_CASE("sched E: launch orders are bijections onto the tiles") {
    auto spec  = gemm(8, 8, 1);
    auto r     = full(spec);
    auto key   = [](const Ranges& t) { return std::pair{t[0].lo, t[1].lo}; };
    auto lex   = over({{0, lit(2)}, {1, lit(2)}}, atom(2));
    auto tiles = tiles_of(*lex, r, {});
    REQUIRE(tiles.size() == 16);
    CHECK(key(tiles[1]) == std::pair<salg::foot::Int, salg::foot::Int>{0, 2});
    std::set<std::pair<salg::foot::Int, salg::foot::Int>> all;
    for (const auto& t : tiles)
        all.insert(key(t));

    for (auto order : {sched::Order_ctor::Swizzle, sched::Order_ctor::Hilbert}) {
        auto o     = over({{0, lit(2)}, {1, lit(2)}}, atom(2));
        o->order   = order;
        o->order_d = 0;
        o->group   = lit(2);
        auto ts    = tiles_of(*o, r, {});
        std::set<std::pair<salg::foot::Int, salg::foot::Int>> seen;
        for (const auto& t : ts)
            seen.insert(key(t));
        CHECK(seen == all);
        CHECK(ts.size() == 16);
        if (order == sched::Order_ctor::Hilbert)
            for (size_t i = 1; i != ts.size(); ++i) {
                auto [a, b] = key(ts[i - 1]);
                auto [c, d] = key(ts[i]);
                CHECK(std::abs(a - c) + std::abs(b - d) == 2);
            }
    }

    // A ragged edge tile is clipped to the range.
    auto ragged = over({{0, lit(3)}}, atom(2));
    auto rt     = tiles_of(*ragged, r, {});
    REQUIRE(rt.size() == 3);
    CHECK(rt[2][0].lo == 6);
    CHECK(rt[2][0].hi == 8);
}

TEST_CASE("sched E: keep boxes cover the halo their readers need") {
    // p[i] = Σ_j a[i, j]; w[o] = Σ_t p[o + t] over the axes (i, j, o, t).
    Spec spec{{12, 4, 10, 3},
              {input({0, 1}), compute({0}, 0, {{0, {ax(0), ax(1)}}}, {1}),
               compute({2}, 0, {{1, {Cut{{{2, 1}, {3, 1}}, 0, 1}}}}, {3})},
              {2}};
    auto k    = keep({1}, node(sched::Sched_ctor::Hole));
    auto sums = block(carry(2, 3), over({{3, lit(1)}}, atom(2)));
    auto band = block(std::move(k), std::move(sums));
    auto f    = facts(spec, *band);
    auto r    = full(spec);
    r[2]      = {4, 8};
    auto box  = keep_ranges(spec, f, {}, *band->kids[0], std::span(band->kids).subspan(1), r);
    CHECK(box[0].lo == 4);
    CHECK(box[0].hi == 10);
    CHECK(box[1].lo == 0);
    CHECK(box[1].hi == 4);

    auto root = over({{2, lit(4)}}, std::move(band), true);
    CHECK(peak(spec, facts(spec, *root), *root, {}, 0) == (4 + 2) * 4);
    CHECK(replay(spec, *root, {}) == 1);
}

TEST_CASE("sched R: evaluate follows the specification") {
    auto spec = gemm(2, 3, 4);
    auto v    = evaluate(spec);
    REQUIRE(v.size() == 3);
    for (size_t i = 0; i != 2; ++i)
        for (size_t j = 0; j != 3; ++j) {
            double s = 0;
            for (size_t k = 0; k != 4; ++k)
                s += v[0][i * 4 + k] * v[1][k * 3 + j];
            CHECK(v[2][i * 3 + j] == doctest::Approx(s));
        }
    for (auto x : v[0])
        CHECK(std::abs(x) <= 1);
}

TEST_CASE("sched R: schedules of a GEMM agree with the specification") {
    auto spec = gemm(7, 9, 11);
    CHECK(replay(spec, *micro(2, 4, 1), {}) == 1);
    CHECK(replay(spec, *micro(3, 3, 4), {}) == 1);

    // Packed panels of b and a around the register tile, the core tiles in parallel.
    auto per_core = over({{0, hole(1)}}, block(keep({0}, node(sched::Sched_ctor::Hole)), micro(2, 4, 1)), true);
    auto panels   = over({{2, hole(0)}}, block(keep({1}, node(sched::Sched_ctor::Hole)), std::move(per_core)));
    CHECK(replay(spec, *panels, std::vector<u64>{4, 3}) == 1);
    CHECK(replay(spec, *panels, std::vector<u64>{11, 7}) == 1);
    CHECK(rejection(spec, *panels, {4}) == "hole `?1` has no value");

    // Both alternatives of an `either` run.
    CHECK(replay(spec, *either(micro(2, 2, 1), micro(7, 9, 2)), {}) == 2);
}

TEST_CASE("sched R: rejections") {
    auto spec = gemm(4, 4, 4);
    spec.vals.push_back(compute({0, 1}, 3, {{2, {ax(0), ax(1)}}}));
    spec.outs = {3};
    auto relu = [] { return atom(3); };

    // The epilogue reads c below a tile of k that splits the reduction.
    auto split_k = over({{0, lit(2)}, {1, lit(2)}},
                        over({{2, lit(2)}}, block(carry(2, 2), over({{2, lit(1)}}, atom(2)), relu())));
    CHECK(rejection(spec, *split_k) == "v2 is read at (0, 0) before it is complete");

    auto racy = over({{0, lit(4)}, {1, lit(4)}}, block(over({{2, lit(2)}}, atom(2), true), relu()));
    CHECK(rejection(spec, *racy) == "two tiles of a `par` over write v2 at (0, 0)");

    auto twice = over({{0, lit(4)}, {1, lit(4)}}, block(carry(2, 2), atom(2), atom(2), relu()));
    CHECK(rejection(spec, *twice) == "v2 at (0, 0) receives a contribution twice");

    auto hollow = over({{0, lit(4)}, {1, lit(4)}}, block(keep({2}, block()), relu()));
    CHECK(rejection(spec, *hollow) == "the producer of the `keep` of v2 leaves (0, 0) incomplete");

    CHECK(rejection(spec, *block()) == "output v3 at (0, 0) is never completed");
    CHECK(rejection(spec, *node(sched::Sched_ctor::Lift)) == "`lift` by law 0 is not executed yet; only `online_softmax` and `welford`");

    // The race needs two tiles: a `par` over one tile of k is fine.
    auto one = over({{0, lit(4)}, {1, lit(4)}}, block(over({{2, lit(4)}}, atom(2), true), relu()));
    CHECK(rejection(spec, *one).empty());
}

namespace {

bool same_double(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (a == 0.0 && b == 0.0) return std::signbit(a) == std::signbit(b);
    return a == b;
}

void load_math_plugin(mim::Driver& driver) {
    auto& w = driver.world();
    w.set("sched_math_test");
    auto ast    = mim::ast::AST(w);
    auto parser = mim::ast::Parser(ast);
    auto source = std::istringstream("plugin math;");
    auto file   = parser.import(source, "sched_math_test.mim");
    REQUIRE(file);
    file->bind(ast);
    ast.error().ack();
    file->compile(ast);
    driver.move_to_library(w);
}

} // namespace

TEST_CASE("sched math_spec: single definition agrees between eval_op, emit_op, and eval_scalar") {
    mim::Driver driver;
    load_math_plugin(driver);
    auto& w = driver.world();

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::vector<double>> inputs = {
        {0.7, 0.3, -0.4},
        {4.0, 0.25, 1.5},
        {-0.0, 0.0, 0.5},
        {qnan, 0.5, 1.0},
        {0.5, qnan, 1.0},
    };

    for (auto spec : {sched::MathSpec::Torch, sched::MathSpec::Strict, sched::MathSpec::Fast}) {
        for (u64 op = 0; op != sched::num_ops; ++op) {
            auto* fn = sched::emit_op(w, op, spec);
            for (const auto& r : inputs) {
                double direct  = sched::eval_op(op, r, spec);
                double via_mim = sched::eval_scalar(fn, r, spec);
                CAPTURE(op);
                CAPTURE(static_cast<u64>(spec));
                CHECK(same_double(direct, via_mim));
            }
        }
    }

    // PyTorch exact erf GELU (op 4) differs materially from tanh approximation (op 16) at v = 1.5.
    double v        = 1.5;
    double ref_erf  = 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752440));
    double ref_tanh = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    CHECK(sched::eval_op(4, {1.0, 0.5, 0.0}, sched::MathSpec::Torch) == doctest::Approx(ref_erf).epsilon(1e-6));
    CHECK(sched::eval_op(16, {1.0, 0.5, 0.0}, sched::MathSpec::Torch) == doctest::Approx(ref_tanh).epsilon(1e-6));
    CHECK(std::abs(ref_erf - ref_tanh) > 1e-4);

    // True LayerNorm rsqrt(var + 1e-5) (op 14) on var = 4 gives ~0.5, not rsqrt_sq's ~0.25.
    CHECK(sched::eval_op(14, {4.0, 0.0, 0.0}, sched::MathSpec::Torch) == doctest::Approx(1.0 / std::sqrt(4.0 + 1e-5)).epsilon(1e-6));
    CHECK(sched::eval_op(15, {4.0, 1e-3, 0.0}, sched::MathSpec::Torch) == doctest::Approx(1.0 / std::sqrt(4.0 + 1e-3)).epsilon(1e-6));
}

TEST_CASE("sched math_spec: NaN, signed zero, CLI parsing, and Call rewriting per spec") {
    using namespace mim::plug;
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    // max combiner & relu: NaN propagates in torch/strict; strict orders -0.0 < +0.0 while torch relaxes signed zero
    // (`nsz`, matching PyTorch CPU kernels); fast uses maxnum (drops NaN).
    for (auto spec : {sched::MathSpec::Torch, sched::MathSpec::Strict}) {
        CHECK(std::isnan(sched::eval_comb(1, qnan, 1.0, spec)));
        CHECK(std::isnan(sched::eval_comb(1, 1.0, qnan, spec)));
        CHECK(sched::eval_comb(1, -0.0, +0.0, spec) == 0.0);
        CHECK(sched::eval_comb(1, +0.0, -0.0, spec) == 0.0);
        CHECK(std::isnan(sched::eval_op(3, {qnan, 0.0, 0.0}, spec)));
        CHECK(sched::eval_op(3, {-0.0, 0.0, 0.0}, spec) == 0.0);
    }
    CHECK(!std::signbit(sched::eval_comb(1, -0.0, +0.0, sched::MathSpec::Strict)));
    CHECK(!std::signbit(sched::eval_comb(1, +0.0, -0.0, sched::MathSpec::Strict)));
    CHECK(!std::signbit(sched::eval_op(3, {-0.0, 0.0, 0.0}, sched::MathSpec::Strict)));
    CHECK(sched::extrema_mode(sched::MathSpec::Torch) == math::Mode::nsz);
    CHECK(sched::extrema_mode(sched::MathSpec::Strict) == math::Mode::none);
    CHECK(sched::extrema_mode(sched::MathSpec::Fast) == math::Mode::none);
    CHECK(sched::eval_comb(1, qnan, 1.0, sched::MathSpec::Fast) == 1.0);
    CHECK(sched::eval_comb(1, 1.0, qnan, sched::MathSpec::Fast) == 1.0);
    CHECK(sched::eval_op(3, {qnan, 0.0, 0.0}, sched::MathSpec::Fast) == 0.0);

    // CLI parsing via -X sched:math=...
    mim::Driver driver;
    load_math_plugin(driver);
    CHECK(sched::math_spec(driver) == sched::MathSpec::Torch);
    driver.add_arg("sched", "math=strict");
    CHECK(sched::math_spec(driver) == sched::MathSpec::Strict);
    driver.add_arg("sched", "math=fast");
    CHECK(sched::math_spec(driver) == sched::MathSpec::Fast);
    driver.add_arg("sched", "math=bogus");
    CHECK_THROWS_AS(sched::math_spec(driver), Violation);

    // Rewrite a Call lambda f(v) = fmax(exp(add(v0, v1)), 0.0) under every spec.
    auto& w   = driver.world();
    auto* f32 = w.annex<math::F32>();
    auto* fn  = w.mut_lam(w.arr(3, f32), f32);
    auto* sum = w.call(math::arith::add, math::mode(w, math::Mode::none), mim::Defs{fn->var(3, 0), fn->var(3, 1)});
    auto* ex  = w.call(math::exp::exp, math::mode(w, math::Mode::none), sum);
    auto* mx  = w.call(math::extrema::fmax, math::mode(w, math::Mode::none), mim::Defs{ex, math::lit_f(w, 0.0f)});
    fn->set(true, mx);

    for (auto spec : {sched::MathSpec::Torch, sched::MathSpec::Strict, sched::MathSpec::Fast}) {
        auto* rw  = sched::rewrite_fn(w, fn, spec)->as_mut<mim::Lam>();
        auto* bod = rw->body();
        auto ext  = mim::Axm::isa<math::extrema>(bod);
        REQUIRE(ext);
        CHECK(ext.id() == (sched::propagates_nan(spec) ? math::extrema::ieee754max : math::extrema::fmax));
        auto ext_mode = mim::Lit::isa(ext->uncurry_args<3>()[0]);
        CHECK(ext_mode == std::to_underlying(sched::extrema_mode(spec)));
        auto exp_ax = mim::Axm::isa<math::exp>(ext->arg(2, 0));
        if (!exp_ax) exp_ax = mim::Axm::isa<math::exp>(ext->arg(2, 1));
        REQUIRE(exp_ax);
        auto exp_mode = mim::Lit::isa(exp_ax->uncurry_args<3>()[0]);
        CHECK(exp_mode == std::to_underlying(sched::trans_mode(spec)));
        auto add_ax = mim::Axm::isa<math::arith>(exp_ax->arg());
        REQUIRE(add_ax);
        auto add_mode = mim::Lit::isa(add_ax->uncurry_args<3>()[0]);
        CHECK(add_mode == std::to_underlying(sched::arith_mode(spec)));

        for (const auto& r : std::vector<std::vector<double>>{{0.25, -0.5, 0.0}, {qnan, 0.0, 0.0}})
            CHECK(same_double(sched::eval_scalar(fn, r, spec), sched::eval_scalar(rw, r, spec)));
    }
}
