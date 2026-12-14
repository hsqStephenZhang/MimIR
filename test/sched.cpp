#include <cmath>

#include <algorithm>
#include <limits>
#include <set>
#include <sstream>

#include <doctest/doctest.h>

#include <mim/driver.h>
#include <mim/lam.h>

#include <mim/ast/parser.h>

#include <mim/plug/math/math.h>
#include <mim/plug/sched/lift.h>
#include <mim/plug/sched/math_spec.h>
#include <mim/plug/sched/prog.h>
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

NodeP carry(std::vector<size_t> vs, size_t axis) {
    auto n  = node(sched::Sched_ctor::Carry);
    n->vs   = std::move(vs);
    n->axis = axis;
    return n;
}

NodeP carry(size_t v, size_t axis) { return carry(std::vector<size_t>{v}, axis); }

NodeP lift(std::vector<size_t> vs, u64 law, size_t axis) {
    auto n  = node(sched::Sched_ctor::Lift);
    n->vs   = std::move(vs);
    n->law  = law;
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

NodeP keep_as(std::vector<size_t> vs, u64 axis, u64 width, NodeP body) {
    auto n = node(sched::Sched_ctor::Keep);
    n->vs  = std::move(vs);
    n->mem = 0;
    n->lay = 1 + axis + 8 * width;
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
    CHECK(rejection(spec, *node(sched::Sched_ctor::Lift))
          == "`lift` by law 0 is not executed yet; only `online_softmax` and `welford`");

    // The race needs two tiles: a `par` over one tile of k is fine.
    auto one = over({{0, lit(4)}, {1, lit(4)}}, block(over({{2, lit(4)}}, atom(2), true), relu()));
    CHECK(rejection(spec, *one).empty());
}

TEST_CASE("sched L: a register cell is read by the threads that hold it only") {
    auto cst = [](Int c) -> Ex { return std::make_shared<ExNode>(ExNode{ExK::Const, c, {}, {}}); };
    auto var = [](size_t i) -> Ex { return std::make_shared<ExNode>(ExNode{ExK::Var, Int(i), {}, {}}); };
    auto store = [](size_t buf, Ex idx, Sc val) {
        Stmt s;
        s.buf = buf;
        s.idx = std::move(idx);
        s.val = std::move(val);
        return s;
    };
    auto loop = [&](size_t v, Int n, Stmt body) {
        Stmt f;
        f.k    = StK::For;
        f.var  = v;
        f.lo   = cst(0);
        f.hi   = cst(n);
        f.body = {std::move(body)};
        return f;
    };
    // Two warps each write the register cell of their step, then each reads the cell `at`.
    auto program = [&](Ex at) {
        Prog p;
        p.bufs   = {{2, std::nullopt, 1}, {2, std::nullopt, 0}};
        p.vars   = 3;
        p.allocs = {0, 1};
        auto get = std::make_shared<ScNode>();
        get->k   = ScK::Load;
        get->idx = std::move(at);
        auto put = loop(0, 2, store(0, var(0), std::make_shared<ScNode>()));
        auto use = loop(1, 2, store(1, var(1), get));
        for (auto* f : {&put, &use})
            f->at = 2, f->at_n = 32;
        auto launch = loop(2, 1, std::move(put));
        launch.par  = true;
        launch.body.push_back(std::move(use));
        p.body.push_back(std::move(launch));
        return p;
    };
    auto spec = gemm(4, 4, 4);
    CHECK_NOTHROW(run(spec, program(var(1)), {}));
    auto other = std::make_shared<ExNode>(ExNode{ExK::Sub, 0, cst(1), var(1)});
    std::string what;
    try {
        run(spec, program(other), {});
    } catch (const Violation& v) { what = v.what; }
    CHECK(what == "threads [0, 32) of block 0 read register cell 1 of buffer 0, which threads [32, 64) of block 0 hold");
}

TEST_CASE("sched L: SMEM RAW/WAR/WAW hazards and CTA thread-count / wraparound checks") {
    auto cst   = [](Int c) -> Ex { return std::make_shared<ExNode>(ExNode{ExK::Const, c, {}, {}}); };
    auto var   = [](size_t i) -> Ex { return std::make_shared<ExNode>(ExNode{ExK::Var, Int(i), {}, {}}); };
    auto store = [](size_t buf, Ex idx, Sc val) {
        Stmt s;
        s.buf = buf;
        s.idx = std::move(idx);
        s.val = std::move(val);
        return s;
    };
    auto load_sc = [](size_t buf, Ex idx) {
        auto s = std::make_shared<ScNode>();
        s->k   = ScK::Load;
        s->buf = buf;
        s->idx = std::move(idx);
        return s;
    };
    auto tloop = [&](size_t v, Int n, Stmt body, bool no_sync = false) {
        Stmt f;
        f.k       = StK::For;
        f.var     = v;
        f.lo      = cst(0);
        f.hi      = cst(n);
        f.at      = 2;
        f.at_n    = 1;
        f.no_sync = no_sync;
        f.body    = {std::move(body)};
        return f;
    };
    auto spec = gemm(4, 4, 4);

    // 1. SMEM RAW hazard when writer loop omits trailing barrier (`no_sync = true`); fixed by `StK::Sync`.
    auto make_raw = [&](bool with_sync) {
        Prog p;
        p.bufs = {{2, std::nullopt, 0}, {2, std::nullopt, 0}};
        p.vars = 3;
        auto w = tloop(0, 2, store(0, var(0), std::make_shared<ScNode>()), /*no_sync=*/true);
        auto r = tloop(1, 2, store(1, var(1), load_sc(0, std::make_shared<ExNode>(ExNode{ExK::Sub, 0, cst(1), var(1)}))));
        Stmt launch;
        launch.k      = StK::For;
        launch.var    = 2;
        launch.lo     = cst(0);
        launch.hi     = cst(1);
        launch.par    = true;
        launch.nt     = 32;
        launch.allocs = {0, 1};
        launch.body.push_back(std::move(w));
        if (with_sync) {
            Stmt syn;
            syn.k = StK::Sync;
            launch.body.push_back(std::move(syn));
        }
        launch.body.push_back(std::move(r));
        p.body.push_back(std::move(launch));
        return p;
    };
    {
        std::string what;
        try {
            run(spec, make_raw(false), {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("read shared cell") != std::string::npos);
        CHECK(what.find("without a barrier") != std::string::npos);
        CHECK_NOTHROW(run(spec, make_raw(true), {}));
    }

    // 2. SMEM WAR hazard when reader loop omits release barrier before overwrite.
    {
        Prog p;
        p.bufs = {{2, std::nullopt, 0}, {2, std::nullopt, 0}};
        p.vars = 4;
        auto w1 = tloop(0, 2, store(0, var(0), std::make_shared<ScNode>()), /*no_sync=*/false);
        auto r1 = tloop(1, 2, store(1, var(1), load_sc(0, std::make_shared<ExNode>(ExNode{ExK::Sub, 0, cst(1), var(1)}))),
                        /*no_sync=*/true);
        auto w2 = tloop(2, 2, store(0, var(2), std::make_shared<ScNode>()), /*no_sync=*/false);
        Stmt launch;
        launch.k      = StK::For;
        launch.var    = 3;
        launch.lo     = cst(0);
        launch.hi     = cst(1);
        launch.par    = true;
        launch.nt     = 32;
        launch.allocs = {0, 1};
        launch.body   = {std::move(w1), std::move(r1), std::move(w2)};
        p.body.push_back(std::move(launch));
        std::string what;
        try {
            run(spec, p, {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("overwrote shared cell") != std::string::npos);
    }

    // 3. SMEM WAW hazard when two threads write the same shared cell concurrently.
    {
        Prog p;
        p.bufs = {{1, std::nullopt, 0}};
        p.vars = 2;
        auto w = tloop(0, 2, store(0, cst(0), std::make_shared<ScNode>()));
        Stmt launch;
        launch.k      = StK::For;
        launch.var    = 1;
        launch.lo     = cst(0);
        launch.hi     = cst(1);
        launch.par    = true;
        launch.nt     = 32;
        launch.allocs = {0};
        launch.body   = {std::move(w)};
        p.body.push_back(std::move(launch));
        std::string what;
        try {
            run(spec, p, {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("also written by") != std::string::npos);
    }

    // 4. Register wraparound when CTA thread count is smaller than the number of register executors.
    {
        // 4a. Collective fragment buffer (`execs = 32`) exceeding CTA thread count.
        Prog p;
        p.bufs = {{64, std::nullopt, 1, 32}};
        p.vars = 1;
        Stmt launch;
        launch.k      = StK::For;
        launch.var    = 0;
        launch.lo     = cst(0);
        launch.hi     = cst(1);
        launch.par    = true;
        launch.nt     = 48;
        launch.allocs = {0};
        p.body.push_back(std::move(launch));
        std::string what;
        try {
            run(spec, p, {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("exceeding CTA's 48 threads") != std::string::npos);

        // 4b. Lane-dealt buffer (`execs = 0`) that cannot stripe evenly across CTA threads (`64 % 48 != 0`).
        p.bufs[0].execs = 0;
        what.clear();
        try {
            run(spec, p, {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("cannot stripe evenly across 48 threads") != std::string::npos);
    }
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

    const double qnan                             = std::numeric_limits<double>::quiet_NaN();
    const double ninf                             = -std::numeric_limits<double>::infinity();
    const double pinf                             = std::numeric_limits<double>::infinity();
    const std::vector<std::vector<double>> inputs = {
        {0.7, 0.3, -0.4}, {4.0, 0.25, 1.5}, {-0.0, 0.0, 0.5},  {0.0, qnan, 1.0},
        {qnan, 0.5, 1.0}, {0.5, qnan, 1.0}, {ninf, ninf, 0.0}, {pinf, pinf, 0.0},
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
    CHECK(sched::eval_op(14, {4.0, 0.0, 0.0}, sched::MathSpec::Torch)
          == doctest::Approx(1.0 / std::sqrt(4.0 + 1e-5)).epsilon(1e-6));
    CHECK(sched::eval_op(15, {4.0, 1e-3, 0.0}, sched::MathSpec::Torch)
          == doctest::Approx(1.0 / std::sqrt(4.0 + 1e-3)).epsilon(1e-6));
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

TEST_CASE("sched math_spec: online softmax masked tile, Welford F32 merge, comparison, and strict F32 rounding") {
    using namespace mim::plug;
    const double ninf = -std::numeric_limits<double>::infinity();
    const double pinf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    // 1. exp_sub(-inf, -inf) == +0.0 across all specs; (+inf, +inf) and NaN remain NaN.
    for (auto spec : {sched::MathSpec::Torch, sched::MathSpec::Strict, sched::MathSpec::Fast}) {
        double z = sched::eval_op(5, {ninf, ninf}, spec);
        CHECK(z == 0.0);
        CHECK(!std::signbit(z));
        CHECK(sched::eval_op(5, {ninf, 0.0}, spec) == 0.0);
        CHECK(std::isinf(sched::eval_op(5, {0.0, ninf}, spec)));
        CHECK(std::isnan(sched::eval_op(5, {pinf, pinf}, spec)));
        CHECK(std::isnan(sched::eval_op(5, {qnan, ninf}, spec)));
        CHECK(std::isnan(sched::eval_op(5, {ninf, qnan}, spec)));
    }

    // Online softmax with fully masked tiles: [-inf, -inf, 0, 1], [0, 1, -inf, -inf], and all -inf.
    {
        // Axes: (0: R=3, 1: C=4). Values: 0=x, 1=m, 2=p=exp_sub(x, m), 3=l=sum(p), 4=y=p/l.
        // We compute o[r, c] = p[r, c] / l[r] where m and l are lifted across tiles of C=2,
        // and also check a weighted sum o = sum_c p[r, c] * v[r, c] / l[r] with v = identity columns.
        Spec s{
            {3, 4, 4},
            {
                input({0, 1}),                                                          // 0: x[r, c]
                input({1, 2}),                                                          // 1: v[c, d]
                compute({0}, 0, {{0, {ax(0), ax(1)}}}, {1}, 1),                         // 2: m[r]
                compute({0, 1}, 5, {{0, {ax(0), ax(1)}}, {2, {ax(0)}}}),                // 3: p[r, c]
                compute({0}, 0, {{3, {ax(0), ax(1)}}}, {1}, 0),                         // 4: l[r]
                compute({0, 2}, 1, {{3, {ax(0), ax(1)}}, {1, {ax(1), ax(2)}}}, {1}, 0), // 5: pv[r, d]
                compute({0, 2}, 6, {{5, {ax(0), ax(2)}}, {4, {ax(0)}}}),                // 6: y[r, d]
            },
            {6},
        };
        auto tile = block(carry({2, 4, 5}, 1), atom(2), atom(4), atom(5));
        auto row  = block(carry({2, 4, 5}, 1), over({{1, lit(2)}}, std::move(tile)), atom(6));
        auto root = block(lift({2, 4, 5}, 3, 1), over({{0, lit(1)}}, std::move(row)));
        auto prog = lower(s, *root, {});

        std::vector<std::vector<double>> vals(s.vals.size());
        vals[0] = {ninf, ninf, 0.0, 1.0, 0.0, 1.0, ninf, ninf, ninf, ninf, ninf, ninf};
        vals[1] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        sched::ScopedMathSpec guard(sched::MathSpec::Strict);
        auto got  = run(s, prog, vals)[6];
        double e0 = std::exp(-1.0) / (std::exp(-1.0) + 1.0);
        double e1 = 1.0 / (std::exp(-1.0) + 1.0);
        // Row 0: [-inf, -inf, 0, 1]
        CHECK(got[0] == 0.0);
        CHECK(got[1] == 0.0);
        CHECK(got[2] == doctest::Approx(e0).epsilon(1e-6));
        CHECK(got[3] == doctest::Approx(e1).epsilon(1e-6));
        // Row 1: [0, 1, -inf, -inf]
        CHECK(got[4] == doctest::Approx(e0).epsilon(1e-6));
        CHECK(got[5] == doctest::Approx(e1).epsilon(1e-6));
        CHECK(got[6] == 0.0);
        CHECK(got[7] == 0.0);
        // Row 2: all -inf -> NaN
        for (size_t i = 8; i != 12; ++i)
            CHECK(std::isnan(got[i]));
    }

    // 2. Welford Chan et al. merge in F32: [10000, 10002] in two tiles of 1 gives variance 1, not 0.
    {
        auto check_welford = [](u64 C, u64 tc, std::vector<double> xs, double inv) {
            // Axes: (0: R=1, 1: C). Values: 0=x, 1=inv, 2=s1, 3=mean, 4=s2, 5=var.
            Spec s{
                {1, C},
                {
                    input({0, 1}),                                                 // 0: x[r, c]
                    input({}),                                                     // 1: inv
                    compute({0}, 0, {{0, {ax(0), ax(1)}}}, {1}, 0),                // 2: s1[r]
                    compute({0}, 1, {{2, {ax(0)}}, {1, {}}}),                      // 3: mean[r]
                    compute({0}, 11, {{0, {ax(0), ax(1)}}, {3, {ax(0)}}}, {1}, 0), // 4: s2[r]
                    compute({0}, 1, {{4, {ax(0)}}, {1, {}}}),                      // 5: var[r]
                },
                {5},
            };
            auto tile = block(carry({2, 4}, 1), atom(2), atom(4));
            auto row  = block(carry({2, 4}, 1), over({{1, lit(tc)}}, std::move(tile)), atom(5));
            auto root = block(lift({2, 4}, 4, 1), over({{0, lit(1)}}, std::move(row)));
            auto prog = lower(s, *root, {});

            std::vector<std::vector<double>> vals(s.vals.size());
            vals[0] = std::move(xs);
            vals[1] = {inv};
            sched::ScopedMathSpec guard(sched::MathSpec::Strict);
            auto got = run(s, prog, vals)[5];
            CHECK(got[0] == doctest::Approx(1.0).epsilon(1e-6));
        };
        check_welford(2, 1, {10000.0, 10002.0}, 0.5);
        check_welford(4, 2, {100000.0, 100002.0, 100000.0, 100002.0}, 0.25);

        // Two-level nested Welford carry: 8 elements [100000, 100002, ...] split 4 -> 2.
        {
            Spec s{
                {1, 8},
                {
                    input({0, 1}),
                    input({}),
                    compute({0}, 0, {{0, {ax(0), ax(1)}}}, {1}, 0),
                    compute({0}, 1, {{2, {ax(0)}}, {1, {}}}),
                    compute({0}, 11, {{0, {ax(0), ax(1)}}, {3, {ax(0)}}}, {1}, 0),
                    compute({0}, 1, {{4, {ax(0)}}, {1, {}}}),
                },
                {5},
            };
            auto inner = block(carry({2, 4}, 1), atom(2), atom(4));
            auto outer = block(carry({2, 4}, 1), over({{1, lit(2)}}, std::move(inner)));
            auto row   = block(carry({2, 4}, 1), over({{1, lit(4)}}, std::move(outer)), atom(5));
            auto root  = block(lift({2, 4}, 4, 1), over({{0, lit(1)}}, std::move(row)));
            auto prog  = lower(s, *root, {});

            std::vector<std::vector<double>> vals(s.vals.size());
            vals[0] = {100000.0, 100002.0, 100000.0, 100002.0, 100000.0, 100002.0, 100000.0, 100002.0};
            vals[1] = {0.125};
            for (auto ms : {sched::MathSpec::Strict, sched::MathSpec::Torch}) {
                sched::ScopedMathSpec guard(ms);
                auto got = run(s, prog, vals)[5];
                CHECK(got[0] == doctest::Approx(1.0).epsilon(1e-6));
            }
        }
    }

    // 3. Reference comparison accepts matching NaN and matching +/-inf, and distinguishes signed zeros only under
    // Strict.
    {
        CHECK(sched::math_spec_close(qnan, qnan, 1e-9, sched::MathSpec::Strict));
        CHECK(sched::math_spec_close(qnan, qnan, 1e-9, sched::MathSpec::Torch));
        CHECK(!sched::math_spec_close(qnan, 0.0, 1e-9, sched::MathSpec::Torch));
        CHECK(sched::math_spec_close(pinf, pinf, 1e-9, sched::MathSpec::Strict));
        CHECK(sched::math_spec_close(ninf, ninf, 1e-9, sched::MathSpec::Strict));
        CHECK(!sched::math_spec_close(pinf, ninf, 1e-9, sched::MathSpec::Strict));
        CHECK(!sched::math_spec_close(0.0, -0.0, 1e-9, sched::MathSpec::Strict));
        CHECK(sched::math_spec_close(-0.0, -0.0, 1e-9, sched::MathSpec::Strict));
        CHECK(sched::math_spec_close(0.0, -0.0, 1e-9, sched::MathSpec::Torch));
        CHECK(sched::math_spec_close(0.0, -0.0, 1e-9, sched::MathSpec::Fast));
        Spec nan_spec{
            {4},
            {
                input({0}),                                    // 0: x
                compute({0}, 8, {{0, {ax(0)}}, {0, {ax(0)}}}), // 1: x - x = 0
                compute({0}, 6, {{1, {ax(0)}}, {1, {ax(0)}}}), // 2: 0 / 0 = NaN
            },
            {2},
        };
        CHECK(replay(nan_spec, *atom(2), {}, sched::MathSpec::Torch) == 1);
        CHECK(replay(nan_spec, *atom(2), {}, sched::MathSpec::Strict) == 1);

        Spec inf_spec{
            {4},
            {
                input({0}),                                    // 0: x
                compute({0}, 8, {{0, {ax(0)}}, {0, {ax(0)}}}), // 1: 0
                compute({0}, 5, {{1, {ax(0)}}, {1, {ax(0)}}}), // 2: exp(0 - 0) = 1
                compute({0}, 6, {{2, {ax(0)}}, {1, {ax(0)}}}), // 3: +inf
                compute({0}, 8, {{1, {ax(0)}}, {3, {ax(0)}}}), // 4: -inf
            },
            {3, 4},
        };
        CHECK(replay(inf_spec, *block(atom(3), atom(4)), {}, sched::MathSpec::Torch) == 1);
        CHECK(replay(inf_spec, *block(atom(3), atom(4)), {}, sched::MathSpec::Strict) == 1);
    }

    // 4. Strict reference rounds F32 after every operation (catches FMA contraction on (1+2^-23)*(1-2^-23)-1).
    {
        double a = double(1.0f + 0x1p-23f);
        double b = double(1.0f - 0x1p-23f);
        double c = -1.0;
        CHECK(sched::eval_op(10, {a, b, c}, sched::MathSpec::Strict) == 0.0);

        mim::Driver driver;
        load_math_plugin(driver);
        auto& w    = driver.world();
        auto* fn32 = sched::emit_op(w, 10, sched::MathSpec::Strict);
        CHECK(sched::eval_scalar(fn32, {a, b, c}, sched::MathSpec::Strict) == 0.0);

        // An explicit F64 Call operator stays in double even under Strict.
        auto* f64  = w.annex<math::F64>();
        auto* fn64 = w.mut_lam(w.arr(3, f64), f64);
        auto* m0   = math::mode(w, math::Mode::none);
        auto* prod = w.call(math::arith::mul, m0, mim::Defs{fn64->var(3, 0), fn64->var(3, 1)});
        auto* sum  = w.call(math::arith::add, m0, mim::Defs{prod, fn64->var(3, 2)});
        fn64->set(true, sum);
        CHECK(sched::eval_scalar(fn64, {a, b, c}, sched::MathSpec::Strict) == doctest::Approx(-0x1p-46));
    }

    // 5. Lifted maximum in replay follows the active math spec (including NaN tiles).
    {
        // Scores contain NaN on cells where input < 0 (via rsqrt_add(x, 0) = 1 / sqrt(x)).
        Spec s{
            {1, 4},
            {
                input({0, 1}),                                                   // 0: x
                compute({0, 1}, 8, {{0, {ax(0), ax(1)}}, {0, {ax(0), ax(1)}}}),  // 1: 0
                compute({0, 1}, 15, {{0, {ax(0), ax(1)}}, {1, {ax(0), ax(1)}}}), // 2: 1/sqrt(x) (NaN where x < 0)
                compute({0}, 0, {{2, {ax(0), ax(1)}}}, {1}, 1),                  // 3: m
                compute({0, 1}, 5, {{2, {ax(0), ax(1)}}, {3, {ax(0)}}}),         // 4: p
                compute({0}, 0, {{4, {ax(0), ax(1)}}}, {1}, 0),                  // 5: l
                compute({0, 1}, 6, {{4, {ax(0), ax(1)}}, {5, {ax(0)}}}),         // 6: y
            },
            {3, 6},
        };
        auto tile = block(carry({3, 5}, 1), atom(3), atom(5));
        auto row  = block(carry({3, 5}, 1), over({{1, lit(2)}}, std::move(tile)), atom(6));
        auto root = block(lift({3, 5}, 3, 1), over({{0, lit(1)}}, std::move(row)));
        for (auto ms : {sched::MathSpec::Torch, sched::MathSpec::Strict, sched::MathSpec::Fast})
            CHECK(replay(s, *root, {}, ms) == 1);
    }
}

TEST_CASE("sched L: swizzle layout lowers ExK::Xor and agrees with GEMM specification") {
    constexpr u64 Swizzle = u64(1) << 21;
    std::function<bool(const Ex&)> has_xor = [&](const Ex& e) {
        if (!e) return false;
        if (e->k == ExK::Xor) return true;
        return has_xor(e->a) || has_xor(e->b);
    };
    std::function<bool(const std::vector<Stmt>&)> stmts_have_xor = [&](const std::vector<Stmt>& ss) {
        for (const auto& s : ss) {
            if (s.k == StK::Store && has_xor(s.idx)) return true;
            if (stmts_have_xor(s.body)) return true;
        }
        return false;
    };

    for (u64 bk : {u64(16), u64(32), u64(64)}) {
        auto spec = gemm(16, 16, bk);
        auto ka   = keep({0}, atom(0));
        ka->lay   = Swizzle;
        auto kb   = keep({1}, atom(1));
        kb->lay   = Swizzle;
        auto root = over({{0, lit(16)}, {1, lit(16)}},
                         block(carry(2, 2), over({{2, lit(bk)}}, block(std::move(ka), std::move(kb), atom(2)))));
        auto prog = lower(spec, *root, {});
        CHECK(stmts_have_xor(prog.body));

        auto ref = evaluate(spec);
        auto got = run(spec, prog, ref);
        REQUIRE(got[2].size() == ref[2].size());
        for (size_t i = 0; i != ref[2].size(); ++i)
            CHECK(got[2][i] == doctest::Approx(ref[2][i]).epsilon(1e-6));
    }
}

TEST_CASE("sched: 2D parallel collapse, non-divisible tiles, and SIMD transcendental eligibility") {
    // 1. 2D parallel Over collapse on non-divisible extents (19x23 with tiles 6x8) exercises Ex#Div / Ex#Mod.
    {
        Spec s{
            {19, 23, 13},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0),
            },
            {2},
        };
        auto uk   = over({{1, lit(8)}, {0, lit(6)}}, block(carry({2}, 2), over({{2, lit(1)}}, atom(2))));
        auto root = over({{0, lit(6)}, {1, lit(8)}}, std::move(uk), true);
        CHECK(replay(s, *root, {}) == 1);
    }

    // 2. Vectorizable transcendental ops (`exp_sub`, `gelu_add`, `gelu_tanh_add`).
    {
        CHECK(sched::can_vectorize_op(5));
        CHECK(sched::can_vectorize_op(12));
        CHECK(sched::can_vectorize_op(13));
    }

    // 3. Split-K GEMM with non-divisible panel packing (`panel(0, 6)` + `panel(1, 8)`):
    //    - non-divisible `M, N, K` (`19x23x13`) replays accurately across peeled tiles;
    //    - divisible split-K (`19x23x16`, `tile=8`) also elides `Init(C)` via overwrite-on-first-slice.
    for (u64 k_ext : {u64(13), u64(16)}) {
        Spec s{
            {19, 23, k_ext},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0),
            },
            {2},
        };
        auto pack_a = keep_as({0}, 0, 6, node(sched::Sched_ctor::Hole));
        auto pack_b = keep_as({1}, 1, 8, node(sched::Sched_ctor::Hole));
        auto uk     = over({{1, lit(8)}, {0, lit(6)}}, block(carry(2, 2), over({{2, lit(1)}}, atom(2))));
        auto root = over({{2, lit(k_ext == 13 ? 5 : 8)}}, block(std::move(pack_b), std::move(pack_a),
                                                                over({{0, lit(6)}, {1, lit(8)}}, std::move(uk), true)));
        CHECK(replay(s, *root, {}) == 1);
        if (k_ext == 16) {
            auto prog       = lower(s, *root, {}, {}, 8, true);
            bool has_init_c = std::ranges::any_of(prog.body, [](const Stmt& st) { return st.k == StK::Init; });
            CHECK_FALSE(has_init_c);
        }
    }

    // 4. 3D grouped GEMM `[M, K, G, C]` with `panel(C, 8)` on `W[K, G, C]` replays accurately.
    {
        Spec s{
            {11, 13, 3, 16},
            {
                input({0, 1}),
                input({1, 2, 3}),
                compute({0, 2, 3}, 1, {{0, {ax(0), ax(1)}}, {1, {ax(1), ax(2), ax(3)}}}, {1}, 0),
            },
            {2},
        };
        auto pack_w = keep_as({1}, 2, 8, over({{2, lit(1)}}, node(sched::Sched_ctor::Hole), true));
        auto uk     = over({{3, lit(8)}, {0, lit(6)}}, block(carry({2}, 1), over({{1, lit(1)}}, atom(2))));
        auto root   = block(std::move(pack_w), over({{2, lit(1)}, {0, lit(6)}}, std::move(uk), true));
        CHECK(replay(s, *root, {}) == 1);
    }
}

TEST_CASE("sched: dead keep Init elimination, fused online_softmax merge, and pipeline WAR barrier") {
    auto cst = [](Int c) { return std::make_shared<ExNode>(ExNode{ExK::Const, c, {}, {}}); };
    auto var = [](size_t v) { return std::make_shared<ExNode>(ExNode{ExK::Var, Int(v), {}, {}}); };
    auto sub = [](Ex a, Ex b) { return std::make_shared<ExNode>(ExNode{ExK::Sub, 0, std::move(a), std::move(b)}); };
    auto load = [](size_t b, Ex i) {
        auto n = std::make_shared<ScNode>();
        n->k   = ScK::Load;
        n->buf = b;
        n->idx = std::move(i);
        return n;
    };
    auto add_sc = [](Sc a, Sc b) {
        auto n  = std::make_shared<ScNode>();
        n->k    = ScK::Op;
        n->op   = 2;
        n->args = {std::move(a), std::move(b)};
        return n;
    };
    auto store = [](size_t b, Ex i, Sc v) {
        Stmt s;
        s.k   = StK::Store;
        s.buf = b;
        s.idx = std::move(i);
        s.val = std::move(v);
        return s;
    };
    auto tloop = [&](size_t v, Int hi, Stmt body, bool no_sync = false) {
        Stmt f;
        f.k       = StK::For;
        f.var     = v;
        f.lo      = cst(0);
        f.hi      = cst(hi);
        f.at      = 2;
        f.at_n    = 1;
        f.no_sync = no_sync;
        f.body.push_back(std::move(body));
        return f;
    };

    // 1. `keep(s)` whose body immediately carries the full reduction of `s` and overwrites every cell of `s`
    //    must eliminate the dead `StK::Init` on the kept buffer while replaying identically.
    {
        Spec s{
            {8, 8, 8},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0), // 2: s = a * b
                compute({0, 1}, 3, {{2, {ax(0), ax(1)}}}),                              // 3: y = relu(s)
            },
            {3},
        };
        auto score = keep({2}, block(carry(2, 2), atom(2)));
        auto root  = over({{0, lit(4)}, {1, lit(4)}}, block(std::move(score), atom(3)));
        auto prog  = lower(s, *root, {});
        CHECK(replay(s, *root, {}) == 1);
        size_t inits = 0;
        auto count_inits = [&](auto& self, const std::vector<Stmt>& ss) -> void {
            for (const auto& st : ss) {
                if (st.k == StK::Init) ++inits;
                self(self, st.body);
            }
        };
        count_inits(count_inits, prog.body);
        CHECK(inits == 1);
    }

    // 2. Pipeline WAR-aware barrier under `calm`: a thread loop reading SMEM buffer 3 followed by a sibling
    //    overwriting buffer 3 must synchronize automatically (passing Machine), whereas dropping that barrier via
    //    `no_sync` must trigger Machine's SMEM WAR violation.
    {
        Spec spec{{4}, {input({0}), compute({0}, 0, {{0, {ax(0)}}})}, {1}};
        auto make_prog = [&](bool drop_war_barrier) {
            Prog p;
            p.vars = 3; // 0: cta, 1: k (pipeline), 2: t
            p.bufs = {{4, 0, 0}, {4, 1, 0}, {4, std::nullopt, 0}, {4, std::nullopt, 0}};
            auto fill_s = tloop(2, 4, store(2, var(2), load(0, var(2))));
            auto reader = tloop(2, 4, store(1, var(2), add_sc(load(2, var(2)), load(3, sub(cst(3), var(2))))),
                                drop_war_barrier);
            auto writer = tloop(2, 4, store(3, var(2), load(2, var(2))));
            Stmt pipe;
            pipe.k     = StK::For;
            pipe.var   = 1;
            pipe.lo    = cst(0);
            pipe.hi    = cst(2);
            pipe.ahead = 2;
            pipe.body  = {std::move(fill_s), std::move(reader), std::move(writer)};
            Stmt init3;
            init3.k   = StK::Init;
            init3.buf = 3;
            Stmt cta;
            cta.k      = StK::For;
            cta.var    = 0;
            cta.lo     = cst(0);
            cta.hi     = cst(1);
            cta.par    = true;
            cta.nt     = 4;
            cta.allocs = {2, 3};
            cta.body   = {std::move(init3), std::move(pipe)};
            p.body.push_back(std::move(cta));
            return p;
        };
        std::vector<std::vector<double>> vals{{1.0, 2.0, 3.0, 4.0}, {}};
        CHECK_NOTHROW(run(spec, make_prog(false), vals));
        CHECK_THROWS_AS(run(spec, make_prog(true), vals), Violation);
    }
}

TEST_CASE("sched FA2: single-accumulator in-place online_softmax, quad_reduce_4, and mma_m16n16k16_ldm") {
    // 1. CPU single-accumulator in-place online_softmax (including masked -inf tiles).
    {
        // Axes: (0: i=3, 1: j=4, 2: d=4). Values: 0=x[i,j], 1=v[j,d], 2=mx[i], 3=p[i,j], 4=l[i], 5=o[i,d], 6=out[i,d].
        Spec s{
            {3, 4, 4},
            {
                input({0, 1}),                                                          // 0: x
                input({1, 2}),                                                          // 1: v
                compute({0}, 0, {{0, {ax(0), ax(1)}}}, {1}, 1),                         // 2: mx
                compute({0, 1}, 5, {{0, {ax(0), ax(1)}}, {2, {ax(0)}}}),                // 3: p = exp_sub(x, mx)
                compute({0}, 0, {{3, {ax(0), ax(1)}}}, {1}, 0),                         // 4: l
                compute({0, 2}, 1, {{3, {ax(0), ax(1)}}, {1, {ax(1), ax(2)}}}, {1}, 0), // 5: o
                compute({0, 2}, 6, {{5, {ax(0), ax(2)}}, {4, {ax(0)}}}),                // 6: out = o / l
            },
            {6},
        };
        auto tile = block(carry({2, 4}, 1), atom(2), keep({3}, atom(3)), atom(4), atom(5));
        auto root = block(lift({2, 4, 5}, 3, 1), carry({2, 4, 5}, 1), over({{1, lit(2)}}, std::move(tile)), atom(6));
        CHECK(replay(s, *root, {}) == 1);
        auto prog = lower(s, *root, {});

        // Masked tiles: row 0 = [-inf, -inf, 0, 1], row 1 = [0, 1, -inf, -inf], row 2 = all -inf.
        const double ninf = -std::numeric_limits<double>::infinity();
        std::vector<std::vector<double>> vals(s.vals.size());
        vals[0] = {ninf, ninf, 0.0, 1.0, 0.0, 1.0, ninf, ninf, ninf, ninf, ninf, ninf};
        vals[1] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        auto out = run(s, prog, vals)[6];
        double e0 = 1.0 / (1.0 + std::exp(1.0)), e1 = std::exp(1.0) / (1.0 + std::exp(1.0));
        CHECK(out[0] == doctest::Approx(0.0));
        CHECK(out[1] == doctest::Approx(0.0));
        CHECK(out[2] == doctest::Approx(e0));
        CHECK(out[3] == doctest::Approx(e1));
        CHECK(out[4] == doctest::Approx(e0));
        CHECK(out[5] == doctest::Approx(e1));
        CHECK(out[6] == doctest::Approx(0.0));
        CHECK(out[7] == doctest::Approx(0.0));
        for (size_t c = 8; c != 12; ++c)
            CHECK(std::isnan(out[c]));
    }

    // 2. GPU register-resident FA2: single-acc O + quad_reduce_4 (repl=4) + mma_m16n16k16_ldm (atom=69).
    {
        // Axes: (0: h=1, 1: i=32, 2: j=64, 3: d=16, 4: e=16)
        // Values: 0=q, 1=k, 2=v, 3=s, 4=mx, 5=p, 6=l, 7=o, 8=out
        Spec s{
            {1, 32, 64, 16, 16},
            {
                input({0, 1, 3}),
                input({0, 3, 2}),
                input({0, 2, 4}),
                compute({0, 1, 2}, 1, {{0, {ax(0), ax(1), ax(3)}}, {1, {ax(0), ax(3), ax(2)}}}, {3}, 0), // 3: s
                compute({0, 1}, 0, {{3, {ax(0), ax(1), ax(2)}}}, {2}, 1),                                // 4: mx
                compute({0, 1, 2}, 5, {{3, {ax(0), ax(1), ax(2)}}, {4, {ax(0), ax(1)}}}),                // 5: p
                compute({0, 1}, 0, {{5, {ax(0), ax(1), ax(2)}}}, {2}, 0),                                // 6: l
                compute({0, 1, 4}, 1, {{5, {ax(0), ax(1), ax(2)}}, {2, {ax(0), ax(2), ax(4)}}}, {2}, 0), // 7: o
                compute({0, 1, 4}, 6, {{7, {ax(0), ax(1), ax(4)}}, {6, {ax(0), ax(1)}}}),                // 8: out
            },
            {8},
        };
        auto par_over = [&](std::vector<Tile> ts, u64 at, u64 at_n, NodeP body, u64 nt = 0) {
            auto n       = over(std::move(ts), std::move(body), true);
            n->at        = at;
            n->at_n      = at_n;
            n->par_units = nt ? lit(nt) : Size{sched::Size_ctor::Auto, 0, 0};
            return n;
        };
        auto atom_k = [&](u64 k, size_t v) {
            auto n  = atom(v);
            n->atom = k;
            return n;
        };
        auto pack = [&](size_t v, size_t x, size_t y) {
            auto n = keep({v}, par_over({{x, lit(1)}, {y, lit(8)}}, 2, 1, atom_k(72, v)));
            n->mem = 1;
            n->lay = u64(1) << 21; // swizzle
            return n;
        };
        auto mma = [&](size_t v, size_t y, size_t z, u64 wn) {
            return par_over(
                {{1, lit(16)}, {y, lit(wn)}}, 2, 32,
                over({{z, lit(16)}}, over({{1, lit(16)}, {y, lit(16)}}, atom_k(69, v))));
        };
        auto carry_reg = [&](std::vector<size_t> vs, size_t axis) {
            auto n = carry(std::move(vs), axis);
            n->mem = 0;
            return n;
        };
        auto qrow = [&](size_t v) { return par_over({{1, lit(16)}}, 2, 32, atom_k(75, v)); };
        auto stream_body = block(pack(1, 3, 2), pack(2, 2, 4), carry_reg({3}, 3), carry_reg({4, 6}, 2),
                                 mma(3, 2, 3, 32), qrow(4), keep({5}, atom(5)), qrow(6), mma(7, 4, 2, 16));
        auto stream      = over({{2, lit(32)}}, std::move(stream_body));
        stream->depth    = lit(2);
        auto cta_body    = block(pack(0, 1, 3), carry_reg({4, 6}, 2), carry_reg({7}, 2), std::move(stream), atom(8));
        auto root        = block(lift({4, 6, 7}, 3, 2), par_over({{0, lit(1)}, {1, lit(32)}}, 1, 1, std::move(cta_body), 64));

        auto prog = lower(s, *root, {});
        // Verify quad-replicated register buffers (repl == 4) exist for mx/l carries.
        size_t repl4_bufs = 0;
        for (const auto& b : prog.bufs)
            if (b.repl == 4 && b.own > 0) ++repl4_bufs;
        CHECK(repl4_bufs >= 4);
        CHECK(replay(s, *root, {}) == 1);

        // 3. Rejection: `quad_reduce_4` outside a warp must be rejected.
        auto bad_body = block(pack(0, 1, 3), carry_reg({4, 6}, 2), carry_reg({7}, 2),
                              over({{2, lit(32)}}, block(pack(1, 3, 2), pack(2, 2, 4), carry_reg({3}, 3),
                                                         carry_reg({4, 6}, 2), mma(3, 2, 3, 32), atom_k(75, 4),
                                                         keep({5}, atom(5)), qrow(6), mma(7, 4, 2, 16))),
                              atom(8));
        auto bad_root = block(lift({4, 6, 7}, 3, 2), par_over({{0, lit(1)}, {1, lit(32)}}, 1, 1, std::move(bad_body), 64));
        CHECK_THROWS_AS(lower(s, *bad_root, {}), Violation);
    }
}

TEST_CASE("sched contracts: AtomSpec validation, mutation, custom target, and Lean-witness hazards") {
    auto par_over = [](std::vector<Tile> ts, u64 at, u64 at_n, NodeP body, u64 nt = 0) {
        auto n       = over(std::move(ts), std::move(body), true);
        n->at        = at;
        n->at_n      = at_n;
        n->par_units = nt ? lit(nt) : Size{sched::Size_ctor::Auto, 0, 0};
        return n;
    };
    auto atom_k = [](u64 k, size_t v) {
        auto n  = atom(v);
        n->atom = k;
        return n;
    };
    auto carry_mem = [](std::vector<size_t> vs, size_t axis, u64 mem) {
        auto n = carry(std::move(vs), axis);
        n->mem = mem;
        return n;
    };
    auto pack_smem = [&](size_t v, size_t x, size_t y, u64 copy_atom = 72, u64 at_n = 1, Int wy = 8) {
        auto n = keep({v}, par_over({{x, lit(1)}, {y, lit(wy)}}, 2, at_n, atom_k(copy_atom, v)));
        n->mem = 1;
        n->lay = u64(1) << 21;
        return n;
    };

    // 1. SM80 AtomSpec table invariants & unknown atom ID rejection.
    {
        const auto& sm80 = sm80_target();
        for (u64 id : {0u, 1u, 2u, 3u}) {
            REQUIRE(sm80.find_atom(id) != nullptr);
            CHECK(sm80.find_atom(id)->kind == AtomKind::Scalar);
            CHECK_FALSE(sm80.is_collective(id));
        }
        for (u64 id : {64u, 65u, 66u, 67u, 68u, 69u, 72u, 73u, 74u, 75u}) {
            REQUIRE(sm80.find_atom(id) != nullptr);
            CHECK(sm80.is_collective(id));
        }
        CHECK(sm80.find_atom(68)->out_frag.team_lanes() == 32);
        CHECK(sm80.find_atom(75)->out_frag.team_lanes() == 32);
        CHECK(sm80.find_atom(72)->is_async);
        CHECK_FALSE(sm80.find_atom(73)->is_async);
        CHECK(sm80.find_atom(70) == nullptr);
        CHECK(sm80.find_atom(999) == nullptr);

        Spec s{{16, 8, 16}, {input({0, 2}), input({2, 1}), compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2})}, {2}};
        auto bad_unknown = par_over({{0, lit(16)}, {1, lit(8)}}, 1, 1, atom_k(999, 2), 32);
        CHECK_THROWS_AS(lower(s, *bad_unknown, {}), Violation);
    }

    // 2. Single-attribute AtomSpec contract rejection matrix on GEMM (`mma_m16n8k16_ldm` & `fill_16`).
    {
        // C[32, 16] = A[32, 16] * B[16, 16] (2 warps of 16x16 per CTA, nt=64)
        Spec gemm{
            {32, 16, 16},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}),
            },
            {2},
        };
        auto make_gemm = [&](u64 mma_at_n, Int mma_m, Int mma_n, Int mma_k, bool stage_a, bool stage_b, u64 carry_m,
                             u64 fill_at_n = 1, Int fill_w = 8) {
            std::vector<NodeP> steps;
            if (stage_a) steps.push_back(pack_smem(0, 0, 2, 72, fill_at_n, fill_w));
            if (stage_b) steps.push_back(pack_smem(1, 2, 1, 72, fill_at_n, fill_w));
            steps.push_back(par_over(
                {{0, lit(16)}, {1, lit(16)}}, 2, mma_at_n,
                over({{0, lit(mma_m)}, {1, lit(mma_n)}}, over({{2, lit(mma_k)}}, atom_k(68, 2)))));
            NodeP body = std::make_unique<Node>();
            body->kind = sched::Sched_ctor::Block;
            body->kids.push_back(carry_mem({2}, 2, carry_m));
            NodeP kstep = std::make_unique<Node>();
            kstep->kind = sched::Sched_ctor::Block;
            kstep->kids = std::move(steps);
            body->kids.push_back(over({{2, lit(16)}}, std::move(kstep)));
            return par_over({{0, lit(32)}, {1, lit(16)}}, 1, 1, std::move(body), 64);
        };
        // Baseline valid schedule passes lower + verify + replay.
        auto ok = make_gemm(32, 16, 8, 16, true, true, 0);
        auto p  = lower(gemm, *ok, {});
        CHECK_NOTHROW(verify(p));
        CHECK(replay(gemm, *ok, {}) == 1);

        // Wrong execution view for MMA (lane=1 instead of warp=32).
        CHECK_THROWS_AS(lower(gemm, *make_gemm(1, 16, 8, 16, true, true, 0), {}), Violation);
        // Wrong execution view for fill_16 (warp=32 instead of lane=1).
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 8, 16, true, true, 0, 32, 8), {}), Violation);
        // Wrong copy tile width for fill_16 (4 instead of 8).
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 8, 16, true, true, 0, 1, 4), {}), Violation);
        // Wrong MMA tile shape (16x16x16 passed to mma_m16n8k16_ldm).
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 16, 16, true, true, 0), {}), Violation);
        // Unstaged Global operand A on RegOrShared contract.
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 8, 16, false, true, 0), {}), Violation);
        // Unstaged Global operand B on Shared contract.
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 8, 16, true, false, 0), {}), Violation);
        // Accumulator placed in SMEM instead of register fragment (`out_frag` contract).
        CHECK_THROWS_AS(lower(gemm, *make_gemm(32, 16, 8, 16, true, true, 1), {}), Violation);

        // Misaligned SMEM row width (N=12 not divisible by 8) rejected by `fill_16` / `ldm`.
        Spec misalign{
            {16, 12, 16},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}),
            },
            {2},
        };
        auto bad_align = par_over({{0, lit(16)}, {1, lit(12)}}, 1, 1, pack_smem(1, 2, 1, 72, 1, 8), 32);
        CHECK_THROWS_AS(lower(misalign, *bad_align, {}), Violation);

        // Table mutation test: mutating `mma_m16n8k16_ldm` tile shape in TargetSpec rejects the valid schedule.
        TargetSpec mutated = sm80_target();
        for (auto& a : mutated.atoms)
            if (a.id == 68) a.tile_shape = {16, 16, 16};
        CHECK_THROWS_AS(lower(gemm, *ok, {}, {}, 8, false, mutated), Violation);
    }

    // 3. Table mutation test on `quad_reduce_4`: mutating `reduce_group` from 4 -> 2 diverges from Spec reference.
    {
        // S[32, 16] = A[32, 16] * B[16, 16], M[32] = sum_j S[i, j], Y[32, 16] = S[i, j] + M[i]
        Spec s{
            {32, 16, 16},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0), // 2: S
                compute({0}, 0, {{2, {ax(0), ax(1)}}}, {1}, 0),                         // 3: M = sum_j S
                compute({0, 1}, 2, {{2, {ax(0), ax(1)}}, {3, {ax(0)}}}),                // 4: Y = S + M
            },
            {4},
        };
        auto body = block(
            pack_smem(0, 0, 2), pack_smem(1, 2, 1), carry_mem({2}, 2, 0), carry_mem({3}, 1, 0),
            par_over({{0, lit(16)}, {1, lit(16)}}, 2, 32, over({{2, lit(16)}}, atom_k(69, 2))),
            par_over({{0, lit(16)}}, 2, 32, atom_k(75, 3)), atom(4));
        auto root = par_over({{0, lit(32)}}, 1, 1, std::move(body), 64);
        auto prog = lower(s, *root, {});
        CHECK_NOTHROW(verify(prog));
        std::vector<std::vector<double>> vals(s.vals.size());
        vals[0].assign(32 * 16, 1.0);
        vals[1].assign(16 * 16, 1.0);
        // Each S[i,j] = 16, M[i] = 16 * 16 = 256, so Y[i,j] = 272.
        auto good_out = run(s, prog, vals)[4];
        for (double x : good_out)
            CHECK(x == doctest::Approx(272.0));

        // Mutate `quad_reduce_4` reduce_group = 2 (half-quad): Machine disagrees with independent Spec ground truth!
        TargetSpec bad_reduce = sm80_target();
        for (auto& a : bad_reduce.atoms)
            if (a.id == 75) a.reduce_group = 2;
        auto bad_out = run(s, prog, vals, bad_reduce)[4];
        CHECK(bad_out[0] == doctest::Approx(144.0));
        CHECK(bad_out[0] != doctest::Approx(good_out[0]));
    }

    // 4. Custom non-SM80 TargetSpec (64-lane wavefront) executes end-to-end with zero edits to lower/machine.
    {
        TargetSpec wave64;
        wave64.name            = "wave64";
        wave64.cta_level       = 10;
        wave64.thread_level    = 20;
        wave64.warp_size       = 64;
        wave64.max_cta_threads = 512;
        wave64.reg_mem         = 0;
        wave64.shared_mem      = 1;

        const FragLayout w64_mma{{{8, 1}, {16, 2}}, 1}; // 8 * 8 = 64 lanes
        const FragLayout w64_row{{{8, 1}}, 8};          // 8 rows * 8-way repl = 64 lanes
        REQUIRE(w64_mma.team_lanes() == 64);
        REQUIRE(w64_row.team_lanes() == 64);

        using P = OperandContract::Placement;
        wave64.atoms = {
            {0, "scalar", AtomKind::Scalar, 0, 0, {}, {}, {}, 0, {1, 1}, false},
            {100, "mma_w64_16x16x16", AtomKind::Mma, 20, 64, {16, 16, 16}, w64_mma,
             {{P::Any, {}, 1, 1}, {P::Any, {}, 1, 1}}, 0, {1, 1}, false},
            {101, "oct_reduce_8", AtomKind::CollectiveReduce, 20, 64, {}, w64_row, {{P::Reg, w64_mma, 1, 1}}, 8,
             {16, 2}, false},
        };

        // S[32, 16] = A[32, 16] * B[16, 16], M[32] = sum_j S[i, j], Y[32, 16] = S[i, j] + M[i] (2 wavefronts, nt=128).
        Spec s{
            {32, 16, 16},
            {
                input({0, 2}),
                input({2, 1}),
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0), // 2: S
                compute({0}, 0, {{2, {ax(0), ax(1)}}}, {1}, 0),                         // 3: M
                compute({0, 1}, 2, {{2, {ax(0), ax(1)}}, {3, {ax(0)}}}),                // 4: Y = S + M
            },
            {4},
        };
        auto body = block(
            carry_mem({2}, 2, 0), carry_mem({3}, 1, 0),
            par_over({{0, lit(16)}, {1, lit(16)}}, 20, 64, over({{2, lit(16)}}, atom_k(100, 2))),
            par_over({{0, lit(16)}}, 20, 64, atom_k(101, 3)), atom(4));
        auto root = par_over({{0, lit(32)}}, 10, 1, std::move(body), 128);

        auto prog = lower(s, *root, {}, {}, 8, false, wave64);
        CHECK(declared_nt(prog, wave64) == 128);
        CHECK_NOTHROW(verify(prog, wave64));
        std::vector<std::vector<double>> vals(s.vals.size());
        vals[0].resize(32 * 16);
        vals[1].resize(16 * 16);
        for (size_t i = 0; i != 32; ++i)
            for (size_t k = 0; k != 16; ++k)
                vals[0][i * 16 + k] = double((i + 1) * (k + 1));
        for (size_t k = 0; k != 16; ++k)
            for (size_t j = 0; j != 16; ++j)
                vals[1][k * 16 + j] = double(j + 1);
        auto out = run(s, prog, vals, wave64)[4];
        // Reference: S[i,j] = (i+1)*(j+1)*136, M[i] = (i+1)*136*136 = (i+1)*18496
        for (size_t i = 0; i != 32; ++i)
            for (size_t j = 0; j != 16; ++j)
                CHECK(out[i * 16 + j] == doctest::Approx(double(i + 1) * (double(j + 1) * 136.0 + 18496.0)));

        // Exceeding `wave64.max_cta_threads` (512) must be rejected.
        auto too_big = par_over({{0, lit(32)}}, 10, 1, atom_k(0, 4), 513);
        CHECK_THROWS_AS(lower(s, *too_big, {}, {}, 8, false, wave64), Violation);
    }

    // 5. Lean-witness adversarial hazards: adjacent CTA `3*b+i` collision, intra-CTA global race, and `cp.async` visibility.
    {
        auto ex_c   = [](Int c) { return std::make_shared<ExNode>(ExNode{ExK::Const, c, {}, {}}); };
        auto ex_v   = [](size_t i) { return std::make_shared<ExNode>(ExNode{ExK::Var, Int(i), {}, {}}); };
        auto ex_add = [](Ex a, Ex b) { return std::make_shared<ExNode>(ExNode{ExK::Add, 0, std::move(a), std::move(b)}); };
        auto ex_mul = [](Ex a, Int c) { return std::make_shared<ExNode>(ExNode{ExK::Mul, c, std::move(a), {}}); };
        auto sc_ld  = [](size_t buf, Ex idx) {
            auto s = std::make_shared<ScNode>();
            s->k = ScK::Load; s->buf = buf; s->idx = std::move(idx);
            return s;
        };
        auto st_store = [](size_t buf, Ex idx, Sc val) {
            Stmt s; s.k = StK::Store; s.buf = buf; s.idx = std::move(idx); s.val = std::move(val);
            return s;
        };

        // 5a. Adjacent CTA `stride*b + i` write witness: stride=3 collides at cell 3; stride=4 is disjoint.
        auto make_cta_stride = [&](Int stride) {
            Prog p;
            p.vars = 2;
            p.bufs = {{8, 0}, {8, 1}};
            Stmt thr;
            thr.k = StK::For; thr.var = 1; thr.lo = ex_c(0); thr.hi = ex_c(4); thr.at = 2; thr.at_n = 1;
            auto idx = ex_add(ex_mul(ex_v(0), stride), ex_v(1));
            thr.body = {st_store(1, idx, sc_ld(0, idx))};
            Stmt cta;
            cta.k = StK::For; cta.var = 0; cta.lo = ex_c(0); cta.hi = ex_c(2);
            cta.par = true; cta.at = 1; cta.at_n = 1; cta.nt = 4;
            cta.body = {std::move(thr)};
            p.body   = {std::move(cta)};
            return p;
        };
        Spec s8{{8}, {input({0}), compute({0}, 0, {{0, {ax(0)}}})}, {1}};
        std::vector<std::vector<double>> vals8{{1, 2, 3, 4, 5, 6, 7, 8}, {}};
        CHECK_NOTHROW(verify(make_cta_stride(4)));
        CHECK_NOTHROW(run(s8, make_cta_stride(4), vals8));
        CHECK_THROWS_AS(verify(make_cta_stride(3)), Violation);
        CHECK_THROWS_AS(run(s8, make_cta_stride(3), vals8), Violation);

        // 5b. Intra-CTA global WAW race: 4 threads write global cell 0 without barrier.
        {
            Prog p;
            p.vars = 2;
            p.bufs = {{4, 0}, {4, 1}};
            Stmt thr;
            thr.k = StK::For; thr.var = 1; thr.lo = ex_c(0); thr.hi = ex_c(4); thr.at = 2; thr.at_n = 1;
            thr.body = {st_store(1, ex_c(0), sc_ld(0, ex_v(1)))};
            Stmt cta;
            cta.k = StK::For; cta.var = 0; cta.lo = ex_c(0); cta.hi = ex_c(1);
            cta.par = true; cta.at = 1; cta.at_n = 1; cta.nt = 4;
            cta.body = {std::move(thr)};
            p.body   = {std::move(cta)};
            Spec s4{{4}, {input({0}), compute({0}, 0, {{0, {ax(0)}}})}, {1}};
            std::vector<std::vector<double>> vals4{{1, 2, 3, 4}, {}};
            CHECK_THROWS_AS(verify(p), Violation);
            CHECK_THROWS_AS(run(s4, p, vals4), Violation);
        }

        // 5c. `cp.async` (`72`, is_async=true) vs `fill_16_simt` (`73`, is_async=false):
        //     missing wait/barrier on same-thread read AND premature overwrite are caught for 72,
        //     while explicit Sync makes 72 pass and synchronous 73 allows same-thread read without barrier.
        auto make_async_prog = [&](u64 copy_atom, bool insert_sync, bool overwrite_instead_of_read) {
            Prog p;
            // Each thread moves one whole 16-byte window of 8 elements, as the emitted `cp.async` does.
            p.vars = 3;
            p.bufs = {{32, 0}, {32, 1}, {32, std::nullopt}}; // 0=in, 1=out, 2=smem
            auto cell = [&] { return ex_add(ex_mul(ex_v(1), 8), ex_v(2)); };
            auto row  = [&](Stmt st) {
                Stmt f;
                f.k    = StK::For;
                f.var  = 2;
                f.lo   = ex_c(0);
                f.hi   = ex_c(8);
                f.body = {std::move(st)};
                return f;
            };
            Stmt cp_atom;
            cp_atom.k    = StK::Atom;
            cp_atom.at   = copy_atom;
            cp_atom.body = {row(st_store(2, cell(), sc_ld(0, cell())))};
            Stmt fill_loop;
            fill_loop.k       = StK::For;
            fill_loop.var     = 1;
            fill_loop.lo      = ex_c(0);
            fill_loop.hi      = ex_c(4);
            fill_loop.at      = 2;
            fill_loop.at_n    = 1;
            fill_loop.no_sync = true;
            fill_loop.body    = {std::move(cp_atom)};

            Stmt use_loop;
            use_loop.k       = StK::For;
            use_loop.var     = 1;
            use_loop.lo      = ex_c(0);
            use_loop.hi      = ex_c(4);
            use_loop.at      = 2;
            use_loop.at_n    = 1;
            use_loop.no_sync = true;
            use_loop.body    = {row(overwrite_instead_of_read ? st_store(2, cell(), sc_ld(0, cell()))
                                                              : st_store(1, cell(), sc_ld(2, cell())))};

            Stmt cta;
            cta.k = StK::For; cta.var = 0; cta.lo = ex_c(0); cta.hi = ex_c(1);
            cta.par = true; cta.at = 1; cta.at_n = 1; cta.nt = 4;
            cta.allocs = {2};
            cta.body.push_back(std::move(fill_loop));
            if (insert_sync) {
                Stmt sy; sy.k = StK::Sync;
                cta.body.push_back(std::move(sy));
            }
            cta.body.push_back(std::move(use_loop));
            p.body = {std::move(cta)};
            return p;
        };
        Spec s4{{32}, {input({0}), compute({0}, 0, {{0, {ax(0)}}})}, {1}};
        std::vector<std::vector<double>> vals4{{}, {}};
        for (int i = 0; i != 32; ++i)
            vals4[0].push_back(10.0 * (i + 1));

        // Async 72 without wait/sync: same-thread read caught!
        CHECK_THROWS_AS(verify(make_async_prog(72, false, false)), Violation);
        CHECK_THROWS_AS(run(s4, make_async_prog(72, false, false), vals4), Violation);
        // Async 72 without wait/sync: premature overwrite caught!
        CHECK_THROWS_AS(verify(make_async_prog(72, false, true)), Violation);
        CHECK_THROWS_AS(run(s4, make_async_prog(72, false, true), vals4), Violation);
        // Async 72 WITH Sync: passes with exact values!
        CHECK_NOTHROW(verify(make_async_prog(72, true, false)));
        auto sync_out = run(s4, make_async_prog(72, true, false), vals4)[1];
        CHECK(sync_out == vals4[0]);
        // A body that moves a single element per call is not what one 16-byte transfer does.
        {
            auto narrow = make_async_prog(72, true, false);
            auto& atom  = narrow.body[0].body[0].body[0];
            REQUIRE(atom.k == StK::Atom);
            atom.body[0].hi = ex_c(1);
            CHECK_THROWS_AS(verify(narrow), Violation);
        }
        // Synchronous 73 without barrier: same-thread read is immediately visible and passes!
        CHECK_NOTHROW(verify(make_async_prog(73, false, false)));
        auto simt_out = run(s4, make_async_prog(73, false, false), vals4)[1];
        CHECK(simt_out == vals4[0]);
    }
}

TEST_CASE("sched lift: SoftmaxInplacePlan single source of truth") {
    LiftRule fa_rule{{4, 6, 7}, LiftLaw::OnlineSoftmax};
    LiftRule wf_rule{{4, 6, 7}, LiftLaw::Welford};
    LiftRule short_rule{{4, 6}, LiftLaw::OnlineSoftmax};

    // Active: `o` (7) is outer-only carry, `l` (6) is re-carried inside scope with outer carry below.
    {
        auto p = analyze_softmax_inplace(
            &fa_rule, 4, [](size_t v) { return v == 4 || v == 6; },
            [](size_t v, bool inner) { return (v == 6 && inner) || (v == 7 && !inner); });
        CHECK(p.active);
        CHECK(p.max_v == 4);
        CHECK(p.sum_v == 6);
        CHECK(p.acc_v == 7);
        CHECK(p.sum_in_scope);
    }
    // Active: `l` (6) also outer-only carry (no inner `l` carry).
    {
        auto p = analyze_softmax_inplace(
            &fa_rule, 4, [](size_t v) { return v == 4; },
            [](size_t v, bool inner) { return !inner && (v == 6 || v == 7); });
        CHECK(p.active);
        CHECK_FALSE(p.sum_in_scope);
    }
    // Inactive: 2-accumulator mode (`o` re-carried in inner scope).
    {
        auto p = analyze_softmax_inplace(
            &fa_rule, 4, [](size_t v) { return v == 4 || v == 6 || v == 7; }, [](size_t, bool) { return true; });
        CHECK_FALSE(p.active);
    }
    // Inactive: wrong law, wrong lead value, too few values, or missing outer carry.
    CHECK_FALSE(analyze_softmax_inplace(&wf_rule, 4, [](size_t) { return false; }, [](size_t, bool) { return true; }).active);
    CHECK_FALSE(analyze_softmax_inplace(&short_rule, 4, [](size_t) { return false; }, [](size_t, bool) { return true; }).active);
    CHECK_FALSE(analyze_softmax_inplace(&fa_rule, 6, [](size_t) { return false; }, [](size_t, bool) { return true; }).active);
    CHECK_FALSE(analyze_softmax_inplace(&fa_rule, 4, [](size_t) { return false; }, [](size_t, bool) { return false; }).active);
}

TEST_CASE("sched P0 regressions: multi-tile lane carry striping and non-divisible halo edge flush") {
    auto par_over = [](std::vector<Tile> ts, u64 at, u64 at_n, NodeP body, u64 nt = 0) {
        auto n       = over(std::move(ts), std::move(body), true);
        n->at        = at;
        n->at_n      = at_n;
        n->par_units = nt ? lit(nt) : Size{sched::Size_ctor::Auto, 0, 0};
        return n;
    };
    auto carry_reg = [](std::vector<size_t> vs, size_t axis) {
        auto n = carry(std::move(vs), axis);
        n->mem = 0;
        return n;
    };

    // 1. P0-1 & P0-2: Multi-tile per-thread lane-dealt register carry (`8x8x16 = 1024` tiles across 128 and 64 threads).
    {
        // y[8, 8, 16] = sum_{cm in 0..8} d[8, 8, 8] * w[16, 8]
        Spec s{
            {8, 8, 8, 16}, // 0:oh, 1:ow, 2:cm, 3:co
            {
                input({0, 1, 2}),                                                                  // 0: d
                input({3, 2}),                                                                     // 1: w
                compute({0, 1, 3}, 1, {{0, {ax(0), ax(1), ax(2)}}, {1, {ax(3), ax(2)}}}, {2}, 0), // 2: y
            },
            {2},
        };
        auto pw_tile = par_over({{0, lit(1)}, {1, lit(1)}, {3, lit(1)}}, 2, 1,
                                block(carry_reg({2}, 2), over({{2, lit(4)}}, atom(2))));
        auto step_cm = over({{2, lit(4)}}, std::move(pw_tile));
        auto root    = par_over({{0, lit(8)}, {1, lit(8)}, {3, lit(16)}}, 1, 1,
                                block(carry_reg({2}, 2), std::move(step_cm)));
        auto prog = lower(s, *root, {});
        CHECK(required_nt(prog) == 0);
        CHECK_NOTHROW(verify(prog, sm80_target(), 128));
        CHECK_NOTHROW(verify(prog, sm80_target(), 64));
        CHECK_THROWS_AS(verify(prog, sm80_target(), 100), Violation);
        CHECK(replay(s, *root, {}) == 1);
    }

    // 2. P0-3: Non-divisible PW->DW halo (`20x20`, tile 16 -> edge tile 4) keeps register flush `For.lo` free of `Max`.
    {
        // e[h, w, cm] = sum_ci x[h, w, ci] * w1[cm, ci], y[oh, ow, cm] = sum_{kh,kw} e[oh+kh-1, ow+kw-1, cm] * dw[kh, kw, cm]
        Spec s{
            {20, 20, 4, 4, 3, 3, 20, 20}, // 0:h, 1:w, 2:ci, 3:cm, 4:kh, 5:kw, 6:oh, 7:ow
            {
                input({0, 1, 2}),                                                                    // 0: x
                input({3, 2}),                                                                       // 1: w1
                compute({0, 1, 3}, 1, {{0, {ax(0), ax(1), ax(2)}}, {1, {ax(3), ax(2)}}}, {2}, 0),   // 2: e
                input({4, 5, 3}),                                                                    // 3: dw
                compute({6, 7, 3}, 1,
                        {{2, {Cut{{{6, 1}, {4, 1}}, 0, 1}, Cut{{{7, 1}, {5, 1}}, 0, 1}, ax(3)}, {1, 1, 0}, true},
                         {3, {ax(4), ax(5), ax(3)}}},
                        {4, 5}, 0), // 4: y
            },
            {4},
        };
        auto pw_tile = par_over({{0, lit(1)}, {1, lit(1)}, {3, lit(1)}}, 2, 1,
                                block(carry_reg({2}, 2), over({{2, lit(4)}}, atom(2))));
        auto keep_e = keep({2}, std::move(pw_tile));
        keep_e->mem = 1;
        auto dw_tile = par_over({{6, lit(1)}, {7, lit(1)}, {3, lit(1)}}, 2, 1,
                                block(carry_reg({4}, 4), over({{4, lit(1)}, {5, lit(1)}}, atom(4))));
        auto root = par_over({{6, lit(16)}, {7, lit(16)}, {3, lit(4)}}, 1, 1,
                             block(std::move(keep_e), std::move(dw_tile)));
        auto prog = lower(s, *root, {});
        CHECK_NOTHROW(verify(prog, sm80_target(), 128));
        CHECK(replay(s, *root, {}) == 1);
    }
}

TEST_CASE("sched P1 regressions: SMEM lifetime reuse, capacity limits, and keep-reg placement") {
    auto par_over = [](std::vector<Tile> ts, u64 at, u64 at_n, NodeP body, u64 nt = 0) {
        auto n       = over(std::move(ts), std::move(body), true);
        n->at        = at;
        n->at_n      = at_n;
        n->par_units = nt ? lit(nt) : Size{sched::Size_ctor::Auto, 0, 0};
        return n;
    };
    auto keep_mem = [](std::vector<size_t> vs, u64 mem, NodeP body) {
        auto n = keep(std::move(vs), std::move(body));
        n->mem = mem;
        return n;
    };
    auto carry_mem = [](std::vector<size_t> vs, u64 mem, size_t axis) {
        auto n = carry(std::move(vs), axis);
        n->mem = mem;
        return n;
    };

    // 1. P1-1: Matmul->Softmax SMEM reuse merges `s`+`p` (in-place elementwise handoff) and `mx`+`l` (disjoint).
    {
        // a[32,16], b[16,128], s[32,128], mx[32], p[32,128], l[32], y[32,128]
        Spec s{
            {32, 128, 16}, // 0:m, 1:n, 2:k
            {
                input({0, 2}),                                                                  // 0: a
                input({2, 1}),                                                                  // 1: b
                compute({0, 1}, 1, {{0, {ax(0), ax(2)}}, {1, {ax(2), ax(1)}}}, {2}, 0),         // 2: s
                compute({0}, 0, {{2, {ax(0), ax(1)}}}, {1}, 1),                                 // 3: mx
                compute({0, 1}, 5, {{2, {ax(0), ax(1)}}, {3, {ax(0)}}}),                        // 4: p = exp_sub(s, mx)
                compute({0}, 0, {{4, {ax(0), ax(1)}}}, {1}, 0),                                 // 5: l
                compute({0, 1}, 4, {{4, {ax(0), ax(1)}}, {5, {ax(0)}}}),                        // 6: y = div(p, l)
            },
            {6},
        };
        auto cells = [&](NodeP body) { return par_over({{0, lit(1)}, {1, lit(1)}}, 2, 1, std::move(body)); };
        auto rows  = [&](NodeP body) { return par_over({{0, lit(1)}}, 2, 1, std::move(body)); };
        auto dot   = cells(block(carry_mem({2}, 0, 2), over({{2, lit(1)}}, atom(2))));
        auto rmax  = rows(block(carry_mem({3}, 0, 1), over({{1, lit(1)}}, atom(3))));
        auto expo  = cells(atom(4));
        auto rsum  = rows(block(carry_mem({5}, 0, 1), over({{1, lit(1)}}, atom(5))));
        auto divy  = cells(atom(6));
        auto root  = par_over({{0, lit(32)}}, 1, 1,
                              block(keep_mem({2}, 1, std::move(dot)), keep_mem({3}, 1, std::move(rmax)),
                                    keep_mem({4}, 1, std::move(expo)), keep_mem({5}, 1, std::move(rsum)),
                                    std::move(divy)),
                              128);
        auto prog = lower(s, *root, {});
        // Without reuse: 4096*4 + 32*4 + 4096*4 + 32*4 = 33024 B. With reuse: 4096*4 + 32*4 = 16512 B!
        CHECK(peak_smem_bytes(prog, sm80_target()) == 16512);
        CHECK_NOTHROW(verify(prog, sm80_target(), 128));
        CHECK(replay(s, *root, {}) == 1);
    }

    // 2. P1-2: Compile-time SMEM limit rejection when packed SMEM exceeds target capacity.
    {
        Spec s{
            {256, 256},
            {
                input({0, 1}),
                compute({0, 1}, 0, {{0, {ax(0), ax(1)}}}),
                compute({0, 1}, 0, {{1, {ax(0), ax(1)}}}),
            },
            {2},
        };
        auto fill = par_over({{0, lit(1)}, {1, lit(1)}}, 2, 1, atom(1));
        auto out  = par_over({{0, lit(1)}, {1, lit(1)}}, 2, 1, atom(2));
        // 256 * 256 * 4 = 262144 B > sm80 166912 B limit.
        auto root = par_over({{0, lit(256)}, {1, lit(256)}}, 1, 1,
                             block(keep_mem({1}, 1, std::move(fill)), std::move(out)), 128);
        auto prog = lower(s, *root, {});
        CHECK(peak_smem_bytes(prog, sm80_target()) == 262144);
        std::string what;
        try {
            verify(prog, sm80_target(), 128);
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("bytes of shared memory") != std::string::npos);
    }

    // 3. P1-4: `keep v reg` at CTA scope without thread/fragment ownership is rejected (never silently downgraded to SMEM).
    {
        Spec s{
            {16, 16},
            {
                input({0, 1}),
                compute({0, 1}, 0, {{0, {ax(0), ax(1)}}}),
                compute({0, 1}, 0, {{1, {ax(0), ax(1)}}}),
            },
            {2},
        };
        auto root = par_over({{0, lit(16)}, {1, lit(16)}}, 1, 1,
                             block(keep_mem({1}, 0, atom(1)), atom(2)), 128);
        std::string what;
        try {
            (void)lower(s, *root, {});
        } catch (const Violation& v) { what = v.what; }
        CHECK(what.find("requests registers (`reg`) at CTA scope") != std::string::npos);
    }
}
