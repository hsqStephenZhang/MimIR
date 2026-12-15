#include <cmath>

#include <optional>
#include <random>

#include <doctest/doctest.h>

#include <mim/plug/sched/prog.h>
#include <mim/plug/sched/tile_port.h>

using namespace mim::plug::sched::ir;
namespace sched = mim::plug::sched;
using mim::nat_t;
using mim::u64;

namespace {

Size lit(u64 n) { return {sched::Size_ctor::Lit, n, n}; }
Cut ax(size_t d) { return {{{d, 1}}, 0, 1}; }

NodeP node(nat_t kind) {
    auto n  = std::make_unique<Node>();
    n->kind = kind;
    return n;
}

NodeP over(std::vector<Tile> tiles, NodeP body) {
    auto n   = node(sched::Sched_ctor::Over);
    n->tiles = std::move(tiles);
    n->kids.push_back(std::move(body));
    return n;
}

constexpr size_t M = 0, N = 1, K = 2;

// A `mr × nr` block of C stays in tiles over each `kc` panel of K, as `accept/amx/src/gemm.mim` schedules it.
NodeP gemm_sched(size_t c, u64 nc, u64 kc, u64 mc, u64 mr = 32, u64 nr = 32, u64 atom = 80) {
    auto a    = node(sched::Sched_ctor::Atom);
    a->vs     = {c};
    a->atom   = atom;
    auto car  = node(sched::Sched_ctor::Carry);
    car->vs   = {c};
    car->mem  = 0;
    car->axis = K;
    auto blk  = node(sched::Sched_ctor::Block);
    blk->kids.push_back(std::move(car));
    blk->kids.push_back(over({{K, lit(32)}}, over({{M, lit(16)}, {N, lit(16)}}, std::move(a))));
    auto micro = over({{M, lit(mr)}, {N, lit(nr)}}, std::move(blk));
    return over({{N, lit(nc)}}, over({{K, lit(kc)}}, over({{M, lit(mc)}}, std::move(micro))));
}

// The stores that add to a cell outside the atoms.
size_t accumulations(const std::vector<Stmt>& ss) {
    size_t n = 0;
    for (const auto& s : ss)
        if (s.k != StK::Atom) n += (s.k == StK::Store && s.acc) + accumulations(s.body);
    return n;
}

Val input(std::vector<size_t> dims) { return {true, std::move(dims), 0, {}, {}, 0}; }
Val compute(std::vector<size_t> dims, u64 op, std::vector<Access> reads, std::vector<size_t> red = {}) {
    return {false, std::move(dims), op, std::move(reads), std::move(red), 0};
}

// `c = op(a) · op(b)`, where a transposed operand is stored with its two axes swapped.
Spec gemm(u64 m, u64 n, u64 k, bool ta, bool tb) {
    auto a = ta ? std::vector<size_t>{K, M} : std::vector<size_t>{M, K};
    auto b = tb ? std::vector<size_t>{N, K} : std::vector<size_t>{K, N};
    return {{m, n, k},
            {input(a), input(b), compute({M, N}, 1, {{0, {ax(a[0]), ax(a[1])}}, {1, {ax(b[0]), ax(b[1])}}}, {K})},
            {2}};
}

std::vector<double> random(size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> d(-4, 4);
    std::vector<double> v(n);
    for (auto& x : v)
        x = d(g);
    return v;
}

// The value `v` at `x`, computing an elementwise product from its operands.
double at(const std::vector<std::vector<double>>& vals, const Spec& s, size_t v, std::array<size_t, 3> x) {
    if (!s.vals[v].input) {
        double r = 1;
        for (const auto& acc : s.vals[v].reads)
            r *= at(vals, s, acc.v, x);
        return r;
    }
    size_t i = 0;
    for (auto d : s.vals[v].dims)
        i = i * s.ext[d] + x[d];
    return vals[v][i];
}

/// Lowers `root` for `target`, runs it, and checks `c = a · b` exactly on small integers.
std::vector<PortNote> lower_and_check(const Spec& spec, Node& root, const TargetSpec& target) {
    auto padded = spec;
    pad_tile_tails(padded, root, target);
    auto notes = derive_tile_ports(padded, root, target);
    auto prog  = lower(padded, root, {}, {}, 1, true, target);
    check_tile_atoms(prog, target);
    std::vector<std::vector<double>> vals(spec.vals.size());
    for (size_t v = 0; v != spec.vals.size(); ++v)
        if (spec.vals[v].input) {
            size_t n = 1;
            for (auto d : spec.vals[v].dims)
                n *= spec.ext[d];
            vals[v] = random(n, unsigned(7 + v));
        }
    auto out          = run(padded, prog, vals, target);
    const auto& c     = out[padded.outs[0]];
    const auto& cv    = spec.vals[spec.outs[0]];
    const auto& reads = cv.reads;
    size_t wrong      = 0;
    for (size_t m = 0; m != spec.ext[M]; ++m)
        for (size_t n = 0; n != spec.ext[N]; ++n) {
            double want = 0;
            for (size_t k = 0; k != spec.ext[K]; ++k) {
                std::array<size_t, 3> x{m, n, k};
                want += at(vals, spec, reads[0].v, x) * at(vals, spec, reads[1].v, x);
            }
            wrong += c[m * spec.ext[N] + n] != want;
        }
    CHECK(wrong == 0);
    return notes;
}

} // namespace

TEST_CASE("tile-port: the B slot relation of tdpbf16ps") {
    auto target   = amx_target(1);
    const auto& b = target.find_atom(80)->tile_ports[1];
    CHECK(slot_coord(b, 0, 1) == std::array<Int, 3>{0, 0, 1});
    CHECK(slot_coord(b, 0, 2) == std::array<Int, 3>{0, 1, 0});
    CHECK(slot_coord(b, 1, 0) == std::array<Int, 3>{0, 0, 2});
    // Row-major B[32, 16]: the second element of a row is B[0, 1], the port needs B[1, 0].
    auto row_major = bind_tile(b, [](std::array<Int, 3> x) { return x[2] * 16 + x[1]; });
    REQUIRE_FALSE(row_major);
    CHECK(row_major.error().r == 0);
    CHECK(row_major.error().j == 1);
    auto pair = bind_tile(b, [](std::array<Int, 3> x) { return x[2] / 2 * 32 + 2 * x[1] + x[2] % 2; });
    REQUIRE(pair);
    CHECK(pair->stride == 32);
}

TEST_CASE("tile-port: NN, NT, TN and TT derive their packing") {
    auto target = amx_target(1);
    for (auto [ta, tb] : {std::pair{false, false}, {false, true}, {true, false}, {true, true}}) {
        CAPTURE(ta);
        CAPTURE(tb);
        auto spec  = gemm(64, 64, 128, ta, tb);
        auto root  = gemm_sched(2, 64, 64, 32);
        auto notes = lower_and_check(spec, *root, target);
        REQUIRE(notes.size() == 2);
        CHECK(notes[0].action == (ta ? "keep" : "direct"));
        CHECK(notes[1].action == "keep");
        // B does not depend on M: one copy per (N, K) panel, above the M loop.
        CHECK(notes[1].runs == 2);
        CHECK(notes[1].bytes == 64 * 64 * 2);
        if (ta) {
            // Each 16 × 32 tile of the copy of A is contiguous.
            CHECK(notes[0].lay == lay::pair(1, 16, 0, 32));
            CHECK(notes[0].bytes == 32 * 64 * 2);
        }
        CHECK(notes[1].lay == (tb ? lay::pair(0, 16, 1, 2) : lay::pair(1, 16, 0, 2)));
    }
}

TEST_CASE("tile-port: a fused producer writes B in the pair layout") {
    auto target = amx_target(1);
    // c = a · (w ⊙ s): the elementwise product is the only producer of B.
    Spec spec{{64, 64, 64},
              {input({M, K}), input({K, N}), input({K, N}),
               compute({K, N}, 1, {{1, {ax(K), ax(N)}}, {2, {ax(K), ax(N)}}}),
               compute({M, N}, 1, {{0, {ax(M), ax(K)}}, {3, {ax(K), ax(N)}}}, {K})},
              {4}};
    auto root  = gemm_sched(4, 64, 64, 32);
    auto notes = lower_and_check(spec, *root, target);
    REQUIRE(notes.size() == 2);
    CHECK(notes[1].action == "producer");
    CHECK(notes[1].lay == lay::pair(1, 16, 0, 2));
}

TEST_CASE("tile-port: the derivation follows the port, not the instruction's name") {
    auto target = amx_target(1);
    auto plain  = target;
    // A test target whose B port reads B[k, n] row by row: row-major B binds as it is.
    plain.atoms.back().tile_ports[1] = {32, 16, 2, {{false, 32, MmaAxis::K, 1}, {true, 16, MmaAxis::N, 1}}};
    auto renamed                     = plain;
    renamed.atoms.back().id          = 99;
    renamed.atoms.back().name        = "dot_rows";
    auto spec                        = gemm(64, 64, 64, false, false);
    auto paired                      = gemm_sched(2, 64, 64, 32);
    auto rows                        = gemm_sched(2, 64, 64, 32);
    auto rows99                      = gemm_sched(2, 64, 64, 32, 32, 32, 99);
    auto a                           = derive_tile_ports(spec, *paired, target);
    auto b                           = derive_tile_ports(spec, *rows, plain);
    auto c                           = derive_tile_ports(spec, *rows99, renamed);
    CHECK(a[1].action == "keep");
    CHECK(b[1].action == "direct");
    REQUIRE(c.size() == b.size());
    for (size_t i = 0; i != b.size(); ++i) {
        CHECK(c[i].action == b[i].action);
        CHECK(c[i].lay == b[i].lay);
    }
}

TEST_CASE("tile-port: the tile budget decides between resident and streamed operands") {
    auto spec = gemm(64, 64, 64, false, false);
    auto plan = [&](u64 tiles, u64 mr, u64 nr) {
        auto target      = amx_target(1);
        target.num_tiles = tiles;
        auto root        = gemm_sched(2, 64, 64, 32, mr, nr);
        derive_tile_ports(spec, *root, target);
        return check_tile_atoms(lower(spec, *root, {}, {}, 1, true, target), target);
    };
    auto p8 = plan(8, 32, 32);
    REQUIRE(!p8.empty());
    CHECK(p8[0].accs == 4);
    CHECK(p8[0].resident);
    auto p7 = plan(7, 32, 32);
    CHECK_FALSE(p7[0].resident);
    std::string why;
    try {
        plan(5, 32, 32);
    } catch (const Violation& v) { why = v.what; }
    CHECK(why.find("4 accumulator tiles with 2 A and 2 B tiles per K step need 8 tiles") != std::string::npos);
    CHECK(plan(5, 16, 32)[0].resident);
}

TEST_CASE("tile-port: tails are padded to whole tiles") {
    auto target = amx_target(1);
    for (auto [ta, tb] : {std::pair{false, false}, {true, true}}) {
        CAPTURE(ta);
        CAPTURE(tb);
        auto spec   = gemm(100, 72, 70, ta, tb);
        auto root   = gemm_sched(2, 64, 64, 64);
        auto padded = spec;
        auto pads   = pad_tile_tails(padded, *root, target);
        CHECK(pads.size() == 3);
        CHECK(padded.ext[M] == 128);
        CHECK(padded.ext[N] == 96);
        CHECK(padded.ext[K] == 96);
        auto again = gemm_sched(2, 64, 64, 64);
        auto notes = lower_and_check(spec, *again, target);
        // A zero-padded copy has to exist anyway, so both operands are written in the port layout by it.
        CHECK(notes[0].action == "producer");
        CHECK(notes[1].action == "producer");
    }
}

TEST_CASE("tile-port: a prepacked B is read as it is") {
    auto target = amx_target(1);
    auto lay    = lay::pair(0, 16, 1, 2);
    auto pre    = [&](size_t v) {
        auto n = node(sched::Sched_ctor::Keep);
        n->vs  = {v};
        n->mem = target.l2_mem;
        n->lay = lay;
        n->pre = true;
        n->kids.push_back(node(sched::Sched_ctor::Hole));
        return n;
    };
    // The packing kernel writes W[n, k] into the pair layout that the GEMM then reads.
    Spec pack{{64, 64, 128}, {input({N, K}), compute({N, K}, 0, {{0, {ax(N), ax(K)}}})}, {1}};
    auto pack_root = node(sched::Sched_ctor::Block);
    pack_root->kids.push_back(pre(1));
    auto copy = node(sched::Sched_ctor::Atom);
    copy->vs  = {1};
    pack_root->kids.push_back(std::move(copy));
    auto spec = gemm(64, 64, 128, false, true);
    auto root = node(sched::Sched_ctor::Block);
    root->kids.push_back(pre(1));
    root->kids.push_back(gemm_sched(2, 64, 64, 32));
    auto notes = derive_tile_ports(spec, *root, target);
    REQUIRE(notes.size() == 2);
    CHECK(notes[1].action == "prepacked");
    auto prog = lower(spec, *root, {}, {}, 1, true, target);
    check_tile_atoms(prog, target);
    for (const auto& b : prog.bufs)
        CHECK((b.param || b.cells <= 32 * 32));
    auto x = random(64 * 128, 7), w = random(64 * 128, 8);
    auto packed = run(pack, lower(pack, *pack_root, {}, {}, 1, true, target), {w, {}}, target)[1];
    CHECK(packed != w);
    auto c       = run(spec, prog, {x, packed}, target)[2];
    size_t wrong = 0;
    for (size_t m = 0; m != 64; ++m)
        for (size_t n = 0; n != 64; ++n) {
            double want = 0;
            for (size_t k = 0; k != 128; ++k)
                want += x[m * 128 + k] * w[n * 128 + k];
            wrong += c[m * 64 + n] != want;
        }
    CHECK(wrong == 0);
}

TEST_CASE("tile-port: a prepacked B blocked by the K panel its tiles reuse, and tiles seeded from a carry") {
    auto target = amx_target(1);
    auto pre    = [&](size_t v, std::optional<u64> lay) {
        auto n = node(sched::Sched_ctor::Keep);
        n->vs  = {v};
        n->mem = target.l2_mem;
        n->lay = lay;
        n->pre = true;
        n->kids.push_back(node(sched::Sched_ctor::Hole));
        return n;
    };
    Spec pack{{64, 64, 128}, {input({N, K}), compute({N, K}, 0, {{0, {ax(N), ax(K)}}})}, {1}};
    auto spec = gemm(64, 64, 128, false, true);
    auto a    = node(sched::Sched_ctor::Atom);
    a->vs     = {2};
    a->atom   = 80;
    auto reg  = node(sched::Sched_ctor::Carry);
    reg->vs   = {2};
    reg->mem  = 0;
    reg->axis = K;
    auto tile = node(sched::Sched_ctor::Block);
    tile->kids.push_back(std::move(reg));
    tile->kids.push_back(over({{K, lit(32)}}, over({{M, lit(16)}, {N, lit(16)}}, std::move(a))));
    auto near  = node(sched::Sched_ctor::Carry);
    near->vs   = {2};
    near->mem  = target.l2_mem;
    near->axis = K;
    auto blk   = node(sched::Sched_ctor::Block);
    blk->kids.push_back(std::move(near));
    blk->kids.push_back(over({{K, lit(64)}}, over({{M, lit(32)}, {N, lit(32)}}, std::move(tile))));
    auto root = node(sched::Sched_ctor::Block);
    root->kids.push_back(pre(1, std::nullopt));
    root->kids.push_back(over({{N, lit(64)}}, over({{M, lit(64)}}, std::move(blk))));
    auto notes = derive_tile_ports(spec, *root, target);
    REQUIRE(notes.size() == 2);
    CHECK(notes[1].action == "prepacked");
    CHECK(notes[1].lay == lay::pair(0, 16, 1, 2, 6));
    auto pack_root = node(sched::Sched_ctor::Block);
    pack_root->kids.push_back(pre(1, notes[1].lay));
    auto copy = node(sched::Sched_ctor::Atom);
    copy->vs  = {1};
    pack_root->kids.push_back(over({{N, lit(16)}}, std::move(copy)));
    auto prog = lower(spec, *root, {}, {}, 1, true, target);
    check_tile_atoms(prog, target);
    // The tiles start from the carry and overwrite it, so nothing is added cell by cell.
    CHECK(accumulations(prog.body) == 0);
    auto x = random(64 * 128, 9), w = random(64 * 128, 10);
    auto packed = run(pack, lower(pack, *pack_root, {}, {}, 1, true, target), {w, {}}, target)[1];
    // W[0, 64] starts the second K block, which follows the 64 rows of the first.
    CHECK(packed[64 * 64] == w[64]);
    auto c       = run(spec, prog, {x, packed}, target)[2];
    size_t wrong = 0;
    for (size_t m = 0; m != 64; ++m)
        for (size_t n = 0; n != 64; ++n) {
            double want = 0;
            for (size_t k = 0; k != 128; ++k)
                want += x[m * 128 + k] * w[n * 128 + k];
            wrong += c[m * 64 + n] != want;
        }
    CHECK(wrong == 0);
}

TEST_CASE("tile-port: a padded K adds nothing when both operands come from producers with a bias") {
    auto target = amx_target(1);
    // c = (x + a) · (y + b): neither producer is zero where K is padded, only its copy for the atom is.
    for (u64 k : {33, 63}) {
        Spec spec{{32, 32, k},
                  {input({M, K}), input({K, N}), input({M}), input({N}),
                   compute({M, K}, 2, {{0, {ax(M), ax(K)}}, {2, {ax(M)}}}),
                   compute({K, N}, 2, {{1, {ax(K), ax(N)}}, {3, {ax(N)}}}),
                   compute({M, N}, 1, {{4, {ax(M), ax(K)}}, {5, {ax(K), ax(N)}}}, {K})},
                  {6}};
        auto root = gemm_sched(6, 32, 64, 32);
        pad_tile_tails(spec, *root, target);
        derive_tile_ports(spec, *root, target);
        auto prog = lower(spec, *root, {}, {}, 1, true, target);
        check_tile_atoms(prog, target);
        auto x = random(32 * k, 11), y = random(32 * k, 12), a = random(32, 13), b = random(32, 14);
        auto c       = run(spec, prog, {x, y, a, b}, target).at(spec.outs[0]);
        size_t wrong = 0;
        for (size_t m = 0; m != 32; ++m)
            for (size_t n = 0; n != 32; ++n) {
                double want = 0;
                for (size_t h = 0; h != k; ++h)
                    want += (x[m * k + h] + a[m]) * (y[h * 32 + n] + b[n]);
                wrong += std::abs(c[m * 32 + n] - want) > 1e-9 * (1 + std::abs(want));
            }
        CHECK(wrong == 0);
    }
}
