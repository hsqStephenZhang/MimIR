#include <algorithm>
#include <expected>
#include <format>
#include <numeric>

#include <mim/axm.h>
#include <mim/check.h>
#include <mim/def.h>
#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/nom.h>
#include <mim/variant.h>

#include <mim/plug/btensor/btensor.h>
#include <mim/plug/buffer/buffer.h>
#include <mim/plug/core/core.h>
#include <mim/plug/mem/mem.h>

#include "mim/plug/tensor/phase/lower_to_mem.h"
#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor::phase {

namespace {

const Inj* ctor_of(const Def* def) {
    if (auto name = def->isa<Name>()) return name->op()->isa<Inj>();
    return nullptr;
}

using Row = LowerToMem::ScopePlan::Row;

void decode_row(const Def* e, const Def* vals, size_t s, u64 scale, Row& row) {
    auto inj = ctor_of(e);
    if (!inj) {
        row.linear = false;
        return;
    }
    auto i = inj->index();
    auto v = inj->value();
    if (i == AffE_ctor::Dim) {
        if (auto l = Lit::isa(v))
            row.terms.emplace_back(*l, scale);
        else
            row.linear = false;
    } else if (i == AffE_ctor::Lit) {
        row.lit += Lit::isa(v).value_or(0) * scale;
    } else if (i == AffE_ctor::Sym) {
        auto k   = Lit::isa(v);
        auto val = k && *k < s ? Lit::isa(elem(vals, s, *k)) : std::nullopt;
        if (val)
            row.lit += *val * scale;
        else
            row.linear = false;
    } else if (i == AffE_ctor::Add) {
        auto [a, b] = v->projs<2>();
        decode_row(a, vals, s, scale, row);
        decode_row(b, vals, s, scale, row);
    } else if (i == AffE_ctor::Mul) {
        auto [a, b] = v->projs<2>();
        auto k      = ctor_of(b);
        auto c      = k && k->index() == AffK_ctor::Num ? Lit::isa(k->value()) : std::nullopt;
        if (c)
            decode_row(a, vals, s, scale * *c, row);
        else
            row.linear = false;
    } else {
        row.linear = false;
    }
}

/// The rows of the `tensor.Aff` @p aff from @p rn loops to rank @p r.
fe::Vector<Row> rows_of(const Def* aff, const Def* Rn, u64 r) {
    auto res   = fe::Vector<Row>(r, Row{.linear = false});
    auto canon = aff_canon(aff, Rn, Rn->world().lit_nat(r));
    auto name  = canon ? canon->isa<Name>() : nullptr;
    auto body  = name ? name->op() : canon;
    if (!body || body->num_projs() != 3) return res;
    auto [s, vals, rows] = body->projs<3>();
    auto ns = Lit::isa(s);
    if (!ns) return res;
    for (u64 j = 0; j != r; ++j) {
        res[j] = Row{};
        decode_row(elem(rows, r, j), vals, *ns, 1, res[j]);
    }
    return res;
}

/// The loop with coefficient 1 of the largest extent in @p row, which the row follows; any other term is a window.
std::optional<u64> lead(const Row& row, std::span<const u64> ext) {
    if (!row.linear) return {};
    std::optional<u64> best;
    for (auto [l, c] : row.terms)
        if (c == 1 && l < ext.size() && (!best || ext[l] > ext[*best])) best = l;
    return best;
}

/// Whether @p row is loop @p l as it is.
bool unit_row(const Row& row, u64 l) {
    return row.linear && row.lit == 0 && row.terms.size() == 1 && row.terms[0] == std::pair<u64, u64>{l, 1};
}

struct Uf {
    fe::Vector<size_t> up;
    size_t find(size_t x) {
        while (up[x] != x)
            x = up[x] = up[up[x]];
        return x;
    }
    void unite(size_t a, size_t b) { up[find(a)] = find(b); }
};

} // namespace

std::optional<std::string> LowerToMem::scope_check(const ScopePlan& plan) {
    auto n = plan.nodes.size();
    for (size_t k = 0; k != n; ++k) {
        const auto& v = plan.nodes[k];
        for (auto col : {false, true}) {
            auto ties = 0;
            for (u64 d = 0; d != v.rn; ++d)
                ties += v.tie[d] && v.col[d] == col;
            if (ties > 1) return std::format("node {} ties two loops to the {} axis", k, col ? "inner" : "outer");
        }
        auto tied     = std::ranges::count_if(v.tie, [](bool t) { return t; });
        auto gathered = false;
        for (u64 d = v.ro; d != v.rn; ++d)
            gathered |= v.tie[d] && !v.col[d];
        if (gathered && !v.readers.empty())
            return std::format("node {} is read in a tile before it gathers over the others", k);
        for (auto [j, i] : v.readers)
            if (v.inner && plan.nodes[j].slot != v.slot)
                return std::format("node {} reads the tile of node {} in a later pass over the inner axis", j, k);
        auto across = false;
        for (u64 d = v.ro; d != v.rn; ++d)
            across |= v.tie[d] && v.col[d];
        for (auto [j, i] : v.readers)
            if (across && plan.nodes[j].slot <= v.slot)
                return std::format("node {} reads node {} before it gathers over the inner tiles", j, k);
        if (v.temp) {
            if (v.readers.empty()) return std::format("node {} writes a temporary that no node reads", k);
            for (u64 d = 0; d != v.rn; ++d)
                if (v.tie[d] && !(v.col[d] && d >= v.ro))
                    return std::format("node {} writes a temporary but ties loop {}", k, d);
            if (std::ranges::none_of(v.axial, [&](bool a) { return a; }))
                return std::format("node {} writes a temporary without a coordinate along the axis", k);
            for (u64 d = v.ro; d != v.rn; ++d)
                if (v.axial[d]) return std::format("node {} would reduce its temporary over the axis in every tile", k);
        } else if (tied == 0) {
            return std::format("node {} writes a result in every tile", k);
        } else {
            // An untied output loop along an axis needs a reduction loop tied to it to split what each tile adds.
            auto splits = [&](bool col) {
                for (u64 d = v.ro; d != v.rn; ++d)
                    if (v.tie[d] && v.col[d] == col) return true;
                return false;
            };
            if (std::ranges::none_of(std::views::iota(u64(0), v.rn), [&](u64 d) { return v.tie[d] && !v.col[d]; }))
                return std::format("node {} writes its result in every tile of the axis", k);
            for (u64 e = 0; e != v.ro; ++e)
                if (auto d = v.loops[e]; (v.axial[d] || v.col[d]) && !v.tie[d] && !splits(v.col[d]))
                    return std::format("node {} writes coordinate {} of its result in every tile of the axis", k, e);
        }
        // A box that moves with a loop off the axes is derived for one temporary, not through a chain of them.
        for (u64 d = v.ro; d != v.rn; ++d) {
            if (!v.tie[d] || v.axial[d] || v.col[d]) continue;
            for (u64 i = 0; i != v.nis; ++i)
                if (auto j = v.in[i];
                    j && plan.nodes[*j].temp
                    && std::ranges::any_of(plan.nodes[*j].in, [](auto x) { return x.has_value(); })
                    && std::ranges::any_of(v.rows[i], [&](const Row& row) { return lead(row, v.ext) == d; }))
                    return std::format(
                        "node {} reads a chain of temporaries through loop {}, which does not run along an axis", k, d);
        }
        // Lean ties any loop; the prototype ties one off the axes only as a reduction loop within the axis's tiles.
        for (u64 d = 0; d != v.rn; ++d)
            if (v.tie[d] && !v.axial[d] && !v.col[d] && (d < v.ro || v.ext[d] > plan.extent))
                return std::format("node {} ties loop {}, which does not run along an axis", k, d);
        for (u64 d = v.ro + 1; d < v.rn; ++d)
            if (v.tie[d] && !v.reassoc) return std::format("node {} cuts reduction loop {} without a merge", k, d);
        if (std::ranges::count_if(v.axial, [](bool a) { return a; }) > 1)
            return std::format("node {} runs two loops along the axis", k);
        if (std::ranges::count_if(v.col, [](bool a) { return a; }) > 1)
            return std::format("node {} runs two loops along the inner axis", k);
        for (auto [j, i] : v.readers) {
            if (plan.pos[j] <= plan.pos[k]) return std::format("node {} reads node {} before it runs", j, k);
            const auto& r = plan.nodes[j];
            for (u64 e = 0; e != v.ro; ++e) {
                if (v.inner && v.col[v.loops[e]]) {
                    auto l = lead(r.rows[i][e], r.ext);
                    if (!l || !r.col[*l] || !(r.tie[*l] || (r.temp && r.inner)) || !unit_row(r.rows[i][e], *l))
                        return std::format("node {} reads coordinate {} of node {} outside its inner tile", j, e, k);
                }
                if (!v.axial[v.loops[e]]) continue;
                auto l = lead(r.rows[i][e], r.ext);
                if (!l || !r.axial[*l])
                    return std::format("node {} reads coordinate {} of node {} away from the axis", j, e, k);
                if (!v.temp && (!r.tie[*l] || !unit_row(r.rows[i][e], *l)))
                    return std::format("node {} reads coordinate {} of the result of node {} outside its tile", j, e,
                                       k);
            }
        }
    }
    return {};
}

static bool reaches_def(const Def* def, const Def* target, DefMap<bool>& memo) {
    if (def == target) return true;
    if (def->isa_mut()) return false;
    if (auto i = memo.find(def); i != memo.end()) return i->second;
    memo[def] = false;
    auto res  = std::ranges::any_of(def->ops(), [&](const Def* op) { return op && reaches_def(op, target, memo); });
    return memo[def] = res;
}

// A node runs within a loop over the inner axis if it holds a tile of it or is tied to it.
static bool in_pass(const LowerToMem::ScopePlan::Node& v) {
    if (v.inner) return true;
    for (size_t d = 0; d != v.tie.size(); ++d)
        if (v.tie[d] && v.col[d]) return true;
    return false;
}

// `-X tensor:scope-lean=1` logs each plan as a term of Lean's `Sched.Scope`, for the differential check against it.
static std::optional<std::string> lean_term(const LowerToMem::ScopePlan& plan, u64 ts) {
    auto n     = plan.nodes.size();
    auto cols  = plan.extent1 != 0;
    auto glob  = DefMap<size_t>();
    auto temp  = fe::Vector<std::optional<size_t>>(n);
    auto temps = std::string();
    for (size_t k = 0, b = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        if (!v.temp) continue;
        auto shape = std::string();
        for (u64 e = 0; e != v.ro; ++e)
            shape += std::format("{}{}", e ? ", " : "", v.ext[v.loops[e]]);
        temps += std::format("{}⟨[{}], some {}⟩", b ? ", " : "", shape, v.inner ? 1 : 0);
        temp[k] = b++;
    }
    auto port = [&](const Def* x, std::optional<size_t> j) {
        if (j && temp[*j]) return std::format(".temp {}", *temp[*j]);
        auto key     = j ? static_cast<const Def*>(plan.nodes[*j].app) : x;
        auto [it, _] = glob.emplace(key, glob.size());
        return std::format(".global {}", it->second);
    };
    auto nodes = std::string();
    for (size_t k = 0; k != n; ++k) {
        auto& v  = plan.nodes[k];
        auto xs  = v.app->arg()->proj(2, 0)->projs(v.nis);
        auto ext = std::string(), tie = std::string(), reads = std::string(), wperm = std::string();
        auto perm = false;
        for (u64 d = 0; d != v.rn; ++d) {
            ext += std::format("{}{}", d ? ", " : "", v.ext[d]);
            auto t = !v.tie[d] ? std::string("none")
                   : v.col[d]  ? std::string("some (1, 1, 0)")
                               : std::string("some (0, 1, 0)");
            tie += std::format("{}{}", d ? ", " : "", t);
        }
        for (u64 e = 0; e != v.ro; ++e) {
            wperm += std::format("{}{}", e ? ", " : "", v.loops[e]);
            perm |= v.loops[e] != e;
        }
        for (u64 i = 0; i != v.nis; ++i) {
            auto rows = std::string();
            for (size_t r = 0; r != v.rows[i].size(); ++r) {
                auto& row = v.rows[i][r];
                if (!row.linear) return {};
                auto a = std::format(".lit {}", row.lit);
                for (auto [l, c] : row.terms)
                    a = std::format(".add ({}) ({})",
                                    c == 1 ? std::format(".dim {}", l) : std::format(".mul (.dim {}) {}", l, c), a);
                rows += std::format("{}{}", r ? ", " : "", a);
            }
            reads += std::format("{}⟨{}, [{}]⟩", i ? ", " : "", port(xs[i], v.in[i]), rows);
        }
        auto out = port(v.app, k);
        nodes += std::format("{}{{ name := \"n{}\", ext := [{}], ro := {}, tie := [{}], reads := [{}], out := {}, "
                             "wperm := [{}], reassoc := {} }}",
                             k ? ", " : "", k, ext, v.ro, tie, reads, out, perm ? wperm : std::string(),
                             v.reassoc ? "true" : "false");
    }
    auto seq = fe::Vector<size_t>(n);
    for (size_t k = 0; k != n; ++k)
        seq[plan.pos[k]] = k;
    auto ops = [](std::span<const size_t> ks) {
        auto r = std::string();
        for (auto k : ks)
            r += std::format("{}.op {}", r.empty() ? "" : ", ", k);
        return r;
    };
    auto body = std::string();
    if (!cols) {
        body = ops(seq);
    } else {
        u64 last = 0;
        for (auto& v : plan.nodes)
            last = std::max(last, v.slot);
        for (u64 s = 0; s <= last; ++s) {
            auto pass = fe::Vector<size_t>(), after = fe::Vector<size_t>();
            for (auto k : seq)
                if (plan.nodes[k].slot == s) (in_pass(plan.nodes[k]) ? pass : after).emplace_back(k);
            if (!pass.empty()) body += std::format("{}.loop 1 [{}]", body.empty() ? "" : ", ", ops(pass));
            if (!after.empty()) body += std::format("{}{}", body.empty() ? "" : ", ", ops(after));
        }
    }
    auto axes = std::format("({}, {})", plan.extent, ts);
    if (cols) axes += std::format(", ({}, {})", plan.extent1, plan.ts1);
    return std::format("{{ axes := [{}], temps := [{}], nodes := [{}], body := [.loop 0 [{}]] }}", axes, temps, nodes,
                       body);
}

const DefSet& LowerToMem::scope_body() {
    if (scope_body_) return *scope_body_;
    auto& seen = scope_body_.emplace();
    auto lam   = curr_mut<Lam>();
    auto stack = DefVec();
    if (lam && lam->is_set()) stack.emplace_back(lam->body());
    while (!stack.empty()) {
        auto d = stack.back();
        stack.pop_back();
        if (!d || !seen.emplace(d).second) continue;
        if (auto l = d->isa_mut<Lam>(); d->isa_mut() && !(l && !Pi::isa_cn(l->type()) && l->is_set() && l->is_open()))
            continue;
        for (auto op : d->ops())
            stack.emplace_back(op);
    }
    return *scope_body_;
}

bool LowerToMem::reads_tensor(const Def* def) const {
    auto seen  = DefSet();
    auto stack = DefVec{def};
    while (!stack.empty()) {
        auto d = stack.back();
        stack.pop_back();
        if (!d || !seen.emplace(d).second) continue;
        if (d->type() && is_tensor_type(d->type())) return true;
        for (auto op : d->ops())
            stack.emplace_back(op);
    }
    return false;
}

std::expected<LowerToMem::ScopePlan, std::string> LowerToMem::plan_scope(const App* app, bool siblings, DefSet skip) {
    auto& w   = new_world();
    auto& drv = w.driver();
    // A node of a scope: a map-reduce that the interpreter runs over boxes.
    auto facts = [&](const Def* def) -> std::optional<ScopePlan::Node> {
        auto a = Axm::isa<tensor::map_reduce_post>(def);
        if (!a || claimed_.contains(a)) return {};
        auto old_mr = map_red(a->callee()->as<App>());
        auto ranks  = old_mr.ranks();
        // The interpreter indexes a node's output loops, which a scalar has none of.
        if (!ranks || ranks->nps != 0 || ranks->ro == 0) return {};
        // Planning rewrites the callee, which must not lower a tensor that its closures read.
        if (reads_tensor(a->callee())) return {};
        auto c  = rewrite(a->callee())->as<App>();
        auto mr = map_red(c);
        if (!Check::test_alpha(mr.To, mr.Tp)) return {};
        auto rn  = ranks->nloops();
        auto ext = lit_projs(mr.Sr, rn);
        auto so  = lit_projs(mr.So, ranks->ro);
        if (!ext || !so) return {};
        auto loops = out_loops(btensor::MapRedPost::of(c).map_out, mr.Rn, mr.Ro);
        if (!loops) return {};
        auto node
            = ScopePlan::Node{.app = a, .nis = ranks->nis, .ro = ranks->ro, .rn = rn, .ext = *ext, .loops = *loops};
        node.plain = is_identity_post(old_mr.post);
        if (pe_cpu_plan(c, &node.cpu, true) == w.lit_tt())
            node.contraction = true;
        else if (!pe_generic_plan(c, &node.gen))
            return {};
        auto maps = node.contraction ? node.cpu.maps : node.gen.maps;
        for (u64 i = 0; i != ranks->nis; ++i) {
            auto r = Lit::isa(mr.Ris->proj(ranks->nis, i));
            if (!r) return {};
            node.rows.emplace_back(rows_of(maps->proj(ranks->nis, i), mr.Rn, *r));
        }
        node.reassoc = !node.contraction && node.gen.merge != nullptr;
        return node;
    };

    // A map-reduce that the body of this Lam does not reach runs in another Lam, a sibling branch, or another function.
    auto local = [&](const App* a) {
        auto lam = curr_mut();
        for (auto var : a->free_vars())
            if (auto b = var->binder(); lam && b != lam && !b->nests(lam)) return false;
        return a == app || !lam || scope_body().contains(a);
    };

    // The map-reduces around `app`: its producers, and the other consumers of a producer, which then need not hold it.
    auto plan  = ScopePlan{};
    auto index = DefMap<size_t>();
    auto todo  = fe::Vector<const App*>{app};
    auto limit = drv.arg_nat("tensor", "scope-nodes").value_or(6);
    for (size_t q = 0; q != todo.size() && plan.nodes.size() < limit; ++q) {
        auto a = todo[q];
        if (index.contains(a) || skip.contains(a) || !local(a)) continue;
        auto node = facts(a);
        if (!node) {
            if (a == app) return std::unexpected("not a node");
            continue;
        }
        index[a] = plan.nodes.size();
        plan.nodes.emplace_back(std::move(*node));
        for (auto x : a->arg()->proj(2, 0)->projs(plan.nodes.back().nis)) {
            if (auto p = Axm::isa<tensor::map_reduce_post>(x)) todo.emplace_back(p);
            if (auto rs = fe::lookup(readers_, x); rs && siblings)
                for (auto r : *rs)
                    todo.emplace_back(r);
        }
        if (auto cs = fe::lookup(consumers_, a))
            for (auto c : *cs)
                todo.emplace_back(c);
    }
    auto n = plan.nodes.size();
    if (n < 2) return std::unexpected("no other node");

    // A node of the scope must not reach another through a def outside it, which would run before the scope.
    {
        auto memo = DefMap<bool>();
        for (auto& v : plan.nodes)
            for (auto x : v.app->arg()->proj(2, 0)->projs(v.nis)) {
                if (index.contains(x)) continue;
                for (auto& u : plan.nodes) {
                    memo.clear();
                    if (reaches_def(x, u.app, memo))
                        return std::unexpected("a path between two of its nodes leaves the scope");
                }
            }
    }

    // Topological order: a node after the nodes it reads.
    {
        auto order = fe::Vector<size_t>();
        auto done  = fe::Vector<bool>(n, false);
        while (order.size() != n) {
            auto before = order.size();
            for (size_t k = 0; k != n; ++k) {
                if (done[k]) continue;
                auto ready = true;
                for (auto x : plan.nodes[k].app->arg()->proj(2, 0)->projs(plan.nodes[k].nis))
                    if (auto j = fe::lookup(index, x); j && !done[*j]) ready = false;
                if (ready) done[k] = true, order.emplace_back(k);
            }
            if (order.size() == before) return std::unexpected("a cycle");
        }
        auto nodes = fe::Vector<ScopePlan::Node>();
        auto again = DefMap<size_t>();
        for (auto k : order) {
            again[plan.nodes[k].app] = nodes.size();
            nodes.emplace_back(std::move(plan.nodes[k]));
        }
        plan.nodes = std::move(nodes);
        index      = std::move(again);
    }

    // Inputs within the scope, readers, and whether a node's result is needed outside.
    auto inside = DefMap<u64>();
    for (size_t k = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        auto xs = v.app->arg()->proj(2, 0)->projs(v.nis);
        v.in.assign(v.nis, std::nullopt);
        for (u64 i = 0; i != v.nis; ++i)
            if (auto j = fe::lookup(index, xs[i])) {
                // Size-1 axes collapse in types, so a slot may declare another shape than its producer writes.
                auto& p = plan.nodes[*j];
                if (map_red(p.app->callee()->as<App>()).So != map_red(v.app->callee()->as<App>()).Sis->proj(v.nis, i)
                    || v.rows[i].size() != p.ro)
                    return std::unexpected(std::format("node {} reads node {} in another shape", k, *j));
                v.in[i] = *j;
                plan.nodes[*j].readers.emplace_back(k, i);
                ++inside[xs[i]];
            }
    }
    for (auto& v : plan.nodes)
        v.temp = uses_[v.app] == inside[v.app] && !v.readers.empty();
    // A temporary has no buffer to stand for it, so the scope forms around one of its readers.
    if (auto j = fe::lookup(index, app); !j || plan.nodes[*j].temp)
        return std::unexpected("it is a temporary of the scope around its readers");

    // The loops that run along the axis: those that read one coordinate as the loops of other nodes write or read it.
    auto base = fe::Vector<size_t>(n + 1, 0);
    for (size_t k = 0; k != n; ++k)
        base[k + 1] = base[k] + plan.nodes[k].rn;
    auto uf = Uf{};
    uf.up.resize(base[n]);
    std::iota(uf.up.begin(), uf.up.end(), size_t(0));
    auto shared = DefMap<fe::Vector<std::pair<size_t, u64>>>();
    for (size_t k = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        auto xs = v.app->arg()->proj(2, 0)->projs(v.nis);
        for (u64 i = 0; i != v.nis; ++i) {
            auto& rows = v.rows[i];
            if (v.in[i]) {
                auto& p = plan.nodes[*v.in[i]];
                for (u64 e = 0; e != p.ro && e < rows.size(); ++e)
                    if (auto l = lead(rows[e], v.ext)) uf.unite(base[k] + *l, base[*v.in[i]] + p.loops[e]);
            } else {
                for (u64 e = 0; e != rows.size(); ++e)
                    if (auto l = lead(rows[e], v.ext); l && unit_row(rows[e], *l)) {
                        auto& seen = shared[xs[i]];
                        if (seen.size() <= e) seen.resize(e + 1, {n, 0});
                        if (seen[e].first == n)
                            seen[e] = {k, *l};
                        else
                            uf.unite(base[k] + *l, base[seen[e].first] + seen[e].second);
                    }
            }
        }
    }
    // The axis follows the first output loop of more than one iteration of the last result.
    size_t anchor = n;
    for (size_t k = n; k-- != 0;)
        if (!plan.nodes[k].temp) {
            anchor = k;
            break;
        }
    if (anchor == n) return std::unexpected("no result");
    auto& av              = plan.nodes[anchor];
    std::optional<u64> al = drv.arg_nat("tensor", "scope-axis");
    if (al && (*al >= av.rn || av.ext[*al] < 2)) al.reset();
    for (u64 d = 0; d != av.ro && !al; ++d)
        if (av.ext[d] > 1) al = d;
    if (!al) return std::unexpected("no axis");
    auto cls    = uf.find(base[anchor] + *al);
    plan.extent = av.ext[*al];
    for (size_t k = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        v.axial.assign(v.rn, false);
        v.tie.assign(v.rn, false);
        v.col.assign(v.rn, false);
        for (u64 d = 0; d != v.rn; ++d) {
            // A temporary read through a window is longer than the axis, and its readers ask for a box per tile.
            auto len   = v.ext[d] == plan.extent || (v.temp && d < v.ro && v.ext[d] > plan.extent);
            v.axial[d] = uf.find(base[k] + d) == cls && len;
            v.tie[d]   = v.axial[d] && !v.temp;
        }
    }
    // A temporary off the axis that reads nothing of the scope runs before it, once.
    auto before = skip.size();
    for (auto& v : plan.nodes)
        if (v.temp && std::ranges::none_of(v.in, [](auto j) { return j.has_value(); })
            && std::ranges::none_of(std::span(v.loops).first(v.ro), [&](u64 d) { return v.axial[d]; }))
            skip.emplace(v.app);
    if (skip.size() != before) return plan_scope(app, siblings, std::move(skip));

    // `-X tensor:scope-cols=<tile>` runs each node in a loop of its own over the tiles of a second loop of the result.
    if (auto ts1 = drv.arg_nat("tensor", "scope-cols")) {
        // `-X tensor:scope-inner-node=<k> -X tensor:scope-inner-loop=<d>` picks loop `d` of the `k`-th node.
        auto in_k = drv.arg_nat("tensor", "scope-inner-node").value_or(anchor);
        auto in_d = drv.arg_nat("tensor", "scope-inner-loop");
        if (in_k >= n) return std::unexpected("no such node for the inner axis");
        auto& iv = plan.nodes[in_k];
        std::optional<u64> bl;
        if (in_d && *in_d < iv.rn && iv.ext[*in_d] > 1 && uf.find(base[in_k] + *in_d) != cls) bl = in_d;
        for (u64 d = 0; d != iv.rn && !bl && !in_d; ++d)
            if (d != *al && iv.ext[d] > 1 && uf.find(base[in_k] + d) != cls) bl = d;
        if (!bl) return std::unexpected("no inner axis");
        auto cls1    = uf.find(base[in_k] + *bl);
        plan.extent1 = iv.ext[*bl];
        plan.ts1     = std::clamp<u64>(*ts1, 1, plan.extent1);
        for (size_t k = 0; k != n; ++k) {
            auto& v = plan.nodes[k];
            for (u64 d = 0; d != v.rn; ++d) {
                v.col[d] = !v.axial[d] && uf.find(base[k] + d) == cls1 && v.ext[d] == plan.extent1;
                if (v.col[d] && (!v.temp || d >= v.ro)) v.tie[d] = true;
            }
        }
    }

    // A node runs in the pass over the inner axis that writes a tile it reads, after those that complete its inputs.
    for (size_t k = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        for (u64 e = 0; e != v.ro; ++e)
            v.inner |= v.temp && v.col[v.loops[e]];
        auto pass = in_pass(v);
        for (auto j : v.in)
            if (j) v.slot = std::max(v.slot, plan.nodes[*j].slot + (pass && plan.nodes[*j].inner ? 0 : 1));
    }

    plan.pos.resize(n);
    std::iota(plan.pos.begin(), plan.pos.end(), size_t(0));
    // `-X tensor:scope-mutate` breaks a valid plan, for which scope_check must refuse it.
    auto mutate  = drv.arg_nat("tensor", "scope-mutate").value_or(0);
    auto mutated = false;
    for (auto& v : plan.nodes) {
        if (mutate == 2 && !v.temp)
            for (u64 d = v.rn; d-- != 0;)
                if (!v.axial[d]) {
                    std::ranges::fill(v.tie, false);
                    v.tie[d] = mutated = true;
                    break;
                }
        if (mutate == 3 && !v.temp && v.rn >= v.ro + 2 && !mutated) {
            v.axial.assign(v.rn, false);
            std::ranges::fill(v.tie, false);
            v.axial[v.ro + 1] = v.tie[v.ro + 1] = mutated = true;
            v.reassoc                                     = false;
        }
    }
    for (auto& v : plan.nodes)
        if (mutate == 4 && v.temp && v.rn > v.ro && !mutated) {
            v.temp = false;
            v.axial.assign(v.rn, false);
            v.tie.assign(v.rn, false);
            v.axial[v.ro] = v.tie[v.ro] = mutated = true;
        }
    for (auto& v : plan.nodes)
        for (auto [j, i] : v.readers)
            if (mutate == 5 && !mutated && !v.inner && std::ranges::any_of(v.col, [](bool c) { return c; }))
                plan.nodes[j].slot = v.slot, mutated = true;
    for (auto& v : plan.nodes)
        for (u64 d = v.ro; d != v.rn && mutate == 6 && !mutated && !v.temp; ++d)
            if (!v.tie[d] && v.ext[d] <= plan.extent && std::ranges::any_of(v.axial, [](bool x) { return x; }))
                v.tie[d] = mutated = true;
    if (mutate == 1) std::ranges::reverse(plan.pos), mutated = true;
    if (mutate && !mutated)
        log().i("mutation {} does not apply to the scope around {}", mutate, map_red(app->callee()->as<App>()).Sr);
    auto why = scope_check(plan);
    if (drv.arg_nat("tensor", "scope-lean").value_or(0)) {
        auto ts = std::clamp<u64>(drv.arg_nat("tensor", "scope-ts").value_or(plan.extent), 1, plan.extent);
        if (auto term = lean_term(plan, ts))
            log().i("LEAN {} {} ;; {}", mutate, *term, why ? *why : std::string("ok"));
        else
            log().i("LEAN-SKIP a row that is no sum of loops");
    }
    if (why) {
        if (mutated) app->blame("scope_check: {}", *why).bail();
        return std::unexpected(*why);
    }
    return plan;
}

const Def* LowerToMem::lower_scope(const App* app) {
    auto& w   = new_world();
    auto& drv = w.driver();
    if (!drv.arg_nat("tensor", "scope").value_or(0) || drv.is_loaded("gpu")) return nullptr;
    if (scope_tried_.contains(app)) return nullptr;

    auto plan = plan_scope(app, true);
    if (!plan) plan = plan_scope(app, false);
    if (!plan) {
        log().i("no scope around the map-reduce over {}: {}", map_red(app->callee()->as<App>()).Sr, plan.error());
        return scope_tried_.emplace(app), nullptr;
    }
    return emit_scope(app, tile_scope(app, std::move(*plan)));
}

LowerToMem::ScopePlan LowerToMem::tile_scope(const App* app, ScopePlan plan) {
    auto& drv = new_world().driver();
    auto n    = plan.nodes.size();
    // The tile: what the temporaries and the results read again hold per step along the axis fits the budget.
    if (auto ts = drv.arg_nat("tensor", "scope-ts")) {
        plan.ts = std::min<u64>(*ts, plan.extent);
    } else {
        u64 per = 0;
        for (auto& v : plan.nodes) {
            if (!v.temp && v.readers.empty()) continue;
            u64 elems = 1;
            for (u64 e = 0; e != v.ro; ++e)
                elems *= v.axial[v.loops[e]] ? 1 : v.ext[v.loops[e]];
            per += elems * std::max<u64>(elem_bytes(map_red(rewrite(v.app->callee())->as<App>()).To), 1);
        }
        // A contraction packs the operand that does not move along the axis again in every tile.
        u64 repack = 0;
        for (auto& v : plan.nodes) {
            if (!v.contraction) continue;
            auto mr = map_red(rewrite(v.app->callee())->as<App>());
            for (u64 i = 0; i != v.nis; ++i) {
                if (std::ranges::any_of(v.rows[i], [&](const Row& row) {
                        auto l = lead(row, v.ext);
                        return !l || v.axial[*l];
                    }))
                    continue;
                auto r     = Lit::isa(mr.Ris->proj(v.nis, i)).value_or(0);
                auto shape = lit_projs(mr.Sis->proj(v.nis, i), r);
                if (!shape) continue;
                u64 bytes = std::max<u64>(elem_bytes(mr.Tis->proj(v.nis, i)), 1);
                for (auto e : *shape)
                    bytes *= e;
                repack += bytes;
            }
        }
        auto budget = drv.arg_nat("tensor", "scope-budget").value_or(32768);
        auto least  = (repack + 4095) / 4096;
        plan.ts     = std::clamp<u64>(std::max(budget / std::max<u64>(per, 1), least), 1, plan.extent);
        // A tail tile runs every node again in another shape, which a slightly larger divisor of the extent avoids.
        for (auto t = plan.ts; t <= plan.ts + plan.ts / 2 && t <= plan.extent; ++t)
            if (plan.extent % t == 0) {
                plan.ts = t;
                break;
            }
    }
    log().i("scope of {} map-reduces around the one over {}, along an axis of {} in tiles of {}, inner {} in {}", n,
            map_red(app->callee()->as<App>()).Sr, plan.extent, plan.ts, plan.extent1, plan.ts1);
    for (size_t k = 0; k != n; ++k) {
        auto& v = plan.nodes[k];
        claimed_.emplace(v.app);
        log().i("  node {}: over {}, {}, ties {}{}", k, map_red(v.app->callee()->as<App>()).Sr,
                v.inner  ? "a temporary of the inner tile"
                : v.temp ? "a temporary"
                         : "a result",
                fe::Join(v.tie, ", "), plan.extent1 ? std::format(", pass {}", v.slot) : std::string());
    }
    return plan;
}

const Def* LowerToMem::emit_scope(const App* app, const ScopePlan& plan) {
    auto& w            = new_world();
    auto n             = plan.nodes.size();
    auto anchors_scope = fe::Restore(anchors_, {});
    auto bufs          = DefVec(n, nullptr);
    auto shapes        = DefVec(n, nullptr);
    auto types         = DefVec(n, nullptr);
    for (size_t k = 0; k != n; ++k) {
        auto mr   = map_red(rewrite(plan.nodes[k].app->callee())->as<App>());
        shapes[k] = mr.So;
        types[k]  = mr.To;
        if (!plan.nodes[k].temp) bufs[k] = buffer::op_alloc(mr.Ro, mr.So, mr.To, fresh_mem())->proj(2, 1);
    }

    auto members = DefVec(n), ops = DefVec(n), env = DefVec(n), bx = DefVec(n);
    for (size_t k = 0; k != n; ++k) {
        const auto& v = plan.nodes[k];
        auto c        = rewrite(v.app->callee())->as<App>();
        auto mr       = map_red(c);
        auto maps     = v.contraction ? v.cpu.maps : v.gen.maps;
        auto old_is   = v.app->arg()->proj(2, 0);
        auto xs = DefVec(v.nis), sis = DefVec(v.nis), prods = DefVec(v.nis), zero = DefVec(v.nis, w.lit_nat_0());
        for (u64 i = 0; i != v.nis; ++i) {
            auto r = mr.Ris->proj(v.nis, i), T = mr.Tis->proj(v.nis, i);
            if (v.in[i] && plan.nodes[*v.in[i]].temp) {
                // The slot's buffer is never read: the box the `Temp` of its producer holds is.
                auto shape = w.tuple(DefVec(*Lit::isa(r), [&](size_t) { return w.lit_nat(2); }));
                xs[i]      = w.bot(w.app(w.annex<buffer::Buf>(), {r, shape, T}));
                sis[i]     = shape;
                prods[i]   = w.app(w.app(w.annex<tensor::prod_env>(), {r, T}), w.lit_nat(*v.in[i]));
            } else if (v.in[i]) {
                xs[i]    = bufs[*v.in[i]];
                sis[i]   = shapes[*v.in[i]];
                prods[i] = w.app(w.annex<tensor::prod_plain>(), {r, T});
            } else {
                xs[i] = whole(old_is->proj(v.nis, i));
                if (floats(old_is->proj(v.nis, i))) anchors_.emplace_back(xs[i]);
                sis[i]   = mr.Sis->proj(v.nis, i);
                prods[i] = w.app(w.annex<tensor::prod_plain>(), {r, T});
            }
        }
        auto fuse  = w.tuple(zero);
        auto cheap = w.app(w.app(w.annex<tensor::stage_cheap>(), {mr.nis, mr.Rn, mr.Ris, mr.Tis}), {maps, fuse});
        const Def* tree_of;
        if (v.contraction) {
            auto& p = v.cpu;
            tree_of = w.app(w.app(w.annex<tensor::cpu_tree_at>(), {mr.Rn, mr.Ro}),
                            {w.lit_nat(p.bytes), p.a, p.dep, p.unit_b, p.step_b, p.per_b, p.lay_a, fuse, cheap});
        } else {
            auto& g = v.gen;
            tree_of = w.app(w.app(w.annex<tensor::generic_tree>(), {mr.nis, mr.Rn, mr.Ro}),
                            {g.red_unit, g.out_unit, g.wdim, g.rdim, g.lanes, g.bytes, g.outer, fuse, cheap});
        }
        auto [cTo, ins_ty] = mr.comb->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
        auto memcomb       = w.app(w.app(w.annex<btensor::lift_mem>(), {cTo, ins_ty, cTo}), mr.comb);
        auto post          = w.app(w.annex<btensor::id>(), mr.To);
        if (!v.plain) {
            auto [pTo, pexts_ty] = mr.post->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
            post                 = w.app(w.app(w.annex<btensor::lift_mem>(), {pTo, pexts_ty, mr.Tp}), mr.post);
        }
        auto inv = DefVec(v.ro);
        for (u64 e = 0; e != v.ro; ++e)
            inv[v.loops[e]] = w.lit_nat(e);
        // A result gathered over the tiles of a reduction loop takes its epilogue once all of them are in.
        const Def* m = w.annex<tensor::levels_member>();
        m            = w.app(m, {mr.nis, mr.To, mr.Ro, mr.Rn, mr.Tis, mr.Ris, w.tuple(sis)});
        m            = w.app(m, {mr.Sr, w.tuple(inv)});
        m            = w.app(m, {memcomb, mr.init});
        m            = w.app(m, {post, w.lit_bool(!v.plain)});
        auto take
            = w.app(w.app(w.annex<btensor::lift_mem>(), {mr.To, mr.To, mr.To}), w.app(w.annex<tensor::take>(), mr.To));
        auto merge
            = !v.contraction && v.gen.merge ? w.app(w.app(w.annex<tensor::levels_merge>(), mr.To), v.gen.merge) : take;
        m          = w.app(m, {merge, v.contraction ? w.lit_nat_0() : v.gen.lanes});
        m          = w.app(m, mr.map_out);
        m          = w.app(m, {maps, w.tuple(prods)});
        m          = w.app(m, tree_of);
        members[k] = w.app(m, w.tuple(xs));

        auto rn       = w.lit_nat(v.rn);
        auto tied     = DefVec(v.rn, [&](size_t d) { return w.lit_bool(v.tie[d]); });
        auto zeros    = DefVec(v.rn, [&](size_t) { return w.lit_nat_0(); });
        auto axis     = DefVec(v.rn, [&](size_t d) { return w.lit_nat(v.col[d] ? 1 : 0); });
        auto ones     = DefVec(v.rn, [&](size_t) { return w.lit_nat_1(); });
        auto readers  = DefVec(v.readers.size(), [&](size_t q) {
            return w.tuple({w.lit_nat(v.readers[q].first), w.lit_nat(v.readers[q].second)});
        });
        const Def* op = w.app(w.annex<tensor::scope_op>(), rn);
        auto along    = DefVec(v.rn, [&](size_t d) { return w.lit_bool(v.axial[d] || v.col[d]); });
        auto clamp    = DefVec(v.rn, [&](size_t d) {
            return w.lit_bool(v.tie[d] && !v.axial[d] && !v.col[d] && v.ext[d] != plan.extent);
        });
        op     = w.app(op, {w.tuple(tied), w.tuple(along), w.tuple(clamp), w.tuple(axis), w.tuple(ones), w.tuple(zeros),
                            w.lit_bool(v.temp)});
        op     = w.app(op, w.lit_nat(readers.size()));
        ops[k] = w.app(op, w.tuple(readers));
        if (v.temp) {
            env[k] = w.app(w.annex<tensor::scope_none>(), w.tuple());
            bx[k]  = w.app(w.annex<tensor::scope_box>(), {w.lit_nat_0(), w.tuple(), w.tuple()});
        } else {
            env[k] = w.app(w.annex<tensor::scope_result>(), {mr.Ro, mr.To, mr.So, bufs[k]});
            bx[k]  = w.app(w.annex<tensor::scope_box>(),
                           {mr.Ro, mr.So, w.tuple(DefVec(v.ro, [&](size_t) { return w.lit_ff(); }))});
        }
    }

    // Every node runs in each tile in turn, within the boxes of the temporaries of the nodes after it.
    auto seq = fe::Vector<size_t>(n);
    for (size_t k = 0; k != n; ++k)
        seq[plan.pos[k]] = k;
    auto cols   = plan.extent1 != 0;
    auto in_col = [&](size_t k) { return in_pass(plan.nodes[k]); };
    auto chain  = [&](std::span<const size_t> ks) {
        const Def* t = nullptr;
        for (auto k : ks | std::views::reverse) {
            auto at = w.app(w.annex<tensor::scope_at>(), w.lit_nat(k));
            t       = t ? w.app(w.annex<tensor::scope_seq>(), {at, t}) : at;
        }
        return t;
    };
    auto items = DefVec();
    if (!cols) {
        items.emplace_back(chain(seq));
    } else {
        u64 last = 0;
        for (auto& v : plan.nodes)
            last = std::max(last, v.slot);
        for (u64 s = 0; s <= last; ++s) {
            auto pass = fe::Vector<size_t>(), after = fe::Vector<size_t>();
            for (auto k : seq)
                if (plan.nodes[k].slot == s) (in_col(k) ? pass : after).emplace_back(k);
            if (!pass.empty()) {
                auto body = chain(pass);
                // The `Temp` of a reader encloses its producer's, which asks the reader for its box.
                for (auto k : pass)
                    if (plan.nodes[k].inner) body = w.app(w.annex<tensor::scope_temp>(), {w.lit_nat(k), body});
                items.emplace_back(w.app(w.annex<tensor::scope_loop>(), {w.lit_nat_1(), body}));
            }
            if (!after.empty()) items.emplace_back(chain(after));
        }
    }
    const Def* tree = nullptr;
    for (auto item : items | std::views::reverse)
        tree = tree ? w.app(w.annex<tensor::scope_seq>(), {item, tree}) : item;
    auto hold = w.driver().arg_nat("tensor", "scope-hold").value_or(1) != 0;
    for (size_t k = 0; k != n; ++k)
        if (plan.nodes[k].temp && !plan.nodes[k].inner)
            tree = w.app(hold ? w.annex<tensor::scope_held>() : w.annex<tensor::scope_temp>(), {w.lit_nat(k), tree});
    tree = w.app(w.annex<tensor::scope_loop>(), {w.lit_nat_0(), tree});
    for (size_t k = 0; k != n && hold; ++k)
        if (plan.nodes[k].temp && !plan.nodes[k].inner)
            tree = w.app(w.annex<tensor::scope_hold_at>(), {w.lit_nat(k), tree});

    auto K    = w.lit_nat(n);
    auto g    = w.app(w.app(w.annex<tensor::levels_group>(), K), w.tuple(members));
    auto axes = DefVec{w.tuple({w.lit_nat(plan.extent), w.lit_nat(plan.ts)})};
    if (cols) axes.emplace_back(w.tuple({w.lit_nat(plan.extent1), w.lit_nat(plan.ts1)}));
    auto m = w.app(w.annex<tensor::run_scope>(), {g, w.tuple(ops), w.lit_nat(axes.size()), w.tuple(axes), tree,
                                                  w.tuple(env), w.tuple(bx), anchored_mem()});
    for (size_t k = 0; k != n; ++k) {
        if (plan.nodes[k].temp) continue;
        auto mr    = map_red(rewrite(plan.nodes[k].app->callee())->as<App>());
        auto sync  = w.app(w.app(w.annex<buffer::sync>(), {mr.Ro, mr.So, mr.To}), {m, bufs[k]});
        auto a     = plan.nodes[k].app;
        scoped_[a] = sync->proj(2, 1);
    }
    return fe::lookup(scoped_, app) ? scoped_[app] : nullptr;
}

} // namespace mim::plug::tensor::phase
