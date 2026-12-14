#include <mim/nom.h>
#include <mim/variant.h>

#include "mim/plug/sched/ir.h"

namespace mim::plug::sched::ir {

namespace {

struct Fail {};

std::pair<nat_t, const Def*> ctor(const Def* d) {
    if (auto name = d->isa<Name>())
        if (auto inj = name->op()->isa<Inj>()) return {inj->index(), inj->value()};
    throw Fail{};
}

const Def* field(const Def* d, size_t n, size_t i) {
    if (auto name = d->isa<Name>()) return name->op()->proj(n, i);
    return d->proj(n, i);
}

u64 nat(const Def* d) {
    if (auto l = Lit::isa(d)) return *l;
    throw Fail{};
}

std::vector<const Def*> elems(const Def* list, u64 n) {
    std::vector<const Def*> res;
    if (n == 0) return res;
    auto data = field(list, 2, 1);
    for (u64 i = 0; i != n; ++i)
        res.push_back(n == 1 ? data : data->proj(n, i));
    return res;
}

std::vector<size_t> idxs(const Def* list, u64 n) {
    std::vector<size_t> res;
    for (auto e : elems(list, n))
        res.push_back(nat(e));
    return res;
}

std::optional<u64> opt(const Def* d) {
    auto [i, v] = ctor(d);
    if (i == 0) return std::nullopt;
    return nat(v);
}

Size size(const Def* d) {
    auto [i, v] = ctor(d);
    Size s{i};
    if (i == Size_ctor::Lit || i == Size_ctor::Hole) s.n = s.h = nat(v);
    if (i == Size_ctor::Mul) s.n = nat(v->proj(2, 0)), s.h = nat(v->proj(2, 1));
    return s;
}

Cut cut(const Def* d) {
    Cut c;
    auto n = nat(field(d, 4, 0));
    for (auto t : elems(field(d, 4, 1), n))
        c.terms.push_back({nat(field(t, 2, 0)), nat(field(t, 2, 1))});
    c.shift = nat(field(d, 4, 2));
    c.den   = std::max<u64>(1, nat(field(d, 4, 3)));
    return c;
}

std::vector<Cut> cuts(const Def* list, u64 n) {
    std::vector<Cut> res;
    for (auto e : elems(list, n))
        res.push_back(cut(e));
    return res;
}

NodeP node(const Def* d) {
    auto [k, v] = ctor(d);
    auto res    = std::make_unique<Node>();
    res->kind   = k;
    auto f      = [v](size_t n, size_t i) { return v->proj(n, i); };
    switch (k) {
        case Sched_ctor::Block: {
            for (auto s : elems(f(2, 1), nat(f(2, 0))))
                res->kids.push_back(node(s));
            break;
        }
        case Sched_ctor::Over: {
            auto [pk, pv] = ctor(f(4, 0));
            if (pk != Part_ctor::Tiles) throw Fail{};
            for (auto t : elems(pv->proj(2, 1), nat(pv->proj(2, 0)))) {
                if (ctor(field(t, 3, 2)).first != Dist_ctor::Block) throw Fail{};
                res->tiles.push_back({nat(field(t, 3, 0)), size(field(t, 3, 1))});
            }
            auto [mk, mv] = ctor(f(4, 1));
            res->par      = mk == Mode_ctor::Par;
            if (res->par) {
                auto view      = mv->proj(2, 0);
                res->at        = nat(field(view, 2, 0));
                res->at_n      = nat(field(view, 2, 1));
                res->par_units = size(mv->proj(2, 1));
            }
            auto [ok, ov] = ctor(f(4, 2));
            res->order    = ok;
            if (ok == Order_ctor::Swizzle) res->order_d = nat(ov->proj(2, 0)), res->group = size(ov->proj(2, 1));
            res->kids.push_back(node(f(4, 3)));
            break;
        }
        case Sched_ctor::Lift: {
            res->vs  = idxs(f(4, 1), nat(f(4, 0)));
            res->law = nat(f(4, 2));
            if (auto a = opt(f(4, 3))) res->axis = *a, res->has_axis = true;
            break;
        }
        case Sched_ctor::Split: {
            res->vs   = idxs(f(4, 1), nat(f(4, 0)));
            res->axis = nat(f(4, 2));
            res->u    = size(f(4, 3));
            break;
        }
        case Sched_ctor::Peel: {
            res->axis = nat(f(4, 0));
            res->cuts = cuts(f(4, 2), nat(f(4, 1)));
            res->kids.push_back(node(f(4, 3)));
            break;
        }
        case Sched_ctor::Keep: {
            res->vs  = idxs(f(7, 1), nat(f(7, 0)));
            res->mem = opt(f(7, 2));
            res->lay = opt(f(7, 3));
            res->pre = nat(f(7, 4)) != 0;
            res->kids.push_back(node(f(7, 5)));
            res->slide = opt(f(7, 6));
            break;
        }
        case Sched_ctor::Carry: {
            res->vs   = idxs(f(4, 1), nat(f(4, 0)));
            res->mem  = opt(f(4, 2));
            res->axis = nat(f(4, 3));
            break;
        }
        case Sched_ctor::Atom: {
            res->atom = nat(f(2, 0));
            res->vs   = {nat(f(2, 1))};
            break;
        }
        case Sched_ctor::Pipeline: {
            res->kind  = Sched_ctor::Over;
            res->depth = size(f(7, 2));
            res->roles = nat(f(7, 5));
            res->tiles.push_back({nat(f(7, 0)), size(f(7, 1))});
            auto block  = std::make_unique<Node>();
            block->kind = Sched_ctor::Block;
            for (auto s : elems(f(7, 4), nat(f(7, 3))))
                block->kids.push_back(node(s));
            res->kids.push_back(std::move(block));
            break;
        }
        case Sched_ctor::Either: {
            res->kids.push_back(node(f(2, 0)));
            res->kids.push_back(node(f(2, 1)));
            break;
        }
        default: break;
    }
    return res;
}

} // namespace

NodeP decode_sched(const Def* s, size_t, size_t) {
    if (!s->is_closed()) return nullptr;
    try {
        return node(s);
    } catch (Fail) { return nullptr; }
}

std::optional<Spec> decode_spec(const Def* d, size_t V, size_t X) {
    if (!d->is_closed()) return std::nullopt;
    try {
        Spec spec;
        for (auto e : elems(field(d, 4, 0), X))
            spec.ext.push_back(nat(e));
        for (auto e : elems(field(d, 4, 1), V)) {
            auto [k, v] = ctor(e);
            Val val;
            if (k == Val_ctor::Input) {
                val.dims = idxs(v->proj(2, 1), nat(v->proj(2, 0)));
            } else {
                val.input = false;
                val.dims  = idxs(v->proj(8, 1), nat(v->proj(8, 0)));
                if (k == Val_ctor::Call)
                    val.fn = v->proj(8, 2);
                else
                    val.op = nat(v->proj(8, 2));
                for (auto r : elems(v->proj(8, 4), nat(v->proj(8, 3)))) {
                    auto n = nat(field(r, 5, 1));
                    Access a{nat(field(r, 5, 0)), cuts(field(r, 5, 2), n), {}, nat(field(r, 5, 4)) != 0};
                    for (auto o : elems(field(r, 5, 3), n))
                        a.off.push_back(nat(o));
                    val.reads.push_back(std::move(a));
                }
                val.red  = idxs(v->proj(8, 6), nat(v->proj(8, 5)));
                val.comb = nat(v->proj(8, 7));
            }
            spec.vals.push_back(std::move(val));
        }
        spec.outs = idxs(field(d, 4, 3), nat(field(d, 4, 2)));
        return spec;
    } catch (Fail) { return std::nullopt; }
}

std::optional<std::vector<u64>> decode_nats(const Def* a, size_t n) {
    std::vector<u64> res;
    for (size_t i = 0; i != n; ++i)
        if (auto l = Lit::isa(n == 1 ? a : a->proj(n, i)))
            res.push_back(*l);
        else
            return std::nullopt;
    return res;
}

} // namespace mim::plug::sched::ir
