#include "mim/plug/tensor/phase/lower_to_mem.h"

#include <charconv>

#include <format>
#include <ranges>

#include <fe/worklist.h>

#include <mim/axm.h>
#include <mim/check.h>
#include <mim/def.h>
#include <mim/driver.h>
#include <mim/lam.h>
#include <mim/nom.h>
#include <mim/plugin.h>
#include <mim/variant.h>

#include <mim/plug/affine/affine.h>
#include <mim/plug/btensor/btensor.h>
#include <mim/plug/buffer/buffer.h>
#include <mim/plug/core/core.h>
#include <mim/plug/cps/cps.h>
#include <mim/plug/mem/mem.h>

#include "mim/plug/tensor/phase/constraints.h"
#include "mim/plug/tensor/tensor.h"

namespace mim::plug::tensor::phase {

namespace {

/// Does `t` (recursively through immutable sigmas) contain a Pi?
bool contains_pi(const Def* t) {
    if (t->isa<Pi>()) return true;
    if (auto sig = t->isa_imm<Sigma>())
        for (auto op : sig->ops())
            if (contains_pi(op)) return true;
    return false;
}

/// Peels nested `Pack`s off `d`; returns the innermost body iff `d` is a constant splat — every axis a
/// `Pack` (so `d` is uniform, not e.g. a `Tuple` of distinct rows), bottoming out in a closed scalar
/// (index-independent, non-array). So `‹784, 1024; 1e-3›` yields the scalar `1e-3`, while an index-dependent
/// pack `‹i; f i›` or a genuine literal `((1, 2), (3, 4))` yields `nullptr`.
const Def* splat_scalar(const Def* d) {
    if (!d->isa<Pack>()) return nullptr;
    while (auto pack = d->isa<Pack>())
        d = pack->body();
    return (d->is_closed() && !d->type()->isa<Arr>()) ? d : nullptr;
}

/// Is `app` a tensor op whose lowering consumes a LowerToMem::fresh_mem?
bool wants_fresh_mem(const App* app) {
    return Axm::isa<tensor::generate>(app) || Axm::isa<tensor::broadcast>(app) || Axm::isa<tensor::map_reduce_post>(app)
        || Axm::isa<tensor::pad>(app) || Axm::isa<tensor::concat>(app) || Axm::isa<tensor::gather>(app)
        || Axm::isa<tensor::scatter>(app) || Axm::isa<tensor::set>(app) || Axm::isa<tensor::from_array>(app)
        || Axm::isa<tensor::scalar>(app) || Axm::isa<tensor::splat>(app) || Axm::isa<tensor::scan>(app);
}

void validate_array_literal(const App* app) {
    auto [r, s, T] = TensorType::decode(app->type()->as<Nom>());
    auto rank      = Lit::isa<u64>(r);
    if (!rank) app->blame("from_array requires a static shape").bail();
    for (auto extent : s->projs(*rank))
        if (!Lit::isa<u64>(extent)) app->blame("from_array requires a static shape").bail();
    auto wl = fe::BFSWorklist<DefSet>();
    wl.push(app->arg());
    while (!wl.empty()) {
        auto d = wl.pop();
        if (d->isa<Lit>()) continue;
        if (d->isa<Tuple>())
            wl.push(d->ops());
        else if (auto pack = d->isa<Pack>(); pack && Lit::isa<u64>(pack->arity()))
            wl.push(pack->body());
        else
            app->blame("from_array requires a static array literal").bail();
    }
}

} // namespace

bool LowerToMem::is_tensor_type(const Def* t) const {
    if (auto nom = t->isa<Nom>()) return nom->key() == tensor_key_;
    return false;
}

bool LowerToMem::mentions_tensor(const Def* type) const {
    auto wl = fe::BFSWorklist<DefSet>();
    wl.push(type);
    while (!wl.empty()) {
        auto t = wl.pop();
        if (is_tensor_type(t)) return true;
        if (t->isa<Sigma>() || t->isa<Variant>())
            wl.push(t->ops());
        else if (auto arr = t->isa<Arr>())
            wl.push(arr->body());
        else if (auto pi = t->isa<Pi>())
            wl.push(pi->ops());
        else if (auto nom = t->isa<Nom>())
            wl.push(nom->op());
    }
    return false;
}

bool LowerToMem::is_tensor_fn(Lam* lam) const { return mentions_tensor(lam->type()); }

void LowerToMem::validate() {
    auto wl = fe::BFSWorklist<DefSet>();
    wl.push(old_world().externals().muts());
    while (!wl.empty()) {
        auto d = wl.pop();
        if (d->isa<Axm>()) continue;
        if (is_tensor_type(d)) {
            tensors_seen_      = true;
            auto [r, shape, T] = TensorType::decode(d->as<Nom>());
            if (!Lit::isa<u64>(r)) d->blame("cannot bufferize: non-literal tensor rank").bail();
            auto rank = *Lit::isa<u64>(r);
            for (u64 i = 0; i != rank; ++i) {
                auto extent = shape->proj(rank, i);
                if (Lit::isa<u64>(extent) == 0)
                    d->blame("cannot bufferize: zero-extent tensors are not supported").bail();
            }
            if (T->isa<Arr>() || mentions_tensor(T))
                d->blame("cannot bufferize: tensor with aggregate tensor element type").bail();
        } else if ((d->isa<Nom>() || d->isa<Variant>()) && mentions_tensor(d)) {
            d->blame("cannot bufferize: unsupported tensor aggregate carrier").bail();
        }
        if (auto app = Axm::isa<tensor::from_array>(d)) validate_array_literal(app);
        if (auto lam = d->isa_mut<Lam>()) {
            if (is_tensor_fn(lam)) {
                if (!lam->is_set())
                    lam->blame("cannot bufferize: tensor external requires an explicit buffer ABI").bail();
                if (!Pi::isa_cn(lam->type())) {
                    if (auto inner = lam->body()->isa_mut<Lam>(); inner && Pi::isa_cn(inner->type()))
                        shape_poly_.emplace(lam);
                    else
                        lam->blame("cannot bufferize: tensor function requires memory-aware CPS conversion").bail();
                }
                for (auto param : lam->vars()) {
                    auto type = param->type();
                    if (!mentions_tensor(type)) continue;
                    if (auto pi = type->isa<Pi>()) {
                        if (!Pi::isa_cn(pi) || contains_pi(pi->dom()))
                            param->blame("cannot bufferize: unsupported higher-order tensor contract").bail();
                    } else if (contains_pi(type)) {
                        param->blame("cannot bufferize: unsupported higher-order tensor contract").bail();
                    }
                }
            }
        }
        for (auto op : d->ops()) {
            if (!op) continue;
            if (auto lam = d->isa_mut<Lam>(); lam && shape_poly_.contains(lam) && lam->body() == op) {
                wl.push(op);
                continue;
            }
            if (auto sh = op->isa<App>())
                if (auto f = sh->callee()->isa_mut<Lam>(); f && shape_poly_.contains(f))
                    if (!(d->isa<App>() && d->as<App>()->callee() == op))
                        sh->blame("cannot bufferize: partially applied shape-polymorphic function").bail();
            if (auto f = op->isa_mut<Lam>(); f && is_tensor_fn(f) && f->ret_pi() && !d->isa<Var>()
                                             && !(d->isa<App>() && d->as<App>()->callee() == op)
                                             && !Axm::isa<cps::cps2ds_dep>(d) && !Axm::isa<tensor::scan, 1>(d))
                f->blame("cannot bufferize: tensor-processing function used as a value").bail();
            wl.push(op);
        }
        if (auto app = d->isa<App>()) {
            auto [axm, curry, trip] = Axm::get(app);
            // Partial axiom applications still carry uninstantiated tensor ranks in their schemas.
            if (axm && curry) continue;
        }
        if (d->type()) wl.push(d->type());
    }
}

void LowerToMem::start() {
    tensor_key_ = tensor_key(old_world());
    validate();
    if (!tensors_seen_) return;
    // A tuple of arguments that several consumers share charges each of them.
    auto counted = [&](const Def* d) {
        if (Axm::isa<tensor::map_reduce_post>(d)) return true;
        auto app = d->isa<App>();
        return app && tileable(app);
    };
    visit_consumers(old_world(), counted, [&](const Def* consumer, const Def* d) {
        // A query about a tensor computes nothing from it.
        if (Axm::isa<tensor::pe_cpu_candidate>(consumer) || Axm::isa<tensor::fastest_axis>(consumer)) return;
        ++uses_[d];
        auto app = Axm::isa<tensor::map_reduce_post>(consumer);
        if (app && Axm::isa<tensor::map_reduce_post>(d) && std::ranges::contains(app->arg()->proj(2, 0)->projs(), d))
            consumers_[d].emplace_back(app);
    });
    for (auto& [_, consumers] : consumers_)
        std::ranges::sort(consumers, GIDLt<const Def*>());
    if (old_world().driver().arg_nat("tensor", "scope").value_or(0))
        visit_consumers(
            old_world(), [](const Def* d) { return !d->isa<Tuple>() && !d->isa<Pack>(); },
            [&](const Def* consumer, const Def* d) {
                auto app = Axm::isa<tensor::map_reduce_post>(consumer);
                if (app && std::ranges::contains(app->arg()->proj(2, 0)->projs(), d)) readers_[d].emplace_back(app);
            });
    for (auto& [_, readers] : readers_)
        std::ranges::sort(readers, GIDLt<const Def*>());
    auto path = arg_value(old_world().driver().args("tensor"), "groups");
    if (path) groups_ = std::make_unique<Groups>();
    RWPhase::start();
    assert(pending_.empty());
    if (groups_) groups_->print(*Out(std::string(*path)).os());
}

const Def* LowerToMem::buf_of(const Def* type) {
    auto [r, s, T] = TensorType::decode(type->as<Nom>());
    return buffer::type_buf(rewrite(r), rewrite(s), rewrite(T));
}

const Def* LowerToMem::rewrite_imm_Nom(const Nom* nom) {
    return is_tensor_type(nom) ? buf_of(nom) : RWPhase::rewrite_imm_Nom(nom);
}

const Def* LowerToMem::rewrite_imm_Name(const Name* name) {
    if (is_tensor_type(name->type())) name->blame("cannot bufferize: escaped Tensor representation").bail();
    return RWPhase::rewrite_imm_Name(name);
}

const Def* LowerToMem::rewrite_imm_Struc(const Struc* struc) {
    if (is_tensor_type(struc->op()->type())) struc->blame("cannot bufferize: escaped Tensor representation").bail();
    return RWPhase::rewrite_imm_Struc(struc);
}

const Def* LowerToMem::bot_mem() {
    auto& w = new_world();
    return w.bot(w.call<mem::M>(0));
}

const Def* LowerToMem::fresh_mem() {
    auto k = mem::mut_con(new_world())->set("fresh_mem");
    pending_.push_back(k);
    return k->var();
}

const Def* LowerToMem::anchored_mem() {
    auto& w = new_world();
    auto m  = fresh_mem();
    for (auto x : std::exchange(anchors_, {})) {
        auto [r, sh, T] = Axm::isa<buffer::Buf>(x->type())->args<3>();
        auto rank       = Lit::isa(r);
        if (!rank) continue;
        auto ext = sh->projs(*rank);
        if (std::ranges::any_of(ext, [](const Def* e) { return Lit::isa(e) == 0; })) continue;
        // A read of a `buffer.lit` folds to its value and would order nothing.
        if (auto ex = x->isa<Extract>(); ex && Axm::isa<buffer::lit>(ex->tuple())) {
            m = w.app(w.app(w.annex<buffer::sync>(), {r, sh, T}), {m, x})->proj(2, 0);
            continue;
        }
        // The read only orders the memory and is dead, so a run-time extent of 0 never executes it.
        m = buffer::op_read(m, x, btensor::folded_idx(sh, DefVec(*rank, [&](size_t) { return w.lit_i64(0); })))
                ->proj(2, 0);
    }
    return m;
}

const Def* LowerToMem::wrap_fresh_mem(const Def* body) {
    auto& w = new_world();
    // The last-minted continuation carries the original body; the lam ends up requesting the first memory.
    for (auto k : pending_ | std::views::reverse) {
        if (auto call = fe::lookup(calls_, k)) {
            k->set(false, body);
            body = call;
            continue;
        }
        k->set(true, body); // filter `tt`: k vanishes as soon as AddMem substitutes the real memory
        body = w.app(w.annex<mem::fresh>(), w.tuple({w.lit_nat_0(), k}));
    }
    return body;
}

const Def* LowerToMem::rewrite(const Def* old_def) {
    // An op lowering that consumes a fresh memory references its receiving continuation's var (see
    // fresh_mem). The global memo would share such a lowering with every other function that mentions the
    // same (closed) old op - where that var would dangle - so these ops are memoized per enclosing lam.
    auto app = old_def->isa<App>();
    if (app && wants_fresh_mem(app)) {
        if (auto new_def = fe::lookup(fresh_memo_, old_def)) return new_def;
        auto new_def = rewrite_imm_App(app);
        fresh_memo_.emplace(old_def, new_def);
        return new_def;
    }
    return RWPhase::rewrite(old_def);
}

const Def* LowerToMem::rewrite_mut_Lam(Lam* lam) {
    // Scope the fresh-memory bookkeeping: ops lowered while this body is rewritten mint their receiving
    // continuations into pending_, which are chained in front of the finished body. Nested lams anchor
    // their own requests (and their own per-lam op memo).
    // An open element function sees the ops that lower_element_refs lowered in its enclosing continuation.
    auto element = !Pi::isa_cn(lam->type()) && lam->is_open();
    auto _       = fe::Restore(pending_, {});
    auto c_      = fe::Restore(calls_, {});
    auto __      = fe::Restore(fresh_memo_, element ? fresh_memo_ : DefMap<const Def*>());
    auto d_      = fe::Restore(drained_, {});
    auto s_      = fe::Restore(shared_, {});
    // A scope lowered in one Lam holds buffers made from its fresh memory, which another Lam must not reuse.
    auto sc_ = fe::Restore(scoped_, element ? scoped_ : DefMap<const Def*>());
    auto cl_ = fe::Restore(claimed_, element ? claimed_ : DefSet());
    auto st_ = fe::Restore(scope_tried_, {});
    auto sb_ = fe::Restore(scope_body_, std::optional<DefSet>());
    if (shape_poly_.contains(lam)) return uncurry(lam);
    auto new_lam = new_world().mut_lam(rewrite(lam->type())->as<Pi>());
    map(lam, new_lam);
    if (!lam->is_set()) return new_lam;

    auto ___    = enter(lam);
    auto filter = rewrite(lam->filter());
    if (Pi::isa_cn(lam->type())) lower_element_refs(lam->body());
    auto body = wrap_fresh_mem(rewrite(lam->body()));
    new_lam->set(filter, body);
    return seal(lam, new_lam);
}

const Def* LowerToMem::uncurry(Lam* lam) {
    auto& w     = new_world();
    auto pi     = lam->type()->as<Pi>();
    auto pi_mut = pi->isa_mut<Pi>();
    auto inner  = lam->body()->as_mut<Lam>();
    auto k = pi->dom()->num_projs(), m = inner->num_vars(), n = k + m;
    auto sigma = w.mut_sigma(n);
    push();
    if (pi_mut) bind_old(pi_mut->has_var());
    bind_old(lam->has_var());
    bind_old(inner->has_var());
    for (size_t i = 0; i != k; ++i) {
        sigma->set(i, rewrite(lam->var(k, i)->type()));
        if (pi_mut) map(pi_mut->var(k, i), sigma->var(n, i));
        map(lam->var(k, i), sigma->var(n, i));
    }
    if (k > 1) {
        auto vars = w.tuple(DefVec(k, [&](size_t i) { return sigma->var(n, i); }));
        if (pi_mut) map(pi_mut->var(), vars);
        map(lam->var(), vars);
    }
    for (size_t i = 0; i != m; ++i) {
        sigma->set(k + i, rewrite(inner->var(m, i)->type()));
        map(inner->var(m, i), sigma->var(n, k + i));
    }
    pop();

    auto new_lam = w.mut_con(sigma)->set(lam->dbg());
    map(lam, new_lam);
    for (size_t i = 0; i != k; ++i)
        map(lam->var(k, i), new_lam->var(n, i));
    if (k > 1) map(lam->var(), w.tuple(DefVec(k, [&](size_t i) { return new_lam->var(n, i); })));
    for (size_t i = 0; i != m; ++i)
        map(inner->var(m, i), new_lam->var(n, k + i));
    if (m > 1) map(inner->var(), w.tuple(DefVec(m, [&](size_t i) { return new_lam->var(n, k + i); })));
    auto adapter = w.mut_con(rewrite(inner->type())->as<Pi>()->dom())->set(inner->dbg());
    map(inner, adapter);
    DefVec args;
    for (size_t i = 0; i != k; ++i)
        args.emplace_back(new_lam->var(n, i));
    for (auto arg : adapter->vars())
        args.emplace_back(arg);
    adapter->app(true, new_lam, w.tuple(args));
    auto ___    = enter(lam);
    auto filter = rewrite(inner->filter());
    lower_element_refs(inner->body());
    new_lam->set(filter, wrap_fresh_mem(rewrite(inner->body())));
    return seal(lam, new_lam);
}

const Def* LowerToMem::rewrite_imm_Extract(const Extract* extract) {
    // A residualized choice among tensors lowers only the chosen one.
    if (auto tuple = extract->tuple()->isa<Tuple>(); tuple && mentions_tensor(tuple->type()))
        if (auto i = Lit::isa(rewrite(extract->index()))) return rewrite(tuple->op(*i));
    return RWPhase::rewrite_imm_Extract(extract);
}

const Def* LowerToMem::rewrite_imm_App(const App* app) {
    auto& w = new_world();
    if (Axm::isa<tensor::if_static>(app)) return rewrite(app->arg(3, 2));
    // A candidate still open by now waits on run-time values only.
    if (Axm::isa<tensor::pe_cpu_candidate>(app)) {
        auto producer = Axm::isa<tensor::map_reduce_post>(app->arg());
        return w.lit_bool(producer && pe_cpu_plan(rewrite(producer->callee())->as<App>(), nullptr, true) == w.lit_tt());
    }
    if (Axm::isa<tensor::from_array>(app)) return lower_from_array(app);
    if (Axm::isa<tensor::get>(app)) return lower_get(app);
    if (Axm::isa<tensor::set>(app)) return lower_set(app);
    if (Axm::isa<tensor::scalar>(app)) {
        auto T = rewrite(app->arg()->type());
        return buffer::op_init(w.lit_nat_0(), w.tuple(), T, fresh_mem(), rewrite(app->arg()))->proj(2, 1);
    }
    if (Axm::isa<tensor::item>(app)) return buffer::op_read(bot_mem(), rewrite(app->arg()), w.tuple())->proj(2, 1);
    if (Axm::isa<tensor::splat>(app)) return lower_splat(app);
    if (Axm::isa<tensor::generate>(app)) return lower_generate(app);
    if (Axm::isa<tensor::broadcast>(app)) return lower_broadcast(app);
    if (Axm::isa<tensor::map_reduce_post>(app)) return lower_map_reduce(app);
    if (Axm::isa<tensor::pad>(app)) return lower_pad(app);
    if (Axm::isa<tensor::concat>(app)) return lower_concat(app);
    if (Axm::isa<tensor::gather>(app)) return lower_gather(app);
    if (Axm::isa<tensor::scatter>(app)) return lower_scatter(app);
    if (Axm::isa<tensor::scan>(app)) return lower_scan(app);
    if (auto sh = app->callee()->isa<App>())
        if (auto f = sh->callee()->isa_mut<Lam>(); f && shape_poly_.contains(f)) {
            auto callee = rewrite(f);
            DefVec args;
            for (auto shape : sh->arg()->projs())
                args.emplace_back(rewrite(shape));
            for (auto arg : app->arg()->projs(f->body()->as_mut<Lam>()->num_vars()))
                args.emplace_back(rewrite(arg));
            return w.app(callee, w.tuple(args));
        }
    return RWPhase::rewrite_imm_App(app);
}

const Def* LowerToMem::splat_buffer(const Def* type, const Def* value) {
    auto [r, s, T] = Axm::isa<buffer::Buf>(buf_of(type))->args<3>();
    return buffer::op_lit(r, s, T, fresh_mem(), value)->proj(2, 1);
}

const Def* LowerToMem::lower_from_array(const App* app) {
    auto [r, s, T] = TensorType::decode(app->type()->as<Nom>());
    if (auto value = splat_scalar(app->arg()); value && value->type() == T)
        return splat_buffer(app->type(), rewrite(value));
    auto [br, bs, bT] = Axm::isa<buffer::Buf>(buf_of(app->type()))->args<3>();
    return buffer::op_init(br, bs, bT, fresh_mem(), rewrite(app->arg()))->proj(2, 1);
}

const Def* LowerToMem::lower_get(const App* app) {
    auto [old, index] = app->args<2>();
    auto [r, s, T]    = TensorType::decode(old->type()->as<Nom>());
    auto shape        = rewrite(s);
    auto idx          = Shape(rewrite(index)).fold(shape);
    return buffer::op_read(bot_mem(), rewrite(old), *idx)->proj(2, 1);
}

const Def* LowerToMem::lower_set(const App* app) {
    auto [old, index, value] = app->args<3>();
    auto [r, s, T]           = TensorType::decode(app->type()->as<Nom>());
    auto shape               = rewrite(s);
    auto source              = rewrite(old);
    auto [br, bs, bT]        = Axm::isa<buffer::Buf>(source->type())->args<3>();
    auto [m, dst]            = buffer::op_alloc(br, bs, bT, fresh_mem())->projs<2>();
    auto copied              = btensor::copy_buffer(m, dst, source, shape, *Lit::isa<u64>(r));
    auto idx                 = *Shape(rewrite(index)).fold(shape);
    return buffer::op_write(copied, dst, idx, rewrite(value))->proj(2, 1);
}

const Def* LowerToMem::lower_splat(const App* app) {
    return splat_buffer(app->type(), rewrite(app->arg()->proj(2, 1)));
}

const Def* LowerToMem::lower_generate(const App* app) {
    auto& w            = new_world();
    auto [meta, s_out] = rewrite(app->callee())->as<App>()->uncurry_args<2>();
    auto [T, r]        = meta->projs<2>();
    auto r_l           = Lit::isa<u64>(r);
    auto rn            = *r_l;
    auto body          = rewrite(app->arg());

    auto out_ty       = buf_of(app->type());
    auto [br, bs, bT] = Axm::isa<buffer::Buf>(out_ty)->args<3>();
    auto result_ty    = w.sigma({w.call<mem::M>(0), out_ty});
    auto compute      = [&](Defs iters, const Def*, const Def* m) -> std::pair<const Def*, const Def*> {
        return {m, w.call(body, iters)};
    };
    auto [am, dst] = buffer::op_alloc(br, bs, bT, fresh_mem())->projs<2>();
    return btensor::build_pointwise(result_ty, am, dst, w.tuple(), s_out, rn, "generate", compute)->proj(2, 1);
}

const Def* LowerToMem::lower_broadcast(const App* app) {
    // Thin bufferization: map the SSA `tensor.broadcast` onto the buffer-world `btensor.broadcast`.
    // The loop generation lives in the btensor plugin (`btensor.lower_map_reduce`).
    auto& w                   = new_world();
    auto c                    = rewrite(app->callee())->as<App>();
    auto arg                  = rewrite(app->arg());
    auto [s_in, s_out, input] = arg->projs<3>();
    auto [T, r]               = c->args<2>();

    // No-op broadcast (already normalized away in most cases).
    if (s_in == s_out) return input;

    auto in_buf = Axm::isa<buffer::Buf>(input->type());

    // Actual (size-1-folded) input/output buffer shapes — `btensor.broadcast` is parameterised by them.
    auto [bri, bsi, biT] = in_buf->args<3>();
    auto [bro, bso, boT] = Axm::isa<buffer::Buf>(buf_of(app->type()))->args<3>();

    // NB: no `w.call` here — `{ro, so}` (the *output* buffer shape) occur nowhere but in the result type, so
    // there is no argument for inference to read them off.
    auto op        = w.annex<btensor::broadcast>();
    op             = w.app(op, w.tuple({T, bri, bsi, bro, bso, r}));
    op             = w.app(op, w.tuple({s_in, s_out}));
    auto [am, dst] = buffer::op_alloc(bro, bso, boT, fresh_mem())->projs<2>();
    auto [m, out]  = w.app(op, w.tuple({am, dst, input}))->projs<2>();
    return out;
}

namespace {

/// What each slot reads, by `tensor.aff_reads`.
const Def* reads_of(World& w, const Def* Rn, const Def* Ris, const Def* maps, size_t nis) {
    // Evaluating `aff_reads` would log between the lines that tests match in order.
    auto& log  = w.driver().log();
    auto level = log.level();
    log.set(fe::Log::Level::Error);
    auto reads = w.tuple(DefVec(nis, [&](size_t i) {
        return w.app(w.app(w.annex<tensor::aff_reads>(), {Rn, Ris->proj(nis, i)}), maps->proj(nis, i));
    }));
    log.set(level);
    return reads;
}

} // namespace

std::pair<const Def*, u64> LowerToMem::cpu_levels(u64 rn) {
    auto& w   = new_world();
    auto text = arg_value(w.driver().args("tensor"), "cpu-levels");
    if (!text) return {};
    auto levels = DefVec();
    for (auto level : std::views::split(*text, '/')) {
        auto sizes = DefVec();
        for (auto size : std::views::split(level, ',')) {
            auto n = u64(0);
            auto v = std::string_view(size.begin(), size.end());
            if (auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
                ec != std::errc() || ptr != v.data() + v.size()) {
                log().w("ignoring `-X tensor:cpu-levels={}`: `{}` is not a number", *text, v);
                return {};
            }
            sizes.emplace_back(w.lit_nat(n));
        }
        if (sizes.size() != rn) {
            log().w("ignoring `-X tensor:cpu-levels={}` for a contraction over {} loops", *text, rn);
            return {};
        }
        levels.emplace_back(w.tuple(sizes));
    }
    return {w.tuple(levels), levels.size()};
}

bool LowerToMem::shares(const Def* input, bool contraction, u64 work, bool linear) {
    auto& w = new_world();
    // Inside a staged producer, each further producer computed again multiplies with the ones around it.
    bool all = w.driver().arg_nat("tensor", "pe-fuse").value_or(1) == 2;
    // A map-reduce of the same consumer that reads the producer may share its staged box instead of computing it again.
    u64 uses = uses_[input];
    // A sibling read that share_sibling() refuses still needs the producer materialised.
    if (fuse_depth_ == 1 && w.driver().arg_nat("tensor", "pe-sibling").value_or(1))
        for (u64 k = 0; k != cur_inputs_.size(); ++k)
            if (auto q = Axm::isa<tensor::map_reduce_post>(cur_inputs_[k]); q && cur_inputs_[k] != input)
                if (auto rq = map_red(q->callee()->as<App>()).ranks();
                    rq && sibling_reads_in_place(input, cur_slot_, k))
                    for (auto x : q->arg()->proj(2, 0)->projs(rq->nis))
                        if (x == input && uses > 1) --uses;
    if (!all && fuse_depth_ > 1 && uses > 1) return false;
    auto f = w.app(w.annex<tensor::fuse_shared>(), {w.lit_bool(contraction), w.lit_nat(work)});
    return w.app(w.app(f, w.lit_nat(uses)), w.lit_bool(linear)) == w.lit_tt();
}

bool LowerToMem::wants(bool into, u64 work, u64 rows) {
    auto& w = new_world();
    auto pe = w.driver().arg_nat("tensor", "pe-fuse").value_or(1);
    return pe == 2
        || (pe == 1
            && w.app(w.annex<tensor::fuse_policy>(), {w.lit_bool(into), w.lit_nat(work), w.lit_nat(rows)})
                   == w.lit_tt());
}

namespace {

/// The full name of the axiom that @p app applies, if it applies it to all its arguments.
std::optional<Sym> axm_sym(World& w, const App* app) {
    auto [axm, curry, _] = Axm::get(app);
    if (!axm || curry != 0) return {};
    auto flags = w.annexes().flags(axm);
    if (!flags) return {};
    auto entry = fe::lookup(w.annexes().flags2entry(), *flags);
    if (!entry) return {};
    return entry->sym;
}

/// What the group dump calls the old tensor @p def: the axiom that computes it, or what else it is.
std::string op_name(World& w, const Def* def) {
    if (Axm::isa<tensor::map_reduce_post>(def)) return "tensor.map_reduce";
    while (auto ex = def->isa<Extract>())
        def = ex->tuple();
    if (def->isa<Var>()) return "parameter";
    auto app = def->isa<App>();
    auto sym = app ? axm_sym(w, app) : std::nullopt;
    return sym ? std::string(sym->view()) : std::string("value");
}

} // namespace

size_t LowerToMem::group_member(const Def* old_def,
                                std::string_view family,
                                const Def* loops,
                                u64 ro,
                                u64 rn,
                                bool contraction) {
    if (!group_) return 0;
    u64 work = 1;
    for (u64 d = ro; d != rn; ++d)
        work *= Lit::isa(elem(loops, rn, d)).value_or(0);
    group_->members.emplace_back(Groups::Member{.op          = groups_->op(old_def),
                                                .name        = op_name(old_world(), old_def),
                                                .family      = std::string(family),
                                                .ro          = ro,
                                                .rn          = rn,
                                                .work        = work,
                                                .uses        = uses_[old_def],
                                                .contraction = contraction,
                                                .loops       = loops});
    return group_->members.size() - 1;
}

void LowerToMem::group_read(size_t member, const Def* input, const Def* map, u64 r) {
    auto [i, fresh] = group_->external.emplace(input, group_->slots.size());
    if (fresh) {
        auto slot = Groups::Slot{.what  = op_name(old_world(), input),
                                 .uses  = uses_[input],
                                 .bytes = elem_bytes(TensorType::isa(input->type())->T)};
        if (floats(input) && input->isa<App>()) slot.op = groups_->op(input);
        group_->slots.emplace_back(slot);
    }
    group_->members[member].reads.emplace_back(i->second, map, r);
}

bool LowerToMem::tileable(const App* app) {
    auto axm = std::get<0>(Axm::get(app));
    if (!axm) return false;
    if (auto i = tileable_.find(axm); i != tileable_.end()) return i->second;
    auto& w  = old_world();
    auto sym = axm_sym(w, app);
    if (!sym) return tileable_[axm] = false;
    // Looking the annex up would import it into the old world.
    auto tile = w.sym(std::format("{}_tile", *sym));
    auto lib  = w.driver().library();
    return tileable_[axm]
         = w.annexes().sym2flags().contains(tile) || (lib && lib->annexes().sym2flags().contains(tile));
}

const Def* LowerToMem::tile_of(const App* input) {
    auto& w = new_world();
    if (!tileable(input)) return nullptr;
    auto tile = w.annex(w.sym(std::format("{}_tile", *axm_sym(old_world(), input))));
    auto args = DefVec();
    for (const App* h = input; h; h = h->callee()->isa<App>())
        args.emplace_back(whole(h->arg()));
    for (auto a : args | std::views::reverse)
        tile = w.app(tile, a);
    return tile;
}

std::optional<LowerToMem::Staged>
LowerToMem::fuse_producer(const Def* input, const Def* map, const Def* Rn, const Def* r, bool into, u64 rows) {
    auto& w = new_world();
    auto _  = fe::Restore(fuse_depth_, fuse_depth_ + 1);
    if (!Lit::isa(r) || !w.driver().arg_nat("tensor", "pe-fuse").value_or(1)) return {};
    if (auto s = share_sibling(input, map, Rn, r)) return s;
    if (auto app = input->isa<App>(); app && !Axm::isa<tensor::map_reduce_post>(input)) {
        auto tile = tile_of(app);
        if (!tile) return {};
        auto [ok, prod, contraction, work] = tile->projs<4>();
        auto c                             = Lit::isa<bool>(contraction);
        auto n                             = Lit::isa(work);
        if (ok != w.lit_tt() || !c || !n || !shares(input, *c, *n, false) || !wants(into, *n, rows)) return {};
        for (const App* h = app; h; h = h->callee()->isa<App>())
            for (auto x : rewrite(h->arg())->projs())
                if (Axm::isa<buffer::Buf>(x->type())) anchors_.emplace_back(x);
        auto [_, shape, __] = *TensorType::isa(input->type());
        log().i("fuse the {} of {} into its consumer", *axm_sym(old_world(), app), shape);
        auto rank   = *Lit::isa(r);
        auto member = group_member(input, "tile", shape, rank, rank, *c);
        if (group_) {
            group_->members[member].work = *n;
            for (const App* h = app; h; h = h->callee()->isa<App>())
                for (auto x : h->arg()->projs())
                    if (is_tensor_type(x->type())) group_read(member, x, nullptr, 0);
        }
        return Staged{prod, *c, *n, member};
    }
    auto papp = Axm::isa<tensor::map_reduce_post>(input);
    if (!papp || !shares(input, false, 1, false)) return {};
    // What its own producer's tiles fill is not computed again.
    if (drained(papp) || scoped_.contains(papp)) return {};
    auto old_mr = map_red(papp->callee()->as<App>());
    auto ranks  = old_mr.ranks();
    if (!ranks || ranks->nps != 0) return {};
    auto c  = rewrite(papp->callee())->as<App>();
    auto mr = map_red(c);
    // An epilogue without inputs that keeps the type runs in the producer's own leaves.
    bool plain = is_identity_post(old_mr.post);
    if (!plain && !Check::test_alpha(mr.To, mr.Tp)) return {};
    u64 ro = ranks->ro, rn = ranks->nloops(), nis = ranks->nis;
    // The consumer bounds the box of the output it asks for, but not the reduction.
    u64 work = 1;
    for (u64 d = ro; d != rn; ++d)
        if (auto n = Lit::isa(mr.Sr->proj(rn, d)))
            work *= *n;
        else
            return {};
    // A consumer that broadcasts an elementwise producer would compute it once outside its bands anyway.
    if (auto n = Lit::isa(Rn); !into && ro == rn && n && *Lit::isa(r) < *n) return {};
    // `fill_of` computes a box of the output from loops that start at its corner, so the output loops come first; the
    // output may permute them.
    auto loops = out_loops(btensor::MapRedPost::of(c).map_out, mr.Rn, mr.Ro);
    if (!loops) return {};
    auto inv = DefVec(ro);
    for (u64 e = 0; e != ro; ++e)
        inv[(*loops)[e]] = w.lit_nat(e);

    // A contraction is tiled by `cpu_tree`, any other map-reduce by `generic_tree`; either may fuse producers of its
    // own.
    const Def *maps, *xs, *sis, *prods, *tree_of, *fuse, *cheap;
    auto plan        = PeCpu{};
    auto gen         = PeGeneric{};
    auto contraction = pe_cpu_plan(c, &plan, true) == w.lit_tt();
    auto linear      = contraction && w.app(w.app(w.annex<tensor::aff_linear>(), {Rn, r}), map) == w.lit_tt();
    if (!shares(input, contraction, work, linear) || !wants(into, work, rows)) return {};
    auto generic = !contraction && pe_generic_plan(c, &gen);
    auto member  = contraction || generic
                     ? group_member(input, contraction ? "cpu_tree" : "generic_tree", mr.Sr, ro, rn, contraction)
                     : 0;
    if (group_ && (contraction || generic)) {
        group_->members[member].inv.resize(ro);
        for (u64 e = 0; e != ro; ++e)
            group_->members[member].inv[(*loops)[e]] = e;
    }
    auto m_        = fe::Restore(member_, member);
    auto inv_loops = std::vector<u64>(ro);
    for (u64 e = 0; e != ro; ++e)
        inv_loops[(*loops)[e]] = e;
    auto ctx = fe::Restore<std::optional<ShareCtx>>(share_ctx_, ShareCtx{siblings_, Rn, map, ro, inv_loops, cur_slot_, edges_});
    if (contraction) {
        std::tie(xs, sis, prods, fuse, cheap) = pe_slots(papp, mr.Rn, mr.Ris, mr.Sis, mr.Tis, plan.maps, plan.a, true);
        maps                                  = plan.maps;
        tree_of                               = w.app(
            w.app(w.annex<tensor::cpu_tree_at>(), {mr.Rn, mr.Ro}),
            {w.lit_nat(plan.bytes), plan.a, plan.dep, plan.unit_b, plan.step_b, plan.per_b, plan.lay_a, fuse, cheap});
    } else if (generic) {
        std::tie(xs, sis, prods, fuse, cheap) = generic_slots(papp, mr.Rn, mr.Ris, mr.Sis, mr.Tis, gen.maps);
        maps                                  = gen.maps;
        tree_of
            = w.app(w.app(w.annex<tensor::generic_tree>(), {mr.nis, mr.Rn, mr.Ro}),
                    {gen.red_unit, gen.out_unit, gen.wdim, gen.rdim, w.lit_nat_0(), gen.bytes, gen.outer, fuse, cheap});
    } else {
        return {};
    }
    // Only partial evaluation knows the box a `Stage` asks the producer for, so its tree shows itself there.
    if (log().level() >= fe::Log::Level::Verbose) {
        auto shown = w.mut_lam(tree_of->type()->as<Pi>())->set("tree_of");
        auto show  = w.app(w.annex<tensor::sched_show>(), {mr.nis, mr.Rn});
        auto tree  = w.app(tree_of, shown->var());
        auto reads = reads_of(w, mr.Rn, mr.Ris, maps, nis);
        shown->set(true, w.app(show, {mr.Ro, shown->var(2, 0), shown->var(2, 1), fuse, reads, tree}));
        tree_of = shown;
    }
    auto [cTo, ins_ty] = mr.comb->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
    auto memcomb       = w.app(w.app(w.annex<btensor::lift_mem>(), {cTo, ins_ty, cTo}), mr.comb);
    const Def* fill    = w.annex<tensor::levels_member>();
    fill               = w.app(fill, {mr.nis, mr.To, mr.Ro, mr.Rn, mr.Tis, mr.Ris, sis});
    auto post          = w.app(w.annex<btensor::id>(), mr.To);
    if (!plain) {
        auto [pTo, pexts_ty] = mr.post->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
        post                 = w.app(w.app(w.annex<btensor::lift_mem>(), {pTo, pexts_ty, mr.Tp}), mr.post);
    }
    fill = w.app(fill, {mr.Sr, w.tuple(inv)});
    fill = w.app(fill, {memcomb, mr.init});
    fill = w.app(fill, {post, w.lit_bool(!plain)});
    fill = w.app(
        fill, {w.app(w.app(w.annex<btensor::lift_mem>(), {mr.To, mr.To, mr.To}), w.app(w.annex<tensor::take>(), mr.To)),
               w.lit_nat_0()});
    fill = w.app(fill, mr.map_out);
    fill = w.app(fill, {maps, prods});
    fill = w.app(fill, tree_of);
    log().i("fuse the map-reduce over {} into its consumer", mr.Sr);
    levels_members_.emplace_back(w.app(fill, xs));
    auto j  = levels_members_.size() - 1;
    auto by = w.app(w.app(w.annex<tensor::prod_by>(), {mr.Ro, mr.To}), w.lit_nat(j));
    return Staged{by, contraction, work, member, j, mr.To};
}

namespace {

/// The loop each dimension of the map @p aff from @p Rn loops to rank @p r reads, if each reads one loop as it is.
std::optional<fe::Vector<u64>> unit_loops(World& w, const Def* Rn, u64 r, const Def* aff) {
    auto axes                              = w.app(w.app(w.annex<tensor::aff_axes>(), {Rn, w.lit_nat(r)}), aff);
    auto [distinct, loops, scales, shifts] = axes->projs<4>();
    auto ls = lit_projs(loops, r), sc = lit_projs(scales, r), sh = lit_projs(shifts, r);
    if (distinct != w.lit_tt() || !ls || !sc || !sh) return {};
    for (u64 e = 0; e != r; ++e)
        if ((*sc)[e] != 1 || (*sh)[e] != 0) return {};
    return ls;
}

/// Whether the box of an input a `Stage` of a consumer over @p cRn holds covers what a `Stage` of its producer asks.
bool reads_in_place(World& w,
                    const Def* cRn,
                    const Def* theirs_map,
                    const Def* via_map,
                    u64 ro,
                    std::span<const u64> inv,
                    const Def* Rn,
                    const Def* map,
                    u64 rank) {
    auto mine   = unit_loops(w, Rn, rank, map);
    auto theirs = unit_loops(w, cRn, rank, theirs_map);
    auto via    = unit_loops(w, cRn, ro, via_map);
    if (!mine || !theirs || !via) return false;
    for (u64 e = 0; e != rank; ++e)
        if ((*mine)[e] >= ro || (*via)[inv[(*mine)[e]]] != (*theirs)[e]) return false;
    return true;
}

} // namespace

std::optional<LowerToMem::Staged>
LowerToMem::share_sibling(const Def* input, const Def* map, const Def* Rn, const Def* r) {
    auto& w = new_world();
    if (!share_ctx_ || !w.driver().arg_nat("tensor", "pe-sibling").value_or(1)) return {};
    auto& ctx = *share_ctx_;
    for (const auto& sib : ctx.siblings) {
        if (sib.input != input || !sib.staged.levels) continue;
        // The producer reads the sibling at the coordinates its output loops compute, which the consumer reads at the
        // same loops as the sibling: the box the sibling's `Stage` holds covers what a `Stage` inside it asks.
        if (!reads_in_place(w, ctx.Rn, sib.map, ctx.map, ctx.ro, ctx.inv, Rn, map, *Lit::isa(r))) return {};
        if (ctx.edges) ctx.edges->emplace_back(ctx.slot, sib.slot);
        log().i("share the staged box of the producer of slot {} in its sibling of slot {}", sib.slot, ctx.slot);
        auto T    = sib.staged.T;
        auto prod = w.app(w.app(w.annex<tensor::prod_env>(), {r, T}), w.lit_nat(*sib.staged.levels));
        return Staged{prod, false, 0, sib.staged.member, sib.staged.levels, T, true};
    }
    return {};
}

bool LowerToMem::sibling_reads_in_place(const Def* input, u64 slot, u64 k) {
    auto& w = new_world();
    auto n  = cur_inputs_.size();
    if (!cur_Rn_ || !cur_maps_ || k <= slot || !Axm::isa<tensor::map_reduce_post>(input)) return false;
    auto q     = Axm::isa<tensor::map_reduce_post>(cur_inputs_[k]);
    auto ranks = map_red(q->callee()->as<App>()).ranks();
    if (!ranks || ranks->nps != 0) return false;
    auto c     = rewrite(q->callee())->as<App>();
    auto mr    = map_red(c);
    auto loops = out_loops(btensor::MapRedPost::of(c).map_out, mr.Rn, mr.Ro);
    if (!loops) return false;
    u64 ro = ranks->ro, nis = ranks->nis;
    auto inv = std::vector<u64>(ro);
    for (u64 e = 0; e != ro; ++e)
        inv[(*loops)[e]] = e;
    auto plan = PeCpu{};
    auto gen  = PeGeneric{};
    auto maps = pe_cpu_plan(c, &plan, true) == w.lit_tt() ? plan.maps : pe_generic_plan(c, &gen) ? gen.maps : nullptr;
    if (!maps) return false;
    auto xs = q->arg()->proj(2, 0);
    for (u64 p = 0; p != nis; ++p) {
        if (xs->proj(nis, p) != input) continue;
        auto rank = Lit::isa(mr.Ris->proj(nis, p));
        if (!rank
            || !reads_in_place(w, cur_Rn_, cur_maps_->proj(n, slot), cur_maps_->proj(n, k), ro, inv, mr.Rn,
                               maps->proj(nis, p), *rank))
            return false;
    }
    return true;
}

const Def* LowerToMem::levels_group() {
    auto& w = new_world();
    if (levels_members_.empty()) return w.app(w.annex<tensor::levels_no_group>(), w.tuple());
    auto K = w.lit_nat(levels_members_.size());
    return w.app(w.app(w.annex<tensor::levels_group>(), K), w.tuple(levels_members_));
}

const Def* LowerToMem::mem_after(const Def* old_args, const Def* args) {
    // A host read of an operand would bring a kernel's result back from the device.
    if (new_world().driver().is_loaded("gpu")) return fresh_mem();
    auto _ = fe::Restore(anchors_, {});
    auto n = old_args->num_projs();
    for (size_t i = 0; i != n; ++i)
        if (auto x = args->proj(n, i); floats(old_args->proj(n, i)) && Axm::isa<buffer::Buf>(x->type()))
            anchors_.emplace_back(x);
    return anchored_mem();
}

bool LowerToMem::floats(const Def* old_def) {
    // A parameter is there before the loops.
    while (auto ex = old_def->isa<Extract>())
        old_def = ex->tuple();
    return !old_def->isa<Var>();
}

const Def* LowerToMem::whole(const Def* old_def) {
    auto _  = fe::Restore(anchors_, {});
    auto __ = fe::Restore(fuse_depth_, size_t(0));
    return rewrite(old_def);
}

bool LowerToMem::pushes(const App* app) {
    auto& w = new_world();
    if (!consumers_.contains(app) || !w.driver().arg_nat("tensor", "pe-fuse").value_or(1)
        || !w.driver().arg_nat("tensor", "pe-drain").value_or(0))
        return false;
    auto ranks = map_red(app->callee()->as<App>()).ranks();
    if (!ranks) return false;
    auto c           = rewrite(app->callee())->as<App>();
    auto contraction = pe_cpu_plan(c, nullptr, true) == w.lit_tt();
    // A run-time reduction extent counts as more than elementwise work.
    u64 work = 1, rn = ranks->nloops();
    for (u64 d = ranks->ro; d != rn; ++d)
        work *= Lit::isa(map_red(c).Sr->proj(rn, d)).value_or(2);
    auto policy = w.app(w.annex<tensor::drain_policy>(), {w.lit_bool(contraction), w.lit_nat(work)});
    return w.app(policy, w.lit_nat(uses_[app])) == w.lit_tt();
}

namespace {

bool reaches(const Def* def, const Def* target, DefMap<bool>& memo) {
    if (def == target) return true;
    if (def->isa_mut()) return false;
    if (auto i = memo.find(def); i != memo.end()) return i->second;
    memo[def]        = false;
    auto res         = std::ranges::any_of(def->ops(), [&](const Def* op) { return op && reaches(op, target, memo); });
    return memo[def] = res;
}

} // namespace

std::pair<const Def*, fe::Vector<std::pair<const App*, const Def*>>> LowerToMem::sinks_of(const App* app) {
    auto& w   = new_world();
    auto sunk = fe::Vector<std::pair<const App*, const Def*>>();
    auto none = std::pair{(const Def*)nullptr, sunk};
    if (!pushes(app)) return none;
    auto old_mr = map_red(app->callee()->as<App>());
    auto pr     = *old_mr.ranks();
    auto mr     = map_red(rewrite(app->callee())->as<App>());
    // The cells must end up in the result itself.
    if (!Check::test_alpha(mr.To, mr.Tp) || pr.ro == 0) return none;
    // Dimension `e` of the result is its output loop `loop_of[e]`.
    auto out = out_loops(btensor::MapRedPost::of(rewrite(app->callee())->as<App>()).map_out, mr.Rn, mr.Ro);
    if (!out) return none;
    const auto& loop_of = *out;

    const Def* drain = nullptr;
    auto memo        = DefMap<bool>();
    for (auto consumer : consumers_[app]) {
        auto old_c = map_red(consumer->callee()->as<App>());
        auto cr    = old_c.ranks();
        if (!cr || drained_.contains(consumer)) continue;
        auto old_is = consumer->arg()->proj(2, 0)->projs(cr->nis);
        if (std::ranges::count(old_is, app) != 1) continue;
        u64 slot  = std::ranges::find(old_is, app) - old_is.begin();
        auto rest = [&](const Def* def) { return def != app && reaches(def, app, memo); };
        if (reaches(consumer->callee(), app, memo) || rest(consumer->arg()->proj(2, 1))
            || std::ranges::any_of(old_is, rest))
            continue;
        auto cc   = rewrite(consumer->callee())->as<App>();
        auto c    = map_red(cc);
        auto plan = PeCpu{};
        auto gen  = PeGeneric{};
        if (pe_cpu_plan(cc, &plan, true) == w.lit_tt() || !pe_generic_plan(cc, &gen, true)) continue;
        u64 rn = cr->nloops();
        if (Lit::isa(c.Ris->proj(cr->nis, slot)) != pr.ro || !Check::test_alpha(c.Sis->proj(cr->nis, slot), mr.So)
            || !Check::test_alpha(c.Tis->proj(cr->nis, slot), mr.To))
            continue;
        // Tie the loop of the consumer that reads each coordinate of the result to the tile; `levels_sink` checks it.
        auto f_aff                             = gen.maps->proj(cr->nis, slot);
        auto axes                              = w.app(w.app(w.annex<tensor::aff_axes>(), {c.Rn, mr.Ro}), f_aff);
        auto [distinct, loops, scales, shifts] = axes->projs<4>();
        auto reads                             = lit_projs(loops, pr.ro);
        auto sc = lit_projs(scales, pr.ro), sh = lit_projs(shifts, pr.ro);
        auto tied = DefVec(rn, w.lit_ff()), ploop = DefVec(rn, w.lit_nat_0());
        auto scale = DefVec(rn, w.lit_nat_1()), shift = DefVec(rn, w.lit_nat_0());
        bool ok = distinct == w.lit_tt() && reads && sc && sh;
        for (u64 e = 0; e != pr.ro && ok; ++e) {
            u64 d = (*reads)[e];
            // A loop that reads a coordinate as it is must also span all of it, since a tile then runs over it
            // unclamped.
            if ((*sc)[e] == 1 && (*sh)[e] == 0 && !Check::test_alpha(c.Sr->proj(rn, d), mr.So->proj(pr.ro, e)))
                ok = false;
            tied[d]  = w.lit_tt();
            ploop[d] = w.lit_nat(loop_of[e]);
            scale[d] = w.lit_nat((*sc)[e]);
            shift[d] = w.lit_nat((*sh)[e]);
        }
        for (u64 d = 0; d != rn && ok; ++d)
            ok = tied[d] == w.lit_tt() ? d <= cr->ro || Lit::isa(gen.lanes) != 0
                                       : Lit::isa(c.Sr->proj(rn, d)).has_value();
        if (!ok) continue;

        log().i("drain the tiles of the map-reduce over {} into the one over {}", mr.Sr, c.Sr);
        auto buf = buffer::type_buf(mr.Ro, mr.So, mr.To);
        auto xs  = w.mut_lam(buf, w.sigma(DefVec(cr->nis, [&](size_t i) {
            return buffer::type_buf(c.Ris->proj(cr->nis, i), c.Sis->proj(cr->nis, i), c.Tis->proj(cr->nis, i));
        })));
        auto ins = DefVec(cr->nis, [&](size_t i) {
            if (i == slot) return xs->var();
            auto x = whole(old_is[i]);
            anchors_.emplace_back(x);
            return x;
        });
        xs->set(true, w.tuple(ins));
        auto out           = buffer::op_alloc(c.Ro, c.So, c.To, fresh_mem())->proj(2, 1);
        auto [cTo, ins_ty] = c.comb->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
        auto memcomb       = w.app(w.app(w.annex<btensor::lift_mem>(), {cTo, ins_ty, cTo}), c.comb);
        auto merge         = gen.merge ? w.app(w.app(w.annex<tensor::levels_merge>(), c.To), gen.merge)
                                       : w.app(w.app(w.annex<btensor::lift_mem>(), {c.To, c.To, c.To}),
                                               w.app(w.annex<tensor::take>(), c.To));
        auto tree_of
            = w.app(w.app(w.annex<tensor::sink_tree>(), {c.nis, c.Rn, c.Ro}), {gen.red_unit, gen.out_unit, gen.lanes});
        auto dim_loop   = w.tuple(DefVec(pr.ro, [&](size_t e) { return w.lit_nat(loop_of[e]); }));
        const Def* sink = w.app(w.annex<tensor::levels_sink>(), {mr.To, mr.Ro, mr.So});
        sink            = w.app(sink, {c.nis, c.To, c.Ro, c.Rn, c.Tis, c.Ris, c.Sis});
        sink            = w.app(sink, {c.So, c.Sr});
        sink            = w.app(sink, {memcomb, c.init, merge, gen.lanes});
        sink            = w.app(sink, {c.map_out, gen.maps, gen.maps->proj(cr->nis, slot)});
        sink            = w.app(sink, {w.tuple(tied), w.tuple(ploop), w.tuple(scale), w.tuple(shift), dim_loop});
        sink            = w.app(sink, tree_of);
        sink            = w.app(sink, {out, xs});
        auto both       = w.app(w.annex<tensor::levels_drain_both>(), {mr.To, mr.Ro, mr.So});
        drain           = drain ? w.app(both, {drain, sink}) : sink;
        sunk.emplace_back(consumer, out);
    }
    return {drain, sunk};
}

const Def* LowerToMem::drained(const App* app) {
    auto ranks = map_red(app->callee()->as<App>()).ranks();
    if (!ranks) return nullptr;
    for (auto input : app->arg()->proj(2, 0)->projs(ranks->nis))
        if (auto p = Axm::isa<tensor::map_reduce_post>(input); p && pushes(p)) whole(p);
    auto filled = fe::lookup(drained_, app);
    return filled ? apply_post(app, filled->proj(2, 0), filled->proj(2, 1)) : nullptr;
}

std::array<const Def*, 5> LowerToMem::pe_slots(const App* app,
                                               const Def* Rn,
                                               const Def* Ris,
                                               const Def* Sis,
                                               const Def* Tis,
                                               const Def* maps,
                                               const Def* a,
                                               bool may_fuse) {
    auto old_is = app->arg()->proj(2, 0);
    auto ai     = Lit::as(a);
    auto staged = std::array<std::optional<Staged>, 2>{};
    auto old_mr = map_red(app->callee()->as<App>());
    auto ranks  = old_mr.ranks();
    auto rows   = ranks && ranks->ro >= 2 ? Lit::isa(old_mr.Sr->proj(ranks->nloops(), ranks->ro - 2)).value_or(0) : 0;
    auto sib_   = fe::Restore(siblings_, std::vector<Sibling>());
    auto e_     = fe::Restore<std::vector<std::pair<u64, u64>>*>(edges_, nullptr);
    auto in_    = fe::Restore(cur_inputs_, DefVec());
    // One staged slot per contraction: the policy bands the loop it reads, which the other slot's producer would not
    // read.
    for (auto s : {ai, 1 - ai})
        if (may_fuse
            && (staged[s] = fuse_producer(old_is->proj(2, s), maps->proj(2, s), Rn, Ris->proj(2, s), true, rows)))
            break;
    return slots(app, 2, Rn, Ris, Sis, Tis, maps, staged);
}

std::array<const Def*, 5> LowerToMem::generic_slots(const App* app,
                                                    const Def* Rn,
                                                    const Def* Ris,
                                                    const Def* Sis,
                                                    const Def* Tis,
                                                    const Def* maps) {
    auto old_is = app->arg()->proj(2, 0);
    auto nis    = map_red(app->callee()->as<App>()).ranks()->nis;
    auto staged = fe::Vector<std::optional<Staged>>(nis);
    // A later slot's producer may share the staged box of an earlier one; the tree then stages it inside that one.
    auto edges = std::vector<std::pair<u64, u64>>();
    auto sib_  = fe::Restore(siblings_, std::vector<Sibling>());
    auto e_    = fe::Restore(edges_, &edges);
    auto in_   = fe::Restore(cur_inputs_, DefVec(old_is->projs(nis)));
    auto rn_   = fe::Restore<const Def*>(cur_Rn_, Rn);
    auto mp_   = fe::Restore<const Def*>(cur_maps_, maps);
    for (size_t i = 0; i != nis; ++i) {
        auto c_   = fe::Restore(cur_slot_, u64(i));
        staged[i] = fuse_producer(old_is->proj(nis, i), maps->proj(nis, i), Rn, Ris->proj(nis, i), false);
        if (staged[i] && staged[i]->levels && !staged[i]->shared)
            siblings_.emplace_back(Sibling{old_is->proj(nis, i), *staged[i], i, maps->proj(nis, i)});
    }
    return slots(app, nis, Rn, Ris, Sis, Tis, maps, staged, edges);
}

std::array<const Def*, 5> LowerToMem::slots(const App* app,
                                            u64 nis,
                                            const Def* Rn,
                                            const Def* Ris,
                                            const Def* Sis,
                                            const Def* Tis,
                                            const Def* maps,
                                            std::span<const std::optional<Staged>> staged,
                                            std::span<const std::pair<u64, u64>> edges) {
    auto& w     = new_world();
    auto old_is = app->arg()->proj(2, 0);
    auto xs = DefVec(nis), sis = DefVec(nis), prods = DefVec(nis), fuse = DefVec(nis), work = DefVec(nis);
    for (size_t i = 0; i != nis; ++i) {
        auto r = Ris->proj(nis, i), T = Tis->proj(nis, i);
        auto& p = staged[i];
        fuse[i] = w.lit_nat(p && !p->shared ? 1 + p->contraction : 0);
        work[i] = w.lit_nat(p ? p->work : 0);
        if (p && p->shared) {
            // The slot's buffer is never read: the box a `Stage` around it holds is.
            auto shape = w.tuple(DefVec(*Lit::isa(r), [&](size_t) { return w.lit_nat(2); }));
            xs[i]      = buffer::op_alloc(r, shape, T, fresh_mem())->proj(2, 1);
            sis[i]     = shape;
            prods[i]   = p->prod;
            if (group_) {
                group_->members[member_].reads.emplace_back(group_->slots.size(), maps->proj(nis, i), *Lit::isa(r));
                group_->slots.emplace_back(Groups::Slot{
                    .by = p->member, .what = "shared", .uses = uses_[old_is->proj(nis, i)], .bytes = elem_bytes(T)});
            }
        } else if (p) {
            // The slot's buffer is never read; it only fills the call's signature.
            auto shape = w.tuple(DefVec(*Lit::isa(r), [&](size_t) { return w.lit_nat(2); }));
            xs[i]      = buffer::op_alloc(r, shape, T, fresh_mem())->proj(2, 1);
            sis[i]     = shape;
            prods[i]   = p->prod;
            if (group_) {
                group_->members[p->member].writes = group_->slots.size();
                group_->members[member_].reads.emplace_back(group_->slots.size(), maps->proj(nis, i), *Lit::isa(r));
                group_->slots.emplace_back(
                    Groups::Slot{.by = p->member, .uses = uses_[old_is->proj(nis, i)], .bytes = elem_bytes(T)});
            }
        } else {
            // Lowering it must not take the anchors of the slots staged before.
            xs[i] = whole(old_is->proj(nis, i));
            if (floats(old_is->proj(nis, i))) anchors_.emplace_back(xs[i]);
            sis[i]   = Sis->proj(nis, i);
            prods[i] = w.app(w.annex<tensor::prod_plain>(), {r, T});
            if (group_) group_read(member_, old_is->proj(nis, i), maps->proj(nis, i), Lit::isa(r).value_or(0));
        }
    }
    auto cheap = w.app(w.app(w.annex<tensor::stage_cheap>(), {w.lit_nat(nis), Rn, Ris, Tis}), {maps, w.tuple(work)});
    if (!edges.empty()) {
        auto after = std::vector<DefVec>(nis, DefVec(nis, w.lit_ff()));
        for (auto [k, i] : edges)
            after[k][i] = w.lit_tt();
        auto rows = DefVec(nis, [&](size_t k) { return w.tuple(after[k]); });
        cheap     = w.app(w.app(w.annex<tensor::stage_after>(), {w.lit_nat(nis), Rn}), {cheap, w.tuple(rows)});
    }
    return {w.tuple(xs), w.tuple(sis), w.tuple(prods), w.tuple(fuse), cheap};
}

const Def* LowerToMem::lower_pe_cpu(const App* app) {
    auto& w     = new_world();
    auto old_mr = map_red(app->callee()->as<App>());
    auto ranks  = old_mr.ranks();
    if (!ranks) return nullptr;
    auto c    = rewrite(app->callee())->as<App>();
    auto mr   = map_red(c);
    auto plan = PeCpu{};
    if (pe_cpu_plan(c, &plan, true) != w.lit_tt()) return nullptr;
    auto g_ = fe::Restore(group_, groups_ ? groups_->open() : nullptr);
    auto m_ = fe::Restore(member_, group_member(app, "cpu_tree", mr.Sr, ranks->ro, ranks->nloops(), true));
    if (group_) group_->slots.emplace_back(Groups::Slot{.bytes = elem_bytes(mr.Tp), .root = true});
    log().i("tile the contraction over {} with tensor.run_levels", mr.Sr);
    // A run-time extent has no static bound until a `Split` gives it one; the sentinel only loses every `min`.
    u64 rn      = ranks->nloops();
    auto extent = [&](size_t d) { return Lit::isa(mr.Sr->proj(rn, d)); };
    auto sizes  = w.tuple(DefVec(rn, [&](size_t d) { return w.lit_nat(extent(d).value_or(0)); }));
    auto caps   = w.tuple(
        DefVec(rn, [&](size_t d) { return extent(d) ? w.lit_nat(*extent(d)) : w.annex<tensor::levels_unbounded>(); }));
    auto dyn                           = w.tuple(DefVec(rn, [&](size_t d) { return w.lit_bool(!extent(d)); }));
    auto [levels, nlevels]             = cpu_levels(rn);
    auto members                       = fe::Restore(levels_members_, DefVec());
    auto ctx_                          = fe::Restore<std::optional<ShareCtx>>(share_ctx_, std::nullopt);
    auto [xs, sis, prods, fuse, cheap] = pe_slots(app, mr.Rn, mr.Ris, mr.Sis, mr.Tis, plan.maps, plan.a, !levels);
    auto tree = w.app(w.app(w.annex<tensor::cpu_tree>(), {mr.Rn, mr.Ro}),
                      {w.lit_nat(plan.bytes), plan.a, plan.dep, plan.unit_b, plan.step_b, plan.per_b, plan.lay_a, sizes,
                       dyn, fuse, cheap});
    if (levels) {
        auto n = w.lit_nat(nlevels);
        tree   = w.app(w.app(w.annex<tensor::sched_levels>(), {w.lit_nat(2), mr.Rn, n}),
                       {levels, w.lit_nat(ranks->ro - 2)});
        log().i("tile the contraction over {} at the levels {}", mr.Sr, levels);
    }
    if (group_) {
        auto& m = group_->members[member_];
        m.tree = tree, m.caps = caps, m.dyn = dyn;
    }

    if (log().level() >= fe::Log::Level::Verbose) {
        auto text = std::string();
        show_tree(text, tree, 0);
        auto root
            = show_root(mr.Ro, w.lit_nat_0(), sizes, caps, dyn, fuse, reads_of(w, mr.Rn, mr.Ris, plan.maps, 2), rn, 2);
        log().v("schedule tree: {} {}\n{}", root, show_maps(plan.maps, sis, mr.Ris, 2), text);
    }
    auto [cTo, ins_ty] = mr.comb->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
    auto memcomb       = w.app(w.app(w.annex<btensor::lift_mem>(), {cTo, ins_ty, cTo}), mr.comb);

    // An epilogue that keeps the type runs in the leaf that ends a tile's reduction.
    bool inner = Check::test_alpha(mr.To, mr.Tp) && !(ranks->nps == 0 && is_identity_post(old_mr.post));
    if (inner) log().i("map the epilogue in the leaf that ends each tile's reduction");
    auto [drain, sunk] = sinks_of(app);
    auto post_is       = inner ? epilogue_inputs(app) : w.tuple();
    // Contractions that differ only in their buffers share one function, which holds the tiled loops once.
    bool staged = std::ranges::any_of(fuse->projs(2), [](const Def* f) { return Lit::isa(f) != 0; });
    bool share  = w.driver().arg_nat("tensor", "pe-share").value_or(1) != 0 && !staged && !drain && !levels
               && dyn == w.tuple(DefVec(rn, [&](size_t) { return w.lit_ff(); }));
    if (share)
        for (auto [key, shared] : shared_)
            if (key == app->callee() || Check::test_alpha(key, app->callee())) {
                log().i("share the tiled loops of the contraction over {}", mr.Sr);
                auto [am, dst] = buffer::op_alloc(mr.Ro, mr.So, mr.To, anchored_mem())->projs<2>();
                auto [m, out]  = held(w.app(shared, {am, dst, xs, post_is}), dst)->projs<2>();
                return inner ? out : apply_post(app, m, out);
            }
    auto args = xs, pins = post_is;
    Lam* fn = nullptr;
    if (share) {
        // The caller allocates the output and keeps its handle, so that it also frees it.
        auto buf = buffer::type_buf(mr.Ro, mr.So, mr.To);
        auto M   = w.call<mem::M>(0);
        fn       = w.mut_lam(w.sigma({M, buf, xs->type(), post_is->type()}), M)->set("contraction");
        xs       = fn->var(4, 2);
        post_is  = fn->var(4, 3);
    }
    const Def* run = inner || drain ? w.annex<tensor::run_levels_post_group>() : w.annex<tensor::run_levels_with_group>();
    if (fn) run = inner ? w.annex<tensor::run_levels_at>() : w.annex<tensor::run_levels_into>();
    run = w.app(run, {mr.nis, mr.To, mr.Ro, mr.Rn, mr.Tis, mr.Ris, sis});
    if (fn && inner)
        run = w.app(run, {mr.So, mr.Sr, w.tuple(DefVec(rn, [&](size_t) { return w.lit_nat_0(); }))});
    else
        run = w.app(run, {mr.So, mr.Sr});
    if (inner || drain) {
        auto [post, epi, eager] = inner ? epilogue(app, post_is) : no_epilogue(mr.To, mr.Ro, mr.So);
        auto take
            = w.app(w.app(w.annex<btensor::lift_mem>(), {mr.To, mr.To, mr.To}), w.app(w.annex<tensor::take>(), mr.To));
        run = w.app(run, {memcomb, mr.init, post});
        run = w.app(run, {take, w.lit_nat_0(), w.lit_bool(inner)});
        run = w.app(run, {epi, eager, drain ? drain : no_drain(mr.To, mr.Ro, mr.So), w.lit_bool(drain)});
    } else {
        run = w.app(run, {memcomb, mr.init});
    }
    run = w.app(run, mr.map_out);
    if (fn && !inner) {
        run = w.app(run, {plan.maps, prods});
    } else if (fn) {
        auto g = levels_group();
        run    = w.app(run, {plan.maps, prods, g, w.app(w.annex<tensor::levels_no_env>(), g)});
    } else {
        run = w.app(run, {plan.maps, prods, levels_group()});
    }
    run = w.app(run, {tree, caps, dyn});
    const Def* res;
    if (fn) {
        fn->set(false, w.app(run, {fn->var(4, 0), fn->var(4, 1), xs})->proj(2, 0));
        shared_.emplace_back(app->callee(), fn);
        auto [am, dst] = buffer::op_alloc(mr.Ro, mr.So, mr.To, anchored_mem())->projs<2>();
        res            = held(w.app(fn, {am, dst, args, pins}), dst);
    } else {
        res = w.app(run, {anchored_mem(), xs});
    }
    auto [m, out] = res->projs<2>();
    fill(sunk, m);
    return inner ? out : apply_post(app, m, out);
}

const Def* LowerToMem::held(const Def* m, const Def* dst) {
    auto& w        = new_world();
    auto [r, s, T] = Axm::isa<buffer::Buf>(dst->type())->args<3>();
    return w.app(w.app(w.annex<buffer::sync>(), {r, s, T}), {m, dst});
}

const Def* LowerToMem::epilogue_inputs(const App* app) {
    auto old_ps  = app->arg()->proj(2, 1);
    auto post_is = whole(old_ps);
    // Only the leaves read an epilogue input, which would compute it again.
    auto nps = old_ps->num_projs();
    for (size_t j = 0; j != nps; ++j)
        if (auto x = post_is->proj(nps, j); floats(old_ps->proj(nps, j)) && Axm::isa<buffer::Buf>(x->type()))
            anchors_.emplace_back(x);
    return post_is;
}

std::array<const Def*, 3> LowerToMem::epilogue(const App* app, const Def* post_is) {
    auto& w              = new_world();
    auto mr              = map_red(rewrite(app->callee())->as<App>());
    auto [pTo, pexts_ty] = mr.post->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
    auto mempost         = w.app(w.app(w.annex<btensor::lift_mem>(), {pTo, pexts_ty, mr.Tp}), mr.post);
    auto epi             = w.app(
        w.app(w.app(w.annex<tensor::levels_epilogue>(), {mr.To, mr.Ro, mr.So}), {mr.nps, mr.Tps, mr.Rps, mr.Sps}),
        {mempost, mr.post_maps, post_is});
    // Without inputs, the epilogue may also run inside a leaf that spans the whole reduction.
    bool eager = Lit::isa(mr.nps) == 0;
    return {eager ? mempost : w.app(w.annex<btensor::id>(), mr.To), epi, w.lit_bool(eager)};
}

const Def* LowerToMem::apply_post(const App* app, const Def* m, const Def* out) {
    auto& w     = new_world();
    auto old_mr = map_red(app->callee()->as<App>());
    if (old_mr.ranks()->nps == 0 && is_identity_post(old_mr.post)) return out;
    auto mr      = map_red(rewrite(app->callee())->as<App>());
    auto post_is = rewrite(app->arg()->proj(2, 1));

    // Apply fused epilogue as a pointwise pass (in-place when To == Tp).
    auto [pTo, pexts_ty] = mr.post->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
    auto mempost         = w.app(w.app(w.annex<btensor::lift_mem>(), {pTo, pexts_ty, mr.Tp}), mr.post);
    auto take_fn         = w.app(w.annex<tensor::take>(), mr.To);
    auto memtake         = w.app(w.app(w.annex<btensor::lift_mem>(), {mr.To, mr.To, mr.To}), take_fn);
    auto each            = w.app(w.annex<affine::id>(), mr.Ro);
    auto sched_e         = w.app(w.annex<btensor::mk_sched>(), w.tuple({mr.Ro, w.lit_nat_0()}));
    bool same_ty         = Check::test_alpha(mr.To, mr.Tp);
    const Def* dst_p     = out;
    if (!same_ty) std::tie(m, dst_p) = buffer::op_alloc(mr.Ro, mr.So, mr.Tp, m)->projs<2>();

    const Def* pass = w.annex<btensor::map_reduce_post>();
    pass            = w.app(pass, {w.lit_nat_1(), mr.nps});
    pass            = w.app(pass, {mr.To, mr.Tp, mr.Ro, mr.Ro, sched_e->type()});
    pass            = w.app(pass, {mr.So, mr.So, sched_e});
    pass            = w.app(pass, {mr.To, mr.Ro, mr.So, mr.Tps, mr.Rps, mr.Sps});
    pass            = w.app(pass, mr.To);
    pass            = w.app(pass, {memtake, mr.init, mempost});
    pass            = w.app(pass, each);
    pass            = w.app(pass, {each, mr.post_maps});
    return w.app(pass, {m, dst_p, out, post_is})->proj(2, 1);
}

namespace {

/// Whether @p map_out writes a cell at its loops.
bool writes_loops(const Def* map_out, const Def* Rn, const Def* Ro) {
    auto loops = out_loops(map_out, Rn, Ro);
    if (!loops) return false;
    for (u64 e = 0; e != loops->size(); ++e)
        if ((*loops)[e] != e) return false;
    return true;
}

/// Whether the coordinates of @p map are loops in their order, which reads the input as it lies in memory.
bool reads_loops(World& w, const Def* map, const Def* Rn, const Def* r) {
    auto a  = aff_canon(map, Rn, r);
    auto rn = Lit::isa(Rn), m = Lit::isa(r);
    if (!a || !rn || !m) return false;
    // `aff_loop` gives the number of loops for any row but a loop coordinate.
    auto loops = w.app(w.app(w.annex<tensor::aff_perm_raw>(), {Rn, r}), a)->proj(2, 1);
    auto prev  = std::optional<u64>();
    for (u64 i = 0; i != *m; ++i) {
        auto l = Lit::isa(loops->proj(*m, i));
        if (!l || *l >= *rn || (prev && *l <= *prev)) return false;
        prev = *l;
    }
    return true;
}

} // namespace

const Def* LowerToMem::lower_pe_generic(const App* app) {
    auto& w = new_world();
    // `run_levels` tiles for a CPU; a GPU pipeline launches the map-reduce as a kernel instead.
    if (w.driver().is_loaded("gpu") || !w.driver().arg_nat("tensor", "pe-generic").value_or(1)) return nullptr;
    auto ranks = map_red(app->callee()->as<App>()).ranks();
    if (!ranks) return nullptr;
    auto c    = rewrite(app->callee())->as<App>();
    auto mr   = map_red(c);
    auto plan = PeGeneric{};
    if (!pe_generic_plan(c, &plan)) return nullptr;
    u64 rn = ranks->nloops();
    // A lone leaf would bound a run-time extent's scratch tile by nothing.
    for (u64 d = 0; d != rn; ++d)
        if (!Lit::isa(mr.Sr->proj(rn, d))) return nullptr;
    auto g_ = fe::Restore(group_, groups_ ? groups_->open() : nullptr);
    auto m_ = fe::Restore(member_, group_member(app, "generic_tree", mr.Sr, ranks->ro, rn, false));
    if (group_) group_->slots.emplace_back(Groups::Slot{.bytes = elem_bytes(mr.Tp), .root = true});

    auto nis                           = ranks->nis;
    auto [levels, nlevels]             = cpu_levels(rn);
    auto N                             = w.lit_nat(nis);
    auto pending                       = anchors_.size();
    auto members                       = fe::Restore(levels_members_, DefVec());
    auto ctx_                          = fe::Restore<std::optional<ShareCtx>>(share_ctx_, std::nullopt);
    auto [xs, sis, prods, fuse, cheap] = generic_slots(app, mr.Rn, mr.Ris, mr.Sis, mr.Tis, plan.maps);
    // An elementwise map that stages no producer, drains into no consumer and reads its inputs at its loops leaves a
    // tree nothing to decide.
    bool staged = std::ranges::any_of(fuse->projs(nis), [](const Def* f) { return Lit::isa(f) != 0; });
    bool direct = ranks->ro == rn && !staged && !levels && !pushes(app)
               && writes_loops(btensor::MapRedPost::of(c).map_out, mr.Rn, mr.Ro);
    for (size_t i = 0; i != nis && direct; ++i)
        direct = reads_loops(w, plan.maps->proj(nis, i), mr.Rn, mr.Ris->proj(nis, i));
    if (direct) {
        anchors_.resize(pending);
        if (group_) group_->live = false;
        return nullptr;
    }
    bool inner = Check::test_alpha(mr.To, mr.Tp);
    auto lanes = inner ? plan.lanes : w.lit_nat_0();
    auto dyn   = w.tuple(DefVec(rn, [&](size_t) { return w.lit_ff(); }));
    auto tree
        = w.app(w.app(w.app(w.annex<tensor::generic_tree>(), {N, mr.Rn, mr.Ro}),
                      {plan.red_unit, plan.out_unit, plan.wdim, plan.rdim, lanes, plan.bytes, plan.outer, fuse, cheap}),
                {mr.Sr, dyn});
    if (levels)
        tree = w.app(w.app(w.app(w.annex<tensor::sched_with_levels>(), {N, mr.Rn, w.lit_nat(nlevels)}), levels), tree);
    if (group_) {
        auto& m = group_->members[member_];
        m.tree = tree, m.caps = mr.Sr, m.dyn = dyn;
    }
    log().i("tile the map-reduce over {} with tensor.run_levels{}", mr.Sr, levels ? " at the given levels" : "");
    if (log().level() >= fe::Log::Level::Verbose) {
        auto text = std::string();
        show_tree(text, tree, 0);
        auto root
            = show_root(mr.Ro, lanes, mr.Sr, mr.Sr, dyn, fuse, reads_of(w, mr.Rn, mr.Ris, plan.maps, nis), rn, nis);
        log().v("schedule tree: {} {}\n{}", root, show_maps(plan.maps, sis, mr.Ris, nis), text);
    }

    auto [cTo, ins_ty] = mr.comb->type()->as<Pi>()->dom()->proj(2, 0)->projs<2>();
    auto memcomb       = w.app(w.app(w.annex<btensor::lift_mem>(), {cTo, ins_ty, cTo}), mr.comb);

    // The leaves, which may also merge partial results, run an epilogue that keeps the type.
    auto old_mr        = map_red(app->callee()->as<App>());
    bool plain         = ranks->nps == 0 && is_identity_post(old_mr.post);
    auto merge         = plan.merge ? w.app(w.annex<tensor::levels_merge>(), mr.To) : nullptr;
    merge              = merge ? w.app(merge, plan.merge)
                               : w.app(w.app(w.annex<btensor::lift_mem>(), {mr.To, mr.To, mr.To}),
                                       w.app(w.annex<tensor::take>(), mr.To));
    auto [drain, sunk] = sinks_of(app);
    const Def* run     = inner || drain ? w.annex<tensor::run_levels_post_group>()
                                        : w.annex<tensor::run_levels_with_group>();
    run                = w.app(run, {mr.nis, mr.To, mr.Ro, mr.Rn, mr.Tis, mr.Ris, sis});
    run                = w.app(run, {mr.So, mr.Sr});
    if (inner || drain) {
        auto [post, epi, eager] = inner ? epilogue(app, epilogue_inputs(app)) : no_epilogue(mr.To, mr.Ro, mr.So);
        run                     = w.app(run, {memcomb, mr.init, post});
        run                     = w.app(run, {merge, lanes, w.lit_bool(inner && !plain)});
        run = w.app(run, {epi, eager, drain ? drain : no_drain(mr.To, mr.Ro, mr.So), w.lit_bool(drain)});
    } else {
        run = w.app(run, {memcomb, mr.init});
    }
    run           = w.app(run, mr.map_out);
    run           = w.app(run, {plan.maps, prods, levels_group()});
    run           = w.app(run, {tree, mr.Sr, dyn});
    auto [m, out] = w.app(run, {anchored_mem(), xs})->projs<2>();
    fill(sunk, m);
    return inner ? out : apply_post(app, m, out);
}

std::array<const Def*, 3> LowerToMem::no_epilogue(const Def* To, const Def* Ro, const Def* So) {
    auto& w = new_world();
    return {w.app(w.annex<btensor::id>(), To), w.app(w.annex<tensor::levels_no_epilogue>(), {To, Ro, So}), w.lit_tt()};
}

const Def* LowerToMem::no_drain(const Def* To, const Def* Ro, const Def* So) {
    return new_world().app(new_world().annex<tensor::levels_no_drain>(), {To, Ro, So});
}

void LowerToMem::fill(const fe::Vector<std::pair<const App*, const Def*>>& sunk, const Def* m) {
    auto& w = new_world();
    for (auto [consumer, out] : sunk) {
        auto [r, s, T]     = Axm::isa<buffer::Buf>(out->type())->args<3>();
        drained_[consumer] = w.app(w.app(w.annex<buffer::sync>(), {r, s, T}), {m, out});
    }
}

const Def* LowerToMem::lower_view(const App* app) {
    auto& w = new_world();
    auto pr = is_pure_read(app);
    if (!pr || !w.driver().arg_nat("tensor", "pe-view").value_or(1)) return nullptr;
    // A caller frees what it passes and what it gets back, so a view of a parameter could be freed twice.
    auto base = pr->src->isa<Extract>() ? pr->src->as<Extract>()->tuple() : pr->src;
    if (base->isa<Var>()) return nullptr;
    auto mr = map_red(rewrite(app->callee())->as<App>());
    auto R = rewrite(pr->R), S = rewrite(pr->S);
    auto ri = Lit::isa(R), ro = Lit::isa(mr.Ro);
    auto si = ri ? lit_projs(S, *ri) : std::nullopt;
    auto so = ro ? lit_projs(mr.So, *ro) : std::nullopt;
    if (!si || !so
        || std::ranges::fold_left(*si, u64(1), std::multiplies{})
               != std::ranges::fold_left(*so, u64(1), std::multiplies{}))
        return nullptr;
    auto expected = w.app(w.app(w.annex<tensor::reshape_aff>(), {R, mr.Ro}), {S, mr.So});
    auto a        = aff_canon(rewrite(pr->aff), mr.Ro, R);
    if (!a || a != aff_canon(expected, mr.Ro, R)) return nullptr;
    auto src = rewrite(pr->src);
    if (!Axm::isa<buffer::Buf>(src->type())) return nullptr;
    log().i("view the row-major reshape of {} as {}", S, mr.So);
    return w.app(w.app(w.annex<buffer::alias>(), {mr.Ro, mr.So, mr.To}), {R, S, src});
}

const Def* LowerToMem::lower_map_reduce(const App* app) {
    if (auto out = fe::lookup(scoped_, app)) return out;
    if (auto out = lower_scope(app)) return out;
    claimed_.emplace(app);
    if (auto out = drained(app)) return out;
    if (auto out = lower_view(app)) return out;
    if (auto pe = lower_pe_cpu(app)) return pe;
    if (auto pe = lower_pe_generic(app)) return pe;
    // Thin bufferization: map the SSA `tensor.map_reduce_post` onto the buffer-world `btensor.map_reduce_post`,
    // reusing the (rewritten) meta. The loop generation lives in the btensor plugin (`btensor.lower_map_reduce`).
    auto& w            = new_world();
    auto c             = rewrite(app->callee())->as<App>();
    auto args          = rewrite(app->arg()); // (is, post_is): the (bufferized) input buffers
    auto [is, post_is] = args->projs<2>();

    auto mr = map_red(c);

    // Wrap the pure tensor combiner `Fn [To, «nis; Tis»] → To` into the mem-threaded combiner
    // `Fn [mem.M 0, To, «nis; Tis»] → [mem.M 0, To]` that `btensor.map_reduce_post` expects.
    auto mem_ty           = w.call<mem::M>(0);
    auto inner            = mr.comb->type()->as<Pi>()->dom()->proj(2, 0); // [To, «nis; Tis»]
    auto [cTo, ins_ty]    = inner->projs<2>();
    auto memcomb          = w.mut_fun(w.sigma({mem_ty, cTo, ins_ty}), w.sigma({mem_ty, cTo}))->set("memComb");
    auto [cdata, cret]    = memcomb->vars<2>();
    auto [cm, cacc, cins] = cdata->projs<3>();
    auto after            = w.mut_con(cTo)->set("afterComb");
    after->app(true, cret, w.tuple({cm, after->var()}));
    memcomb->set(true, w.app(mr.comb, w.tuple({w.tuple({cacc, cins}), after})));

    // Likewise wrap the pure epilogue `Fn [To, «nps; Tps»] → Tp` into
    // `Fn [mem.M 0, To, «nps; Tps»] → [mem.M 0, Tp]`.
    auto pTp               = mr.Tp;
    auto pin               = mr.post->type()->as<Pi>()->dom()->proj(2, 0); // [To, «nps; Tps»]
    auto [pTo, pexts_ty]   = pin->projs<2>();
    auto mempost           = w.mut_fun(w.sigma({mem_ty, pTo, pexts_ty}), w.sigma({mem_ty, pTp}))->set("memPost");
    auto [pdata, pret]     = mempost->vars<2>();
    auto [pm, pacc, pexts] = pdata->projs<3>();
    auto pafter            = w.mut_con(pTp)->set("afterPost");
    pafter->app(true, pret, w.tuple({pm, pafter->var()}));
    mempost->set(true, w.app(mr.post, w.tuple({w.tuple({pacc, pexts}), pafter})));

    // NB: no `w.call` here — the meta groups are *forwarded* from the tensor op on purpose. Leaving them to
    // inference would re-derive `{Tis, Ris, Sis}` from the `buffer.Buf` operands, whose literal size-1 axes are
    // already folded away, so they would no longer agree with the logical shapes the loop generation iterates.
    auto op        = w.annex<btensor::map_reduce_post>();
    op             = w.app(op, mr.nis_nps);
    op             = w.app(op, mr.meta);
    op             = w.app(op, mr.shapes);
    op             = w.app(op, mr.in_tys);
    op             = w.app(op, mr.To);
    op             = w.app(op, w.tuple({memcomb, mr.init, mempost}));
    op             = w.app(op, mr.map_out);
    op             = w.app(op, mr.maps_all);
    auto [am, dst] = buffer::op_alloc(mr.Ro, mr.So, mr.Tp, fresh_mem())->projs<2>();
    auto [m, out]  = w.app(op, w.tuple({am, dst, is, post_is}))->projs<2>();
    return out;
}

const Def* LowerToMem::lower_pad(const App* app) {
    // Thin bufferization: map the SSA `tensor.pad` onto the buffer-world `btensor.pad`.
    // The loop generation lives in the btensor plugin (`btensor.lower_map_reduce`).
    auto& w             = new_world();
    auto c              = rewrite(app->callee())->as<App>();
    auto [input, value] = rewrite(app->arg())->projs<2>();

    auto [Tr, s_in, params] = c->uncurry_args<3>();
    auto [T, r]             = Tr->projs<2>();
    auto [mode, lo, hi]     = params->projs<3>();

    auto r_l = Lit::isa<u64>(r);
    if (!r_l) app->blame("cannot bufferize: pad requires a literal rank").bail();

    // The LOGICAL output shape `s_out#d = lo#d + s_in#d + hi#d` — the loop generation iterates it, so it
    // must keep size-1 axes (the result type's `Buf` folds them away and cannot be used here).
    auto add = [&](const Def* a, const Def* b) { return w.call(core::nat::add, Defs{a, b}); };
    DefVec so(*r_l, [&](size_t d) { return add(add(lo->proj(*r_l, d), s_in->proj(*r_l, d)), hi->proj(*r_l, d)); });
    auto s_out = w.tuple(so);

    // `{T, r}` is inferred: `s_in` pins `r`, and `input`'s `buffer.Buf (r, s_in, T)` pins `T`.
    auto [am, dst] = buffer::op_alloc(r, s_out, T, mem_after(app->arg(), w.tuple({input, value})))->projs<2>();
    // A constant pad fills its box like the producer a consumer stages, which writes the interior without a clamp.
    // A GPU pipeline launches the pad as a kernel instead.
    if (auto tile = w.driver().is_loaded("gpu") ? nullptr : tile_of(app); tile && tile->proj(4, 0) == w.lit_tt()) {
        auto fill = w.app(w.app(w.app(w.annex<tensor::prod_fill>(), {r, T}), s_out), tile->proj(4, 1));
        return w.app(fill, {am, dst})->proj(2, 1);
    }
    auto [m, out] = w.call<btensor::pad>(s_in, Defs{mode, lo, hi}, s_out, Defs{am, dst, input, value})->projs<2>();
    return out;
}

const Def* LowerToMem::lower_concat(const App* app) {
    // Thin bufferization: map the SSA `tensor.concat` onto the buffer-world `btensor.concat`.
    // The loop generation lives in the btensor plugin (`btensor.lower_map_reduce`).
    auto& w  = new_world();
    auto c   = rewrite(app->callee())->as<App>();
    auto arg = rewrite(app->arg());

    auto [TnisR, ax, Sis] = c->uncurry_args<3>();
    auto [T, nis, r]      = TnisR->projs<3>();

    auto nis_l = Lit::isa<u64>(nis);
    auto r_l   = Lit::isa<u64>(r);
    auto ax_l  = Lit::isa<u64>(ax);
    if (!nis_l || !r_l || !ax_l)
        app->blame("cannot bufferize: concat requires literal operand count, rank and axis").bail();

    // The logical output shape retains size-1 axes for loop generation.
    u64 sum_ax = 0;
    for (u64 i = 0; i < *nis_l; ++i) {
        auto e = Lit::isa<u64>(Sis->proj(*nis_l, i)->proj(*r_l, *ax_l));
        if (!e) app->blame("cannot bufferize: concat requires literal extents along its axis").bail();
        sum_ax += *e;
    }
    DefVec so(*r_l, [&](size_t d) { return d == *ax_l ? w.lit_nat(sum_ax) : Sis->proj(*nis_l, 0)->proj(*r_l, d); });
    auto s_out = w.tuple(so);

    // NB: `{T, nis, r}` and `{Sis}` cannot be left to inference (hence no `w.call` here). `Sis` holds the
    // *logical* per-input shapes, but the operands are `buffer.Buf` handles with their literal size-1 axes
    // already folded away — unifying `buffer.Buf (r, Sis#i, T)` against a folded handle fails, because the
    // left-hand side only folds once `Sis#i` is known. Passing the logical shapes makes both sides fold alike.
    auto op        = w.annex<btensor::concat>();
    op             = w.app(op, w.tuple({T, nis, r}));
    op             = w.app(op, ax);
    op             = w.app(op, Sis);
    op             = w.app(op, s_out);
    auto [am, dst] = buffer::op_alloc(r, s_out, T, mem_after(app->arg(), arg))->projs<2>();
    auto [m, out]  = w.app(op, w.tuple({am, dst, arg}))->projs<2>();
    return out;
}

void LowerToMem::lower_element_refs(const Def* body) {
    DefSet outside, inside;
    MutSet elems;
    fe::Vector<std::pair<const Def*, bool>> stack{{body, false}};
    fe::Vector<const App*> ops;
    while (!stack.empty()) {
        auto [d, in] = stack.back();
        stack.pop_back();
        if (!(in ? inside : outside).emplace(d).second) continue;
        if (auto lam = d->isa_mut<Lam>()) {
            if (Pi::isa_cn(lam->type()) || !lam->is_set() || lam->is_closed()) continue;
            elems.emplace(lam);
            in = true;
        } else if (d->isa_mut()) {
            continue;
        } else if (auto app = d->isa<App>(); in && app && wants_fresh_mem(app)) {
            ops.emplace_back(app);
        }
        for (auto op : d->ops())
            stack.emplace_back(op, in);
    }
    std::ranges::sort(ops, GIDLt<const Def*>());
    for (auto op : ops)
        if (std::ranges::none_of(op->free_vars(), [&](const Var* v) { return elems.contains(v->binder()); }))
            rewrite(op);
}

const Def* LowerToMem::lower_scan(const App* app) {
    auto& w                       = new_world();
    auto [meta, shapes, step_arg] = app->callee()->as<App>()->uncurry_args<3>();
    auto n                        = rewrite(meta->proj(5, 2));
    auto input                    = rewrite(app->arg(2, 0));
    auto init                     = rewrite(app->arg(2, 1));
    auto step                     = rewrite(step_arg);
    auto step_dom                 = Pi::isa_cn(step->type())->dom();
    auto done_ty                  = Pi::isa_cn(step_dom->proj(3, 2))->dom();
    auto out_ty                   = buf_of(app->type()->proj(2, 0));
    auto [iro, iso, ioT]          = Axm::isa<buffer::Buf>(input->type())->args<3>();
    auto [bro, bso, boT]          = Axm::isa<buffer::Buf>(out_ty)->args<3>();
    auto mem_ty                   = w.call<mem::M>(0);
    auto state_ty                 = init->type();

    // Input and initial state are parameters, so that a buffer op another scan shares does not land in this loop.
    auto res_ty = w.sigma({mem_ty, out_ty, state_ty});
    auto fun    = w.mut_fun(w.sigma({mem_ty, input->type(), state_ty}), res_ty)->set("tensor_scan");
    // The loop is called from the enclosing continuation, not where its result is first referenced (a `generate`'s
    // element body, say).
    auto call_mem = fresh_mem();
    auto result   = w.mut_con(res_ty)->set("scan_result");
    pending_.push_back(result);
    calls_[result] = w.app(fun, w.tuple({w.tuple({call_mem, input, init}), result}));

    auto [args, ret]              = fun->vars<2>();
    auto [fun_mem, in_arg, state] = args->projs<3>();
    auto [alloc_mem, out]         = buffer::op_alloc(bro, bso, boT, fun_mem)->projs<2>();

    // The loop threads its memory through every continuation; only the step, a tensor function without one, leaves it
    // to `mem.add_mem`.
    auto loop_ty = w.sigma({mem_ty, w.type_i64(), out_ty, state_ty});
    auto head    = w.mut_con(loop_ty)->set("scan_head");
    auto body    = w.mut_con(loop_ty)->set("scan_body");
    auto exit    = w.mut_con(loop_ty)->set("scan_exit");
    auto cmp     = w.call(core::icmp::ul, Defs{head->var(4, 1), w.call<core::bitcast>(w.type_i64(), n)});
    head->branch(false, cmp, body, exit, head->var());
    exit->app(false, ret, w.tuple({exit->var(4, 0), exit->var(4, 2), exit->var(4, 3)}));
    fun->set(false, w.app(head, w.tuple({alloc_mem, w.lit_i64(0), out, state})));

    auto [body_mem, at, acc, carry] = body->vars<4>();
    auto done                       = w.mut_con(done_ty)->set("scan_step");
    auto [slice, next_state]        = done->var()->projs<2>();
    auto done_mem                   = mem::mem_var(done);
    auto step_mem                   = done_mem ? done_mem : bot_mem();
    const Def* written              = nullptr;
    if (auto slice_buf = Axm::isa<buffer::Buf>(slice->type())) {
        auto [sro, sso, soT] = slice_buf->args<3>();
        written              = buffer::op_update_leading_slice(boT, n, bro, bso, sro, sso, step_mem, acc, at, slice);
    } else {
        // Every axis of a position folded away, so the output is one-dimensional and a position is one element.
        written = buffer::op_write(bro, bso, boT, step_mem, acc, w.call(core::conv::u, n, at), slice);
    }
    auto next                       = w.call(core::wrap::add, core::Mode::nsuw, Defs{at, w.lit_i64(1)});
    auto [written_mem, written_out] = written->projs<2>();
    done->app(false, head, w.tuple({written_mem, next, written_out, next_state}));

    const Def* element = nullptr;
    if (auto elem_buf = Axm::isa<buffer::Buf>(step_dom->proj(3, 0))) {
        auto [ero, eso, eoT] = elem_buf->args<3>();
        element              = buffer::op_leading_slice(eoT, n, iro, iso, ero, eso, in_arg, at);
    } else {
        element = buffer::op_read(iro, iso, ioT, body_mem, in_arg, w.call(core::conv::u, n, at))->proj(2, 1);
    }
    body->app(false, step, w.tuple({element, carry, done}));

    auto [res_mem, res_out, res_state] = result->vars<3>();
    return w.tuple({res_out, res_state});
}

const Def* LowerToMem::lower_gather(const App* app) {
    auto& w = new_world();
    auto c  = rewrite(app->callee())->as<App>();

    auto [Tr, shapes, dim] = c->uncurry_args<3>();
    auto [T, r]            = Tr->projs<2>();
    auto [s_src, s_idx]    = shapes->projs<2>();
    if (!check_gather_shape_constraints(app, r, dim, s_src, s_idx))
        app->blame("cannot bufferize: gather requires a literal axis and proven non-axis shape bounds").bail();
    auto [old_input, old_index] = app->args<2>();
    auto input                  = rewrite(old_input);
    auto index                  = rewrite(old_index);

    auto op                 = w.app(w.annex<btensor::gather>(), {T, r});
    auto [am, dst]          = buffer::op_alloc(r, s_idx, T, mem_after(app->arg(), w.tuple({input, index})))->projs<2>();
    auto [out_mem, out_buf] = w.call(op, Defs{s_src, s_idx}, dim, Defs{am, dst, input, index})->projs<2>();
    return out_buf;
}

const Def* LowerToMem::lower_scatter(const App* app) {
    auto& w = new_world();
    auto c  = rewrite(app->callee())->as<App>();

    auto [Tr, shapes, dim]         = c->uncurry_args<3>();
    auto [T, r]                    = Tr->projs<2>();
    auto [s_src, s_idx, s_updates] = shapes->projs<3>();
    if (!check_scatter_shape_constraints(app, r, dim, s_src, s_idx, s_updates))
        app->blame("cannot bufferize: scatter requires a literal axis and proven index shape bounds").bail();
    auto [old_input, old_index, old_updates] = app->args<3>();
    auto input                               = rewrite(old_input);
    auto index                               = rewrite(old_index);
    auto updates                             = rewrite(old_updates);

    auto op        = w.app(w.annex<btensor::scatter>(), {T, r});
    auto [am, dst] = buffer::op_alloc(r, s_src, T, mem_after(app->arg(), w.tuple({input, index, updates})))->projs<2>();
    auto [out_mem, out_buf]
        = w.call(op, Defs{s_src, s_idx, s_updates}, dim, Defs{am, dst, input, index, updates})->projs<2>();
    return out_buf;
}

} // namespace mim::plug::tensor::phase
