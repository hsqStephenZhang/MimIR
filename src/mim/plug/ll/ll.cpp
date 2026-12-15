#include "mim/plug/ll/ll.h"

#include <ranges>
#include <string>

#include <mim/config.h>
#include <mim/phase.h>
#include <mim/plugin.h>

#include <mim/plug/amx/amx.h>
#include <mim/plug/core/core.h>
#include <mim/plug/omp/omp.h>

namespace mim::plug::ll {

using namespace std::string_literals;

namespace clos = mim::plug::clos;
namespace core = mim::plug::core;
namespace omp  = mim::plug::omp;
namespace vecp = mim::plug::vec;

/// Pipeline phase for `ll.drop_hints`.
class DropHints : public RWPhase {
public:
    using RWPhase::RWPhase;

private:
    const Def* rewrite_imm_App(const App* app) final {
        if (Axm::isa<vec>(app) || Axm::isa<novec>(app)) return rewrite(app->arg());
        return RWPhase::rewrite_imm_App(app);
    }
};

/// Pipeline phase for `ll.emit`.
/// Writes the LLVM IR of the fully lowered world to `<world>.ll` (or `a.ll` if the world is unnamed).
/// The output path can be overridden via [`-X ll:o=<file>`](@ref xarg_ll) or `-X ll:output=<file>`.
/// `<file>` may be `-` for stdout.
/// The runtime-wrapper linking mode is selected via `-X ll:rt=embed` (default) or `-X ll:rt=extern`.
class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        world().log().d("ll backend args: {}", fe::Join(args()));

        auto name = world().name() ? world().name().str() : "a"s;
        auto path = name + ".ll"s;
        if (auto o = arg_value(args(), "o", "output")) path = *o;
        auto rt = arg_rt(args());

        auto out     = Out(path);
        auto emitter = Emitter(world(), "llvm_emitter", *out.os());
        emitter.rt_mode(rt);
        // The omp plugin's runtime module carries this plugin's wrappers as well; a spliced module must be one file.
        auto rt_module = world().driver().is_loaded("omp") ? "omp_rt.ll" : "ll_rt.ll";
        if (rt == Emitter::Rt::embed) emitter.load_rt_module(rt_module);
        emitter.run();
    }
};

/*
 * Heavy, target-independent emitter methods.
 * These live here (compiled once into libmim_ll) instead of the header so that
 * libmim_nvptx does not recompile them; nvptx reaches them via the
 * `extern "C"` shims below, looked up with GET_FUN_PTR (see ll.h).
 */

static nat_t idx_bitwidth(const Def* type) { return Idx::size2bitwidth(Idx::isa(type)); }

static std::optional<nat_t> direct_simd_elem_align(std::optional<std::pair<nat_t, const Def*>> simd) {
    if (!simd) return std::nullopt;
    auto elem = simd->second;
    if (math::isa_bf16(elem)) return 2;
    if (auto w = math::isa_f(elem); w && (*w == 16 || *w == 32 || *w == 64)) return *w / 8;
    if (elem->isa<Nat>()) return 8;
    if (Idx::isa(elem)) {
        auto bw = idx_bitwidth(elem);
        if (bw == 8 || bw == 16 || bw == 32 || bw == 64) return bw / 8;
    }
    return std::nullopt;
}

static std::string fmath_flags(math::Mode mode) {
    if (mode == math::Mode::fast) return " fast";
    std::string flags;
    // clang-format off
    if (fe::has_flag(mode, math::Mode::nnan    )) flags += " nnan";
    if (fe::has_flag(mode, math::Mode::ninf    )) flags += " ninf";
    if (fe::has_flag(mode, math::Mode::nsz     )) flags += " nsz";
    if (fe::has_flag(mode, math::Mode::arcp    )) flags += " arcp";
    if (fe::has_flag(mode, math::Mode::contract)) flags += " contract";
    if (fe::has_flag(mode, math::Mode::afn     )) flags += " afn";
    if (fe::has_flag(mode, math::Mode::reassoc )) flags += " reassoc";
    // clang-format on
    return flags;
}

static const char* ncmp_pred(core::ncmp id) {
    switch (id) {
            // clang-format off
        case core::ncmp::e:  return "eq";
        case core::ncmp::ne: return "ne";
        case core::ncmp::g:  return "ugt";
        case core::ncmp::ge: return "uge";
        case core::ncmp::l:  return "ult";
        case core::ncmp::le: return "ule";
        // clang-format on
        default: return nullptr;
    }
}

static const char* icmp_pred(core::icmp id) {
    switch (id) {
            // clang-format off
        case core::icmp::e:   return "eq";
        case core::icmp::ne:  return "ne";
        case core::icmp::sg:  return "sgt";
        case core::icmp::sge: return "sge";
        case core::icmp::sl:  return "slt";
        case core::icmp::sle: return "sle";
        case core::icmp::ug:  return "ugt";
        case core::icmp::uge: return "uge";
        case core::icmp::ul:  return "ult";
        case core::icmp::ule: return "ule";
        // clang-format on
        default: return nullptr;
    }
}

static const char* fcmp_pred(math::cmp id) {
    switch (id) {
            // clang-format off
        case math::cmp::  e: return "oeq";
        case math::cmp::  l: return "olt";
        case math::cmp:: le: return "ole";
        case math::cmp::  g: return "ogt";
        case math::cmp:: ge: return "oge";
        case math::cmp:: ne: return "one";
        case math::cmp::  o: return "ord";
        case math::cmp::  u: return "uno";
        case math::cmp:: ue: return "ueq";
        case math::cmp:: ul: return "ult";
        case math::cmp::ule: return "ule";
        case math::cmp:: ug: return "ugt";
        case math::cmp::uge: return "uge";
        case math::cmp::une: return "une";
        // clang-format on
        default: return nullptr;
    }
}

std::string Emitter::convert_impl(const Def* type, bool simd) {
    if (auto s = fe::lookup(types_[simd], type)) return *s;
    if (simd && !has_vec(type)) return types_[simd][type] = convert_impl(type, false);

    if (Axm::isa<mem::M>(type)) type->blame(MIM_LL_BE "cannot convert a `mem.M` type").bail();
    std::ostringstream s;
    std::string name;

    if (type->isa<Nat>()) {
        return types_[simd][type] = "i64";
    } else if (Idx::isa(type)) {
        // `Idx 1` is zero bits wide information-theoretically, but LLVM has no i0: clamp to i1
        // (its only value is 0, so any i1 zext/trunc of it stays correct).
        auto w                    = idx_bitwidth(type);
        return types_[simd][type] = "i" + std::to_string(std::max<nat_t>(1, w));
    } else if (math::isa_bf16(type)) {
        return types_[simd][type] = "bfloat";
    } else if (Axm::isa<amx::Tile>(type)) {
        return types_[simd][type] = "<256 x float>";
    } else if (auto w = math::isa_f(type)) {
        switch (*w) {
            case 16: return types_[simd][type] = "half";
            case 32: return types_[simd][type] = "float";
            case 64: return types_[simd][type] = "double";
            default: type->blame(MIM_LL_BE "unsupported floating-point width {}", *w).bail();
        }
    } else if (auto ptr = Axm::isa<mem::Ptr>(type)) {
        auto [pointee, addr_space] = ptr->args<2>();
        std::print(s, "{} addrspace({})*", convert(pointee, false), addr_space);
    } else if (auto arr = type->isa<Arr>()) {
        if (auto se = simd ? vectorize(arr) : std::nullopt) {
            auto [size, elem] = *se;
            std::print(s, "<{} x {}>", size, convert(elem));
        } else {
            u64 size = 0;
            if (auto arity = Lit::isa(arr->arity())) size = *arity;
            // One LLVM array level per axis, so a fused Arr nests: `«3, 4; i32»` is `[3 x [4 x i32]]`.
            std::print(s, "[{} x {}]", size, convert(arr->elem(), simd));
        }
    } else if (auto u = Axm::isa<core::Union>(type)) {
        auto size  = Lit::expect(core::op(core::trait::size, u), "a statically-sized union");
        auto align = Lit::expect(core::op(core::trait::align, u), "a statically-aligned union");
        std::print(s, "[{} x i{}]", size / align, 8 * align);
    } else if (auto pi = type->isa<Pi>()) {
        if (!Pi::isa_returning(pi)) pi->blame(MIM_LL_BE "cannot convert the type of a basic block").bail();
        std::print(s, "{} (", convert_ret_pi(pi->ret_pi()));

        if (auto t = detail::isa_mem_sigma_2(pi->dom()))
            std::print(s, "{}", convert(t));
        else {
            auto doms = pi->doms();
            for (auto sep = ""; auto dom : doms.view().rsubspan(1)) {
                if (Axm::isa<mem::M>(dom)) continue;
                std::print(s, "{}{}", sep, convert(dom));
                sep = ", ";
            }
        }
        std::print(s, ")*");
    } else if (auto t = detail::isa_mem_sigma_2(type)) {
        return convert(t, simd);
    } else if (auto sigma = type->isa<Sigma>()) {
        if (sigma->isa_mut()) {
            name                = simd ? id(sigma) + ".simd" : id(sigma);
            types_[simd][sigma] = name;
            std::print(s, "{} = type", name);
        }

        std::print(s, "{{");
        for (auto sep = ""; auto t : sigma->ops()) {
            if (Axm::isa<mem::M>(t)) continue;
            std::print(s, "{}{}", sep, convert(t, simd));
            sep = ", ";
        }
        std::print(s, "}}");
    } else {
        type->blame(MIM_LL_BE "cannot convert this type to LLVM").bail();
    }

    if (name.empty()) return types_[simd][type] = s.str();

    if (s.str().empty()) type->blame(MIM_LL_BE "empty type declaration").bail();
    std::println(type_decls_, "{}", s.str());
    return types_[simd][type] = name;
}

void Emitter::finalize_impl() {
    for (auto& [lam, bbp] : lam2bb_) {
        auto& bb = *bbp;
        for (const auto& [phi, args] : bb.phis) {
            std::print(bb.head().emplace_back(), "{} = phi {} ", id(phi), convert(phi->type()));
            for (auto sep = ""; const auto& [arg, pred] : args) {
                std::print(bb.head().back(), "{}[ {}, {} ]", sep, arg, pred);
                sep = ", ";
            }
        }
    }

    for (auto sep = ""; auto mut : schedule()) { // cached by Emitter::visit - recomputing it here doubled the work
        if (auto lam = mut->isa_mut<Lam>()) {
            if (!lam2bb_.contains(lam)) lam->blame(MIM_LL_BE "no basic block was emitted").bail();
            auto& bb = bb_of(lam);
            std::println(func_impls_, "{}{}:", sep, lam->unique_name());
            sep = "\n";

            ++tab;
            for (const auto& part : bb.parts)
                for (const auto& line : part)
                    std::println(func_impls_, "{}{}", tab, line.str());
            --tab;
        }
    }

    std::println(func_impls_, "}}\n"); // the blank line separates this function from the next
}

/*
 Block           type              return
BB:
          Cn [M, a, A]         →    2 phi
          Cn «2;A»             →    2 phi
          Cn [M, «2;A»]        →    1 phi
Ret:
          Cn[M,A,A]            →    1 phi
          Cn «2;A»             →    1 phi
          Cn[M, «2;A»]         →    1 phi

Fun:
          Cn[A, A, Cn R]       →    2 args + ret
          Cn[«2; A», Cn R]     →    1 args + ret
          Cn[M, A, A, Cn R]    →    2 args + ret
          Cn[M, «2; A», Cn R]  →    1 args + ret
*/
void Emitter::emit_epilogue_impl(Lam* lam) {
    auto app = lam->body()->expect<App>("an application in tail position");
    auto& bb = bb_of(lam);
    // A target-specific intrinsic in tail position (e.g. gpu.launch) emits its own code and
    // yields the continuation to branch to.
    if (auto ret = isa_targetspecific_intrinsic(bb, app)) return bb.tail("br label {}", *ret);
    if (app->callee() == root()->ret_var()) { // return
        // Decide this before emitting the args: their lane Extracts would all be dead.
        if (auto common_src = find_common_simd_src(app)) {
            for (auto arg : app->args())
                if (Axm::isa<mem::M>(arg->type())) emit_unsafe(arg);
            return bb.tail("ret {} {}", convert(common_src->type()), emit(common_src));
        }

        fe::Vector<std::string> values;
        DefVec types;
        for (auto arg : app->args()) {
            if (auto val = emit_unsafe(arg); !val.empty()) {
                values.emplace_back(val);
                types.emplace_back(arg->type());
            }
        }

        switch (values.size()) {
            case 0: return bb.tail("ret void");
            case 1:
                return Axm::isa<mem::M>(types[0]) ? bb.tail("ret void")
                                                  : bb.tail("ret {} {}", convert(types[0]), values[0]);
            default: {
                std::string type;
                std::string prev;

                if (auto se = vectorize(world().sigma(types))) {
                    auto [size, elem] = *se;
                    auto val_t        = convert(elem);

                    type = std::format("<{} x {}>", size, val_t);
                    bool all_const
                        = std::ranges::all_of(values, [](const std::string& v) { return !v.starts_with('%'); });
                    if (all_const) {
                        for (auto val : values) {
                            if (prev.empty())
                                prev = "<";
                            else
                                prev += ", ";
                            prev += std::format("{} {}", val_t, val);
                        }
                        prev += ">";
                    } else {
                        prev = "undef";
                        for (size_t i = 0, n = values.size(); i != n; ++i) {
                            auto namei = id(lam, true) + ".ret_val." + std::to_string(i);
                            bb.tail("{} = insertelement {} {}, {} {}, i32 {}", namei, type, prev, val_t, values[i], i);
                            prev = namei;
                        }
                    }
                } else {
                    prev = "undef";
                    type = convert(world().sigma(types));
                    for (size_t i = 0, n = values.size(); i != n; ++i) {
                        if (Axm::isa<mem::M>(types[i])) continue;
                        auto v_elem = values[i];
                        auto t_elem = convert(types[i]);
                        auto namei  = id(lam, true) + ".ret_val." + std::to_string(i);
                        bb.tail("{} = insertvalue {} {}, {} {}, {}", namei, type, prev, t_elem, v_elem, i);
                        prev = namei;
                    }
                }
                bb.tail("ret {} {}", type, prev);
            }
        }

    } else if (auto dispatch = Dispatch(app)) {
        for (auto callee : dispatch.tuple()->projs([](const Def* def) { return def->isa_mut<Lam>(); }))
            if (size_t n = callee->num_tvars(); n == 1 && vectorize(callee->var(n, 0)->type()))
                emit_phi(callee, callee->var(n, 0), emit(app->arg(n, 0)), lam);
            else
                emit_phi_args(callee, app, lam);

        auto v_index = emit(dispatch.index());
        size_t n     = dispatch.num_targets();
        auto bbs     = fe::Vector<std::string>(n);
        for (size_t i = 0; i != n; ++i)
            bbs[i] = emit(dispatch.target(i));

        if (n == 2) return bb.tail("br i1 {}, label {}, label {}", v_index, bbs[1], bbs[0]);

        auto t_index = convert(dispatch.index()->type());
        bb.tail("switch {} {}, label {} [ ", t_index, v_index, bbs[0]);
        for (size_t i = 1; i != n; ++i)
            std::print(bb.tail().back(), "{} {}, label {} ", t_index, std::to_string(i), bbs[i]);
        std::print(bb.tail().back(), "]");
    } else if (app->callee()->isa<Bot>()) {
        return bb.tail("ret ; bottom: unreachable");
    } else if (auto callee = Lam::isa_mut_basicblock(app->callee())) { // ordinary jump

        if (auto common_src = find_common_simd_src(app)) {
            auto v_src      = emit(common_src);
            auto callee_var = callee->var();
            auto key        = simd_phi_.try_emplace(callee, callee_var).first->second;
            emit_phi(callee, key, v_src, lam);
            for (auto var : callee->vars())
                locals_[var] = id(key);
            locals_[callee_var] = id(key);
        } else {
            emit_phi_args(callee, app, lam);
        }
        // A loop header whose exit condition is wrapped in `ll.vec` or `ll.novec` (see affine's LowerFor)
        // carries this loop's `!llvm.loop` vectorize hint on every branch into it; on the latch
        // `ll.vec` lifts LLVM's tiny-trip-count bailout.
        if (callee->is_set()) {
            if (auto head = callee->body()->isa<App>()) {
                if (auto dispatch = Dispatch(head)) {
                    auto vec   = Axm::isa<ll::vec>(dispatch.index());
                    auto novec = Axm::isa<ll::novec>(dispatch.index());
                    if (vec || novec) {
                        auto [it, _] = loop_md_.emplace(callee, std::pair{LoopMdBase + 2 + loop_md_.size(), bool(vec)});
                        return bb.tail("br label {}, !llvm.loop !{}", id(callee), it->second.first);
                    }
                }
            }
        }
        return bb.tail("br label {}", id(callee));

    } else if (auto longjmp = Axm::isa<clos::longjmp>(app)) {
        declare("void @longjmp(i8*, i32) noreturn");

        auto [mem, jbuf, tag] = app->args<3>();
        emit_unsafe(mem);
        auto v_jb  = emit(jbuf);
        auto v_tag = emit(tag);
        bb.tail("call void @longjmp(i8* {}, i32 {})", v_jb, v_tag);
        return bb.tail("unreachable");
    } else if (auto mslot = Axm::isa<mem::mslot>(app)) {
        // Continuation-based stack slot: allocate and jump to the passed continuation with the fresh pointer.
        auto [Ta, rest]            = mslot->uncurry_args<2>();
        auto [pointee, addr_space] = Ta->projs<2>();
        auto [msize, ret]          = rest->projs<2>();
        emit_unsafe(msize->proj(2, 0)); // mem
        // TODO array with size
        auto ret_lam = ret->expect_mut<Lam>("a mem.slot continuation");
        auto ptr     = ret_lam->var(2, 1);
        auto v_ptr   = emit_slot(bb, app, pointee, addr_space);
        emit_phi(ret_lam, ptr, v_ptr, lam);
        return bb.tail("br label {}", id(ret_lam));
    } else if (Pi::isa_returning(app->callee_type())) { // function call
        auto v_callee = emit(app->callee());

        fe::Vector<std::string> args;
        auto app_args = app->args();
        for (auto arg : app_args.view().rsubspan(1))
            if (auto v_arg = emit_unsafe(arg); !v_arg.empty()) args.emplace_back(convert(arg->type()) + " " + v_arg);

        if (app->args().back()->isa<Bot>()) {
            // TODO: Perhaps it'd be better to simply η-wrap this prior to the BE...
            if (convert_ret_pi(app->callee_type()->ret_pi()) != "void")
                app->blame(MIM_LL_BE "call with a ⊥ return continuation must return void").bail();
            bb.tail("call void {}({})", v_callee, fe::Join(args));
            return bb.tail("unreachable");
        }

        auto ret_lam = app->args().back()->expect_mut<Lam>("a return continuation");
        size_t n     = 0;
        for (auto var : ret_lam->vars())
            if (!Axm::isa<mem::M>(var->type())) ++n;

        if (n == 0) {
            bb.tail("call void {}({})", v_callee, fe::Join(args));
        } else {
            auto name  = "%" + app->unique_name() + "ret";
            auto t_ret = convert_ret_pi(ret_lam->type());
            bb.tail("{} = call {} {}({})", name, t_ret, v_callee, fe::Join(args));
            emit_phi(ret_lam, ret_lam->var(), name, lam);
        }

        return bb.tail("br label {}", id(ret_lam));
    }
}

std::string Emitter::emit_tuple(BB& bb, const std::string& name, const Def* tuple) {
    if (detail::isa_mem_sigma_2(tuple->type())) {
        emit_unsafe(tuple->proj(2, 0));
        return emit(tuple->proj(2, 1));
    }

    auto vec   = vectorize(tuple->type()).has_value();
    auto elems = std::vector<std::pair<std::string, std::string>>();
    for (size_t i = 0, n = tuple->num_projs(); i != n; ++i) {
        auto e = tuple->proj(n, i);
        if (auto v_elem = emit_unsafe(e); !v_elem.empty()) elems.emplace_back(convert(e->type()), v_elem);
    }

    // A closed element may still be computed by an instruction, e.g. a bitcast through a stack slot.
    if (tuple->is_closed() && std::ranges::none_of(elems, [](const auto& e) { return e.second.contains('%'); })) {
        bool is_array = tuple->type()->isa<Arr>();
        std::string s;
        s += vec ? "<" : is_array ? "[" : "{";
        auto sep = "";
        for (const auto& [t_elem, v_elem] : elems) {
            s += sep + t_elem + " " + v_elem;
            sep = ", ";
        }

        return s += vec ? ">" : is_array ? "]" : "}";
    }

    std::string prev = "undef";
    auto t           = convert(tuple->type());
    for (size_t dst = 0; const auto& [elem_t, elem] : elems) {
        auto namei = name + "." + std::to_string(dst);
        if (vec)
            prev = bb.assign(namei, "insertelement {} {}, {} {}, i32 {}", t, prev, elem_t, elem, dst);
        else
            prev = bb.assign(namei, "insertvalue {} {}, {} {}, {}", t, prev, elem_t, elem, dst);
        dst++;
    }
    return prev;
}

std::string Emitter::repack(BB& bb, const std::string& name, const Def* type, const std::string& v, bool simd) {
    if (!has_vec(type)) return v;

    auto t_src    = convert(type, !simd);
    auto t_dst    = convert(type, simd);
    auto vec      = vectorize(type).has_value();
    auto src_vec  = vec && !simd;
    auto dst_vec  = vec && simd;
    auto n        = Lit::expect(type->arity(), "a statically-sized aggregate");
    std::string r = "undef";
    for (u64 i = 0, j = 0; i != n; ++i) {
        auto t_i = type->proj(n, i);
        if (Axm::isa<mem::M>(t_i)) continue;
        auto name_i = name + ".r" + std::to_string(j);
        auto v_i    = bb.assign(name_i, "{} {} {}, {}{}", src_vec ? "extractelement" : "extractvalue", t_src, v,
                                src_vec ? "i32 " : "", j);
        v_i         = repack(bb, name_i, t_i, v_i, simd);
        r = bb.assign(name_i + ".r", "{} {} {}, {} {}, {}{}", dst_vec ? "insertelement" : "insertvalue", t_dst, r,
                      convert(t_i, simd), v_i, dst_vec ? "i32 " : "", j);
        ++j;
    }
    return r;
}

std::string Emitter::emit_gep_index(BB& bb, const std::string& name, const Def* index) {
    if (auto n = Lit::isa(index->type()->arity()); n && *n != 1 && !Idx::isa(index->type())) {
        auto res = std::string();
        for (nat_t i = 0; i != *n; ++i)
            res += (i ? ", " : "") + emit_gep_index(bb, name + "." + std::to_string(i), index->proj(*n, i));
        return res;
    }

    auto v_i = emit(index);
    auto t_i = convert(index->type());

    if (Idx::isa(index->type())) {
        if (auto w = idx_bitwidth(index->type()); w < 64) {
            v_i = bb.assign(name + ".zext",
                            "zext {} {} to i{} ; add one more bit for gep index as it is treated as signed value", t_i,
                            v_i, w + 1);
            t_i = "i" + std::to_string(w + 1);
        }
    }

    return t_i + " " + v_i;
}

void Emitter::emit_slot_gep(BB& bb,
                            const std::string& name,
                            const std::string& t_tup,
                            const std::string& v_tup,
                            const Def* index) {
    auto gep_i = emit_gep_index(bb, name, index);
    entry_alloca(name + ".alloca", t_tup);
    std::print(bb.body().emplace_back(), "store {} {}, {}* {}.alloca", t_tup, v_tup, t_tup, name);
    std::print(bb.body().emplace_back(), "{}.gep = getelementptr inbounds {}, {}* {}.alloca, i64 0, {}", name, t_tup,
               t_tup, name, gep_i);
}

std::string Emitter::emit_simd_index(BB& bb, const std::string& name, const Def* index) {
    auto v_i = emit(index);
    if (Lit::isa(index)) return v_i;

    auto t_i = convert(index->type());
    if (t_i == "i32") return v_i;
    auto w = idx_bitwidth(index->type());
    return bb.assign(name + ".idx", "{} {} {} to i32", w < 32 ? "zext" : "trunc", t_i, v_i);
}

std::string Emitter::emit_lit(const Def* def) {
    if (auto lit = def->isa<Lit>()) {
        if (lit->type()->isa<Nat>() || Idx::isa(lit->type())) {
            return std::to_string(lit->get());
        } else if (math::isa_bf16(lit->type())) {
            return std::format("0xR{:04x}", lit->get<u16>());
        } else if (auto w = math::isa_f(lit->type())) {
            u64 hex;

            switch (*w) {
                case 16: return std::format("0xH{:04x}", lit->get<u16>());
                case 32: hex = std::bit_cast<u64>(f64(lit->get<f32>())); break;
                case 64: hex = lit->get<u64>(); break;
                default: def->blame(MIM_LL_BE "unsupported floating-point width {} for a literal", *w).bail();
            }

            return std::format("0x{:016x}", hex);
        }
        def->blame(MIM_LL_BE "cannot emit a literal of type `{}`", def->type()).bail();
    }
    std::unreachable();
}

std::optional<std::string> Emitter::emit_builtin(BB& bb, const std::string& name, const Def* def) {
    if (def->isa<Var>()) {
        if (vectorize(def->type())) return id(def);
        if (mem::has_mem_ty(def->type())) return std::string();
        return emit_tuple(bb, name, def);
    }

    if (def->isa<Lit>()) {
        return emit_lit(def);
    } else if (def->isa<Bot>()) {
        return "undef";
    } else if (auto top = def->isa<Top>()) {
        if (Axm::isa<mem::M>(top->type())) return std::string();
        // bail out to the dispatcher's error
    } else if (auto tuple = def->isa<Tuple>()) {
        return emit_tuple(bb, name, tuple);
    } else if (auto pack = def->isa<Pack>()) {
        if (auto lit = Lit::isa(pack->body()); lit && *lit == 0) return "zeroinitializer";
        return emit_tuple(bb, name, pack);
    } else if (auto sel = Select(def)) {
        auto t                = convert(sel.extract()->type());
        auto [elem_a, elem_b] = sel.pair()->projs<2>([&](auto e) { return emit_unsafe(e); });
        auto cond_t           = convert(sel.cond()->type());
        auto cond             = emit(sel.cond());
        return bb.assign(name, "select {} {}, {} {}, {} {}", cond_t, cond, t, elem_b, t, elem_a);
    } else if (auto extract = def->isa<Extract>()) {
        auto tuple = extract->tuple();
        auto index = extract->index();
        auto v_tup = emit_unsafe(tuple);

        // this exact location is important: after emitting the tuple -> ordering of mem ops
        // before emitting the index, as it might be a weird value for mem vars.
        if (Axm::isa<mem::M>(extract->type())) return std::string();
        if (auto sigma = extract->type()->isa<Sigma>(); sigma && sigma->num_ops() == 0) return std::string();

        auto t_tup = convert(tuple->type());
        if (vectorize(tuple->type()))
            return bb.assign(name, "extractelement {} {}, i32 {}", t_tup, v_tup, emit_simd_index(bb, name, index));

        if (auto li = Lit::isa(index)) {
            if (detail::isa_mem_sigma_2(tuple->type())) return v_tup;
            // Adjust index: convert() drops mem.M elements from sigmas,
            // so subtract the number of mem elements preceding the index.
            auto v_i = *li;
            if (auto sigma = tuple->type()->isa<Sigma>())
                for (u64 i = 0; i < *li; ++i)
                    if (Axm::isa<mem::M>(sigma->op(i))) --v_i;

            return bb.assign(name, "extractvalue {} {}, {}", t_tup, v_tup, v_i);
        }

        auto t_elem = convert(extract->type());
        emit_slot_gep(bb, name, t_tup, v_tup, index);
        return bb.assign(name, "load {}, {}* {}.gep", t_elem, t_elem, name);
    } else if (auto insert = def->isa<Insert>()) {
        if (Axm::isa<mem::M>(insert->tuple()->proj(insert->tuple()->num_projs(), 0)->type()))
            insert->blame(MIM_LL_BE "cannot insert into a tuple with a `mem.M` element").bail();
        auto t_tup = convert(insert->tuple()->type());
        auto t_val = convert(insert->value()->type());
        auto v_tup = emit(insert->tuple());
        auto v_val = emit(insert->value());
        if (vectorize(insert->tuple()->type()))
            return bb.assign(name, "insertelement {} {}, {} {}, i32 {}", t_tup, v_tup, t_val, v_val,
                             emit_simd_index(bb, name, insert->index()));

        if (auto idx = Lit::isa(insert->index()))
            return bb.assign(name, "insertvalue {} {}, {} {}, {}", t_tup, v_tup, t_val, v_val, *idx);

        emit_slot_gep(bb, name, t_tup, v_tup, insert->index());
        std::print(bb.body().emplace_back(), "store {} {}, {}* {}.gep", t_val, v_val, t_val, name);
        return bb.assign(name, "load {}, {}* {}.alloca", t_tup, t_tup, name);
    }
    return std::nullopt;
}

std::optional<std::string> Emitter::emit_core(BB& bb, const std::string& name, const Def* def) {
    if (auto s = core::isa_odd_idx_op(def))
        def->blame(MIM_LL_BE "`Idx {}` arithmetic is computed modulo its bit width; run `core.legalize_idx` first", *s)
            .bail();
    std::string op;
    if (auto nat = Axm::isa<core::nat>(def)) {
        auto [a, b] = nat->args<2>([this](auto def) { return emit(def); });

        switch (nat.id()) {
            case core::nat::add: return bb.assign(name, "add nsw nuw i64 {}, {}", a, b);
            case core::nat::sub: {
                // nat subtraction saturates at 0: cap result when b > a
                auto ugt = bb.assign(name + ".ugt", "icmp ugt i64 {}, {}", b, a);
                auto raw = bb.assign(name + ".raw", "sub i64 {}, {}", a, b);
                return bb.assign(name, "select i1 {}, i64 0, i64 {}", ugt, raw);
            }
            case core::nat::mul: return bb.assign(name, "mul nsw nuw i64 {}, {}", a, b);
            // core.nat.div/mod define division/modulo by zero as `a / 0 = 0` and `a % 0 = a`.
            // replace a zero divisor by 1 to keep udiv/urem well-defined, then select the
            // defined result for the zero case (0 for div, a for mod).
            case core::nat::div: {
                auto bz   = bb.assign(name + ".bz", "icmp eq i64 {}, 0", b);
                auto bsaf = bb.assign(name + ".bsafe", "select i1 {}, i64 1, i64 {}", bz, b);
                auto q    = bb.assign(name + ".q", "udiv i64 {}, {}", a, bsaf);
                return bb.assign(name, "select i1 {}, i64 0, i64 {}", bz, q);
            }
            case core::nat::rem: {
                auto bz   = bb.assign(name + ".bz", "icmp eq i64 {}, 0", b);
                auto bsaf = bb.assign(name + ".bsafe", "select i1 {}, i64 1, i64 {}", bz, b);
                auto r    = bb.assign(name + ".r", "urem i64 {}, {}", a, bsaf);
                return bb.assign(name, "select i1 {}, i64 {}, i64 {}", bz, a, r);
            }
        }
    } else if (auto ncmp = Axm::isa<core::ncmp>(def)) {
        auto [a, b] = ncmp->args<2>([this](auto def) { return emit(def); });
        auto pred   = ncmp_pred(ncmp.id());
        if (!pred) def->blame(MIM_LL_BE "unhandled `core.ncmp` id").bail();
        op = "icmp "s + pred;

        return bb.assign(name, "{} i64 {}, {}", op, a, b);
    } else if (auto idx = Axm::isa<core::idx>(def)) {
        auto x = emit(idx->arg());
        auto s = idx_bitwidth(idx->type());
        auto t = convert(idx->type());
        if (s < 64) return bb.assign(name, "trunc i64 {} to {}", x, t);
        return x;
    } else if (auto bit1 = Axm::isa<core::bit1>(def)) {
        if (bit1.id() != core::bit1::neg) def->blame(MIM_LL_BE "unhandled `core.bit1` id").bail();
        auto x = emit(bit1->arg());
        auto t = convert(bit1->type());
        return bb.assign(name, "xor {} -1, {}", t, x);
    } else if (auto bit2 = Axm::isa<core::bit2>(def)) {
        auto [a, b] = bit2->args<2>([this](auto def) { return emit(def); });
        auto t      = convert(bit2->type());

        auto neg = [&](std::string_view x) { return bb.assign(name + ".neg", "xor {} -1, {}", t, x); };

        switch (bit2.id()) {
                // clang-format off
            case core::bit2::and_: return bb.assign(name, "and {} {}, {}", t, a, b);
            case core::bit2:: or_: return bb.assign(name, "or  {} {}, {}", t, a, b);
            case core::bit2::xor_: return bb.assign(name, "xor {} {}, {}", t, a, b);
            case core::bit2::nand: return neg(bb.assign(name, "and {} {}, {}", t, a, b));
            case core::bit2:: nor: return neg(bb.assign(name, "or  {} {}, {}", t, a, b));
            case core::bit2::nxor: return neg(bb.assign(name, "xor {} {}, {}", t, a, b));
            case core::bit2:: iff: return bb.assign(name, "or  {} {}, {}", t, neg(a), b);
            case core::bit2::niff: return bb.assign(name, "and {} {}, {}", t, a, neg(b));
            // clang-format on
            default: def->blame(MIM_LL_BE "unhandled `core.bit2` id").bail();
        }
    } else if (auto shr = Axm::isa<core::shr>(def)) {
        auto [a, b] = shr->args<2>([this](auto def) { return emit(def); });
        auto t      = convert(shr->type());

        switch (shr.id()) {
            case core::shr::a: op = "ashr"; break;
            case core::shr::l: op = "lshr"; break;
        }

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto wrap = Axm::isa<core::wrap>(def)) {
        auto [mode, _, ab] = wrap->uncurry_args<3>();
        auto [a, b]        = ab->projs<2>([this](auto def) { return emit(def); });
        auto t             = convert(wrap->type());
        auto lmode         = static_cast<core::Mode>(Lit::expect(mode, "a `core.wrap` mode"));

        switch (wrap.id()) {
            case core::wrap::add: op = "add"; break;
            case core::wrap::sub: op = "sub"; break;
            case core::wrap::mul: op = "mul"; break;
            case core::wrap::shl: op = "shl"; break;
        }

        if (fe::has_flag(lmode, core::Mode::nuw)) op += " nuw";
        if (fe::has_flag(lmode, core::Mode::nsw)) op += " nsw";

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto div = Axm::isa<core::div>(def)) {
        auto [m, xy] = div->args<2>();
        auto [x, y]  = xy->projs<2>();
        auto t       = convert(x->type());
        emit_unsafe(m);
        auto a = emit(x);
        auto b = emit(y);

        switch (div.id()) {
            case core::div::sdiv: op = "sdiv"; break;
            case core::div::udiv: op = "udiv"; break;
            case core::div::srem: op = "srem"; break;
            case core::div::urem: op = "urem"; break;
        }

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto rem = Axm::isa<core::rem>(def)) {
        auto d = Lit::expect(rem->decurry()->arg(), "a literal `core.rem` modulus");
        return bb.assign(name, "urem {} {}, {}", convert(rem->type()), emit(rem->arg()), d);
    } else if (auto mulrem = Axm::isa<core::mulrem>(def)) {
        auto d      = Lit::expect(mulrem->decurry()->arg(), "a literal `core.mulrem` modulus");
        auto [a, b] = mulrem->args<2>([this](auto def) { return emit(def); });
        auto t      = convert(mulrem->type());
        auto w      = std::max<nat_t>(1, idx_bitwidth(mulrem->type()));
        auto wide   = 2 * w <= 64 ? 64_n : 128_n;
        auto ext    = [&](const std::string& x, const std::string& suffix) {
            return w == wide ? x : bb.assign(name + suffix, "zext {} {} to i{}", t, x, wide);
        };
        auto p = bb.assign(name + ".mul", "mul i{} {}, {}", wide, ext(a, ".a"), ext(b, ".b"));
        auto r = bb.assign(name + ".rem", "urem i{} {}, {}", wide, p, d);
        return w == wide ? r : bb.assign(name, "trunc i{} {} to {}", wide, r, t);
    } else if (auto icmp = Axm::isa<core::icmp>(def)) {
        auto [a, b] = icmp->args<2>([this](auto def) { return emit(def); });
        auto t      = convert(icmp->arg(2, 0)->type());
        auto pred   = icmp_pred(icmp.id());
        if (!pred) def->blame(MIM_LL_BE "unhandled `core.icmp` id").bail();
        op = "icmp "s + pred;

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto extr = Axm::isa<core::extrema>(def)) {
        auto [x, y]   = extr->args<2>();
        auto t        = convert(x->type());
        auto a        = emit(x);
        auto b        = emit(y);
        std::string f = "llvm.";
        switch (extr.id()) {
            case core::extrema::Sm: f += "smin."; break;
            case core::extrema::SM: f += "smax."; break;
            case core::extrema::sm: f += "umin."; break;
            case core::extrema::sM: f += "umax."; break;
        }
        f += t;
        declare("{} @{}({}, {})", t, f, t, t);
        return bb.assign(name, "tail call {} @{}({} {}, {} {})", t, f, t, a, t, b);
    } else if (auto abs = Axm::isa<core::abs>(def)) {
        auto [m, x] = abs->args<2>();
        emit_unsafe(m);
        auto t        = convert(x->type());
        auto a        = emit(x);
        std::string f = "llvm.abs." + t;
        declare("{} @{}({}, {})", t, f, t, "i1");
        return bb.assign(name, "tail call {} @{}({} {}, {} {})", t, f, t, a, "i1", "1");
    } else if (auto conv = Axm::isa<core::conv>(def)) {
        auto v_src = emit(conv->arg());
        auto t_src = convert(conv->arg()->type());
        auto t_dst = convert(conv->type());

        nat_t w_src = idx_bitwidth(conv->arg()->type());
        nat_t w_dst = idx_bitwidth(conv->type());

        if (w_src == w_dst) return v_src;

        switch (conv.id()) {
            case core::conv::s: op = w_src < w_dst ? "sext" : "trunc"; break;
            case core::conv::u: op = w_src < w_dst ? "zext" : "trunc"; break;
        }

        return bb.assign(name, "{} {} {} to {}", op, t_src, v_src, t_dst);
    } else if (auto i2n = Axm::isa<core::idx2nat>(def)) {
        auto v_src = emit(i2n->arg());
        auto w_src = idx_bitwidth(i2n->arg()->type());
        if (w_src == 64) return v_src;
        return bb.assign(name, "zext {} {} to {}", convert(i2n->arg()->type()), v_src, convert(i2n->type()));
    } else if (auto bitcast = Axm::isa<core::bitcast>(def)) {
        auto dst_type_ptr = Axm::isa<mem::Ptr>(bitcast->type());
        auto src_type_ptr = Axm::isa<mem::Ptr>(bitcast->arg()->type());
        auto v_src        = emit(bitcast->arg());
        auto t_src        = convert(bitcast->arg()->type());
        auto t_dst        = convert(bitcast->type());

        if (auto lit = Lit::isa(bitcast->arg()); lit && *lit == 0) return "zeroinitializer";
        auto aggregate
            = [](const Def* type) { return type->isa<Sigma>() || type->isa<Arr>() || Axm::isa<core::Union>(type); };
        auto src_t = bitcast->arg()->type();
        auto dst_t = bitcast->type();
        if (aggregate(src_t) || aggregate(dst_t)) {
            // LLVM cannot bitcast aggregates, so the bits go through a stack slot that holds and aligns either.
            auto layout = [](core::trait t, const Def* type) {
                return Lit::expect(core::op(t, type), "a statically laid out bitcast operand");
            };
            auto t_slot = layout(core::trait::size, dst_t) >= layout(core::trait::size, src_t) ? t_dst : t_src;
            entry_alloca(name + ".slot", t_slot,
                         std::max(layout(core::trait::align, src_t), layout(core::trait::align, dst_t)));
            bb.assign(name + ".src", "bitcast {}* {}.slot to {}*", t_slot, name, t_src);
            std::print(bb.body().emplace_back(), "store {} {}, {}* {}.src", t_src, v_src, t_src, name);
            bb.assign(name + ".dst", "bitcast {}* {}.slot to {}*", t_slot, name, t_dst);
            return bb.assign(name, "load {}, {}* {}.dst", t_dst, t_dst, name);
        }

        // clang-format off
        if (src_type_ptr && dst_type_ptr) return bb.assign(name,  "bitcast {} {} to {}", t_src, v_src, t_dst);
        if (src_type_ptr)                 return bb.assign(name, "ptrtoint {} {} to {}", t_src, v_src, t_dst);
        if (dst_type_ptr)                 return bb.assign(name, "inttoptr {} {} to {}", t_src, v_src, t_dst);
        // clang-format on

        auto size2width = [&](const Def* type) {
            if (type->isa<Nat>()) return 64_n;
            if (Idx::isa(type)) return idx_bitwidth(type);
            return 0_n;
        };

        auto src_size = size2width(bitcast->arg()->type());
        auto dst_size = size2width(bitcast->type());

        op = "bitcast";
        if (src_size && dst_size) {
            if (src_size == dst_size) return v_src;
            op = (src_size < dst_size) ? "zext" : "trunc";
        }
        return bb.assign(name, "{} {} {} to {}", op, t_src, v_src, t_dst);
    }
    return std::nullopt;
}

std::optional<std::string> Emitter::emit_mem(BB& bb, const std::string& name, const Def* def) {
    if (auto lea = Axm::isa<mem::lea>(def)) {
        auto [ptr, i]  = lea->args<2>();
        auto pointee   = Axm::expect<mem::Ptr>(ptr->type(), "a `mem.Ptr`")->arg(2, 0);
        auto v_ptr     = emit(ptr);
        auto t_pointee = convert(pointee, false);
        auto t_ptr     = convert(ptr->type());
        if (pointee->isa<Sigma>())
            return bb.assign(name, "getelementptr inbounds {}, {} {}, i64 0, i32 {}", t_pointee, t_ptr, v_ptr,
                             Lit::expect(i, "a struct-field index"));

        auto leaf = pointee->expect<Arr>("an array as `mem.lea` pointee")->elem();
        DefVec dims;
        while (auto dim = leaf->isa<Arr>()) {
            dims.push_back(dim->arity());
            leaf = dim->elem();
        }
        if (std::ranges::any_of(dims, [](const Def* n) { return !Lit::isa(n); })) {
            auto offset = emit(i);
            if (auto width = idx_bitwidth(i->type()); width < 64)
                offset = bb.assign(name + ".index", "zext {} {} to i64", convert(i->type()), offset);
            for (size_t axis = 0; auto dim : dims)
                offset = bb.assign(name + ".offset" + std::to_string(axis++), "mul i64 {}, {}", offset, emit(dim));
            auto t_leaf     = convert(leaf, false);
            auto space      = Axm::isa<mem::Ptr>(ptr->type())->arg(2, 1);
            auto t_leaf_ptr = std::format("{} addrspace({})*", t_leaf, space);
            auto base       = bb.assign(name + ".base", "bitcast {} {} to {}", t_ptr, v_ptr, t_leaf_ptr);
            auto address = bb.assign(name + ".address", "getelementptr inbounds {}, {} {}, i64 {}", t_leaf, t_leaf_ptr,
                                     base, offset);
            return bb.assign(name, "bitcast {} {} to {}", t_leaf_ptr, address, convert(def->type()));
        }
        auto gep_i = emit_gep_index(bb, name, i);

        return bb.assign(name, "getelementptr inbounds {}, {} {}, i64 0, {}", t_pointee, t_ptr, v_ptr, gep_i);
    } else if (auto add = Axm::isa<mem::ptradd>(def)) {
        auto [p, off] = add->args<2>();
        auto v_p      = emit(p);
        auto v_off    = emit(off);
        return bb.assign(name, "getelementptr i8, {} {}, i64 {}", convert(p->type()), v_p, v_off);
    } else if (auto assume = Axm::isa<mem::assume>(def)) {
        auto p = assume->arg(2, 0);
        return bb.assign(name, "bitcast {} {} to {}", convert(p->type()), emit(p), convert(def->type()));
    } else if (auto malloc = Axm::isa<mem::malloc>(def)) {
        auto address_space = malloc->decurry()->arg(2, 1);

        auto [m, n] = malloc->args<2>();
        emit_unsafe(m);
        auto ptr_t = convert(Axm::expect<mem::Ptr>(def->proj(2, 1)->type(), "a `mem.Ptr`"));
        auto i8ptr = std::string();
        // A buffer of a page or more is what vector loops sweep, and a 512-bit load must not straddle cache lines.
        auto bytes = Lit::isa(n);
        // Only `ll_rt.ll` carries the wrapper, not the runtime of a host emitter for another backend.
        if (bytes && *bytes >= 2 << 20 && rt_module_.contains("@mim_alloc_huge(")) {
            declare_rt("noalias i8* @mim_alloc_huge(i64)");
            i8ptr = bb.assign(name + "i8", "call i8* @mim_alloc_huge(i64 {})", *bytes);
        } else if (bytes && *bytes > 4096 && rt_module_.contains("@mim_alloc_ws(")) {
            declare_rt("noalias i8* @mim_alloc_ws(i64)");
            i8ptr = bb.assign(name + "i8", "call i8* @mim_alloc_ws(i64 {})", *bytes);
        } else if (bytes && *bytes >= 4096) {
            declare("noalias i8* @aligned_alloc(i64, i64)");
            i8ptr = bb.assign(name + "i8", "call i8* @aligned_alloc(i64 64, i64 {})", (*bytes + 63) / 64 * 64);
        } else {
            declare("noalias i8* @malloc(i64)");
            i8ptr = bb.assign(name + "i8", "call i8* @malloc(i64 {})", emit(n));
        }
        std::string i8ptr_t = "i8*";
        if (Lit::expect(address_space, "an address space") != 0) {
            i8ptr_t = std::format("i8 addrspace({})*", address_space);
            i8ptr   = bb.assign(name + "i8conv", "addrspacecast i8* {} to {}", i8ptr, i8ptr_t);
        }
        return bb.assign(name, "bitcast {} {} to {}", i8ptr_t, i8ptr, ptr_t);
    } else if (auto free = Axm::isa<mem::free>(def)) {
        auto address_space = free->decurry()->arg(2, 1);
        auto as_val        = Lit::expect(address_space, "an address space");
        auto [m, p]        = free->args<2>();
        emit_unsafe(m);
        auto ptr   = emit(p);
        auto ptr_t = convert(Axm::expect<mem::Ptr>(p->type(), "a `mem.Ptr`"));

        auto i8ptr = bb.assign(name + "i8", "bitcast {} {} to i8 addrspace({})*", ptr_t, ptr, address_space);
        if (as_val != 0) {
            i8ptr = bb.assign(name + "i8conv", "addrspacecast i8 addrspace({})* {} to i8*", address_space, i8ptr);
            declare("void @free(i8*)");
            bb.tail("call void @free(i8* {})", i8ptr);
        } else if (rt_module_.contains("@mim_free_buf(")) {
            declare_rt("void @mim_free_buf(i8*)");
            bb.tail("call void @mim_free_buf(i8* {})", i8ptr);
        } else {
            declare("void @free(i8*)");
            bb.tail("call void @free(i8* {})", i8ptr);
        }
        return std::string();
    } else if (auto load = Axm::isa<mem::load>(def)) {
        auto [m, ptr] = load->args<2>();
        emit_unsafe(m);
        auto v_ptr   = emit(ptr);
        auto t_ptr   = convert(ptr->type());
        auto ptr_ty  = Axm::expect<mem::Ptr>(ptr->type(), "a `mem.Ptr`");
        auto pointee = ptr_ty->arg(2, 0);
        if (auto align = direct_simd_elem_align(vectorize(pointee))) {
            auto t_vec  = convert(pointee, true);
            auto sp     = Lit::expect(ptr_ty->arg(2, 1), "an address space");
            auto t_vptr = sp ? std::format("{} addrspace({})*", t_vec, sp) : std::format("{}*", t_vec);
            auto vp     = bb.assign(name + ".vp", "bitcast {} {} to {}", t_ptr, v_ptr, t_vptr);
            return bb.assign(name, "load {}, {} {}, align {}", t_vec, t_vptr, vp, *align);
        }
        auto t_pointee = convert(pointee, false);
        return repack(bb, name, pointee, bb.assign(name, "load {}, {} {}", t_pointee, t_ptr, v_ptr), true);
    } else if (auto store = Axm::isa<mem::store>(def)) {
        auto [m, ptr, val] = store->args<3>();
        emit_unsafe(m);
        auto v_ptr   = emit(ptr);
        auto t_ptr   = convert(ptr->type());
        auto ptr_ty  = Axm::expect<mem::Ptr>(ptr->type(), "a `mem.Ptr`");
        auto pointee = ptr_ty->arg(2, 0);
        if (auto align = direct_simd_elem_align(vectorize(pointee))) {
            auto v_val  = emit(val);
            auto t_vec  = convert(pointee, true);
            auto sp     = Lit::expect(ptr_ty->arg(2, 1), "an address space");
            auto t_vptr = sp ? std::format("{} addrspace({})*", t_vec, sp) : std::format("{}*", t_vec);
            auto vp     = bb.assign(name + ".vp", "bitcast {} {} to {}", t_ptr, v_ptr, t_vptr);
            std::print(bb.body().emplace_back(), "store {} {}, {} {}, align {}", t_vec, v_val, t_vptr, vp, *align);
            return std::string();
        }
        auto v_val = repack(bb, name, val->type(), emit(val), false);
        auto t_val = convert(val->type(), false);
        std::print(bb.body().emplace_back(), "store {} {}, {} {}", t_val, v_val, t_ptr, v_ptr);
        return std::string();
    } else if (auto q = Axm::isa<clos::alloc_jmpbuf>(def)) {
        // The size of a `jmp_buf` is platform/libc-dependent, so it is computed by a C runtime
        // wrapper (`rt/mim_rt.c`) rather than hard-coded here; see issue #486.
        declare_rt("i64 @mim_jmpbuf_size()");

        emit_unsafe(q->arg());
        auto size = name + ".size";
        bb.assign(size, "call i64 @mim_jmpbuf_size()");
        return bb.assign(name, "alloca i8, i64 {}", size);
    } else if (auto setjmp = Axm::isa<clos::setjmp>(def)) {
        declare("i32 @_setjmp(i8*) returns_twice");

        auto [mem, jmpbuf] = setjmp->arg()->projs<2>();
        emit_unsafe(mem);
        auto v_jb = emit(jmpbuf);
        return bb.assign(name, "call i32 @_setjmp(i8* {})", v_jb);
    } else if (auto launch = Axm::isa<omp::launch>(def)) {
        // The OpenMP runtime wrapper (`omp/rt/mim_omp_rt.c`) forks the threads and hands each one a chunk.
        declare_rt("void @mim_par_for(i64, i64, i64, ptr, ptr)");

        auto [kernel, args]               = launch->uncurry_args<2>();
        auto [mem, env, begin, end, step] = args->projs<5>();
        emit_unsafe(mem);
        auto v_kernel = "@" + tuple2str(kernel);
        auto v_begin  = emit(begin);
        auto v_end    = emit(end);
        auto v_step   = emit(step);

        auto v_env = "null"s;
        if (env->type() != world().sigma()) {
            auto t_env = convert(env->type());
            auto v_val = emit(env);
            v_env      = bb.assign(name + ".env", "alloca {}", t_env);
            std::print(bb.body().emplace_back(), "store {} {}, ptr {}", t_env, v_val, v_env);
        }
        std::print(bb.body().emplace_back(), "call void @mim_par_for(i64 {}, i64 {}, i64 {}, ptr {}, ptr {})", v_begin,
                   v_end, v_step, v_kernel, v_env);
        return std::string();
    }
    return std::nullopt;
}

std::optional<std::string> Emitter::emit_math(BB& bb, const std::string& name, const Def* def) {
    std::string op;
    if (auto arith = Axm::isa<math::arith>(def)) {
        auto [mode, _, ab] = arith->uncurry_args<3>();
        auto [a, b]        = ab->projs<2>([this](auto def) { return emit(def); });
        auto t             = convert(arith->type());
        auto lmode         = static_cast<math::Mode>(Lit::expect(mode, "a `math.arith` mode"));

        switch (arith.id()) {
            case math::arith::add: op = "fadd"; break;
            case math::arith::sub: op = "fsub"; break;
            case math::arith::mul: op = "fmul"; break;
            case math::arith::div: op = "fdiv"; break;
            case math::arith::rem: op = "frem"; break;
        }

        op += fmath_flags(lmode);

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto tri = Axm::isa<math::tri>(def)) {
        auto a    = emit(tri->arg());
        auto t    = convert(tri->type());
        auto mode = Lit::isa(tri->uncurry_args<3>()[0]);
        if (tri.id() == math::tri::tanh && t == "float") {
            if (!(mode && (*mode & std::to_underlying(math::Mode::libm)))) {
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_tanhf(bb, name, a, static_cast<math::Mode>(*mode));
                return strict_tanhf(bb, name, a);
            }
        }

        std::string f;

        if (tri.id() == math::tri::sin) {
            f = std::string("llvm.sin") + detail::llvm_suffix(tri->type());
        } else if (tri.id() == math::tri::cos) {
            f = std::string("llvm.cos") + detail::llvm_suffix(tri->type());
        } else {
            if (tri.sub() & sub_t(math::tri::a)) f += "a";

            switch (math::tri((fe::to_underlying(tri.id()) & 0x3) | Annex::base<math::tri>())) {
                case math::tri::sin: f += "sin"; break;
                case math::tri::cos: f += "cos"; break;
                case math::tri::tan: f += "tan"; break;
                case math::tri::ahFF: def->blame(MIM_LL_BE "this axm is not supposed to occur").bail();
                default: def->blame(MIM_LL_BE "unhandled `math.tri` id").bail();
            }

            if (tri.sub() & sub_t(math::tri::h)) f += "h";
            f += detail::math_suffix(tri->type());
        }

        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto extrema = Axm::isa<math::extrema>(def)) {
        auto [mode, _, ab] = extrema->uncurry_args<3>();
        auto [a, b]        = ab->projs<2>([this](auto def) { return emit(def); });
        auto t             = convert(extrema->type());
        auto lmode         = static_cast<math::Mode>(Lit::expect(mode, "a `math.extrema` mode"));
        std::string f      = "llvm.";
        switch (extrema.id()) {
            case math::extrema::fmin: f += "minnum"; break;
            case math::extrema::fmax: f += "maxnum"; break;
            case math::extrema::ieee754min: f += "minimum"; break;
            case math::extrema::ieee754max: f += "maximum"; break;
        }
        f += detail::llvm_suffix(extrema->type());

        declare("{} @{}({}, {})", t, f, t, t);
        return bb.assign(name, "tail call{} {} @{}({} {}, {} {})", fmath_flags(lmode), t, f, t, a, t, b);
    } else if (auto pow = Axm::isa<math::pow>(def)) {
        auto [a, b]   = pow->args<2>([this](auto def) { return emit(def); });
        auto t        = convert(pow->type());
        std::string f = "llvm.pow";
        f += detail::llvm_suffix(pow->type());
        declare("{} @{}({}, {})", t, f, t, t);
        return bb.assign(name, "tail call {} @{}({} {}, {} {})", t, f, t, a, t, b);
    } else if (auto rt = Axm::isa<math::rt>(def)) {
        auto a = emit(rt->arg());
        auto t = convert(rt->type());
        std::string f;
        if (rt.id() == math::rt::sq)
            f = std::string("llvm.sqrt") + detail::llvm_suffix(rt->type());
        else
            f = std::string("cbrt") += detail::math_suffix(rt->type());
        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto exp = Axm::isa<math::exp>(def)) {
        auto a    = emit(exp->arg());
        auto t    = convert(exp->type());
        auto mode = Lit::isa(exp->uncurry_args<3>()[0]);
        if (exp.id() == math::exp::exp && t == "float") {
            if (!(mode && (*mode & std::to_underlying(math::Mode::libm)))) {
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_expf(bb, name, a, static_cast<math::Mode>(*mode));
                return strict_expf(bb, name, a);
            }
        }
        std::string f = "llvm.";
        f += (exp.sub() & sub_t(math::exp::log)) ? "log" : "exp";
        f += (exp.sub() & sub_t(math::exp::bin)) ? "2" : (exp.sub() & sub_t(math::exp::dec)) ? "10" : "";
        f += detail::llvm_suffix(exp->type());
        // TODO doesn't work for exp10"
        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto er = Axm::isa<math::er>(def)) {
        auto a    = emit(er->arg());
        auto t    = convert(er->type());
        auto mode = Lit::isa(er->uncurry_args<3>()[0]);
        if (er.id() == math::er::f && t == "float") {
            if (!(mode && (*mode & std::to_underlying(math::Mode::libm)))) {
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_erff(bb, name, a, static_cast<math::Mode>(*mode));
                return strict_erff(bb, name, a);
            }
        }
        auto f = er.id() == math::er::f ? std::string("erf") : std::string("erfc");
        f += detail::math_suffix(er->type());
        // `erf` sets no `errno`; declared pure, a loop over it vectorizes through a vector math library.
        declare("{} @{}({}){}", t, f, t, er.id() == math::er::f ? " nounwind willreturn memory(none)" : "");
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto gamma = Axm::isa<math::gamma>(def)) {
        auto a        = emit(gamma->arg());
        auto t        = convert(gamma->type());
        std::string f = gamma.id() == math::gamma::t ? "tgamma" : "lgamma";
        f += detail::math_suffix(gamma->type());
        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto cmp = Axm::isa<math::cmp>(def)) {
        auto [a, b] = cmp->args<2>([this](auto def) { return emit(def); });
        auto t      = convert(cmp->arg(2, 0)->type());
        auto pred   = fcmp_pred(cmp.id());
        if (!pred) def->blame(MIM_LL_BE "unhandled `math.cmp` id").bail();
        op = "fcmp "s + pred;

        return bb.assign(name, "{} {} {}, {}", op, t, a, b);
    } else if (auto is_finite = Axm::isa<math::is_finite>(def)) {
        // https://llvm.org/docs/LangRef.html#llvm-is-fpclass-intrinsic
        // declare i1 @llvm.is.fpclass(<fptype> <op>, i32 <test>)
        auto a  = emit(is_finite->arg());
        auto at = convert(is_finite->arg()->type());
        auto t  = convert(is_finite->type());

        auto s = detail::llvm_suffix(is_finite->arg()->type());
        auto f = "llvm.is.fpclass";
        declare("{} @{}{}({}, i32)", t, f, s, at);
        return bb.assign(name, "tail call {} @{}{}({} {}, i32 504)", t, f, s, at, a);
    } else if (auto conv = Axm::isa<math::conv>(def)) {
        auto v_src = emit(conv->arg());
        auto t_src = convert(conv->arg()->type());
        auto t_dst = convert(conv->type());

        auto width = [](const Def* t) { return math::isa_bf16(t) ? std::optional<nat_t>(16) : math::isa_f(t); };
        auto s_src = width(conv->arg()->type());
        auto s_dst = width(conv->type());

        switch (conv.id()) {
            case math::conv::f2f: op = s_src < s_dst ? "fpext" : "fptrunc"; break;
            case math::conv::s2f: op = "sitofp"; break;
            case math::conv::u2f: op = "uitofp"; break;
            case math::conv::f2s: op = "fptosi"; break;
            case math::conv::f2u: op = "fptoui"; break;
        }

        return bb.assign(name, "{} {} {} to {}", op, t_src, v_src, t_dst);
    } else if (auto abs = Axm::isa<math::abs>(def)) {
        auto a        = emit(abs->arg());
        auto t        = convert(abs->type());
        std::string f = "llvm.fabs";
        f += detail::llvm_suffix(abs->type());
        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    } else if (auto round = Axm::isa<math::round>(def)) {
        auto a        = emit(round->arg());
        auto t        = convert(round->type());
        std::string f = "llvm.";
        switch (round.id()) {
            case math::round::f: f += "floor"; break;
            case math::round::c: f += "ceil"; break;
            case math::round::r: f += "round"; break;
            case math::round::t: f += "trunc"; break;
        }
        f += detail::llvm_suffix(round->type());
        declare("{} @{}({})", t, f, t);
        return bb.assign(name, "tail call {} @{}({} {})", t, f, t, a);
    }
    return std::nullopt;
}

std::optional<std::string> Emitter::emit_vec(BB& bb, const std::string& name, const Def* def) {
    // `ll.vec` annotates a loop's exit condition; as a value it is the identity — the
    // metadata it requests is attached at the branches into the loop's header.
    if (auto v = Axm::isa<ll::vec>(def)) {
        return emit(v->arg());
    } else if (auto nv = Axm::isa<ll::novec>(def)) {
        return emit(nv->arg());
    } else if (auto sel = Axm::isa<vecp::select>(def)) {
        auto [n, _, args] = sel->uncurry_args<3>();
        auto nat_n        = Lit::expect(n, "a literal `vec.select` width");
        auto [vc, vt, vf] = args->projs<3>([this](auto d) { return emit(d); });
        auto t_out        = convert(def->type());
        return bb.assign(name, "select <{} x i1> {}, {} {}, {} {}", nat_n, vc, t_out, vt, t_out, vf);
    } else if (auto zip = Axm::isa<vecp::zip>(def)) {
        auto ni_n   = zip->decurry()->decurry()->decurry()->arg();
        auto nat_ni = Lit::expect(ni_n->proj(2, 0), "the `vec.zip` inputs count");
        auto nat_n  = Lit::expect(ni_n->proj(2, 1), "the `vec.zip` lane count");
        auto f      = zip->decurry()->arg();
        auto inputs = zip->arg();
        auto t_in   = convert(inputs->proj(nat_ni, 0)->type());
        auto t_out  = convert(def->type()); // <n x T>

        std::string op;

        if (auto nat_op = Axm::isa<core::nat, 1>(f)) {
            switch (nat_op.id()) {
                case core::nat::add: op = "add nuw nsw"; break;
                case core::nat::sub: {
                    // nat subtraction saturates at 0: cap per-lane when v2 > v1
                    auto v1  = emit(inputs->proj(nat_ni, 0));
                    auto v2  = emit(inputs->proj(nat_ni, 1));
                    auto ugt = bb.assign(name + ".ugt", "icmp ugt {} {}, {}", t_in, v2, v1);
                    auto raw = bb.assign(name + ".raw", "sub {} {}, {}", t_in, v1, v2);
                    return bb.assign(name, "select <{} x i1> {}, {} zeroinitializer, {} {}", nat_n, ugt, t_out, t_out,
                                     raw);
                }
                case core::nat::mul: op = "mul nuw nsw"; break;
                case core::nat::div:
                case core::nat::rem: {
                    // Same zero-divisor semantics as the scalar case: `a / 0 = 0` and `a % 0 = a`.
                    auto v1   = emit(inputs->proj(nat_ni, 0));
                    auto v2   = emit(inputs->proj(nat_ni, 1));
                    auto bz   = bb.assign(name + ".bz", "icmp eq {} {}, zeroinitializer", t_in, v2);
                    auto bz1  = bb.assign(name + ".bz1", "zext <{} x i1> {} to {}", nat_n, bz, t_in);
                    auto bsaf = bb.assign(name + ".bsafe", "or {} {}, {}", t_in, v2, bz1);
                    auto div  = nat_op.id() == core::nat::div;
                    auto r    = bb.assign(name + ".r", "{} {} {}, {}", div ? "udiv" : "urem", t_in, v1, bsaf);
                    return bb.assign(name, "select <{} x i1> {}, {} {}, {} {}", nat_n, bz, t_out,
                                     div ? std::string("zeroinitializer") : v1, t_out, r);
                }
            }
        } else if (auto arith_op = Axm::isa<math::arith, 1>(f)) {
            auto lmode = static_cast<math::Mode>(
                Lit::expect(f->expect<App>("a zipped `math.arith`")->decurry()->arg(), "a `math.arith` mode"));
            switch (arith_op.id()) {
                case math::arith::add: op = "fadd"; break;
                case math::arith::sub: op = "fsub"; break;
                case math::arith::mul: op = "fmul"; break;
                case math::arith::div: op = "fdiv"; break;
                case math::arith::rem: op = "frem"; break;
            }
            op += fmath_flags(lmode);
        } else if (auto ncmp_op = Axm::isa<core::ncmp, 1>(f)) {
            auto pred = ncmp_pred(ncmp_op.id());
            if (!pred) def->blame(MIM_LL_BE "unhandled zipped `core.ncmp` id").bail();
            op = "icmp "s + pred;
        } else if (auto icmp_op = Axm::isa<core::icmp, 1>(f)) {
            auto pred = icmp_pred(icmp_op.id());
            if (!pred) def->blame(MIM_LL_BE "unhandled zipped `core.icmp` id").bail();
            op = "icmp "s + pred;
        } else if (auto mcmp_op = Axm::isa<math::cmp, 1>(f)) {
            auto pred = fcmp_pred(mcmp_op.id());
            if (!pred) def->blame(MIM_LL_BE "unhandled zipped `math.cmp` id").bail();
            op = "fcmp "s + pred;
        } else if (auto ext_op = Axm::isa<math::extrema, 1>(f)) {
            auto lmode = static_cast<math::Mode>(
                Lit::expect(f->expect<App>("a zipped `math.extrema`")->decurry()->arg(), "a `math.extrema` mode"));
            std::string fn = "llvm.";
            switch (ext_op.id()) {
                case math::extrema::fmin: fn += "minnum"; break;
                case math::extrema::fmax: fn += "maxnum"; break;
                case math::extrema::ieee754min: fn += "minimum"; break;
                case math::extrema::ieee754max: fn += "maximum"; break;
            }
            auto elem = def->type()->expect<Arr>("a `vec.zip` result")->body();
            fn += std::format(".v{}{}", nat_n, std::string_view(detail::llvm_suffix(elem)).substr(1));
            declare("{} @{}({}, {})", t_out, fn, t_out, t_out);
            auto v1 = emit(inputs->proj(nat_ni, 0));
            auto v2 = emit(inputs->proj(nat_ni, 1));
            return bb.assign(name, "tail call{} {} @{}({} {}, {} {})", fmath_flags(lmode), t_out, fn, t_out, v1, t_out,
                             v2);
        } else if (auto rt_op = Axm::isa<math::rt, 1>(f); rt_op && rt_op.id() == math::rt::sq) {
            auto elem      = def->type()->expect<Arr>("a `vec.zip` result")->body();
            std::string fn = "llvm.sqrt";
            fn += std::format(".v{}{}", nat_n, std::string_view(detail::llvm_suffix(elem)).substr(1));
            declare("{} @{}({})", t_out, fn, t_out);
            auto v1 = emit(inputs->proj(nat_ni, 0));
            return bb.assign(name, "tail call {} @{}({} {})", t_out, fn, t_out, v1);
        } else if (Axm::isa<math::abs, 1>(f)) {
            auto elem      = def->type()->expect<Arr>("a `vec.zip` result")->body();
            std::string fn = "llvm.fabs";
            fn += std::format(".v{}{}", nat_n, std::string_view(detail::llvm_suffix(elem)).substr(1));
            declare("{} @{}({})", t_out, fn, t_out);
            auto v1 = emit(inputs->proj(nat_ni, 0));
            return bb.assign(name, "tail call {} @{}({} {})", t_out, fn, t_out, v1);
        } else if (auto exp_op = Axm::isa<math::exp, 1>(f); exp_op && exp_op.id() == math::exp::exp) {
            auto elem = def->type()->expect<Arr>("a `vec.zip` result")->body();
            if (convert(elem) == "float") {
                auto mode = Lit::isa(f->expect<App>("a zipped `math.exp`")->decurry()->arg());
                auto v1   = emit(inputs->proj(nat_ni, 0));
                if (mode && (*mode & std::to_underlying(math::Mode::libm))) {
                    declare("float @llvm.exp.f32(float)");
                    std::string acc = "poison";
                    for (nat_t lane = 0; lane != nat_n; ++lane) {
                        auto el = bb.assign(std::format("{}.el{}", name, lane), "extractelement {} {}, i64 {}", t_out,
                                            v1, lane);
                        auto r = bb.assign(std::format("{}.r{}", name, lane), "tail call float @llvm.exp.f32(float {})",
                                           el);
                        acc    = bb.assign(lane + 1 == nat_n ? name : std::format("{}.ins{}", name, lane),
                                           "insertelement {} {}, float {}, i64 {}", t_out, acc, r, lane);
                    }
                    return acc;
                }
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_expf(bb, name, v1, static_cast<math::Mode>(*mode), nat_n);
                return strict_expf(bb, name, v1, nat_n);
            }
            f->blame(MIM_LL_BE "unhandled zipped `math.exp`").bail();
        } else if (auto er_op = Axm::isa<math::er, 1>(f); er_op && er_op.id() == math::er::f) {
            auto elem = def->type()->expect<Arr>("a `vec.zip` result")->body();
            if (convert(elem) == "float") {
                auto mode = Lit::isa(f->expect<App>("a zipped `math.er`")->decurry()->arg());
                auto v1   = emit(inputs->proj(nat_ni, 0));
                if (mode && (*mode & std::to_underlying(math::Mode::libm))) {
                    declare("float @erff(float) nounwind willreturn memory(none)");
                    std::string acc = "poison";
                    for (nat_t lane = 0; lane != nat_n; ++lane) {
                        auto el = bb.assign(std::format("{}.el{}", name, lane), "extractelement {} {}, i64 {}", t_out,
                                            v1, lane);
                        auto r  = bb.assign(std::format("{}.r{}", name, lane), "tail call float @erff(float {})", el);
                        acc     = bb.assign(lane + 1 == nat_n ? name : std::format("{}.ins{}", name, lane),
                                            "insertelement {} {}, float {}, i64 {}", t_out, acc, r, lane);
                    }
                    return acc;
                }
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_erff(bb, name, v1, static_cast<math::Mode>(*mode), nat_n);
                return strict_erff(bb, name, v1, nat_n);
            }
            f->blame(MIM_LL_BE "unhandled zipped `math.er`").bail();
        } else if (auto tri_op = Axm::isa<math::tri, 1>(f); tri_op && tri_op.id() == math::tri::tanh) {
            auto elem = def->type()->expect<Arr>("a `vec.zip` result")->body();
            if (convert(elem) == "float") {
                auto mode = Lit::isa(f->expect<App>("a zipped `math.tri`")->decurry()->arg());
                auto v1   = emit(inputs->proj(nat_ni, 0));
                if (mode && (*mode & std::to_underlying(math::Mode::libm))) {
                    declare("float @tanhf(float)");
                    std::string acc = "poison";
                    for (nat_t lane = 0; lane != nat_n; ++lane) {
                        auto el = bb.assign(std::format("{}.el{}", name, lane), "extractelement {} {}, i64 {}", t_out,
                                            v1, lane);
                        auto r  = bb.assign(std::format("{}.r{}", name, lane), "tail call float @tanhf(float {})", el);
                        acc     = bb.assign(lane + 1 == nat_n ? name : std::format("{}.ins{}", name, lane),
                                            "insertelement {} {}, float {}, i64 {}", t_out, acc, r, lane);
                    }
                    return acc;
                }
                if (mode && (*mode & std::to_underlying(math::Mode::afn)))
                    return afn_tanhf(bb, name, v1, static_cast<math::Mode>(*mode), nat_n);
                return strict_tanhf(bb, name, v1, nat_n);
            }
            f->blame(MIM_LL_BE "unhandled zipped `math.tri`").bail();
        } else {
            auto match_select = [&](const Def* fn) -> bool {
                if (nat_ni != 3) return false;
                auto check_sel = [](const Def* body, const Def* a) {
                    if (auto sel = Select(body))
                        return sel.cond() == a->proj(3, 0) && sel.pair()->proj(2, 1) == a->proj(3, 1)
                            && sel.pair()->proj(2, 0) == a->proj(3, 2);
                    return false;
                };
                if (auto lam = fn->isa_mut<Lam>(); lam && lam->is_set()) return check_sel(lam->body(), lam->var());
                if (auto c2d = fn->isa<App>())
                    if (auto con = c2d->arg()->isa_mut<Lam>(); con && con->is_set())
                        if (auto app = con->body()->isa<App>()) {
                            auto v = con->var();
                            if (app->callee() == v->proj(2, 1)) return check_sel(app->arg(), v->proj(2, 0));
                        }
                return false;
            };
            if (match_select(f)) {
                auto vc = emit(inputs->proj(3, 0));
                auto vt = emit(inputs->proj(3, 1));
                auto vf = emit(inputs->proj(3, 2));
                return bb.assign(name, "select <{} x i1> {}, {} {}, {} {}", nat_n, vc, t_out, vt, t_out, vf);
            }
            f->blame(MIM_LL_BE "unhandled `vec.zip` operation").bail();
        }

        auto v1 = emit(inputs->proj(nat_ni, 0));
        auto v2 = emit(inputs->proj(nat_ni, 1));
        return bb.assign(name, "{} {} {}, {}", op, t_in, v1, v2);
    }
    return std::nullopt;
}

static std::string f64_hex(f64 v) { return std::format("0x{:016x}", std::bit_cast<u64>(v)); }

static std::string vty(nat_t lanes, std::string_view elem) {
    return lanes ? std::format("<{} x {}>", lanes, elem) : std::string(elem);
}

static std::string vsuf(nat_t lanes, std::string_view elem) {
    return lanes ? std::format("v{}{}", lanes, elem) : std::string(elem);
}

static std::string vlit(nat_t lanes, std::string_view elem, std::string_view val) {
    if (!lanes) return std::string(val);
    std::string s = "<";
    for (nat_t i = 0; i != lanes; ++i) {
        if (i) s += ", ";
        s += std::format("{} {}", elem, val);
    }
    s += ">";
    return s;
}

static std::string f64_c(nat_t lanes, f64 v) { return vlit(lanes, "double", f64_hex(v)); }

// exp of a double in [−104, 89] as 2^k·p(r), with r = x − k·ln 2 in two parts and p of degree 12.
// Its relative error is near 1e-16, so every float argument rounds correctly.
std::string Emitter::exp_f64(BB& bb, const std::string& name, const std::string& x, nat_t lanes) {
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto td = vty(lanes, "double");
    auto ti = vty(lanes, "i64");
    auto sd = vsuf(lanes, "f64");
    declare("{} @llvm.rint.{}({})", td, sd, td);
    declare("{} @llvm.fma.{}({}, {}, {})", td, sd, td, td, td);
    auto k   = bb.assign(n("k0"), "fmul {} {}, {}", td, x, f64_c(lanes, 0x1.71547652b82fep+0));
    k        = bb.assign(n("k"), "tail call {} @llvm.rint.{}({} {})", td, sd, td, k);
    auto nk  = bb.assign(n("nk"), "fneg {} {}", td, k);
    auto r   = bb.assign(n("r0"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, nk, td,
                         f64_c(lanes, 0x1.62e42fefa39efp-1), td, x);
    r        = bb.assign(n("r"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, nk, td,
                         f64_c(lanes, 0x1.abc9e3b39803fp-56), td, r);
    auto p   = f64_c(lanes, 1.0 / 479001600.0);
    f64 fact = 479001600.0;
    for (int i = 12; i-- > 0;) {
        fact = i == 0 ? 1.0 : fact / (i + 1);
        p = bb.assign(n(std::format("p{}", i)), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, p, td, r,
                      td, f64_c(lanes, 1.0 / fact));
    }
    auto e = bb.assign(n("ki"), "fptosi {} {} to {}", td, k, ti);
    e      = bb.assign(n("kb"), "add {} {}, {}", ti, e, vlit(lanes, "i64", "1023"));
    e      = bb.assign(n("ks"), "shl {} {}, {}", ti, e, vlit(lanes, "i64", "52"));
    auto s = bb.assign(n("s"), "bitcast {} {} to {}", ti, e, td);
    return bb.assign(name, "fmul {} {}, {}", td, p, s);
}

// A float exp computed in double, without a call, so that a loop around it vectorizes.
std::string Emitter::strict_expf(BB& bb, const std::string& name, const std::string& a, nat_t lanes) {
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto td = vty(lanes, "double");
    auto tb = vty(lanes, "i1");
    auto sd = vsuf(lanes, "f64");
    declare("{} @llvm.minnum.{}({}, {})", td, sd, td, td);
    declare("{} @llvm.maxnum.{}({}, {})", td, sd, td, td);
    auto x = bb.assign(n("x"), "fpext {} {} to {}", tf, a, td);
    // Beyond these bounds the float result is 0 or ∞ anyway.
    x      = bb.assign(n("hi"), "tail call {} @llvm.minnum.{}({} {}, {} {})", td, sd, td, x, td, f64_c(lanes, 89.0));
    x      = bb.assign(n("lo"), "tail call {} @llvm.maxnum.{}({} {}, {} {})", td, sd, td, x, td, f64_c(lanes, -104.0));
    auto y = exp_f64(bb, n("e"), x, lanes);
    y      = bb.assign(n("f"), "fptrunc {} {} to {}", td, y, tf);
    auto q = bb.assign(n("nan"), "fcmp uno {} {}, {}", tf, a, vlit(lanes, "float", "0.0"));
    return bb.assign(name, "select {} {}, {} {}, {} {}", tb, q, tf, a, tf, y);
}

static std::string
horner_f64(BB& bb, const std::string& name, std::span<const f64> c, const std::string& u, nat_t lanes) {
    auto td = vty(lanes, "double");
    auto sd = vsuf(lanes, "f64");
    auto p  = f64_c(lanes, c.back());
    for (auto i = c.size() - 1; i-- > 0;)
        p = bb.assign(std::format("{}.{}", name, i), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, p,
                      td, u, td, f64_c(lanes, c[i]));
    return p;
}

// A float erf in double without a call: x·Q(x²) below 1, 1 − e^(−x²)·R(x) up to 4, and ±1 beyond.
// Q and R interpolate at Chebyshev nodes; all but 4 floats round correctly.
std::string Emitter::strict_erff(BB& bb, const std::string& name, const std::string& a, nat_t lanes) {
    static constexpr std::array<f64, 11> Q
        = {0.9654687386698673,     -0.14053608902272122,    0.019852496688983864,   -0.0022854855610623184,
           0.00021751715603847516, -1.7537169899206237e-05, 1.2233827558562044e-06, -7.511464577090118e-08,
           4.11576058992764e-09,   -2.0456997595543134e-10, 9.207614215658363e-12};
    static constexpr std::array<f64, 19> R
        = {0.2108063640611436,     -0.11152102018524909,    0.05611049344515329,    -0.027005296631221847,
           0.012489373868989915,   -0.005570706763932134,   0.0024036478700630057,  -0.0010058268022436496,
           0.0004090833745575366,  -0.00016203163441207017, 6.258568298880475e-05,  -2.3559770355414817e-05,
           8.695458597811284e-06,  -3.221891464444791e-06,  1.1378095084762592e-06, -3.2130466212324755e-07,
           1.1124295248853861e-07, -7.42817995568538e-08,   2.4076469105542354e-08};
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto td = vty(lanes, "double");
    auto tb = vty(lanes, "i1");
    auto sd = vsuf(lanes, "f64");
    declare("{} @llvm.fabs.{}({})", td, sd, td);
    declare("{} @llvm.copysign.{}({}, {})", td, sd, td, td);
    declare("{} @llvm.minnum.{}({}, {})", td, sd, td, td);
    declare("{} @llvm.maxnum.{}({}, {})", td, sd, td, td);
    declare("{} @llvm.fma.{}({}, {}, {})", td, sd, td, td, td);
    auto x  = bb.assign(n("x"), "fpext {} {} to {}", tf, a, td);
    auto ax = bb.assign(n("ax"), "tail call {} @llvm.fabs.{}({} {})", td, sd, td, x);
    auto t  = bb.assign(n("t0"), "fmul {} {}, {}", td, ax, ax);
    t       = bb.assign(n("t"), "tail call {} @llvm.minnum.{}({} {}, {} {})", td, sd, td, t, td, f64_c(lanes, 1.0));
    auto u  = bb.assign(n("u"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, t, td, f64_c(lanes, 2.0),
                        td, f64_c(lanes, -1.0));
    auto small = bb.assign(n("small"), "fmul {} {}, {}", td, ax, horner_f64(bb, n("q"), Q, u, lanes));
    auto xr  = bb.assign(n("xr0"), "tail call {} @llvm.minnum.{}({} {}, {} {})", td, sd, td, ax, td, f64_c(lanes, 4.0));
    xr       = bb.assign(n("xr"), "tail call {} @llvm.maxnum.{}({} {}, {} {})", td, sd, td, xr, td, f64_c(lanes, 1.0));
    auto sq  = bb.assign(n("sq"), "fmul {} {}, {}", td, xr, xr);
    sq       = bb.assign(n("nsq"), "fneg {} {}", td, sq);
    auto e   = exp_f64(bb, n("e"), sq, lanes);
    auto v   = bb.assign(n("v"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", td, sd, td, xr, td,
                         f64_c(lanes, 1.0 / 1.5), td, f64_c(lanes, -2.5 / 1.5));
    auto big = bb.assign(n("er"), "fmul {} {}, {}", td, e, horner_f64(bb, n("r"), R, v, lanes));
    big      = bb.assign(n("big"), "fsub {} {}, {}", td, f64_c(lanes, 1.0), big);
    auto lt  = bb.assign(n("lt"), "fcmp olt {} {}, {}", td, ax, f64_c(lanes, 1.0));
    auto y   = bb.assign(n("y"), "select {} {}, {} {}, {} {}", tb, lt, td, small, td, big);
    y        = bb.assign(n("sy"), "tail call {} @llvm.copysign.{}({} {}, {} {})", td, sd, td, y, td, x);
    y        = bb.assign(n("f"), "fptrunc {} {} to {}", td, y, tf);
    auto q   = bb.assign(n("nan"), "fcmp uno {} {}, {}", tf, a, vlit(lanes, "float", "0.0"));
    return bb.assign(name, "select {} {}, {} {}, {} {}", tb, q, tf, a, tf, y);
}

// A float tanh in double without a call: (1 − e^(−2|x|)) / (1 + e^(−2|x|)) for |x| ≥ 1e−4, else |x|.
std::string Emitter::strict_tanhf(BB& bb, const std::string& name, const std::string& a, nat_t lanes) {
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto td = vty(lanes, "double");
    auto tb = vty(lanes, "i1");
    auto sd = vsuf(lanes, "f64");
    declare("{} @llvm.fabs.{}({})", td, sd, td);
    declare("{} @llvm.copysign.{}({}, {})", td, sd, td, td);
    declare("{} @llvm.minnum.{}({}, {})", td, sd, td, td);
    auto x   = bb.assign(n("x"), "fpext {} {} to {}", tf, a, td);
    auto ax  = bb.assign(n("ax"), "tail call {} @llvm.fabs.{}({} {})", td, sd, td, x);
    auto xc  = bb.assign(n("xc"), "tail call {} @llvm.minnum.{}({} {}, {} {})", td, sd, td, ax, td, f64_c(lanes, 10.0));
    auto m2x = bb.assign(n("m2x"), "fmul {} {}, {}", td, xc, f64_c(lanes, -2.0));
    auto e   = exp_f64(bb, n("e"), m2x, lanes);
    auto num = bb.assign(n("num"), "fsub {} {}, {}", td, f64_c(lanes, 1.0), e);
    auto den = bb.assign(n("den"), "fadd {} {}, {}", td, f64_c(lanes, 1.0), e);
    auto big = bb.assign(n("big"), "fdiv {} {}, {}", td, num, den);
    auto lt  = bb.assign(n("lt"), "fcmp olt {} {}, {}", td, ax, f64_c(lanes, 1.0e-4));
    auto y   = bb.assign(n("y"), "select {} {}, {} {}, {} {}", tb, lt, td, ax, td, big);
    y        = bb.assign(n("sy"), "tail call {} @llvm.copysign.{}({} {}, {} {})", td, sd, td, y, td, x);
    y        = bb.assign(n("f"), "fptrunc {} {} to {}", td, y, tf);
    auto q   = bb.assign(n("nan"), "fcmp uno {} {}, {}", tf, a, vlit(lanes, "float", "0.0"));
    return bb.assign(name, "select {} {}, {} {}, {} {}", tb, q, tf, a, tf, y);
}

static std::string f32_hex(f32 v) { return f64_hex(f64(v)); }

static std::string f32_c(nat_t lanes, f32 v) { return vlit(lanes, "float", f32_hex(v)); }

static std::string
horner_f32(BB& bb, const std::string& name, std::span<const f32> c, const std::string& u, nat_t lanes) {
    auto tf = vty(lanes, "float");
    auto sf = vsuf(lanes, "f32");
    auto p  = f32_c(lanes, c.back());
    for (auto i = c.size() - 1; i-- > 0;)
        p = bb.assign(std::format("{}.{}", name, i), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, p,
                      tf, u, tf, f32_c(lanes, c[i]));
    return p;
}

// exp of a float in [−104, 89] as 2^k·(1 + t), t = r + r²·p(r), r = x − k·ln 2 with ln 2 in two parts.
// The high part of r enters t unrounded and 2^k scales 1 + t in one fma, which rounds subnormal results once.
// Over all floats the error is at most 0.853 ulp; p is a Chebyshev fit of (e^r − 1 − r)/r² on |r| ≤ ln 2/2.
std::string Emitter::exp_f32(BB& bb, const std::string& name, const std::string& x, nat_t lanes) {
    static constexpr std::array<f32, 6> P
        = {0x1p-1f, 0x1.555556p-3f, 0x1.5554e8p-5f, 0x1.1110ep-7f, 0x1.6d44d2p-10f, 0x1.a1267p-13f};
    constexpr f32 ln2_hi = 0x1.62e43p-1f;
    constexpr f32 ln2_lo = f32(0.69314718055994530942 - f64(ln2_hi));
    auto n               = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf              = vty(lanes, "float");
    auto ti              = vty(lanes, "i32");
    auto tb              = vty(lanes, "i1");
    auto sf              = vsuf(lanes, "f32");
    declare("{} @llvm.rint.{}({})", tf, sf, tf);
    declare("{} @llvm.fma.{}({}, {}, {})", tf, sf, tf, tf, tf);
    declare("{} @llvm.minnum.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.maxnum.{}({}, {})", tf, sf, tf, tf);
    auto k = bb.assign(n("k0"), "fmul {} {}, {}", tf, x, f32_c(lanes, 0x1.715476p+0f));
    k      = bb.assign(n("k1"), "tail call {} @llvm.rint.{}({} {})", tf, sf, tf, k);
    // 2^−149 is the least subnormal; below it r leaves the fitted range, but only results under 2^−149 do.
    k       = bb.assign(n("k"), "tail call {} @llvm.maxnum.{}({} {}, {} {})", tf, sf, tf, k, tf, f32_c(lanes, -149.0f));
    auto nk = bb.assign(n("nk"), "fneg {} {}", tf, k);
    auto rh = bb.assign(n("rh"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, nk, tf,
                        f32_c(lanes, ln2_hi), tf, x);
    auto rl = bb.assign(n("rl"), "fmul {} {}, {}", tf, nk, f32_c(lanes, ln2_lo));
    auto r  = bb.assign(n("r"), "fadd {} {}, {}", tf, rh, rl);
    auto p  = horner_f32(bb, n("p"), P, r, lanes);
    auto rr = bb.assign(n("rr"), "fmul {} {}, {}", tf, r, r);
    auto t  = bb.assign(n("t0"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, rr, tf, p, tf, rl);
    t       = bb.assign(n("t"), "fadd {} {}, {}", tf, rh, t);
    // 2^128 is no float, so the top power is split off as a final doubling.
    auto kc = bb.assign(n("kc"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, k, tf, f32_c(lanes, 127.0f));
    auto ki = bb.assign(n("ki"), "fptosi {} {} to {}", tf, kc, ti);
    auto k1 = bb.assign(n("ka"), "ashr {} {}, {}", ti, ki, vlit(lanes, "i32", "1"));
    auto k2 = bb.assign(n("kb"), "sub {} {}, {}", ti, ki, k1);
    auto pow2 = [&](const std::string& e, std::string_view tag) {
        auto b = bb.assign(n(std::format("{}b", tag)), "add {} {}, {}", ti, e, vlit(lanes, "i32", "127"));
        b      = bb.assign(n(std::format("{}s", tag)), "shl {} {}, {}", ti, b, vlit(lanes, "i32", "23"));
        return bb.assign(n(std::format("{}f", tag)), "bitcast {} {} to {}", ti, b, tf);
    };
    auto s  = bb.assign(n("s"), "fmul {} {}, {}", tf, pow2(k1, "sa"), pow2(k2, "sb"));
    auto y  = bb.assign(n("y"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, t, tf, s, tf, s);
    auto up = bb.assign(n("up"), "fcmp ogt {} {}, {}", tf, k, kc);
    auto d  = bb.assign(n("d"), "select {} {}, {} {}, {} {}", tb, up, tf, vlit(lanes, "float", "2.0"), tf,
                        vlit(lanes, "float", "1.0"));
    return bb.assign(name, "fmul {} {}, {}", tf, y, d);
}

static std::string keep_nan(BB& bb,
                            const std::string& name,
                            const std::string& a,
                            const std::string& y,
                            math::Mode mode,
                            nat_t lanes = 0) {
    if (fe::has_flag(mode, math::Mode::nnan)) return y;
    auto tf = vty(lanes, "float");
    auto tb = vty(lanes, "i1");
    auto q  = bb.assign(name + ".nan", "fcmp uno {} {}, {}", tf, a, vlit(lanes, "float", "0.0"));
    return bb.assign(name, "select {} {}, {} {}, {} {}", tb, q, tf, a, tf, y);
}

// The `afn` float exp: `exp_f32` without a call, so that a loop around it vectorizes; ±∞ fall out of the clamp.
std::string Emitter::afn_expf(BB& bb, const std::string& name, const std::string& a, math::Mode mode, nat_t lanes) {
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto sf = vsuf(lanes, "f32");
    declare("{} @llvm.minnum.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.maxnum.{}({}, {})", tf, sf, tf, tf);
    auto x = bb.assign(n("hi"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, a, tf, f32_c(lanes, 89.0f));
    x      = bb.assign(n("x"), "tail call {} @llvm.maxnum.{}({} {}, {} {})", tf, sf, tf, x, tf, f32_c(lanes, -104.0f));
    auto y = exp_f32(bb, fe::has_flag(mode, math::Mode::nnan) ? name : n("e"), x, lanes);
    return keep_nan(bb, name, a, y, mode, lanes);
}

// The `afn` float erf: x + x·Q(x²) below 1 and 1 − e^(−x²)·R(x) up to 4, in float with the exp of `exp_f32`.
// x² enters the exp in two parts; Q and R are Chebyshev fits; over all floats the error is at most 1.07 ulp.
std::string Emitter::afn_erff(BB& bb, const std::string& name, const std::string& a, math::Mode mode, nat_t lanes) {
    static constexpr std::array<f32, 7> Q = {0x1.06eba8p-3f, -0x1.81273ep-2f,  0x1.ce2d1p-4f, -0x1.b7fabap-6f,
                                             0x1.54127p-8f,  -0x1.a45088p-11f, 0x1.4a569p-14f};
    static constexpr std::array<f32, 12> R
        = {0x1.afbb3ep-3f, -0x1.c8ca44p-4f,  0x1.cba93p-5f,   -0x1.ba751ap-6f, 0x1.99146ap-7f,  -0x1.6cf598p-8f,
           0x1.3deefp-9f,  -0x1.09b9bep-10f, 0x1.8208cep-12f, -0x1.35277p-13f, 0x1.93dfe4p-14f, -0x1.2b2c3ep-15f};
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto tb = vty(lanes, "i1");
    auto sf = vsuf(lanes, "f32");
    declare("{} @llvm.fabs.{}({})", tf, sf, tf);
    declare("{} @llvm.copysign.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.minnum.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.maxnum.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.fma.{}({}, {}, {})", tf, sf, tf, tf, tf);
    auto ax    = bb.assign(n("ax"), "tail call {} @llvm.fabs.{}({} {})", tf, sf, tf, a);
    auto t     = bb.assign(n("t0"), "fmul {} {}, {}", tf, a, a);
    t          = bb.assign(n("t"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, t, tf, f32_c(lanes, 1.0f));
    auto small = bb.assign(n("small"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, ax, tf,
                           horner_f32(bb, n("q"), Q, t, lanes), tf, ax);
    auto xr = bb.assign(n("xr0"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, ax, tf, f32_c(lanes, 4.0f));
    xr      = bb.assign(n("xr"), "tail call {} @llvm.maxnum.{}({} {}, {} {})", tf, sf, tf, xr, tf, f32_c(lanes, 1.0f));
    auto hi = bb.assign(n("sq"), "fmul {} {}, {}", tf, xr, xr);
    auto nhi = bb.assign(n("nsq"), "fneg {} {}", tf, hi);
    auto lo  = bb.assign(n("sqlo"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, xr, tf, xr, tf, nhi);
    auto e   = exp_f32(bb, n("e0"), nhi, lanes);
    auto ne  = bb.assign(n("ne"), "fneg {} {}", tf, e);
    e        = bb.assign(n("e"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, ne, tf, lo, tf, e);
    auto v   = bb.assign(n("v"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, xr, tf,
                         f32_c(lanes, 0x1.555556p-1f), tf, f32_c(lanes, -0x1.aaaaaap+0f));
    ne       = bb.assign(n("nee"), "fneg {} {}", tf, e);
    auto big = bb.assign(n("big"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, ne, tf,
                         horner_f32(bb, n("r"), R, v, lanes), tf, f32_c(lanes, 1.0f));
    auto lt  = bb.assign(n("lt"), "fcmp olt {} {}, {}", tf, ax, f32_c(lanes, 1.0f));
    auto y   = bb.assign(n("y"), "select {} {}, {} {}, {} {}", tb, lt, tf, small, tf, big);
    y = bb.assign(fe::has_flag(mode, math::Mode::nnan) ? name : n("sy"), "tail call {} @llvm.copysign.{}({} {}, {} {})",
                  tf, sf, tf, y, tf, a);
    return keep_nan(bb, name, a, y, mode, lanes);
}

// The `afn` float tanh: odd polynomial on |x| < 0.5 and (1 − e^(−2|x|)) / (1 + e^(−2|x|)) beyond.
std::string Emitter::afn_tanhf(BB& bb, const std::string& name, const std::string& a, math::Mode mode, nat_t lanes) {
    static constexpr std::array<f32, 6> T
        = {-1.0f / 3.0f, 2.0f / 15.0f, -17.0f / 315.0f, 62.0f / 2835.0f, -1382.0f / 155925.0f, 21844.0f / 6081075.0f};
    auto n  = [&](std::string_view s) { return std::format("{}.{}", name, s); };
    auto tf = vty(lanes, "float");
    auto tb = vty(lanes, "i1");
    auto sf = vsuf(lanes, "f32");
    declare("{} @llvm.fabs.{}({})", tf, sf, tf);
    declare("{} @llvm.copysign.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.minnum.{}({}, {})", tf, sf, tf, tf);
    declare("{} @llvm.fma.{}({}, {}, {})", tf, sf, tf, tf, tf);
    auto ax  = bb.assign(n("ax"), "tail call {} @llvm.fabs.{}({} {})", tf, sf, tf, a);
    auto t   = bb.assign(n("t0"), "fmul {} {}, {}", tf, ax, ax);
    t        = bb.assign(n("t"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, t, tf, f32_c(lanes, 0.25f));
    auto axt = bb.assign(n("axt"), "fmul {} {}, {}", tf, ax, t);
    auto small = bb.assign(n("small"), "tail call {} @llvm.fma.{}({} {}, {} {}, {} {})", tf, sf, tf, axt, tf,
                           horner_f32(bb, n("p"), T, t, lanes), tf, ax);
    auto xc = bb.assign(n("xc"), "tail call {} @llvm.minnum.{}({} {}, {} {})", tf, sf, tf, ax, tf, f32_c(lanes, 10.0f));
    auto m2x = bb.assign(n("m2x"), "fmul {} {}, {}", tf, xc, f32_c(lanes, -2.0f));
    auto e   = exp_f32(bb, n("e"), m2x, lanes);
    auto num = bb.assign(n("num"), "fsub {} {}, {}", tf, f32_c(lanes, 1.0f), e);
    auto den = bb.assign(n("den"), "fadd {} {}, {}", tf, f32_c(lanes, 1.0f), e);
    auto big = bb.assign(n("big"), "fdiv {} {}, {}", tf, num, den);
    auto lt  = bb.assign(n("lt"), "fcmp olt {} {}, {}", tf, ax, f32_c(lanes, 0.5f));
    auto y   = bb.assign(n("y"), "select {} {}, {} {}, {} {}", tb, lt, tf, small, tf, big);
    y = bb.assign(fe::has_flag(mode, math::Mode::nnan) ? name : n("sy"), "tail call {} @llvm.copysign.{}({} {}, {} {})",
                  tf, sf, tf, y, tf, a);
    return keep_nan(bb, name, a, y, mode, lanes);
}

// Tiles travel as `<256 x float>`; X86LowerAMXCast folds the casts, also across phis.
std::optional<std::string> Emitter::emit_amx(BB& bb, const std::string& name, const Def* def) {
    auto to_tile = [&](const std::string& v, const std::string& n) {
        declare("x86_amx @llvm.x86.cast.vector.to.tile.v256f32(<256 x float>)");
        return bb.assign(n, "call x86_amx @llvm.x86.cast.vector.to.tile.v256f32(<256 x float> {})", v);
    };
    auto to_vec = [&](const std::string& t) {
        declare("<256 x float> @llvm.x86.cast.tile.to.vector.v256f32(x86_amx)");
        return bb.assign(name, "call <256 x float> @llvm.x86.cast.tile.to.vector.v256f32(x86_amx {})", t);
    };
    auto shape = [](const Def* d) { return d->projs<2>([](const Def* x) { return Lit::expect(x, "an AMX tile shape"); }); };
    if (auto zero = Axm::isa<amx::zero>(def)) {
        declare("x86_amx @llvm.x86.tilezero.internal(i16, i16)");
        auto [rows, colb] = shape(zero->arg());
        return to_vec(bb.assign(name + ".t", "call x86_amx @llvm.x86.tilezero.internal(i16 {}, i16 {})", rows, colb));
    } else if (auto load = Axm::isa<amx::load>(def)) {
        declare("x86_amx @llvm.x86.tileloadd64.internal(i16, i16, ptr, i64)");
        auto [_, sh, args]  = load->uncurry_args<3>();
        auto [rows, colb]   = shape(sh);
        auto [m, p, stride] = args->projs<3>();
        emit_unsafe(m);
        auto v_p      = emit(p);
        auto v_stride = emit(stride);
        return to_vec(bb.assign(name + ".t", "call x86_amx @llvm.x86.tileloadd64.internal(i16 {}, i16 {}, ptr {}, i64 {})",
                                rows, colb, v_p, v_stride));
    } else if (auto store = Axm::isa<amx::store>(def)) {
        declare("void @llvm.x86.tilestored64.internal(i16, i16, ptr, i64, x86_amx)");
        auto [_, sh, args]     = store->uncurry_args<3>();
        auto [rows, colb]      = shape(sh);
        auto [m, p, stride, t] = args->projs<4>();
        emit_unsafe(m);
        auto v_p      = emit(p);
        auto v_stride = emit(stride);
        auto v_t      = to_tile(emit(t), name + ".t");
        std::print(bb.body().emplace_back(), "call void @llvm.x86.tilestored64.internal(i16 {}, i16 {}, ptr {}, i64 {}, x86_amx {})",
                   rows, colb, v_p, v_stride, v_t);
        return std::string();
    } else if (auto pair = Axm::isa<amx::pair16>(def)) {
        auto [m, src, stride, dst] = pair->args<4>();
        emit_unsafe(m);
        auto v_src    = emit(src);
        auto v_stride = emit(stride);
        auto v_dst    = emit(dst);
        std::vector<std::string> rows(16);
        for (int i = 0; i != 16; ++i) {
            auto off = bb.assign(std::format("{}.o{}", name, i), "mul i64 {}, {}", v_stride, i);
            auto p   = bb.assign(std::format("{}.p{}", name, i), "getelementptr i8, ptr {}, i64 {}", v_src, off);
            rows[i]  = bb.assign(std::format("{}.r{}", name, i), "load <16 x i32>, ptr {}, align 4", p);
        }
        // Each round rotates the bits of (row, column) left by one, so four rounds transpose the 16 × 16 cells.
        std::string lo, hi;
        for (int j = 0; j != 8; ++j) {
            lo += std::format("{}i32 {}, i32 {}", j ? ", " : "", j, 16 + j);
            hi += std::format("{}i32 {}, i32 {}", j ? ", " : "", 8 + j, 24 + j);
        }
        for (int round = 0; round != 4; ++round) {
            std::vector<std::string> next(16);
            for (int i = 0; i != 8; ++i) {
                auto n         = std::format("{}.s{}.{}", name, round, i);
                next[2 * i]     = bb.assign(n + "l", "shufflevector <16 x i32> {}, <16 x i32> {}, <16 x i32> <{}>", rows[i], rows[i + 8], lo);
                next[2 * i + 1] = bb.assign(n + "h", "shufflevector <16 x i32> {}, <16 x i32> {}, <16 x i32> <{}>", rows[i], rows[i + 8], hi);
            }
            rows = std::move(next);
        }
        for (int i = 0; i != 16; ++i) {
            auto p = bb.assign(std::format("{}.d{}", name, i), "getelementptr i8, ptr {}, i64 {}", v_dst, 64 * i);
            std::print(bb.body().emplace_back(), "store <16 x i32> {}, ptr {}, align 4", rows[i], p);
        }
        return std::string();
    } else if (auto dot = Axm::isa<amx::dot_bf16>(def)) {
        declare("x86_amx @llvm.x86.tdpbf16ps.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)");
        auto [sh, args] = dot->uncurry_args<2>();
        auto [m, n, k]  = sh->projs<3>([](const Def* x) { return Lit::expect(x, "an `amx.dot_bf16` shape"); });
        auto [c, a, b]  = args->projs<3>([this](const Def* x) { return emit(x); });
        auto t_c        = to_tile(c, name + ".c");
        auto t_a        = to_tile(a, name + ".a");
        auto t_b        = to_tile(b, name + ".b");
        // The shape operands are the rows and the bytes per row of `c`, and the bytes per row of `a`.
        return to_vec(bb.assign(name + ".t",
                                "call x86_amx @llvm.x86.tdpbf16ps.internal(i16 {}, i16 {}, i16 {}, x86_amx {}, x86_amx {}, x86_amx {})",
                                m, 4 * n, 2 * k, t_c, t_a, t_b));
    }
    return std::nullopt;
}

std::string Emitter::emit_bb_impl(BB& bb, const Def* def) {
    if (auto lam = def->isa<Lam>()) return id(lam);

    auto name = id(def);
    if (auto res = isa_targetspecific_intrinsic(bb, def)) return *std::move(res);
    if (auto res = emit_builtin(bb, name, def)) return *std::move(res);
    if (auto res = emit_core(bb, name, def)) return *std::move(res);
    if (auto res = emit_mem(bb, name, def)) return *std::move(res);
    if (auto res = emit_math(bb, name, def)) return *std::move(res);
    if (auto res = emit_vec(bb, name, def)) return *std::move(res);
    if (auto res = emit_amx(bb, name, def)) return *std::move(res);
    def->blame(MIM_LL_BE "unhandled def of type `{}`", def->type()).bail();
}

extern "C" {
MIM_EXPORT void mim_ll_convert(Emitter& e, const Def* type, bool simd, std::string& res) {
    res = e.convert_impl(type, simd);
}
MIM_EXPORT void mim_ll_finalize(Emitter& e) { e.finalize_impl(); }
MIM_EXPORT void mim_ll_emit_epilogue(Emitter& e, Lam* lam) { e.emit_epilogue_impl(lam); }
MIM_EXPORT void mim_ll_emit_bb(Emitter& e, BB& bb, const Def* def, std::string& res) { res = e.emit_bb_impl(bb, def); }
}

} // namespace mim::plug::ll

using namespace mim;

static void reg_phases(Flags2Phases& phases) {
    Phase::hook<plug::ll::emit, plug::ll::Emit>(phases);
    Phase::hook<plug::ll::drop_hints, plug::ll::DropHints>(phases);
}

// clang-format off
static constexpr PluginArg known_args[] = {
    {"o=<file>, output=<file>", "Writes the LLVM IR to `<file>` instead of the default `<world>.ll`/`a.ll`; `<file>` may be `-` for stdout."},
    {"rt=embed, rt=extern",     "How the C runtime wrappers reach the output: `embed` (default) splices their LLVM IR into the module; `extern` only `declare`s them and leaves linking to you."},
    {"asan=<n>",                "`1` marks every generated function `sanitize_address`, so that `-fsanitize=address` checks its accesses too (default `0`)."},
};
// clang-format on

// MIM_PLUGIN_SYM stringifies its argument, so these names must stay unqualified.
using namespace mim::plug::ll;
static const PluginSym known_syms[] = {
    MIM_PLUGIN_SYM(mim_ll_convert),
    MIM_PLUGIN_SYM(mim_ll_finalize),
    MIM_PLUGIN_SYM(mim_ll_emit_epilogue),
    MIM_PLUGIN_SYM(mim_ll_emit_bb),
};

MIM_PLUGIN_ENTRY(ll) {
    plugin.register_phases = reg_phases;
    plugin.args            = known_args;
    plugin.num_args        = std::size(known_args);
    plugin.syms            = known_syms;
    plugin.num_syms        = std::size(known_syms);
}
