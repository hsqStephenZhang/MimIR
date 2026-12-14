#pragma once

#include <optional>
#include <vector>

#include <mim/def.h>

#include <mim/plug/math/math.h>

namespace mim {
class Driver;
class World;
} // namespace mim

namespace mim::plug::sched {

/// Selectable math semantics for `sched` operators and reductions.
enum class MathSpec : u64 {
    Torch  = 0,
    Strict = 1,
    Fast   = 2,
};

inline constexpr u64 op_select_nz = 17;
inline constexpr u64 num_ops      = 18;

/// Compares `got` against `want` under `spec`: matching NaNs and signed infinities agree, and signed zeros are
/// distinguished only under `MathSpec::Strict`.
bool math_spec_close(double got, double want, double tol, MathSpec spec);

/// Parses `-X sched:math=torch|strict|fast`; defaults to `MathSpec::Torch`.
MathSpec math_spec(const Driver& driver);

/// Parses `-X sched:lanes=1|2|4|8|16`; defaults to 8 (AVX2 `f32`).
nat_t cpu_lanes(const Driver& driver);

/// Converts a `sched.math_spec` literal (`0 = torch`, `1 = strict`, `2 = fast`).
std::optional<MathSpec> math_spec_from_nat(nat_t n);

math::Mode arith_mode(MathSpec spec);
math::Mode trans_mode(MathSpec spec);
math::Mode extrema_mode(MathSpec spec);
bool propagates_nan(MathSpec spec);

/// Thread-local active spec used by `ir::apply`, `ir::call`, and `ir::combine` during `evaluate`/`replay`.
MathSpec active_math_spec();

struct ScopedMathSpec {
    MathSpec prev;
    explicit ScopedMathSpec(MathSpec ms);
    ~ScopedMathSpec();
    ScopedMathSpec(const ScopedMathSpec&)            = delete;
    ScopedMathSpec& operator=(const ScopedMathSpec&) = delete;
};

/// Single-definition evaluation and Mim emission of numbered operators (`sched.ops`).
double eval_op(u64 op, const std::vector<double>& r, MathSpec spec = MathSpec::Torch);
const Def* emit_op(World& w, u64 op, MathSpec spec = MathSpec::Torch);
const Def* emit_horizontal(World& w, u64 comb, MathSpec spec, nat_t lanes);
bool can_vectorize_op(u64 op);
const Def* emit_op_reg(World& w, u64 op, MathSpec spec, nat_t lanes);

/// Single-definition evaluation of reduction combiners (`sched.combs`).
double eval_identity(u64 comb);
double eval_comb(u64 comb, double a, double b, MathSpec spec = MathSpec::Torch);

/// Evaluates and rewrites `Call` function operators (`«3; F32» → F32`) under `spec`.
double eval_scalar(const Def* fn, const std::vector<double>& r, MathSpec spec = MathSpec::Torch);
const Def* rewrite_fn(World& w, const Def* fn, MathSpec spec = MathSpec::Torch);
bool can_vectorize_fn(const Def* fn);
/// Whether `fn` is structurally `math.arith.mul` of its operands 0 and 1 (in either order), and nothing else.
/// Sampling `fn` at finitely many points cannot establish this: a polynomial may vanish on every sample.
bool is_product(const Def* fn);
const Def* rewrite_fn_reg(World& w, const Def* fn, MathSpec spec, nat_t lanes);

} // namespace mim::plug::sched
