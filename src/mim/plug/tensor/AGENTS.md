# tensor

- `lower_via_impl` re-applies an axiom's groups positionally to its `_impl` Lam, so an axiom and its `_impl` must keep identical curry shapes.
- `buffer.Buf` normalizes literal size-1 axes out of its shape, so an implicit that must hold a *logical* shape cannot be inferred from a `Buf` operand; `matrix.concat` and `matrix.map_reduce_aff` therefore stay manually curried in `lower_to_mem`.
- Fusion is guarded by `reads_as_produced`: size-1 axes collapse in types, so a slot may declare another shape than produced.
- The tensor lit tests take 5–12 s each; a "fast" run usually means the compile errored out.
- `tensor.aff_map` canonicalizes on construction: literal values inline into the rows and the others become symbols in `vals`, so the rows are closed and `aff_eval`, `aff_subst`, and `aff_shift` unfold them.
  Specializing a value rebuilds the data without it, so an analysis reads a map through `aff_canon` (in Mim `tensor.aff_canonical`), and a plan in a normalizer decides only on closed maps (`pe_cpu_plan`'s `final`).
- Which tree tiles a map-reduce is `tensor.pe_select`'s choice over literal facts that C++ gathers (`pick_rule` in normalizers.cpp); staging and draining are `fuse_policy`, `fuse_shared`, and `drain_policy` over the `contraction` and `work` of a `tensor.Tile`.
- Any axiom `p.X` with an annex `p.X_tile` (same curry groups, tensors as buffers, returning a `tensor.Tile`) is a producer `LowerToMem` stages, without C++; `gather`, `pad`, and `concat` are.
  `fuse_shared` lets a map-reduce be recomputed in two consumers on purpose: softmax's maximum then reads the input its consumers read in the same bands (`pe_reduce_exec`, `pe_attn_exec`).
- A tree stages a producer per band only where `tensor.stage_cheap` allows it, else once outside the bands: a broadcast slot would otherwise be computed again in every band.
- In library code, never index a tuple whose element types differ (`is#i` for `is: «i: n; Buf (r, S#i, T)»`): once `n` is a literal the tuple type becomes a sigma and `is#i` no longer has type `Buf (r, S#i, T)`.
  Wrap the elements in a nominal record whose shape is a field (`tensor.Slab`, `LevelsView`) and fold over the records themselves, passed as a parameter; a `let` annotation does not let a field resolve.
- `cpu_tree` packs `A` once at the root when loops before `M` are read by `B` alone (a convolution's weights against its batch and output rows), else per cache block; `-X tensor:cpu-pack-a` forces either.
  Neither operand is packed for a single row (`m_ext == 1`, a depthwise convolution); a dense convolution with fewer rows than `mr` still packs.
- A direct convolution's register tile in `generic_tree` is two vectors wide and `mr` rows high, and the narrower pieces of a row jam `2 * mr` rows: fewer than sixteen independent accumulators leave the FMA ports idle (Zen 5).
- A `B` whose fill walks it within a cache line per step of `N` (`step_b` from `aff_step_raw`: a convolution's window, strided or over a flattened output) is packed as one panel as wide as `N` (`wide_b`); the view then reads it like the slot itself, so later splits cut it anywhere.
  Over a flattened loop `cpu_tree` asks for a fill row by row (`Pack`'s `ord`, rows of `per_b` from `aff_per_raw`), which keeps the reads contiguous; the interpreter only checks that the rows cover a whole static axis.
  Do not use that fill for narrow panels: its scattered writes cost 1×1 convolutions 20–70 %.
  Do not widen the panel of a `B` that steps a whole row per step of `N` (a linear layer's transposed weights): its fill walks the columns of the weights, which cost an MLP a factor of 4.
  Filling such a whole-axis panel with `N` outermost (`ord` with the lane first) does not rescue it: `lin512` 0.32 → 1.27 ms.
- A `Stage` with a layout (`StageLay`: a shape and a map) re-views a slot's own buffer through `buffer.alias` without copying; `exec_stage` accepts it only when the slot's map equals the reshape composed with the layout's map (`aff_same` over `aff_digits_in`).
  `cpu_tree` wraps its tree in one for `A` when the classifier (`stage_layout`) found trailing div/mod digit rows of one linear form, as a reshape of convolution weights leaves them: the pack of `A` then reads one flat axis and vectorizes without gathers (`res7` 2.67 → 1.2 ms).
  The classifier proposes a layout only when that same check already normalizes to `tt`, so maps it cannot compare structurally (a grouped convolution's `g + co` rows) keep the box.

## `reassoc`

- Matrix-chain DP over `tensor.product_2d` with costs as polynomials in the symbolic extents, Pareto-pruned, with a runtime `core.ncmp` dispatcher when several bracketings survive.
- Two `lower_to_mem` gaps block the dynamic path, neither caused by `reassoc`: a dynamically shaped tensor cannot cross a function boundary, and a tensor-typed function *value* is rejected.
  Check any design that makes a tensor cross a function boundary against both.
- A BLAS `gemm` hook belongs at `btensor`, after bufferization, matching on the ring (f32/f64 only), never at the `tensor` level.
- Next direction: generalize to `tensor.dot_product` networks via subset DP with a Pareto frontier per DP cell; with pairwise-distinct symbolic extents nothing prunes, so `Catalan(n−1)` enumeration does not scale.
- The dumper does not print a `lam` reachable only as a tuple element under an `Extract`, so dispatcher thunks look absent in `-o` output.
