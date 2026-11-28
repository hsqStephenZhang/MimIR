import Sched.Out

/-!
# A producer that runs inside its consumer

A `Stage` has the slot's producer fill a block with a box of its result.
The producer is a run of the same machine: its leaves write the cells of that box into the consumer's block, at the index relative to the box's corner.
The theorem says that these writes are safe on the consumer's heap, so that the consumer's run stays safe with the producer's events in it.
A producer's own slots are runs of the machine again, each on its own blocks.
-/

namespace Sched

/-- A fused producer: its output rank, the box of its reduction loops, and for the box it is asked for the tree `tree_of` picks and the state `run_levels` starts it in. -/
structure Producer where
  ro   : Nat
  red  : Box
  tree : Box → Tree
  og   : Box → OG

/-- The box of the producer's result that a tile of the consumer reads, as `aff_box` derives it. -/
def askBox (g : HG) (b : Box) : Box := g.rows.map fun r => affBox g.vals (boxLo b) (boxSz b) r

/-- The index of a cell in the block that holds the box: the cell less the box's corner. -/
def relIdx (bx : Box) (c : Point) : List Nat := List.zipWith (· - ·) c (bx.map (·.1))

/-- The producer's events when a `Stage` has it fill the block `id`: the writes of its run over the box asked for and its reduction loops. -/
def prodEv (p : Producer) (g : HG) (b : Box) (id fr : Addr) : List HEv :=
  otrace id fr (relIdx (askBox g b)) p.ro (p.tree (askBox g b ++ p.red)) (p.og (askBox g b ++ p.red)) (askBox g b ++ p.red)

theorem relIdx_inShape : ∀ {bx : Box} {c : Point}, c ∈ points bx → inShape (relIdx bx c) (bx.map (·.2)) = true
  | [], c, h => by
    simp only [points, List.mem_singleton] at h
    subst h
    rfl
  | (lo, n) :: bx, c, h => by
    obtain ⟨i, p, rfl, h1, h2, hp⟩ := mem_points_cons.1 h
    simp only [relIdx, List.map_cons, List.zipWith_cons_cons, inShape, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨by omega, relIdx_inShape hp⟩

/-- The producer's writes are safe on any heap in which the block it fills has the shape of the box asked for. -/
theorem prodEv_safe (p : Producer)
    (hp : ∀ g b, Holds (p.og (askBox g b ++ p.red)).a (askBox g b ++ p.red) ∧ p.ro = g.rows.length)
    (g : HG) (b : Box) (id fr : Addr) (H : Heap) (hblk : ∃ blk, H id = some blk ∧ blk.shape = stageShape g b)
    (hfr : H fr = none) (hne : id ≠ fr) : hreplay H (prodEv p g b id fr) = some H := by
  obtain ⟨hh, hro⟩ := hp g b
  have hlen : (askBox g b).length = p.ro := by simp [askBox, hro]
  have htake : (askBox g b ++ p.red).take p.ro = askBox g b := by
    rw [List.take_append_of_le_length (Nat.le_of_eq hlen.symm), List.take_of_length_le (Nat.le_of_eq hlen)]
  refine otrace_safe hne _ (stageShape g b) _ _ _ H hh (by simp; omega) (fun c hc => ?_) hblk hfr
  rw [htake] at hc
  have := relIdx_inShape hc
  simpa [askBox, stageShape, List.map_map, Function.comp_def] using this

/-- The consumer's run with its producer's events in it: a slot whose `Stage`s have a producer fill their blocks runs safely, and the heap is as before. -/
theorem nested_safe {rn ro slot : Nat} (p : Producer)
    (hp : ∀ g b, Holds (p.og (askBox g b ++ p.red)).a (askBox g b ++ p.red) ∧ p.ro = g.rows.length)
    (t : Tree) (g : HG) (dv : HD) (b : Box) (H : Heap) (hg : g.ready = false) (hst : g.store = none)
    (hu : ∀ e, 0 < g.unit e) (hc : hcheck rn ro slot t g = true) (hrows : Rows rn g) (hh : Holds g.a b)
    (hlen : b.length = rn) (hpos : ∀ e < rn, 0 < boxSz b e) (htop : ∀ i, g.depth < i → H i = none) :
    ∃ H', hreplay H (htrace rn ro slot (prodEv p) t g dv b) = some H' ∧ ∀ i, H' i = H i :=
  root_safe_producer (prodEv_safe p hp) t g dv b H hg hst hu hc hrows hh hlen hpos htop

end Sched
