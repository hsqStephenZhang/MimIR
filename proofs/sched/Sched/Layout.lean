import Sched.Heap

/-!
# Row-major layout

A block is an array of `cap` cells, and a shape lays an index out in row-major order.
An index within the shape has an offset below the number of elements of the shape, and two such indices have different offsets.
A heap whose filled blocks have a shape that fits their capacity therefore reads every cell within the block.
-/

namespace Sched

/-- The row-major offset of an index in a shape. -/
def lin : List Nat → List Nat → Nat
  | i :: idx, _ :: shape => i * prod shape + lin idx shape
  | _, _ => 0

theorem prod_cons (n : Nat) (shape : List Nat) : prod (n :: shape) = n * prod shape := rfl

theorem lin_lt : ∀ {idx shape : List Nat}, inShape idx shape = true → lin idx shape < prod shape
  | [], [], _ => Nat.one_pos
  | i :: idx, n :: shape, h => by
    simp only [inShape, Bool.and_eq_true, decide_eq_true_eq] at h
    have ih := lin_lt h.2
    have : (i + 1) * prod shape ≤ n * prod shape := Nat.mul_le_mul_right _ h.1
    rw [Nat.add_mul, Nat.one_mul] at this
    simp only [lin, prod_cons]
    omega
  | [], _ :: _, h => by simp [inShape] at h
  | _ :: _, [], h => by simp [inShape] at h

/-- Different indices of a shape lie in different cells. -/
theorem lin_inj : ∀ {i j shape : List Nat}, inShape i shape = true → inShape j shape = true →
    lin i shape = lin j shape → i = j
  | [], [], [], _, _, _ => rfl
  | a :: i, b :: j, n :: shape, hi, hj, h => by
    simp only [inShape, Bool.and_eq_true, decide_eq_true_eq] at hi hj
    have li := lin_lt hi.2
    have lj := lin_lt hj.2
    simp only [lin] at h
    have hab : a = b := by
      rcases Nat.lt_trichotomy a b with hlt | heq | hgt
      · have : (a + 1) * prod shape ≤ b * prod shape := Nat.mul_le_mul_right _ hlt
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      · exact heq
      · have : (b + 1) * prod shape ≤ a * prod shape := Nat.mul_le_mul_right _ hgt
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
    subst hab
    rw [lin_inj hi.2 hj.2 (Nat.add_left_cancel h)]
  | [], _ :: _, [], _, hj, _ => by simp [inShape] at hj
  | _ :: _, [], [], hi, _, _ => by simp [inShape] at hi
  | [], _, _ :: _, hi, _, _ => by simp [inShape] at hi
  | _ :: _, [], _ :: _, _, hj, _ => by simp [inShape] at hj

/-- Every filled block holds a shape that fits its capacity. -/
def Heap.Fits (h : Heap) : Prop := ∀ id blk, h id = some blk → blk.tag ≠ none → prod blk.shape ≤ blk.cap

theorem hstep_fits {h h' : Heap} {e : HEv} (hf : h.Fits) (hs : hstep h e = some h') : h'.Fits := by
  cases e with
  | alloc id cap =>
    simp only [hstep] at hs
    split at hs
    · cases hs
      intro i blk hb ht
      by_cases hi : i = id
      · subst hi
        rw [hset_same] at hb
        cases hb
        exact absurd rfl ht
      · rw [hset_ne _ _ hi] at hb
        exact hf i blk hb ht
    · cases hs
  | free id =>
    simp only [hstep] at hs
    split at hs
    · cases hs
      intro i blk hb ht
      by_cases hi : i = id
      · subst hi
        rw [hset_same] at hb
        cases hb
      · rw [hset_ne _ _ hi] at hb
        exact hf i blk hb ht
    · cases hs
  | fill id shape tag =>
    simp only [hstep] at hs
    split at hs
    · split at hs
      · rename_i hc
        cases hs
        intro i blk hb _
        by_cases hi : i = id
        · subst hi
          rw [hset_same] at hb
          cases hb
          exact hc
        · rw [hset_ne _ _ hi] at hb
          exact hf i blk hb ‹_›
      · cases hs
    · cases hs
  | read id tag idx =>
    simp only [hstep] at hs
    split at hs
    · split at hs
      · cases hs; exact hf
      · cases hs
    · cases hs
  | write id idx =>
    simp only [hstep] at hs
    split at hs
    · split at hs
      · cases hs; exact hf
      · cases hs
    · cases hs
  | fault => cases hs

theorem hreplay_fits : ∀ {es : List HEv} {h h' : Heap}, h.Fits → hreplay h es = some h' → h'.Fits
  | [], h, h', hf, hs => by cases hs; exact hf
  | e :: es, h, h', hf, hs => by
    simp only [hreplay] at hs
    cases he : hstep h e with
    | none => rw [he] at hs; cases hs
    | some h1 =>
      rw [he] at hs
      exact hreplay_fits (hstep_fits hf he) hs

/-- A read that the heap allows addresses a cell of its block. -/
theorem read_in_cap {h h' : Heap} (hf : h.Fits) {id : Addr} {tag : Box} {idx : List Nat}
    (hs : hstep h (.read id tag idx) = some h') : ∃ blk, h id = some blk ∧ lin idx blk.shape < blk.cap := by
  simp only [hstep] at hs
  split at hs
  · rename_i blk hb
    split at hs
    · rename_i hc
      exact ⟨blk, hb, Nat.lt_of_lt_of_le (lin_lt hc.2) (hf id blk hb (by rw [hc.1]; simp))⟩
    · cases hs
  · cases hs

/-- A write that the heap allows addresses a cell of its block, if the block holds a shape that fits. -/
theorem write_in_cap {h h' : Heap} {id : Addr} {idx : List Nat} (hs : hstep h (.write id idx) = some h') :
    ∃ blk, h id = some blk ∧ (prod blk.shape ≤ blk.cap → lin idx blk.shape < blk.cap) := by
  simp only [hstep] at hs
  split at hs
  · rename_i blk hb
    split at hs
    · rename_i hc
      exact ⟨blk, hb, fun hp => Nat.lt_of_lt_of_le (lin_lt hc) hp⟩
    · cases hs
  · cases hs

end Sched
