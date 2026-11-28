import Sched.HSafe

/-!
# The output buffer and the scratch buffers of a leaf

A leaf writes the cells of its tile into the output buffer at the address `oid`, at the index `loc` gives a cell.
An edge tile computes in a scratch tile sized by the `cap` of the output loops, and a leaf under a `Reduce` in a buffer with a lane per partial result; both are allocated at the address `sid` and freed by the leaf.
The theorem says that all these writes are in bounds and that the heap is as before afterwards.
-/

namespace Sched

/-- The static state the output's events depend on: the ghost state of the axes, and which slots still read their own buffer. -/
structure OG where
  a     : AState
  own   : List Bool
  fills : List Bool

/-- The output buffer holds the root box from the origin. -/
def outShape (ro : Nat) (rb : Box) : List Nat := (rb.take ro).map fun tl => tl.1 + tl.2

def redAt (a : AState) (d : Nat) : Nat := match a[d]? with | some x => x.red | none => 0

/-- The events of a leaf: the plain kernel writes its cells; the lanes of a `Reduce` and the scratch tile of a run-time edge are filled first. -/
def oleaf (oid sid : Addr) (loc : Point → List Nat) (ro vdim : Nat) (g : OG) (b : Box) : List HEv :=
  let cells := (points (b.take ro)).map fun c => HEv.write oid (loc c)
  if 1 < redAt g.a vdim ∧ dynAt g.a vdim = false then
    [.alloc sid (prod ((List.range ro).map (boxSz b) ++ [redAt g.a vdim])),
      .fill sid ((List.range ro).map (boxSz b) ++ [redAt g.a vdim]) b] ++
      (((points ((List.range ro).map (fun e => (0, boxSz b e)) ++ [(0, redAt g.a vdim)])).map fun o => HEv.write sid o) ++
        (cells ++ [.free sid]))
  else if edgeAt g.a vdim = true then
    [.alloc sid (prod ((List.range ro).map (capOf g.a))), .fill sid ((List.range ro).map (capOf g.a)) b] ++
      (((points ((List.range ro).map fun e => (0, if g.own.all (!·) = true then capOf g.a e else boxSz b e))).map
          fun o => HEv.write sid o) ++
        (cells ++ [.free sid]))
  else cells

/-- The events of the output buffer and of the leaves' scratch buffers in a run. -/
def otrace (oid sid : Addr) (loc : Point → List Nat) (ro : Nat) : Tree → OG → Box → List HEv
  | .leaf vdim, g, b => oleaf oid sid loc ro vdim g b
  | .split d ts mode body, g, b =>
    match b[d]?, g.a[d]? with
    | some (lo, n), some x =>
      (tiles ts lo n).flatMap fun tl => otrace oid sid loc ro body { g with a := g.a.set d (atile ts mode x tl) } (b.set d tl)
    | _, _ => []
  | .reduce d w body, g, b =>
    match g.a[d]? with
    | some x => otrace oid sid loc ro body { g with a := g.a.set d { x with red := w } } b
    | none => []
  | .pack _ _ s _ body, g, b => otrace oid sid loc ro body { g with own := g.own.set s false } b
  | .stage s body, g, b =>
    otrace oid sid loc ro body { g with own := g.own.set s (g.own.getD s false && !g.fills.getD s false) } b
  | .alloc _ body, g, b => otrace oid sid loc ro body g b
  | .switch d c small big, g, b =>
    match b[d]?, g.a[d]? with
    | some (_, n), some x =>
      if n < c then otrace oid sid loc ro small { g with a := g.a.set d (asmall c x) } b else otrace oid sid loc ro big g b
    | _, _ => []

theorem mem_points_inShape : ∀ {bx : Box} {o : Point}, o ∈ points bx → inShape o (bx.map fun tl => tl.1 + tl.2) = true
  | [], o, h => by
    simp only [points, List.mem_singleton] at h
    subst h
    rfl
  | (lo, n) :: bx, o, h => by
    obtain ⟨i, p, rfl, _, h2, hp⟩ := mem_points_cons.1 h
    simp only [List.map_cons, inShape, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨h2, mem_points_inShape hp⟩

theorem inShape_mono {τ : Type} (f g : τ → Nat) : ∀ (l : List τ) (o : List Nat), inShape o (l.map f) = true →
    (∀ x ∈ l, f x ≤ g x) → inShape o (l.map g) = true
  | [], [], _, _ => rfl
  | x :: l, i :: o, h, hle => by
    simp only [List.map_cons, inShape, Bool.and_eq_true, decide_eq_true_eq] at h ⊢
    exact ⟨Nat.lt_of_lt_of_le h.1 (hle x (by simp)), inShape_mono f g l o h.2 fun y hy => hle y (by simp [hy])⟩
  | [], _ :: _, h, _ => by simp [inShape] at h
  | _ :: _, [], h, _ => by simp [inShape] at h

/-- A tile within an axis of a box holds only points of the box. -/
theorem points_set_sub (tl : Tile) : ∀ (bx : Box) (d lo n : Nat), bx[d]? = some (lo, n) → lo ≤ tl.1 →
    tl.1 + tl.2 ≤ lo + n → ∀ c ∈ points (bx.set d tl), c ∈ points bx
  | [], _, _, _, h, _, _, _, _ => by simp at h
  | hd :: bx, 0, lo, n, h, h1, h2, c, hc => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    obtain ⟨i, p, rfl, h3, h4, hp⟩ := mem_points_cons.1 hc
    exact mem_points_cons.2 ⟨i, p, rfl, by omega, by omega, hp⟩
  | (l0, n0) :: bx, d + 1, lo, n, h, h1, h2, c, hc => by
    simp only [List.getElem?_cons_succ] at h
    simp only [List.set_cons_succ] at hc
    obtain ⟨i, p, rfl, h3, h4, hp⟩ := mem_points_cons.1 hc
    exact mem_points_cons.2 ⟨i, p, rfl, h3, h4, points_set_sub tl bx d lo n h h1 h2 p hp⟩

/-- A leaf that allocates a scratch block: it allocates, gives it a shape, writes it and the output, and frees it. -/
theorem scratch_block {H : Heap} {oid sid : Addr} {blk0 : Blk} (h0 : H oid = some blk0) (h1 : H sid = none)
    (hne : oid ≠ sid) (shape : List Nat) (b : Box) (loc : Point → List Nat) (ws cells : List Point)
    (hws : ∀ o ∈ ws, inShape o shape = true) (hcells : ∀ c ∈ cells, inShape (loc c) blk0.shape = true) :
    hreplay H ([.alloc sid (prod shape), .fill sid shape b] ++
      ((ws.map fun o => HEv.write sid o) ++ ((cells.map fun c => HEv.write oid (loc c)) ++ [.free sid]))) = some H := by
  have h2 : hreplay (hset H sid (some ⟨prod shape, shape, some b⟩)) (ws.map fun o => HEv.write sid o) = some _ :=
    hreplay_writes _ sid ⟨prod shape, shape, some b⟩ (hset_same _ _ _) (fun o => o) ws hws
  have h3 : hreplay (hset H sid (some ⟨prod shape, shape, some b⟩)) (cells.map fun c => HEv.write oid (loc c)) = some _ :=
    hreplay_writes _ oid blk0 (by rw [hset_ne _ _ hne]; exact h0) loc cells hcells
  have hfree : hset (hset H sid (some ⟨prod shape, shape, some b⟩)) sid none = H := by
    rw [hset_hset]
    funext i
    by_cases hi : i = sid
    · rw [hi, hset_same, h1]
    · rw [hset_ne _ _ hi]
  simp only [List.cons_append, List.nil_append, hreplay, hstep, h1, Option.bind_some, hset_same, Nat.le_refl, ite_true,
    hset_hset, hreplay_append, h2, h3, hfree]

/-- The writes of a run are in bounds: the cells of a tile lie in the output buffer, a scratch tile holds what its kernel writes, and the lanes hold the partial results. -/
theorem otrace_safe {oid sid : Addr} (hne : oid ≠ sid) (loc : Point → List Nat) {ro : Nat} (shape : List Nat) :
    ∀ (t : Tree) (g : OG) (b : Box) (H : Heap),
    Holds g.a b → ro ≤ b.length → (∀ c ∈ points (b.take ro), inShape (loc c) shape = true) →
    (∃ blk, H oid = some blk ∧ blk.shape = shape) → H sid = none → hreplay H (otrace oid sid loc ro t g b) = some H
  | .leaf vdim, g, b, H, hh, hro, hcells, ⟨blk0, h0, hs0⟩, h1 => by
    have hcells' : ∀ c ∈ points (b.take ro), inShape (loc c) blk0.shape = true := hs0 ▸ hcells
    simp only [otrace, oleaf]
    split
    · refine scratch_block h0 h1 hne _ b loc _ _ (fun o ho => ?_) hcells'
      have := mem_points_inShape ho
      simpa [List.map_map, Function.comp_def] using this
    · split
      · refine scratch_block h0 h1 hne _ b loc _ _ (fun o ho => ?_) hcells'
        have := mem_points_inShape ho
        rw [List.map_map] at this
        refine inShape_mono _ _ _ o this fun e he => ?_
        simp only [Function.comp_apply, Nat.zero_add]
        split
        · exact Nat.le_refl _
        · exact hh.sz_le (Nat.lt_of_lt_of_le (List.mem_range.1 he) hro)
      · exact hreplay_writes H oid blk0 h0 loc _ hcells'
  | .alloc _ body, g, b, H, hh, hro, hc, h0, h1 => otrace_safe hne loc shape body g b H hh hro hc h0 h1
  | .pack _ _ s _ body, g, b, H, hh, hro, hc, h0, h1 => otrace_safe hne loc shape body _ b H hh hro hc h0 h1
  | .stage s body, g, b, H, hh, hro, hc, h0, h1 => otrace_safe hne loc shape body _ b H hh hro hc h0 h1
  | .reduce d w body, g, b, H, hh, hro, hc, h0, h1 => by
    simp only [otrace]
    cases hx : g.a[d]? with
    | none => rfl
    | some x =>
      simp only
      obtain ⟨hda, hxe⟩ := List.getElem?_eq_some_iff.1 hx
      have hdb : d < b.length := hh.1 ▸ hda
      have hxb : x.Holds b[d] := hxe ▸ hh.2 d hda hdb
      have hh' : Holds (g.a.set d { x with red := w }) b := by
        have := hh.set d (y := { x with red := w }) (tl := b[d]) hxb
        rwa [List.set_getElem_self hdb] at this
      exact otrace_safe hne loc shape body _ b H hh' hro hc h0 h1
  | .switch d c small big, g, b, H, hh, hro, hc, h0, h1 => by
    simp only [otrace]
    cases hbd : b[d]? with
    | none => rfl
    | some tl0 =>
      obtain ⟨lo, n⟩ := tl0
      cases hx : g.a[d]? with
      | none => rfl
      | some x =>
        simp only
        obtain ⟨hda, hxe⟩ := List.getElem?_eq_some_iff.1 hx
        obtain ⟨hdb, hbe⟩ := List.getElem?_eq_some_iff.1 hbd
        have hxb : x.Holds (lo, n) := hbe ▸ hxe ▸ hh.2 d hda hdb
        split
        · rename_i hn
          have hh' : Holds (g.a.set d (asmall c x)) b := by
            have : (asmall c x).Holds (lo, n) := by
              refine ⟨by simp only [asmall]; have := hxb.1; simp only at this; omega, fun hd => ?_⟩
              have := hxb.2 hd
              simp only [asmall] at this ⊢
              omega
            have := hh.set d this
            rwa [← hbe, List.set_getElem_self] at this
          exact otrace_safe hne loc shape small _ b H hh' hro hc h0 h1
        · exact otrace_safe hne loc shape big g b H hh hro hc h0 h1
  | .split d ts mode body, g, b, H, hh, hro, hc, h0, h1 => by
    simp only [otrace]
    cases hbd : b[d]? with
    | none => rfl
    | some tl0 =>
      obtain ⟨lo, n⟩ := tl0
      cases hx : g.a[d]? with
      | none => rfl
      | some x =>
        simp only
        obtain ⟨hda, hxe⟩ := List.getElem?_eq_some_iff.1 hx
        obtain ⟨hdb, hbe⟩ := List.getElem?_eq_some_iff.1 hbd
        have hxb : x.Holds (lo, n) := hbe ▸ hxe ▸ hh.2 d hda hdb
        obtain ⟨H', e', p'⟩ := hreplay_flatMap _ (· = H) _ H rfl fun tl htl h hp => by
          subst hp
          refine ⟨h, otrace_safe hne loc shape body { g with a := g.a.set d (atile ts mode x tl) } (b.set d tl) h
            (hh.set d (atile_sound (mode := mode) hxb htl).2) (by simpa using hro) (fun c hcm => hc c ?_) h0 h1, rfl⟩
          rw [List.take_set] at hcm
          by_cases hdr : d < ro
          · have hr := mem_tiles_range htl
            exact points_set_sub tl (b.take ro) d lo n (by rw [List.getElem?_take_of_lt hdr, hbd]) hr.1 hr.2.1 c hcm
          · rwa [List.set_eq_of_length_le (by simp; omega)] at hcm
        rw [e', p']

end Sched
