import Sched.Heap

/-!
# Runs that share one heap

Each slot, the output, and each producer's own slots are runs on their own blocks.
An event only looks at the block at its address and only changes that block.
Two runs whose addresses do not overlap can therefore be interleaved in any order on one heap, and each of them leaves its blocks as it does alone.
Moving the addresses of a run up keeps it safe, which makes the addresses of any two runs disjoint.
-/

namespace Sched

/-- The address an event is about. -/
def HEv.addr : HEv → Option Addr
  | .alloc id _ | .free id | .fill id _ _ | .read id _ _ | .write id _ => some id
  | .fault => none

/-- Every event of the trace is about an address in `s`. -/
def Within (s : Addr → Prop) (l : List HEv) : Prop := ∀ e ∈ l, ∃ a, e.addr = some a ∧ s a

/-- An event that is allowed on a heap is allowed on any heap with the same block at its address, does the same to that block, and leaves every other block alone. -/
theorem hstep_local {h h' g : Heap} {e : HEv} {a : Addr} (ha : e.addr = some a) (hs : hstep h e = some h')
    (hg : g a = h a) : hstep g e = some (hset g a (h' a)) ∧ ∀ i, i ≠ a → h' i = h i := by
  cases e with
  | fault => cases ha
  | alloc id cap =>
    cases ha
    simp only [hstep] at hs ⊢
    rw [hg]
    split at hs
    · rename_i hn
      cases hs
      exact ⟨by simp [hset_same], fun i hi => hset_ne _ _ hi⟩
    · cases hs
  | free id =>
    cases ha
    simp only [hstep] at hs ⊢
    rw [hg]
    split at hs
    · rename_i blk hn
      cases hs
      exact ⟨by simp [hset_same], fun i hi => hset_ne _ _ hi⟩
    · cases hs
  | fill id shape tag =>
    cases ha
    simp only [hstep] at hs ⊢
    rw [hg]
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc
        cases hs
        exact ⟨by simp [hc, hset_same], fun i hi => hset_ne _ _ hi⟩
      · cases hs
    · cases hs
  | read id tag idx =>
    cases ha
    simp only [hstep] at hs ⊢
    rw [hg]
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc
        cases hs
        refine ⟨?_, fun _ _ => rfl⟩
        simp only [hn, hc, and_self, ite_true]
        rw [← hn, ← hg, hset_self]
      · cases hs
    · cases hs
  | write id idx =>
    cases ha
    simp only [hstep] at hs ⊢
    rw [hg]
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc
        cases hs
        refine ⟨?_, fun _ _ => rfl⟩
        simp only [hn, hc, ite_true]
        rw [← hn, ← hg, hset_self]
      · cases hs
    · cases hs

/-- The ways to interleave two traces. -/
inductive Interleave : List HEv → List HEv → List HEv → Prop where
  | nil : Interleave [] [] []
  | left (e : HEv) {l₁ l₂ l : List HEv} : Interleave l₁ l₂ l → Interleave (e :: l₁) l₂ (e :: l)
  | right (e : HEv) {l₁ l₂ l : List HEv} : Interleave l₁ l₂ l → Interleave l₁ (e :: l₂) (e :: l)

/-- Two runs on disjoint addresses, interleaved in any order on a heap that holds the blocks of both, are safe; each leaves its blocks as it does alone, and every other block stays as it was. -/
theorem interleave_safe {s₁ s₂ : Addr → Prop} (hd : ∀ a, s₁ a → s₂ a → False) {l₁ l₂ l : List HEv}
    (hi : Interleave l₁ l₂ l) :
    ∀ (h₁ h₁' h₂ h₂' m : Heap), Within s₁ l₁ → Within s₂ l₂ → hreplay h₁ l₁ = some h₁' → hreplay h₂ l₂ = some h₂' →
      (∀ a, s₁ a → m a = h₁ a) → (∀ a, s₂ a → m a = h₂ a) →
      ∃ m', hreplay m l = some m' ∧ (∀ a, s₁ a → m' a = h₁' a) ∧ (∀ a, s₂ a → m' a = h₂' a) ∧
        ∀ a, ¬s₁ a → ¬s₂ a → m' a = m a := by
  induction hi with
  | nil =>
    intro h₁ h₁' h₂ h₂' m _ _ e₁ e₂ a₁ a₂
    cases e₁
    cases e₂
    exact ⟨m, rfl, a₁, a₂, fun _ _ _ => rfl⟩
  | left e _ ih =>
    intro h₁ h₁' h₂ h₂' m w₁ w₂ e₁ e₂ a₁ a₂
    obtain ⟨a, hea, hsa⟩ := w₁ e (by simp)
    simp only [hreplay] at e₁
    cases hx : hstep h₁ e with
    | none => rw [hx] at e₁; cases e₁
    | some x =>
      rw [hx] at e₁
      obtain ⟨hm, hrest⟩ := hstep_local hea hx (a₁ a hsa)
      obtain ⟨m', em, p₁, p₂, p₃⟩ := ih x h₁' h₂ h₂' (hset m a (x a)) (fun e' he' => w₁ e' (by simp [he'])) w₂ e₁ e₂
        (fun i hi => by
          by_cases hia : i = a
          · rw [hia, hset_same]
          · rw [hset_ne _ _ hia, hrest i hia, a₁ i hi])
        (fun i hi => by
          have hia : i ≠ a := fun h => hd a hsa (h ▸ hi)
          rw [hset_ne _ _ hia, a₂ i hi])
      refine ⟨m', by simp only [hreplay, hm, Option.bind_some]; exact em, p₁, p₂, fun i n₁ n₂ => ?_⟩
      have hia : i ≠ a := fun h => n₁ (h ▸ hsa)
      rw [p₃ i n₁ n₂, hset_ne _ _ hia]
  | right e _ ih =>
    intro h₁ h₁' h₂ h₂' m w₁ w₂ e₁ e₂ a₁ a₂
    obtain ⟨a, hea, hsa⟩ := w₂ e (by simp)
    simp only [hreplay] at e₂
    cases hx : hstep h₂ e with
    | none => rw [hx] at e₂; cases e₂
    | some x =>
      rw [hx] at e₂
      obtain ⟨hm, hrest⟩ := hstep_local hea hx (a₂ a hsa)
      obtain ⟨m', em, p₁, p₂, p₃⟩ := ih h₁ h₁' x h₂' (hset m a (x a)) w₁ (fun e' he' => w₂ e' (by simp [he'])) e₁ e₂
        (fun i hi => by
          have hia : i ≠ a := fun h => hd a (h ▸ hi) hsa
          rw [hset_ne _ _ hia, a₁ i hi])
        (fun i hi => by
          by_cases hia : i = a
          · rw [hia, hset_same]
          · rw [hset_ne _ _ hia, hrest i hia, a₂ i hi])
      refine ⟨m', by simp only [hreplay, hm, Option.bind_some]; exact em, p₁, p₂, fun i n₁ n₂ => ?_⟩
      have hia : i ≠ a := fun h => n₂ (h ▸ hsa)
      rw [p₃ i n₁ n₂, hset_ne _ _ hia]

/-- The event at an address moved up by `k`. -/
def HEv.shift (k : Nat) : HEv → HEv
  | .alloc id cap => .alloc (id + k) cap
  | .free id => .free (id + k)
  | .fill id shape tag => .fill (id + k) shape tag
  | .read id tag idx => .read (id + k) tag idx
  | .write id idx => .write (id + k) idx
  | .fault => .fault

/-- The heap whose blocks sit `k` addresses higher. -/
def hshift (k : Nat) (h : Heap) : Heap := fun i => if k ≤ i then h (i - k) else none

theorem hshift_add (k : Nat) (h : Heap) (i : Addr) : hshift k h (i + k) = h i := by
  simp [hshift]

theorem hshift_hset (k : Nat) (h : Heap) (id : Addr) (v : Option Blk) :
    hshift k (hset h id v) = hset (hshift k h) (id + k) v := by
  funext i
  simp only [hshift, hset]
  by_cases hk : k ≤ i
  · have : (i - k = id) ↔ (i = id + k) :=
      ⟨fun h => by rw [← h]; exact (Nat.sub_add_cancel hk).symm, fun h => by rw [h]; exact Nat.add_sub_cancel id k⟩
    simp [hk, this]
  · have : ¬i = id + k := fun h => hk (h ▸ Nat.le_add_left _ _)
    simp [hk, this]

theorem hstep_shift (k : Nat) {h h' : Heap} {e : HEv} (hs : hstep h e = some h') :
    hstep (hshift k h) (e.shift k) = some (hshift k h') := by
  cases e with
  | fault => cases hs
  | alloc id cap =>
    simp only [hstep, HEv.shift, hshift_add] at hs ⊢
    split at hs
    · cases hs; simp [hshift_hset]
    · cases hs
  | free id =>
    simp only [hstep, HEv.shift, hshift_add] at hs ⊢
    split at hs
    · cases hs; simp [hshift_hset]
    · cases hs
  | fill id shape tag =>
    simp only [hstep, HEv.shift, hshift_add] at hs ⊢
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc; cases hs; simp [hc, hshift_hset]
      · cases hs
    · cases hs
  | read id tag idx =>
    simp only [hstep, HEv.shift, hshift_add] at hs ⊢
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc; cases hs; simp [hc]
      · cases hs
    · cases hs
  | write id idx =>
    simp only [hstep, HEv.shift, hshift_add] at hs ⊢
    split at hs
    · rename_i blk hn
      split at hs
      · rename_i hc; cases hs; simp [hc]
      · cases hs
    · cases hs

/-- A safe run stays safe with its addresses moved up. -/
theorem hreplay_shift (k : Nat) : ∀ {l : List HEv} {h h' : Heap}, hreplay h l = some h' →
    hreplay (hshift k h) (l.map (HEv.shift k)) = some (hshift k h')
  | [], h, h', hs => by cases hs; rfl
  | e :: l, h, h', hs => by
    simp only [hreplay] at hs
    cases hx : hstep h e with
    | none => rw [hx] at hs; cases hs
    | some x =>
      rw [hx] at hs
      simp only [List.map_cons, hreplay, hstep_shift k hx, Option.bind_some]
      exact hreplay_shift k hs

theorem within_shift (k : Nat) : ∀ {l : List HEv} {h h' : Heap}, hreplay h l = some h' →
    Within (fun a => k ≤ a) (l.map (HEv.shift k))
  | [], _, _, _ => fun _ he => by simp at he
  | e :: l, h, h', hs => by
    simp only [hreplay] at hs
    cases hx : hstep h e with
    | none => rw [hx] at hs; cases hs
    | some x =>
      rw [hx] at hs
      intro e' he'
      simp only [List.map_cons, List.mem_cons] at he'
      rcases he' with rfl | hm
      · cases e <;> first | (cases hx) | exact ⟨_, rfl, Nat.le_add_left _ _⟩
      · exact within_shift k hs e' hm

/-- A safe run only touches addresses below some bound. -/
theorem within_bound : ∀ {l : List HEv} {h h' : Heap}, hreplay h l = some h' → ∃ k, Within (fun a => a < k) l
  | [], _, _, _ => ⟨0, fun _ he => by simp at he⟩
  | e :: l, h, h', hs => by
    simp only [hreplay] at hs
    cases hx : hstep h e with
    | none => rw [hx] at hs; cases hs
    | some x =>
      rw [hx] at hs
      obtain ⟨k, hk⟩ := within_bound hs
      have ha : ∃ a, e.addr = some a := by cases e <;> first | (cases hx) | exact ⟨_, rfl⟩
      obtain ⟨a, ha⟩ := ha
      refine ⟨max (a + 1) k, fun e' he' => ?_⟩
      rcases List.mem_cons.1 he' with rfl | hm
      · exact ⟨a, ha, Nat.lt_of_lt_of_le (Nat.lt_succ_self a) (Nat.le_max_left _ _)⟩
      · obtain ⟨a', ha', hlt⟩ := hk e' hm
        exact ⟨a', ha', Nat.lt_of_lt_of_le hlt (Nat.le_max_right _ _)⟩

/-- Two safe runs share one heap: with the second run's blocks placed above the first run's addresses, the two runs interleaved in any order are safe, and each leaves its blocks as it does alone. -/
theorem share_safe {l₁ l₂ l : List HEv} {h₁ h₁' h₂ h₂' : Heap} (k : Nat) (hw : Within (fun a => a < k) l₁)
    (e₁ : hreplay h₁ l₁ = some h₁') (e₂ : hreplay h₂ l₂ = some h₂') (hi : Interleave l₁ (l₂.map (HEv.shift k)) l) :
    ∃ m', hreplay (fun i => if i < k then h₁ i else hshift k h₂ i) l = some m' ∧
      (∀ a, a < k → m' a = h₁' a) ∧ ∀ a, k ≤ a → m' a = hshift k h₂' a := by
  obtain ⟨m', em, p₁, p₂, _⟩ := interleave_safe (s₁ := fun a => a < k) (s₂ := fun a => k ≤ a)
    (fun a h1 h2 => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le h1 h2)) hi h₁ h₁' (hshift k h₂) (hshift k h₂')
    (fun i => if i < k then h₁ i else hshift k h₂ i) hw (within_shift k e₂) e₁ (hreplay_shift k e₂)
    (fun a ha => by simp [ha]) (fun a ha => by simp [Nat.not_lt.2 ha])
  exact ⟨m', em, p₁, p₂⟩

/-- Any two safe runs can be placed on one heap so that every interleaving of them is safe. -/
theorem share_exists {l₁ l₂ : List HEv} {h₁ h₁' h₂ h₂' : Heap} (e₁ : hreplay h₁ l₁ = some h₁')
    (e₂ : hreplay h₂ l₂ = some h₂') :
    ∃ k, ∀ l, Interleave l₁ (l₂.map (HEv.shift k)) l →
      ∃ m', hreplay (fun i => if i < k then h₁ i else hshift k h₂ i) l = some m' ∧
        (∀ a, a < k → m' a = h₁' a) ∧ ∀ a, k ≤ a → m' a = hshift k h₂' a := by
  obtain ⟨k, hk⟩ := within_bound e₁
  exact ⟨k, fun l hi => share_safe k hk e₁ e₂ hi⟩

end Sched
