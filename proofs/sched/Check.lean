import Sched

/-!
Reads the log of `mim -VVVV` on stdin and runs the checks of the model on every schedule tree `LowerToMem` built.
A tree comes as the line `schedule tree: ro <n> lanes <n> sizes <nats> caps <nats> dyn <bools> fuse <nats> reads <bools>` followed by one node per line.
-/

open Sched

def tokens (s : String) : List String :=
  (s.map fun c => if c = '(' ∨ c = ')' ∨ c = ',' then ' ' else c).splitOn " " |>.filter (· ≠ "")

def nat (s : String) : Nat := (String.ofList (s.toList.filter Char.isDigit)).toNat?.getD 0

def keys : List String := ["ro", "lanes", "sizes", "caps", "dyn", "fuse", "reads", "rows", "shapes"]

/-- The tokens that follow the keyword `k`, up to the next keyword. -/
def field (k : String) (ts : List String) : List String :=
  ((ts.dropWhile (· ≠ k)).drop 1).takeWhile (!keys.contains ·)

structure Line where
  depth : Nat
  name  : String
  args  : List String

def nodes : List String := ["Leaf", "Split", "Reduce", "Pack", "Stage", "Alloc", "Switch"]

def line? (s : String) : Option Line :=
  match tokens s with
  | name :: args =>
    if nodes.contains name then some ⟨(s.toList.takeWhile (· = ' ')).length / 2, name, args⟩ else none
  | [] => none

def mode (s : String) : Mode :=
  if s = "Loop" then .loop else if s = "Peel" then .peel else if s = "Grid" then .grid
  else if s = "Threads" then .threads else if s = "Piped" then .piped else .fixed

def build : Nat → List Line → Option (Tree × List Line)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, l :: ls =>
    let a := fun i => nat (l.args.getD i "0")
    match l.name with
    | "Leaf" => some (.leaf (a 0), ls)
    | "Switch" => do
      let (small, ls) ← build fuel ls
      let (big, ls) ← build fuel ls
      pure (.switch (a 0) (a 1) small big, ls)
    | name => do
      let (body, ls) ← build fuel ls
      match name with
      | "Split" => pure (.split (a 0) (a 1) (mode (l.args.getD 2 "")) body, ls)
      | "Reduce" => pure (.reduce (a 0) (a 1) body, ls)
      | "Pack" => pure (.pack (a 0) (a 1) (a 2) ((l.args.drop 3).map (· == "tt")) body, ls)
      | "Stage" => pure (.stage (a 0) body, ls)
      | "Alloc" => pure (.alloc (a 0) body, ls)
      | _ => none

def chunks (n : Nat) (l : List Bool) : Nat → List (List Bool)
  | 0 => []
  | k + 1 => l.take n :: chunks n (l.drop n) k

/-- A `tensor.AffE` in prefix notation; `none` for a symbol without a static value. -/
def affE : Nat → List String → Option (AffE × List String)
  | 0, _ => none
  | fuel + 1, op :: ts =>
    let unary := fun (mk : AffE → Nat → AffE) => do
      let (x, ts) ← affE fuel ts
      match ts with
      | c :: ts => pure (mk x (nat c), ts)
      | [] => none
    match op, ts with
    | "dim", d :: ts => some (.dim (nat d), ts)
    | "lit", c :: ts => some (.lit (nat c), ts)
    | "add", ts => do
      let (x, ts) ← affE fuel ts
      let (y, ts) ← affE fuel ts
      pure (.add x y, ts)
    | "mul", _ => unary .mul
    | "fdiv", _ => unary .fdiv
    | "cdiv", _ => unary .cdiv
    | "mod", _ => unary .mod
    | _, _ => none
  | _, [] => none

/-- The parts of a token list that each start with `sep`. -/
def parts (sep : String) (ts : List String) : List (List String) :=
  (ts.splitBy (fun _ b => b != sep)).filterMap fun p => if p.head? = some sep then some (p.drop 1) else none

/-- The rows of every slot, if all of them are static. -/
def slotRows (ts : List String) : Option (List (List AffE)) :=
  (parts "slot" ts).mapM fun slot =>
    (parts "row" slot).mapM fun row =>
      match affE (row.length + 1) row with
      | some (e, []) => some e
      | _ => none

def wfB : AffE → Bool
  | .add a b => wfB a && wfB b
  | .mul a _ => wfB a
  | .fdiv a c | .cdiv a c | .mod a c => wfB a && decide (0 < c)
  | _ => true

/-- `Rows`: the rows are well-formed and mention only loops the slot reads. -/
def rowsB (rn : Nat) (reads : List Bool) (rows : List AffE) : Bool :=
  rows.all fun r => wfB r && (List.range (rn + 64)).all fun k => !r.mentions k || (decide (k < rn) && reads.getD k false)

/-- Runs the machine on the heap for every slot and for the output, and tells whether a run faults. -/
def heapRuns (rn ro : Nat) (t : Tree) (a : AState) (sizes : List Nat) (fuse : List Nat) (reads : List (List Bool))
    (rows : List (List AffE)) (shapes : List (List Nat)) : Bool :=
  let b : Box := sizes.map fun n => (0, n)
  let own := fuse.map fun _ => true
  let fills := fuse.map (· != 0)
  let slots := (List.range fuse.length).all fun i =>
    let g := rootG (rows.getD i []) (fun _ => 0) (fun k => (reads.getD i []).getD k false) a own fills
    let dv := rootD (rows.getD i []) (fun _ => 0) b
    if fuse.getD i 0 = 0 then
      let shape := shapes.getD i []
      let heap : Heap := fun j => if j = 0 then some ⟨prod shape, shape, some b⟩ else none
      (hreplay heap (htrace rn ro i (fun _ _ _ _ => []) t g dv b)).isSome
    else (hreplay (fun _ => none) (htrace rn ro i (fun _ _ _ _ => []) t { g with ready := false } dv b)).isSome
  let out : Heap := fun j => if j = 0 then some ⟨prod (outShape ro b), outShape ro b, some b⟩ else none
  slots && (hreplay out (otrace 0 1 (fun c => c) ro t ⟨a, own, fills⟩ b)).isSome

/-- Runs the checks on one tree and tells which of them fails. -/
def verdict (header : List String) (t : Tree) : String :=
  let ro := nat ((field "ro" header).getD 0 "0")
  let lanes := nat ((field "lanes" header).getD 0 "0")
  let sizes := (field "sizes" header).map nat
  let caps := (field "caps" header).map nat
  let dyn : List Bool := (field "dyn" header).map (· == "tt")
  let fuse := (field "fuse" header).map nat
  let rn := sizes.length
  let reads := chunks rn ((field "reads" header).map (· == "tt")) fuse.length
  let a : AState := (caps.zip dyn).map fun (p : Nat × Bool) => ⟨p.1, p.2, false, 0⟩
  let gs : List Ghost := (fuse.zip reads).map fun (p : Nat × List Bool) => ⟨p.1 = 0, fun _ => 1, fun k => p.2.getD k false⟩
  if !t.wf rn ro then "FAIL wf"
  else if !scheck lanes ro t a then "FAIL scheck"
  else if !vcheck rn t gs then "FAIL vcheck"
  else if !echeck ro t a gs then "ok, but an edge tile may read beyond a panel"
  else
    let rows := if header.contains "rows" then slotRows (field "rows" header) else none
    let shapes := (parts "slot" (field "shapes" header)).map (·.map nat)
    let rowsOf := fun i => (rows.getD []).getD i []
    if !(List.range fuse.length).all (fun i =>
        hcheck rn ro i t ⟨fuse.getD i 0 == 0, fun _ => 1, fun k => (reads.getD i []).getD k false, fun _ => 0, rowsOf i, none,
          0, a, fuse.map fun _ => true, fuse.map (· != 0)⟩)
      then "ok, but the checks of the heap machine fail"
    else match rows with
      | none => "ok"
      | some rows =>
        if !(List.range fuse.length).all (fun i => rowsB rn (reads.getD i []) (rows.getD i [])) then
          "ok, but a row is ill-formed or mentions a loop its slot does not read"
        else if dyn.all (!·) && decide (prod sizes ≤ 20000) && !heapRuns rn ro t a sizes fuse reads rows shapes then
          "ok, but a run on the heap faults"
        else if dyn.all (!·) && decide (prod sizes ≤ 20000) then "ok, ran on the heap"
        else "ok, rows"

partial def scan (seen bad : Nat) : List String → IO (Nat × Nat)
  | [] => pure (seen, bad)
  | l :: ls =>
    match (l.splitOn "schedule tree: ").drop 1 with
    | h :: _ => do
      let body := ls.takeWhile fun s => (line? s).isSome
      let rest := ls.drop body.length
      let lines := body.filterMap line?
      match build (lines.length + 1) lines with
      | some (t, []) =>
        let v := verdict (tokens h) t
        IO.println s!"{v}: {h}"
        scan (seen + 1) (if v.startsWith "ok" then bad else bad + 1) rest
      | _ =>
        IO.println s!"FAIL parse: {h}"
        scan (seen + 1) (bad + 1) rest
    | [] => scan seen bad ls

def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let mut lines := #[]
  repeat
    let l ← stdin.getLine
    if l.isEmpty then break
    lines := lines.push ((l.splitOn "\n").headD "")
  let (seen, bad) ← scan 0 0 lines.toList
  IO.println s!"{seen} trees, {bad} rejected"
  pure (if bad = 0 then 0 else 1)
