import PrefixScopeData
set_option maxRecDepth 8192
namespace JevBushPrefixScope
/- Step columns: pc own cf st cr | clears creates runs owner reason healthy foreign.
   own: 0 none, 1 the requesting principal, 2 another, 3 a prefix of it.
   owner after: 0 none, 1 the requesting principal, 2 another.
   Reasons: 0 none, 1 CANCEL, 2 DEADLINE, 5 PROVIDER, 7 REJECTED.
   Bind columns: pc fail prior | ok clears ownerReset entryCleared. -/
def stepInputs : List (List Nat) :=
  (List.range 2).flatMap fun pc => (List.range 4).flatMap fun own =>
  (List.range 4).flatMap fun cf => (List.range 4).flatMap fun st =>
  (List.range 2).map fun cr => [pc, own, cf, st, cr]
def bindInputs : List (List Nat) :=
  (List.range 2).flatMap fun pc => (List.range 2).flatMap fun fail =>
  (List.range 2).map fun prior => [pc, fail, prior]
/- The entry's owner changes exactly when prefix caching is on and the
   recorded owner is not the requesting principal. -/
def changed (r : List Nat) : Bool := r[0]! = 1 && r[1]! ≠ 1
theorem fullCoverage : step.map (List.take 5) = stepInputs ∧
    bind.map (List.take 3) = bindInputs := by decide
/- No run ever sees an entry produced for another principal. -/
theorem noForeignPrefix : ∀ r ∈ step, r[11]! = 0 := by decide
/- The worker clears before every principal change, and only then. -/
theorem clearOnChange : ∀ r ∈ step,
    r[5]! = (if changed r && r[3]! ≠ 1 then 1 else 0) := by decide
/- A failed clear is a provider fault: no request, no owner, never REJECTED. -/
theorem failedClearFault : ∀ r ∈ step, r[5]! = 1 → r[2]! ≠ 0 →
    r[6]! = 0 ∧ r[7]! = 0 ∧ r[8]! = 0 ∧ r[9]! = 5 ∧ r[10]! = 0 := by decide
/- The owner is recorded only after a successful clear; otherwise it is kept. -/
theorem ownerAfterClear : ∀ r ∈ step, r[8]! =
    (if r[5]! = 1 then (if r[2]! = 0 then 1 else 0)
     else if r[1]! = 0 then 0 else if r[1]! = 1 then 1 else 2) := by decide
/- A run needs an entry owned by its principal (or none), and no stop: the
   deadline is checked again after publication. -/
theorem runGate : ∀ r ∈ step, r[7]! = 1 →
    r[9]! = 0 ∧ r[4]! = 0 ∧ (r[0]! = 0 ∨ r[8]! = 1) ∧
    (r[3]! = 0 ∨ (r[3]! = 2 ∧ r[5]! = 0)) := by decide
/- Bind clears once with prefix caching, and a failed clear refuses the binding. -/
theorem bindClear : ∀ b ∈ bind, b[4]! = b[0]! ∧
    (b[3]! = 1 ↔ (b[0]! = 0 ∨ b[1]! = 0)) ∧
    (b[3]! = 1 → b[5]! = 1 ∧ b[6]! = b[0]!) := by decide
#print axioms fullCoverage
#print axioms noForeignPrefix
#print axioms clearOnChange
#print axioms failedClearFault
#print axioms ownerAfterClear
#print axioms runGate
#print axioms bindClear
end JevBushPrefixScope
