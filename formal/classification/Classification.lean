import ClassificationData
set_option maxRecDepth 8192
set_option maxHeartbeats 0
namespace JevBushClassification
/- Columns: f s c e v k r | reason healthy stepFault usage serving.
   Statuses by index: 0 INVALID_ARGUMENT, 1 OUT_OF_MEMORY, 2 UNSUPPORTED,
   3 REQUEST, 4 CANCELLED, 5 INTERNAL; 6 is OK, 7 an inconsistent result. -/
/- The domain in export order: one block of 288 rows per failing call and status. -/
def blocks : List (List Nat) := [[0, 0]] ++ [1, 2, 3].flatMap fun f => (List.range 6).map fun s => [f, s]
def block (f s : Nat) : List (List Nat) :=
  (List.range 2).flatMap fun c => (List.range 3).flatMap fun e =>
  (List.range 6).flatMap fun v => (List.range 4).flatMap fun k =>
  (List.range 2).map fun r => [f, s, c, e, v, k, r]
/- The outcome specification (docs/serving-lifecycle.md, Outcomes). -/
def expected (f s c e v k r : Nat) : List Nat :=
  let created := if f = 1 then false else if f = 2 then c = 1 else c = 0
  let invalid := f ≠ 1 && c = 1
  let called := created && !invalid
  let done := f ≠ 3
  let early := called && (v = 5 || v = 1 || v = 2 || e ≠ (if done then 1 else 0) ||
    (done && (v = 3 || v = 4)))
  let status := if f = 0 || (f = 3 && called) then
      (if f = 0 && c = 1 then 0 else if called && done && (v = 5 || v = 1) then 7
       else if f = 0 then 6 else s)
    else s
  let early := early || status = 4
  let retained := created && (k = 1 || k = 2)
  let failed := created && (k = 1 || k = 3)
  let rejected := (!called && !created && !invalid && status ≤ 2) ||
    (!invalid && !failed && !retained && status = 3 && r = 1)
  let late := failed || retained || (status ≠ 6 && status ≠ 4 && !rejected)
  let reason := if early then 5 else if rejected then 7 else if late then 5 else 0
  let healthy := if early || late then 0 else 1
  [reason, healthy, if failed || retained then 1 else 0,
   if called && !early && done then 1 else 0, healthy]
/- Outputs arrive packed, in input order: reason*16 + healthy*8 + stepFault*4
   + usage*2 + serving. -/
def unpack (i : List Nat) (o : Nat) : List Nat :=
  i ++ [o / 16, o / 8 % 2, o / 4 % 2, o / 2 % 2, o % 2]
def tables : List (List (List Nat)) := (blocks.zip outputs).map fun (b, o) =>
  ((block b[0]! b[1]!).zip o).map fun (i, x) => unpack i x
theorem fullCoverage : statuses = [1, 5, 35, 4, 7, 6] ∧ blocks.length = 19 ∧
    outputs.length = 19 ∧ ∀ o ∈ outputs, o.length = 288 := by decide
theorem table : ∀ t ∈ tables, ∀ r ∈ t,
    r.drop 7 = expected r[0]! r[1]! r[2]! r[3]! r[4]! r[5]! r[6]! := by decide
/- REJECTED only before inference (prepare, or a create that returned no
   request) for invalid/out-of-memory/unsupported, or for REQUEST while the
   session is still ready and nothing was left to close. -/
theorem rejectedNarrow : ∀ t ∈ tables, ∀ r ∈ t, r[7]! = 7 →
    (r[2]! = 0 ∨ r[0]! = 1) ∧
    (((r[0]! = 1 ∨ r[0]! = 2) ∧ r[1]! ≤ 2) ∨
     (r[1]! = 3 ∧ r[6]! = 1 ∧ (r[0]! = 3 → r[5]! = 0))) := by decide
theorem noRejectWithFailedSession : ∀ t ∈ tables, ∀ r ∈ t,
    r[7]! = 7 → r[1]! = 3 → r[6]! = 1 := by decide
/- A rejection keeps the worker serving; any provider fault stops dispatch. -/
theorem providerStopsService : ∀ t ∈ tables, ∀ r ∈ t,
    (r[8]! = 0 ↔ r[7]! = 5) ∧ r[11]! = r[8]! := by decide
/- Success is exactly one result event, a consistent record and a clean close. -/
theorem exactlyOneResult : ∀ t ∈ tables, ∀ r ∈ t, (r[7]! = 0 ↔
    r[0]! = 0 ∧ r[2]! = 0 ∧ r[3]! = 1 ∧ r[4]! = 0 ∧ r[5]! = 0) := by decide
theorem stepFault : ∀ t ∈ tables, ∀ r ∈ t, r[9]! = 1 → r[7]! = 5 := by decide
#print axioms fullCoverage
#print axioms table
#print axioms rejectedNarrow
#print axioms noRejectWithFailedSession
#print axioms providerStopsService
#print axioms exactlyOneResult
#print axioms stepFault
end JevBushClassification
