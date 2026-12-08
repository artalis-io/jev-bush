import StartupData
namespace JevBushStartup
theorem fullCoverage : failureDomain = List.range 9 ∧ stopDomain = List.range 7 ∧
  (∀ f : Fin 9, ∀ s : Fin 7,
  (rows.filter (fun r => r.1 == f.val && r.2.1 == s.val)).length = 1) := by decide
theorem stageChain : ∀ r ∈ rows,
  r.2.2.1 = (if 1 ≤ r.1 ∧ r.1 ≤ 5 then 2^r.1-1 else 31) := by decide
theorem readinessGate : ∀ r ∈ rows,
  r.2.2.2.1 = (if r.2.1 = 0 ∧ (r.1 = 0 ∨ r.1 ≥ 7) then 1 else 0) := by decide
theorem closeOrdering : ∀ r ∈ rows,
  r.2.2.2.2.1 = (if 1 ≤ r.1 ∧ r.1 ≤ 5 ∨ r.1 = 6 ∧ r.2.1 = 0 then 0
    else if r.1 = 7 then 1 else 12) := by decide
theorem disposition : ∀ r ∈ rows,
  r.2.2.2.2.2 = (if r.1 = 0 ∨ r.1 = 6 ∧ r.2.1 ≠ 0 then 0 else 1) := by decide
#print axioms fullCoverage
#print axioms stageChain
#print axioms readinessGate
#print axioms closeOrdering
#print axioms disposition
end JevBushStartup
