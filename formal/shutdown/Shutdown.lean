import ShutdownData
namespace JevBushShutdown
theorem fullDomains : coreDomain = List.range 16 ∧ httpDomain = List.range 4 ∧
  unbindDomain = List.range 4 ∧ admissionDomain = List.range 4 ∧
  drain_closeDomain = List.range 16 ∧ drain_dispatchDomain = List.range 16 ∧
  drain_cancelDomain = List.range 16 := by decide
theorem completeAll : (∀ s : Fin 16, (core.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (http.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (unbind.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (admission.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 16, (drain_close.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 16, (drain_dispatch.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 16, (drain_cancel.filter (fun r => r.1 == s.val)).length = 1) := by decide
theorem destroyPolicy : (∀ r ∈ core, r.2.1 = (if r.1 = 0 then 1 else 0)) ∧
  (∀ r ∈ http, r.2.1 = (if r.1 = 0 then 1 else 0)) := by decide
theorem unbindPolicy : ∀ r ∈ unbind, r.2 = (if r.1 = 0 then 1 else 0) := by decide
theorem admissionPolicy : ∀ r ∈ admission, r.2 = (if r.1 = 1 then 1 else 0) := by decide
theorem releaseMatchesDecision : (∀ r ∈ core, r.2.1 = r.2.2) ∧
  (∀ r ∈ http, r.2.1 = r.2.2) := by decide
/-- The 0.5.1 drain. Bits: 1 first stop, 2 second stop, 4 drain limit,
    8 unusable session. A stop or a failure closes admission; admitted work
    still dispatches until the drain cancels, which happens only on a second
    stop, at the limit after a stop, or on a failure. -/
theorem drainPolicy :
  (∀ r ∈ drain_close, r.2 = (if r.1 % 2 + r.1 / 2 % 2 ≥ 1 ∨ r.1 ≥ 8 then 1 else 0)) ∧
  (∀ r ∈ drain_dispatch, r.2 = (if r.1 < 8 ∧ r.1 % 2 + r.1 / 2 % 2 < 2 then 1 else 0)) ∧
  (∀ r ∈ drain_cancel, r.2 = (if r.1 ≥ 8 ∨ r.1 % 2 + r.1 / 2 % 2 = 2 ∨
      (r.1 % 2 + r.1 / 2 % 2 = 1 ∧ r.1 / 4 % 2 = 1) then 1 else 0)) := by decide
#print axioms fullDomains
#print axioms completeAll
#print axioms destroyPolicy
#print axioms unbindPolicy
#print axioms admissionPolicy
#print axioms releaseMatchesDecision
#print axioms drainPolicy
end JevBushShutdown
