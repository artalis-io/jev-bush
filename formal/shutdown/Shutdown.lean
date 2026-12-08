import ShutdownData
namespace JevBushShutdown
theorem fullDomains : coreDomain = List.range 16 ∧ httpDomain = List.range 4 ∧
  unbindDomain = List.range 4 ∧ admissionDomain = List.range 4 := by decide
theorem completeAll : (∀ s : Fin 16, (core.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (http.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (unbind.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 4, (admission.filter (fun r => r.1 == s.val)).length = 1) := by decide
theorem destroyPolicy : (∀ r ∈ core, r.2.1 = (if r.1 = 0 then 1 else 0)) ∧
  (∀ r ∈ http, r.2.1 = (if r.1 = 0 then 1 else 0)) := by decide
theorem unbindPolicy : ∀ r ∈ unbind, r.2 = (if r.1 = 0 then 1 else 0) := by decide
theorem admissionPolicy : ∀ r ∈ admission, r.2 = (if r.1 = 1 then 1 else 0) := by decide
theorem releaseMatchesDecision : (∀ r ∈ core, r.2.1 = r.2.2) ∧
  (∀ r ∈ http, r.2.1 = r.2.2) := by decide
#print axioms fullDomains
#print axioms completeAll
#print axioms destroyPolicy
#print axioms unbindPolicy
#print axioms admissionPolicy
#print axioms releaseMatchesDecision
end JevBushShutdown
