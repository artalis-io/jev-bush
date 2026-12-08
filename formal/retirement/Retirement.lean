import RetireData
namespace JevBushRetirement
theorem fullDomains : retirementDomain = [0,1,2,3,4,5,6,7] ∧
  lookupDomain = [0,1,2,3] := by decide
-- Independent domains: used/detached/done; used/generation-match.
theorem completeRetirement : ∀ s : Fin 8,
  (retirement.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem completeLookup : ∀ s : Fin 4,
  (lookup.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem releaseOnlyAfterCleanup : ∀ row ∈ retirement,
  row.2.1 = (if row.1 = 7 then 1 else 0) := by decide
theorem matchingReleases : ∀ row ∈ retirement, row.2.1 = row.2.2 := by decide
theorem staleRejected : ∀ row ∈ lookup,
  row.2 = (if row.1 = 3 then 1 else 0) := by decide
#print axioms fullDomains
#print axioms completeRetirement
#print axioms completeLookup
#print axioms releaseOnlyAfterCleanup
#print axioms matchingReleases
#print axioms staleRejected
end JevBushRetirement
