import NotifyData
namespace JevBushNotification
def needsWork (s : Nat) : Bool :=
  s % 2 == 1 && ((s / 2 % 2 == 1 &&
    (s / 4 % 2 == 0 || (s / 16 % 2 == 0 && s / 8 % 2 == 1))) || s / 32 % 2 == 1)
theorem fullDomain : domain = List.range 64 := by decide
theorem complete : ∀ s : Fin 64, (rows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem decisionRule : ∀ r ∈ rows, r.2 = (if needsWork r.1 then 1 else 0) := by decide
theorem unusedNeverReady : ∀ r ∈ rows, r.1 % 2 = 0 → r.2 = 0 := by decide
theorem cleanupCompletionVisible : (rows.filter (fun r => r.1 == 15)) = [(15, 1)] := by decide
theorem clearAcquiresPublication : clearAcquires = true := by decide
#print axioms fullDomain
#print axioms complete
#print axioms decisionRule
#print axioms unusedNeverReady
#print axioms cleanupCompletionVisible
#print axioms clearAcquiresPublication
end JevBushNotification
