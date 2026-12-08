import AdmissionData
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000
namespace JevBushAdmission
def bit (n b : Nat) : Bool := n / b % 2 == 1
def stopped (n : Nat) : Bool := !bit n 2 || bit n 4 || bit n 32
-- Readiness ignores bit 64 (the active job is stopping): that job is BUSY.
def dispatchRule (n : Nat) : Nat :=
  if !bit n 1 || !bit n 2 || bit n 4 then 2
  else if bit n 8 || bit n 16 then 3 else if bit n 32 then 4 else 1
theorem fullDomains : dispatchDomain = List.range 128 ∧ cancelDomain = List.range 8 := by decide
theorem completeAll : (∀ s : Fin 128, (dispatch.filter (fun r => r.1 == s.val)).length = 1) ∧
  (∀ s : Fin 8, (cancel.filter (fun r => r.1 == s.val)).length = 1) := by decide
theorem dispatchPolicy : ∀ r ∈ dispatch, r.2.1 = dispatchRule r.1 := by decide
theorem queueBalance : ∀ r ∈ dispatch,
  r.2.2.1 = (if stopped r.1 || dispatchRule r.1 == 1 then 0 else 1) := by decide
theorem terminalPolicy : ∀ r ∈ dispatch, r.2.2.2 = (if stopped r.1 then 1 else 0) := by decide
theorem cancelPolicy : ∀ r ∈ cancel,
  r.2.1 = (if !bit r.1 1 || !bit r.1 2 then 2 else if bit r.1 4 then 3 else 1) ∧
  r.2.2 = (if bit r.1 1 && !bit r.1 2 && !bit r.1 4 then 1 else 0) := by decide
#print axioms fullDomains
#print axioms completeAll
#print axioms dispatchPolicy
#print axioms queueBalance
#print axioms terminalPolicy
#print axioms cancelPolicy
end JevBushAdmission
