import FlowData
namespace JevBushHttpFlow
theorem fullDomains : domain = List.range 14 ∧ statuses = [0,1,2,3,4,5,99] := by decide
theorem complete : ∀ s : Fin 14, (rows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem blockedRetains : ∀ r ∈ rows, r.1 / 2 = 1 →
  r.2.1 = 1 ∧ r.2.2.1 = 0 ∧ r.2.2.2.1 = 0 := by decide
theorem fatalAborts : ∀ r ∈ rows, r.1 ≥ 4 →
  r.2.2.2.1 = 1 ∧ r.2.2.1 = 0 := by decide
theorem successFinishesOnlyTerminal : ∀ r ∈ rows, r.1 < 2 →
  r.2.1 = 0 ∧ r.2.2.2.1 = 0 ∧ r.2.2.1 = r.1 := by decide
theorem singleAttempt : ∀ r ∈ rows, r.2.2.2.2 = 1 := by decide
-- Stall index: answer bytes pending + 2 * transport bytes pending + 4 * progress.
-- A begun response is aborted exactly when bytes wait without progress; the
-- answer is finished exactly when all of it was accepted.
theorem stallCoversAnswer : stall.map (fun r => r[0]!) = List.range 8 ∧
  ∀ r ∈ stall, r.length = 3 ∧
    r[1]! = (if (r[0]! % 2 = 1 ∨ r[0]! / 2 % 2 = 1) ∧ r[0]! / 4 = 0 then 1 else 0) ∧
    r[2]! = (if r[0]! % 2 = 0 then 1 else 0) := by decide
-- Columns: begun, status, answer delivered, finishes, aborts. Nothing begins
-- before the result is terminal and native cleanup completed; a failed result
-- (close failure 503, deadline seen by emit with the result kept 504) is
-- answered with its status and no answer; only a collected answer gets 200.
theorem collectGated : collect =
  [[0,0,0,0,0,0], [1,0,0,0,0,0], [2,1,200,1,1,0], [3,1,503,0,1,0], [4,1,504,0,1,0]] := by decide
-- A response fails once: after a write error or a stall abort whose close is
-- deferred, later stall periods neither abort again nor rewrite the first cause.
theorem failOnce : fail = [[0,1,1], [1,1,1]] := by decide
#print axioms fullDomains
#print axioms complete
#print axioms blockedRetains
#print axioms fatalAborts
#print axioms successFinishesOnlyTerminal
#print axioms singleAttempt
#print axioms stallCoversAnswer
#print axioms collectGated
#print axioms failOnce
end JevBushHttpFlow
