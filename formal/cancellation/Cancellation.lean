import CancelData
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace JevBushCancellation
-- Rows: cancel [state, flag, disposition, flag after, state after];
-- run [state, flag, busy, outcome, status, state after, library called,
--      session running after, session failed, events emitted, flag after].
-- States 0 PREPARED .. 4 FAILED; dispositions 1 ACCEPTED, 2 ALREADY, 3 TOO_LATE;
-- statuses 0 OK, 4 REQUEST, 6 INTERNAL, 7 CANCELLED, 33 INVALID_STATE.
def cancelInputs : List (List Nat) := (List.range 5).flatMap fun s => [[s, 0], [s, 1]]
def runInputs : List (List Nat) := (List.range 5).flatMap fun s => (List.range 2).flatMap fun f =>
  (List.range 2).flatMap fun b => (List.range 4).map fun o => [s, f, b, o]
theorem fullCoverage : cancelDomain = cancelInputs ∧ cancelRows.map (List.take 2) = cancelDomain ∧
    runDomain = runInputs ∧ runRows.map (List.take 4) = runDomain := by decide
-- TOO_LATE exactly when the loaded state is terminal; it changes nothing.
theorem tooLateIffTerminal : ∀ r ∈ cancelRows,
    (r[2]! = 3 ↔ r[0]! ≥ 2) ∧ (r[0]! ≥ 2 → r[3]! = r[1]! ∧ r[4]! = r[0]!) := by decide
-- Otherwise one exchange: ACCEPTED the first time, ALREADY_REQUESTED after.
theorem exchangeOnce : ∀ r ∈ cancelRows, r[0]! < 2 →
    r[2]! = (if r[1]! = 1 then 2 else 1) ∧ r[3]! = 1 ∧ r[4]! = r[0]! := by decide
-- A request runs once: any state but PREPARED is refused untouched.
theorem runOnce : ∀ r ∈ runRows, r[0]! ≠ 0 →
    r[4]! = 33 ∧ r[5]! = r[0]! ∧ r[6]! = 0 ∧ r[7]! = r[2]! ∧ r[10]! = r[1]! := by decide
-- A busy session restores PREPARED and leaves the other run's claim alone.
theorem busyRestores : ∀ r ∈ runRows, r[0]! = 0 → r[2]! = 1 →
    r[4]! = 33 ∧ r[5]! = 0 ∧ r[6]! = 0 ∧ r[7]! = 1 := by decide
-- A cancel accepted before the run starts: no decision runs.
theorem earlyCancelNoDecision : ∀ r ∈ runRows, r[0]! = 0 → r[2]! = 0 → r[1]! = 1 →
    r[6]! = 0 ∧ r[4]! = 7 ∧ r[5]! = 3 ∧ r[9]! = 0 := by decide
-- The library outcome classifies the terminal state and status.
theorem classify : ∀ r ∈ runRows, r[0]! = 0 → r[2]! = 0 → r[1]! = 0 →
    r[6]! = 1 ∧ r[5]! = [2, 3, 4, 4][r[3]!]! ∧ r[4]! = [0, 7, 4, 6][r[3]!]! := by decide
-- A run that ends CANCELLED saw the flag set (refused rows keep their input).
theorem cancelledImpliesFlag : ∀ r ∈ runRows, r[0]! = 0 → r[5]! = 3 → r[10]! = 1 := by decide
-- Every path that claimed the session releases it.
theorem runningReleased : ∀ r ∈ runRows,
    r[7]! = (if r[0]! = 0 ∧ r[2]! = 0 then 0 else r[2]!) := by decide
-- Only an inference fault poisons; a cancelled run leaves the session usable.
theorem poisonOnlyInternal : ∀ r ∈ runRows,
    r[8]! = (if r[6]! = 1 ∧ r[3]! = 3 then 1 else 0) := by decide
theorem cancelledReusable : ∀ r ∈ runRows, r[5]! = 3 → r[8]! = 0 := by decide
-- Exactly one result event, only for a run that completed.
theorem emitsOnCompletion : ∀ r ∈ runRows,
    r[9]! = (if r[0]! = 0 ∧ r[5]! = 2 then 1 else 0) := by decide
-- Forced interleavings of the real C.
theorem races :
    lateAccept = [1, 2, 0, 1, 1] ∧ doubleCancel = [2, 1, 1] ∧ earlyCancel = [1, 7, 0, 3, 0] ∧
    rerun = [0, 33, 1, 2] ∧ busy = [33, 0, 0, 1, 0] ∧ reuse = [1, 7, 1, 0, 0] ∧
    poison = [6, 2, 6, 4, 0] := by decide
-- The terminal state is stored after the session is released (completed, cancelled).
theorem terminalStoredLast : terminalLast = [0, 0] := by decide
#print axioms fullCoverage
#print axioms tooLateIffTerminal
#print axioms exchangeOnce
#print axioms runOnce
#print axioms busyRestores
#print axioms earlyCancelNoDecision
#print axioms classify
#print axioms cancelledImpliesFlag
#print axioms runningReleased
#print axioms poisonOnlyInternal
#print axioms cancelledReusable
#print axioms emitsOnCompletion
#print axioms races
#print axioms terminalStoredLast
end JevBushCancellation
