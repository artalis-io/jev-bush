import HandlesData
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace JevBushHandles
-- Statuses: 0 OK, 3 MODEL, 5 OUT_OF_MEMORY, 33 INVALID_STATE, 34 NOT_READY.
-- Handle states 0 CREATED, 1 READY, 2 FAILED; request states 0 PREPARED .. 4 FAILED.
theorem fullCoverage :
    modelCloseDomain = (List.range 3).map (fun n => [n]) ∧
    modelLoadDomain = (List.range 3).flatMap (fun s => [[s, 0], [s, 1]]) ∧
    sessionCreateDomain = (List.range 3).flatMap (fun s => [[s, 0], [s, 1], [s, 2]]) ∧
    sessionCloseDomain = (List.range 3).flatMap (fun n => [[n, 0], [n, 1]]) ∧
    clearCacheDomain = [[0], [1]] ∧ sessionInfoDomain = [[0], [1]] ∧
    requestCreateDomain = [[0], [1], [2]] ∧ requestCloseDomain = (List.range 5).map (fun s => [s]) ∧
    modelClose.map (List.take 1) = modelCloseDomain ∧
    modelLoad.map (List.take 2) = modelLoadDomain ∧
    sessionCreate.map (List.take 2) = sessionCreateDomain ∧
    sessionClose.map (List.take 2) = sessionCloseDomain ∧
    clearCache.map (List.take 1) = clearCacheDomain ∧
    sessionInfo.map (List.take 1) = sessionInfoDomain ∧
    requestCreate.map (List.take 1) = requestCreateDomain ∧
    requestClose.map (List.take 1) = requestCloseDomain := by decide
-- model_close is refused, keeping the handle, while sessions are counted.
theorem modelClose_guard : ∀ r ∈ modelClose,
    r[1]! = (if r[0]! = 0 then 0 else 33) ∧ r[2]! = (if r[0]! = 0 then 0 else 1) := by decide
-- model_load runs once, from CREATED; a library failure leaves FAILED.
theorem modelLoad_once : ∀ r ∈ modelLoad,
    r[2]! = (if r[0]! ≠ 0 then 33 else if r[1]! = 1 then 3 else 0) ∧
    r[3]! = (if r[0]! ≠ 0 then r[0]! else if r[1]! = 1 then 2 else 1) := by decide
-- session_create needs a READY model; it counts exactly the session it
-- publishes, and a failure releases everything it allocated.
theorem sessionCreate_conserves : ∀ r ∈ sessionCreate,
    r[2]! = (if r[0]! ≠ 1 then 34 else if r[1]! = 0 then 0 else 5) ∧
    r[3]! = (if r[0]! = 1 ∧ r[1]! = 0 then 1 else 0) ∧ r[4]! = r[3]! ∧ r[5]! = 2 * r[3]! := by decide
-- session_close is refused while requests are counted, whatever the running
-- flag; a close releases the handle and library session and the model count.
theorem sessionClose_guard : ∀ r ∈ sessionClose,
    r[2]! = (if r[0]! = 0 then 0 else 33) ∧ r[3]! = (if r[0]! = 0 then 0 else 1) ∧
    r[4]! = r[3]! ∧ r[5]! = 2 * (1 - r[3]!) := by decide
-- request_create counts exactly the request it publishes.
theorem requestCreate_conserves : ∀ r ∈ requestCreate,
    r[1]! = (if r[0]! = 0 then 0 else 5) ∧ r[2]! = (if r[0]! = 0 then 1 else 0) ∧
    r[3]! = r[2]! ∧ r[4]! = 2 * r[2]! := by decide
-- request_close is refused only while RUNNING; otherwise it releases the
-- handle and its JSON copy and the session count.
theorem requestClose_guard : ∀ r ∈ requestClose,
    r[1]! = (if r[0]! = 1 then 33 else 0) ∧ r[2]! = (if r[0]! = 1 then 1 else 0) ∧
    r[3]! = r[2]! ∧ r[4]! = 2 * (1 - r[2]!) := by decide
-- session_clear_cache claims the running flag: refused while it is held,
-- otherwise it drops the prefix and releases the flag.
theorem clearCache_claim : ∀ r ∈ clearCache,
    r[1]! = (if r[0]! = 1 then 33 else 0) ∧ r[2]! = 1 - r[0]! ∧ r[3]! = r[0]! := by decide
theorem sessionInfo_poison : ∀ r ∈ sessionInfo, r[1]! = (if r[0]! = 1 then 2 else 1) := by decide
-- Interleavings of the real C: closes and a second run refused during a
-- decision; model close refused while a session close is releasing; a close
-- at the run's session release refused (the terminal state comes last); a run
-- starting during clear_cache's prefix drop refused.
theorem windows :
    composition = [33, 33, 33, 0, 33, 0, 0, 1, 1, 0] ∧ unchargeRace = [33, 0, 1] ∧
    epilogueClose = [33, 0, 1] ∧ clearRace = [0, 33, 0, 0] := by decide
#print axioms fullCoverage
#print axioms modelClose_guard
#print axioms modelLoad_once
#print axioms sessionCreate_conserves
#print axioms sessionClose_guard
#print axioms requestCreate_conserves
#print axioms requestClose_guard
#print axioms clearCache_claim
#print axioms sessionInfo_poison
#print axioms windows
end JevBushHandles
