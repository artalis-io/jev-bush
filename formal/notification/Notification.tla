------------------------ MODULE Notification ------------------------
\* Models: core.c ifn_serving_wake, ack, emit, worker_finish and result_get.
\* One serialized loop and one worker. Pending RMW modification order is explicit.
\* Scan may see historical publications unless the clear acquired their wake RMW.
EXTENDS Naturals, NotifyData
CONSTANTS Kind, Publications, MissingAcquire, DropCleanup, NotifyFails
VARIABLES published, wakeVersion, pending, hint, healthy, worker,
          loop, acquired, seen, decision, event
vars == <<published,wakeVersion,pending,hint,healthy,worker,loop,acquired,seen,decision,event>>
Init == /\ published = 0 /\ wakeVersion = 0 /\ pending = TRUE /\ hint = TRUE
        /\ healthy = TRUE /\ worker = "publish" /\ loop = "idle"
        /\ acquired = 0 /\ seen = 0 /\ decision = FALSE /\ event = "Init"
Publish == /\ worker = "publish" /\ published < Publications
           /\ published' = published + 1 /\ worker' = "wake" /\ event' = "Publish"
           /\ UNCHANGED <<wakeVersion,pending,hint,healthy,loop,acquired,seen,decision>>
Wake == /\ worker = "wake" /\ wakeVersion' = published /\ pending' = TRUE
        /\ worker' = (IF published = Publications THEN "finished" ELSE "publish")
        /\ hint' = (hint \/ (~pending /\ ~NotifyFails))
        /\ healthy' = (healthy /\ ~(~pending /\ NotifyFails))
        /\ event' = (IF pending THEN "WakeCoalesced" ELSE IF NotifyFails THEN "NotifyFailure" ELSE "WakeDelivered")
        /\ UNCHANGED <<published,loop,acquired,seen,decision>>
Begin == /\ loop = "idle" /\ hint /\ hint' = FALSE /\ loop' = "clear" /\ event' = "Begin"
         /\ UNCHANGED <<published,wakeVersion,pending,healthy,worker,acquired,seen,decision>>
Clear == /\ loop = "clear" /\ pending' = FALSE /\ loop' = "scan"
         /\ acquired' = (IF ClearAcquires /\ ~MissingAcquire THEN wakeVersion ELSE 0)
         /\ event' = "Clear"
         /\ UNCHANGED <<published,wakeVersion,hint,healthy,worker,seen,decision>>
Guard(v) == IF Kind = "output" THEN AckDecision(1 + (IF v > 0 THEN 32 ELSE 0)) = 1
            ELSE IF Kind = "terminal" THEN AckDecision(1 + (IF v > 0 THEN 2 ELSE 0)) = 1
            ELSE ~DropCleanup /\ AckDecision(7 + (IF v > 0 THEN 8 ELSE 0)) = 1
Scan == /\ loop = "scan" /\ \E v \in acquired..published:
             /\ seen' = v /\ decision' = Guard(v) /\ loop' = "return"
             /\ event' = (IF Guard(v) THEN "ScanWork" ELSE "ScanEmpty")
        /\ UNCHANGED <<published,wakeVersion,pending,hint,healthy,worker,acquired>>
Return == /\ loop = "return" /\ loop' = "finished"
          /\ pending' = (pending \/ decision) /\ event' = "Return"
          /\ UNCHANGED <<published,wakeVersion,hint,healthy,worker,acquired,seen,decision>>
Idle == /\ loop = "finished" /\ worker = "finished" /\ UNCHANGED vars
Next == Publish \/ Wake \/ Begin \/ Clear \/ Scan \/ Return \/ Idle
Spec == Init /\ [][Next]_vars /\ WF_vars(Publish) /\ WF_vars(Wake)
        /\ WF_vars(Begin) /\ WF_vars(Clear) /\ WF_vars(Scan) /\ WF_vars(Return)
NoLostWake == ~(loop = "finished" /\ worker = "finished" /\ published > 0 /\ healthy /\ ~decision /\ ~hint)
FailureVisible == event = "NotifyFailure" => ~healthy
EventuallySettled == <>(loop = "finished" /\ worker = "finished")
NoCoalescedWitness == ~(loop = "finished" /\ decision /\ ~hint /\ published = Publications)
NoAfterClearWitness == ~(loop = "finished" /\ worker = "finished" /\ ~decision /\ hint)
NoFailureWitness == healthy
==================================================================
