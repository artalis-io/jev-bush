------------------------ MODULE Shutdown ------------------------
\* Models: core shutdown/unbind/destroy; HTTP stop/pump/destroy; caller-owned join.
\* Stop request is not drain application. Done is not worker exit/join.
\* Jev Bush links its provider: HTTP free is the last release (no module unload).
\* 0.5.1: draining is the coordinator's closed admission; admitted work still
\* runs until cancelling (a second stop, the drain limit or an unusable session,
\* per the C-derived Drain* tables). Expired is the cancel grace running out.
EXTENDS Naturals, FiniteSets, ShutdownData
CONSTANTS Jobs, Failures, Recover, IgnoreJoin, DeadlineFrees, ReopenAdmission, EarlyHttpFree,
          CancelOnStop, Faults, Escalations
VARIABLES stopRequested, draining, running, expired, failed, used, done, closed, drained, detached,
          bound, busy, wakeDone, pending, failures, providerClosed, exited, joined,
          coreDead, transportDead, httpDead, requests, rejected, badAdmission, event,
          second, limit, unusable, cancelling, finishedAfterStop
extra == <<second, limit, unusable, cancelling, finishedAfterStop>>
vars == <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,
          bound,busy,wakeDone,pending,failures,providerClosed,exited,joined,
          coreDead,transportDead,httpDead,requests,rejected,badAdmission,event,
          second,limit,unusable,cancelling,finishedAfterStop>>
J == 1..Jobs
Mask == (IF stopRequested THEN 1 ELSE 0) + (IF second THEN 2 ELSE 0)
        + (IF limit THEN 4 ELSE 0) + (IF unusable THEN 8 ELSE 0)
F == [j \in J |-> FALSE]
Init == /\ stopRequested = FALSE /\ draining = FALSE /\ running = TRUE
 /\ expired = FALSE /\ failed = FALSE /\ used = [j \in J |-> TRUE]
 /\ done = F /\ closed = F /\ drained = F /\ detached = F /\ bound = TRUE /\ busy = TRUE
 /\ wakeDone = FALSE /\ pending = FALSE /\ failures = 0 /\ providerClosed = FALSE
 /\ exited = FALSE /\ joined = FALSE /\ coreDead = FALSE /\ transportDead = FALSE
 /\ httpDead = FALSE /\ requests = 0 /\ rejected = FALSE /\ badAdmission = FALSE /\ event = "Init"
 /\ second = FALSE /\ limit = FALSE /\ unusable = FALSE /\ cancelling = FALSE
 /\ finishedAfterStop = FALSE
Stop == /\ ~stopRequested /\ stopRequested' = TRUE /\ event' = "StopRequested"
 /\ UNCHANGED <<draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Apply == /\ running /\ ~draining /\ DrainClose(Mask) = 1 /\ draining' = TRUE /\ event' = "DrainApplied"
 /\ UNCHANGED <<stopRequested,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Request == /\ running /\ ~coreDead /\ requests < 2 /\ requests' = requests + 1
 /\ LET mask == (IF bound THEN 1 ELSE 0) + (IF draining THEN 2 ELSE 0)
        admit == AdmitDecision(mask) = 1 \/ (ReopenAdmission /\ draining)
    IN /\ rejected' = (rejected \/ (draining /\ ~admit))
       /\ badAdmission' = (badAdmission \/ (draining /\ admit))
       /\ event' = (IF draining /\ ~admit THEN "Rejected" ELSE "Request")
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,
 bound,busy,wakeDone,pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead>> /\ UNCHANGED extra
CancelQueued(j) == /\ j > 1 /\ cancelling /\ ~done[j] /\ done' = [done EXCEPT ![j] = TRUE]
 /\ event' = "QueuedCancelled"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,closed,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
CloseFailure == /\ Recover /\ ~done[1] /\ busy /\ failures < Failures
 /\ failures' = failures + 1 /\ busy' = FALSE /\ pending' = TRUE /\ event' = "CleanupFailed"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,wakeDone,
 providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Retry == /\ Recover /\ ~done[1] /\ ~busy /\ failures > 0
 /\ busy' = TRUE /\ event' = "CleanupRetry"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Cleanup == /\ Recover /\ ~done[1] /\ busy /\ failures = Failures
 /\ done' = [done EXCEPT ![1] = TRUE] /\ event' = "CleanupDone"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,closed,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
Tail == /\ done[1] /\ busy /\ busy' = FALSE /\ event' = "WorkerTail"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Wake == /\ done[1] /\ ~busy /\ ~wakeDone /\ wakeDone' = TRUE /\ pending' = TRUE /\ event' = "LastWake"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,
 failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Ack == /\ ~coreDead /\ pending /\ pending' = FALSE /\ event' = "Ack"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Drain(j) == /\ draining /\ done[j] /\ ~drained[j] /\ drained' = [drained EXCEPT ![j] = TRUE]
 /\ event' = "ResponseDrained"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
Close(j) == /\ draining /\ ~closed[j] /\ (drained[j] \/ expired)
 /\ closed' = [closed EXCEPT ![j] = TRUE] /\ event' = "ConnectionClosed"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
Detach(j) == /\ used[j] /\ ~detached[j] /\ (closed[j] \/ (~running /\ draining))
 /\ detached' = [detached EXCEPT ![j] = TRUE] /\ event' = "Detached"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Reclaim(j) == /\ used[j] /\ detached[j] /\ (done[j] \/ (DeadlineFrees /\ expired)) /\ used' = [used EXCEPT ![j] = FALSE]
 /\ event' = "JobRetired"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,done,closed,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
Expire == /\ running /\ cancelling /\ ~expired /\ expired' = TRUE /\ event' = "Deadline"
 /\ UNCHANGED <<stopRequested,draining,running,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
ExitLoop == /\ running /\ draining /\ (expired \/ \A j \in J: ~used[j])
 /\ running' = FALSE /\ failed' = ((\E j \in J: used[j]) \/ unusable) /\ event' = "LoopExited"
 /\ UNCHANGED <<stopRequested,draining,expired,used,done,closed,drained,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,detached>> /\ UNCHANGED extra
Unbind == /\ bound /\ wakeDone
 /\ UnbindDecision((IF done[1] THEN 0 ELSE 1) + (IF busy THEN 2 ELSE 0)) = 1
 /\ bound' = FALSE /\ event' = "Unbound"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
ProviderClose == /\ ~bound /\ ~providerClosed /\ providerClosed' = TRUE /\ event' = "ProviderClosed"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
ExitWorker == /\ providerClosed /\ ~exited /\ exited' = TRUE /\ event' = "WorkerExited"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Join == /\ exited /\ ~joined /\ joined' = TRUE /\ event' = "Joined"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
Destroy == /\ ~coreDead /\ (joined \/ IgnoreJoin)
 /\ LET b == IF bound THEN 1 ELSE 0
        mask == b + (IF busy THEN 2 ELSE 0) + (IF \E j \in J: used[j] THEN 4 ELSE 0) + (IF pending THEN 8 ELSE 0)
    IN /\ CoreDecision(mask) = 1 /\ HttpDecision((IF running THEN 1 ELSE 0) + 2*b) = 1
 /\ coreDead' = TRUE /\ event' = "CoreDestroyed"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,transportDead,requests,rejected,badAdmission,httpDead>> /\ UNCHANGED extra
TransportDestroy == /\ coreDead /\ joined /\ ~transportDead /\ ~httpDead
 /\ transportDead' = TRUE /\ event' = "TransportQuiesced"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
LateClose(j) == /\ coreDead /\ ~transportDead /\ ~httpDead /\ ~closed[j]
 /\ closed' = [closed EXCEPT ![j] = TRUE] /\ event' = "LateClose"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
HttpFree == /\ coreDead /\ ~httpDead /\ (transportDead \/ EarlyHttpFree)
 /\ httpDead' = TRUE /\ event' = "HttpFreed"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,requests,rejected,badAdmission>> /\ UNCHANGED extra
SecondStop == /\ Escalations /\ running /\ stopRequested /\ ~cancelling /\ ~second /\ second' = TRUE /\ event' = "SecondStop"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,
 limit,unusable,cancelling,finishedAfterStop>>
Limit == /\ Escalations /\ running /\ draining /\ ~cancelling /\ ~limit /\ limit' = TRUE /\ event' = "DrainLimit"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,
 second,unusable,cancelling,finishedAfterStop>>
Fault == /\ Faults /\ running /\ ~unusable /\ unusable' = TRUE /\ event' = "SessionUnusable"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,
 second,limit,cancelling,finishedAfterStop>>
Escalate == /\ running /\ draining /\ ~cancelling
 /\ (DrainCancel(Mask) = 1 \/ (CancelOnStop /\ stopRequested))
 /\ cancelling' = TRUE /\ event' = "DrainCancelled"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,done,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,
 second,limit,unusable,finishedAfterStop>>
FinishQueued(j) == /\ j > 1 /\ draining /\ ~cancelling /\ DrainDispatch(Mask) = 1 /\ done[1] /\ ~done[j]
 /\ done' = [done EXCEPT ![j] = TRUE] /\ finishedAfterStop' = TRUE /\ event' = "QueuedFinished"
 /\ UNCHANGED <<stopRequested,draining,running,expired,failed,used,closed,drained,detached,bound,busy,wakeDone,
 pending,failures,providerClosed,exited,joined,coreDead,transportDead,httpDead,requests,rejected,badAdmission,
 second,limit,unusable,cancelling>>
Idle == /\ (httpDead \/ (~Recover /\ ~running)) /\ UNCHANGED vars
Next == Stop \/ SecondStop \/ Limit \/ Fault \/ Escalate \/ Apply \/ Request \/ CloseFailure \/ Retry \/ Cleanup \/ Tail \/ Wake \/ Ack \/ Expire \/ ExitLoop
 \/ Unbind \/ ProviderClose \/ ExitWorker \/ Join \/ Destroy \/ TransportDestroy \/ HttpFree \/ Idle
 \/ (\E j \in J: CancelQueued(j) \/ FinishQueued(j) \/ Drain(j) \/ Close(j) \/ Detach(j) \/ Reclaim(j) \/ LateClose(j))
Spec == Init /\ [][Next]_vars /\ WF_vars(Stop) /\ WF_vars(Apply) /\ WF_vars(Limit) /\ WF_vars(Escalate)
 /\ WF_vars(CloseFailure) /\ WF_vars(Retry) /\ WF_vars(Cleanup) /\ WF_vars(Tail) /\ WF_vars(Wake)
 /\ WF_vars(Ack) /\ WF_vars(Expire) /\ WF_vars(ExitLoop) /\ WF_vars(Unbind)
 /\ WF_vars(ProviderClose) /\ WF_vars(ExitWorker) /\ WF_vars(Join) /\ WF_vars(Destroy) /\ WF_vars(TransportDestroy) /\ WF_vars(HttpFree)
 /\ \A j \in J: WF_vars(CancelQueued(j)) /\ WF_vars(FinishQueued(j)) /\ WF_vars(Drain(j)) /\ WF_vars(Close(j)) /\ WF_vars(Detach(j)) /\ WF_vars(Reclaim(j))
NoAdmissionAfterDrain == ~badAdmission
NoContextBeforeJoin == coreDead => joined
NoLiveCoreFree == coreDead => (~bound /\ ~busy /\ ~pending /\ ~running /\ \A j \in J: ~used[j])
NoJobFreeBeforeCleanup == \A j \in J: ~used[j] => done[j] /\ detached[j]
EventuallyReleased == <>httpDead
EventuallyStoppedRetained == <> (~running /\ failed /\ ~coreDead)
NoTimeoutWitness == ~(~running /\ failed /\ ~done[1] /\ ~coreDead)
NoRetryWitness == ~(failures > 0 /\ done[1])
NoRejectWitness == ~rejected
NoHttpFreeBeforeQuiescence == httpDead => transportDead /\ joined /\ coreDead
NoLateCallbackWitness == event # "LateClose"
\* 0.5.1: the drain cancels only at its limit, on a second stop or a failure;
\* a loop left after an unusable session reports failure (jb-serve exits 1).
NoCancelBeforeLimit == cancelling => (second \/ limit \/ unusable)
UnusableFails == (~running /\ unusable) => failed
NoFinishAfterStopWitness == ~finishedAfterStop
==================================================================
