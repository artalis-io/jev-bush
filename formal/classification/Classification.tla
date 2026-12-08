--------------------- MODULE Classification ---------------------
\* Worker/loop composition over the real worker-step outcomes. Each Step takes
\* one observable outcome of jb_serving_worker_step, exported from
\* src/serving/core.c (ClassificationData: status index, session ready after
\* the step, events, reason, healthy, step fault). Dispatch is the loop's
\* readiness-gated jb_serving_dispatch. Reasons: 0 none, 5 PROVIDER, 7 REJECTED.
EXTENDS Naturals, ClassificationData
CONSTANTS Requests, RejectFailedSession, DispatchUnhealthy, IgnoreFault
VARIABLES pending, active, healthy, last, served, rejectedBefore, servedAfterReject,
          badDispatch, event
vars == <<pending,active,healthy,last,served,rejectedBefore,servedAfterReject,badDispatch,event>>
None == [status |-> 6, ready |-> 1, events |-> 1, reason |-> 0, healthy |-> 1, fault |-> 0]
\* Mutations of the composition, not of the exported table.
Effective(o) ==
  IF RejectFailedSession /\ o.status = 3 /\ o.reason = 5 /\ o.fault = 0
  THEN [o EXCEPT !.reason = 7, !.healthy = 1]
  ELSE IF IgnoreFault THEN [o EXCEPT !.healthy = 1] ELSE o
Init == /\ pending = Requests /\ active = FALSE /\ healthy = TRUE /\ last = None
        /\ served = 0 /\ rejectedBefore = FALSE /\ servedAfterReject = FALSE
        /\ badDispatch = FALSE /\ event = "Init"
Dispatch == /\ pending > 0 /\ ~active /\ (healthy \/ DispatchUnhealthy)
  /\ pending' = pending - 1 /\ active' = TRUE /\ badDispatch' = (badDispatch \/ ~healthy)
  /\ event' = "Dispatched"
  /\ UNCHANGED <<healthy,last,served,rejectedBefore,servedAfterReject>>
Step(o) == LET x == Effective(o) IN
  /\ active /\ active' = FALSE /\ last' = x /\ served' = served + 1
  /\ healthy' = (healthy /\ x.healthy = 1)
  /\ rejectedBefore' = (rejectedBefore \/ x.reason = 7)
  /\ servedAfterReject' = (servedAfterReject \/ (rejectedBefore /\ x.reason = 0))
  /\ event' = IF x.reason = 7 THEN "Rejected" ELSE IF x.reason = 5 THEN "ProviderFault"
              ELSE "Completed"
  /\ UNCHANGED <<pending,badDispatch>>
\* Nothing left to serve, or service stopped: the loop idles (no deadlock).
Idle == ~active /\ (pending = 0 \/ ~healthy) /\ UNCHANGED vars
Next == Dispatch \/ (\E o \in Outcomes: Step(o)) \/ Idle
Spec == Init /\ [][Next]_vars /\ WF_vars(Dispatch) /\ WF_vars(\E o \in Outcomes: Step(o))
TypeOK == pending \in 0..Requests /\ served \in 0..Requests /\ last.reason \in {0, 5, 7}
NoDispatchAfterFault == ~badDispatch
RejectionKeepsServing == last.reason = 7 => healthy
FaultStopsService == last.reason = 5 => ~healthy
NoRejectWithFailedSession == ~(last.reason = 7 /\ last.status = 3 /\ last.ready = 0)
SuccessOneResult == last.reason = 0 => last.events = 1
Settled == <>((pending = 0 /\ ~active) \/ ~healthy)
NoServeAfterRejectWitness == ~servedAfterReject
NoFaultWitness == healthy
NoSuccessWitness == served = 0 \/ last.reason # 0
==================================================================
