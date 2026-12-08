----------------------- MODULE Handles -----------------------
\* Models: src/infer/provider.c model create/load/close, session create/close
\* and clear_cache, request create/close, and request_run's claims of the
\* request state and the session's running flag; the caller obligations of
\* include/jb_infer.h and docs/inference-abi.md.
\* One model, one session slot, request slots R. Each provider step that
\* touches a parent is its own step: a constructor's allocation, library call
\* and count increment; a close's guard, frees and count decrement; a run's
\* claim, decision, session release and terminal store (published last).
\* Calls on one handle do not overlap (the documented caller obligation),
\* except that a request may be closed once its terminal state is visible,
\* even before request_run returns (documented since 2026-12-08). OverlapModel
\* drops the obligation for the model handle; OverlapRequest lets a close
\* begin while a run of that request is in progress. session_clear_cache
\* claims the session's running flag like a run (Bug "clearcheck" is the old
\* check-only code). The guard decisions come from the real C (HandlesData,
\* generated). Native destruction cannot fail.
EXTENDS Naturals, FiniteSets, HandlesData
CONSTANTS R, LoadFails, AllocFails, Bug, OverlapModel, OverlapRequest
VARIABLES mlive, mstate, msessions, mpc, sb, slive, snative, spub, scharged, ss,
          srequests, srunning, clear, rb, rlive, rpub, rcharged, rstate, rpc, rc,
          objects, sclosed, refused, restored, stop, event
vars == <<mlive, mstate, msessions, mpc, sb, slive, snative, spub, scharged, ss,
          srequests, srunning, clear, rb, rlive, rpub, rcharged, rstate, rpc, rc,
          objects, sclosed, refused, restored, stop, event>>
model == <<mlive, mstate, msessions, mpc>>
session == <<sb, slive, snative, spub, scharged, ss, srequests, srunning, clear>>
request == <<rb, rlive, rpub, rcharged, rstate, rpc, rc>>
ledger == <<objects, sclosed, refused, restored, stop>>

\* JB_HANDLE_*: 0 CREATED, 1 READY, 2 FAILED. JB_REQUEST_*: 0 PREPARED ..
\* 4 FAILED. Session close order (the C, or the "uncharge" mutant).
CloseSteps == IF Bug = "uncharge" THEN <<"uncharge", "native", "free">>
              ELSE <<"native", "free", "uncharge">>
ModelBusy == mpc # "idle" \/ sb # "idle"
SessionBusy == ss # 0 \/ clear # "idle" \/ \E r \in R : rb[r] = "charge"
RequestBusy(r) == rpc[r] # "idle" \/ rc[r] # "idle"
ModelFree == ~ModelBusy \/ OverlapModel
Terminal == {2, 3, 4}
RequestFree(r) == ~RequestBusy(r) \/ OverlapRequest \/ rstate[r] \in Terminal
Holding == {"deciding", "returned", "stored"}

Init == /\ mlive = TRUE /\ mstate = 0 /\ msessions = 0 /\ mpc = "idle"
        /\ sb = "idle" /\ slive = FALSE /\ snative = FALSE /\ spub = FALSE
        /\ scharged = FALSE /\ ss = 0 /\ srequests = 0 /\ srunning = 0 /\ clear = "idle"
        /\ rb = [r \in R |-> "none"] /\ rlive = [r \in R |-> FALSE]
        /\ rpub = [r \in R |-> FALSE] /\ rcharged = [r \in R |-> FALSE]
        /\ rstate = [r \in R |-> 0] /\ rpc = [r \in R |-> "idle"] /\ rc = [r \in R |-> "idle"]
        /\ objects = 0 /\ sclosed = FALSE /\ refused = FALSE /\ restored = FALSE /\ stop = FALSE
        /\ event = "Init"

\* model_load: only from CREATED; a library failure leaves FAILED.
Load == /\ mlive /\ ~stop /\ ModelFree /\ mstate = 0
        /\ \E f \in (IF LoadFails THEN {0, 1} ELSE {0}) : mstate' = LoadState(mstate, f)
        /\ event' = "ModelLoaded"
        /\ UNCHANGED <<mlive, msessions, mpc>> /\ UNCHANGED session /\ UNCHANGED request
        /\ UNCHANGED ledger
\* model_close: refused while sessions are counted, else destroy.
CloseM == /\ mlive /\ mpc = "idle" /\ ModelFree
          /\ IF ModelCloseAllowed(msessions) = 1 \/ Bug = "parent"
                THEN /\ mpc' = "free" /\ event' = "ModelClose" /\ UNCHANGED refused
                ELSE /\ refused' = TRUE /\ event' = "ModelCloseRefused" /\ UNCHANGED mpc
          /\ UNCHANGED <<mlive, mstate, msessions>> /\ UNCHANGED session /\ UNCHANGED request
          /\ UNCHANGED <<objects, sclosed, restored, stop>>
MFree == /\ mpc = "free" /\ mlive' = FALSE /\ mpc' = "idle" /\ event' = "ModelFreed"
         /\ UNCHANGED <<mstate, msessions>> /\ UNCHANGED session /\ UNCHANGED request
         /\ UNCHANGED ledger
\* session_create (a model call): READY check, handle allocation, library
\* session, then the count, then publication through *out.
SCreate == /\ mlive /\ ~stop /\ ModelFree /\ sb = "idle" /\ ~slive /\ ~spub /\ ss = 0
           /\ ~scharged /\ ~sclosed
           /\ IF SessionCreateAllowed(mstate) = 0
                 THEN /\ refused' = TRUE /\ event' = "SessionCreateRefused"
                      /\ UNCHANGED <<sb, slive, objects>>
                 ELSE \/ /\ sb' = "native" /\ slive' = TRUE /\ objects' = objects + 1
                         /\ event' = "SessionAllocated" /\ UNCHANGED refused
                      \/ /\ AllocFails /\ event' = "SessionAllocationFailed"
                         /\ UNCHANGED <<sb, slive, objects, refused>>
           /\ UNCHANGED model /\ UNCHANGED <<snative, spub, scharged, ss, srequests, srunning,
                                             clear>>
           /\ UNCHANGED request /\ UNCHANGED <<sclosed, restored, stop>>
SNative == /\ sb = "native"
           /\ \/ /\ snative' = TRUE /\ sb' = "charge" /\ objects' = objects + 1
                 /\ event' = "SessionNative" /\ UNCHANGED slive
              \/ /\ AllocFails /\ sb' = "idle" /\ slive' = FALSE /\ objects' = objects - 1
                 /\ event' = "SessionNativeFailed" /\ UNCHANGED snative
           /\ UNCHANGED model
           /\ UNCHANGED <<spub, scharged, ss, srequests, srunning, clear>>
           /\ UNCHANGED request /\ UNCHANGED <<sclosed, refused, restored, stop>>
SCharge == /\ sb = "charge" /\ msessions' = msessions + 1 /\ scharged' = TRUE
           /\ spub' = TRUE /\ sb' = "idle" /\ event' = "SessionCharged"
           /\ UNCHANGED <<mlive, mstate, mpc>>
           /\ UNCHANGED <<slive, snative, ss, srequests, srunning, clear>>
           /\ UNCHANGED request /\ UNCHANGED ledger
\* session_close (a session call): refused while requests are counted.
CloseS == /\ spub /\ ~SessionBusy
          /\ IF SessionCloseAllowed(srequests) = 1 \/ Bug = "session"
                THEN /\ ss' = 1 /\ event' = "SessionClose" /\ UNCHANGED refused
                ELSE /\ refused' = TRUE /\ event' = "SessionCloseRefused" /\ UNCHANGED ss
          /\ UNCHANGED model
          /\ UNCHANGED <<sb, slive, snative, spub, scharged, srequests, srunning, clear>>
          /\ UNCHANGED request /\ UNCHANGED <<objects, sclosed, restored, stop>>
SNext == IF ss = 3 THEN 0 ELSE ss + 1
SFreeNative == /\ ss # 0 /\ CloseSteps[ss] = "native"
               /\ snative' = FALSE /\ objects' = objects - 1 /\ ss' = SNext
               /\ sclosed' = (sclosed \/ SNext = 0)
               /\ event' = "SessionNativeFreed"
               /\ UNCHANGED model
               /\ UNCHANGED <<sb, slive, spub, scharged, srequests, srunning, clear>>
               /\ UNCHANGED request /\ UNCHANGED <<refused, restored, stop>>
SFree == /\ ss # 0 /\ CloseSteps[ss] = "free"
         /\ slive' = FALSE /\ spub' = FALSE /\ objects' = objects - 1 /\ ss' = SNext
         /\ sclosed' = (sclosed \/ SNext = 0) /\ event' = "SessionFreed"
         /\ UNCHANGED model
         /\ UNCHANGED <<sb, snative, scharged, srequests, srunning, clear>>
         /\ UNCHANGED request /\ UNCHANGED <<refused, restored, stop>>
SUncharge == /\ ss # 0 /\ CloseSteps[ss] = "uncharge"
             /\ msessions' = msessions - 1 /\ scharged' = FALSE /\ ss' = SNext
             /\ sclosed' = (sclosed \/ SNext = 0) /\ event' = "SessionUncharged"
             /\ UNCHANGED <<mlive, mstate, mpc>>
             /\ UNCHANGED <<sb, slive, snative, spub, srequests, srunning, clear>>
             /\ UNCHANGED request /\ UNCHANGED <<objects, refused, restored, stop>>
\* session_clear_cache (a session call, which may overlap a run): the C
\* claims the running flag 0 -> 1, drops the prefix and releases the flag.
\* Mutant "clearcheck": the old code only read the flag.
Clear == /\ spub /\ ~stop /\ ~SessionBusy
         /\ IF ClearAllowed(srunning) = 1
               THEN /\ clear' = "drop" /\ event' = "ClearChecked" /\ UNCHANGED refused
                    /\ srunning' = (IF Bug = "clearcheck" THEN srunning ELSE 1)
               ELSE /\ refused' = TRUE /\ event' = "ClearRefused"
                    /\ UNCHANGED <<clear, srunning>>
         /\ UNCHANGED model /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srequests>>
         /\ UNCHANGED request /\ UNCHANGED <<objects, sclosed, restored, stop>>
ClearDrop == /\ clear = "drop" /\ clear' = "idle" /\ event' = "PrefixDropped"
             /\ srunning' = (IF Bug = "clearcheck" THEN srunning ELSE 0)
             /\ UNCHANGED model /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srequests>>
             /\ UNCHANGED request /\ UNCHANGED ledger
\* request_create (a session call): allocation (handle, JSON copy), count,
\* publication.
RCreate(r) == /\ spub /\ ~stop /\ ~SessionBusy /\ rb[r] = "none"
              /\ \/ /\ rb' = [rb EXCEPT ![r] = "charge"] /\ rlive' = [rlive EXCEPT ![r] = TRUE]
                    /\ objects' = objects + 1 /\ event' = "RequestAllocated"
                 \/ /\ AllocFails /\ event' = "RequestAllocationFailed"
                    /\ UNCHANGED <<rb, rlive, objects>>
              /\ UNCHANGED model /\ UNCHANGED session
              /\ UNCHANGED <<rpub, rcharged, rstate, rpc, rc>>
              /\ UNCHANGED <<sclosed, refused, restored, stop>>
RCharge(r) == /\ rb[r] = "charge"
              /\ srequests' = srequests + 1 /\ rcharged' = [rcharged EXCEPT ![r] = TRUE]
              /\ rpub' = [rpub EXCEPT ![r] = TRUE] /\ rb' = [rb EXCEPT ![r] = "live"]
              /\ rstate' = [rstate EXCEPT ![r] = 0] /\ event' = "RequestCharged"
              /\ UNCHANGED model
              /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srunning, clear>>
              /\ UNCHANGED <<rlive, rpc, rc>> /\ UNCHANGED ledger
\* request_run (a request call): claim the state, then the session.
Run(r) == /\ rpub[r] /\ ~stop /\ ~RequestBusy(r) /\ rstate[r] = 0
          /\ rstate' = [rstate EXCEPT ![r] = 1] /\ rpc' = [rpc EXCEPT ![r] = "claimed"]
          /\ event' = "RunClaimed"
          /\ UNCHANGED model /\ UNCHANGED session
          /\ UNCHANGED <<rb, rlive, rpub, rcharged, rc>> /\ UNCHANGED ledger
Acquire(r) == /\ rpc[r] = "claimed"
              /\ IF srunning = 0
                    THEN /\ srunning' = 1 /\ rpc' = [rpc EXCEPT ![r] = "deciding"]
                         /\ event' = "SessionClaimed" /\ UNCHANGED <<rstate, restored>>
                    ELSE /\ rstate' = [rstate EXCEPT ![r] = 0]
                         /\ rpc' = [rpc EXCEPT ![r] = "idle"] /\ restored' = TRUE
                         /\ event' = "SessionBusy" /\ UNCHANGED srunning
              /\ UNCHANGED model
              /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srequests, clear>>
              /\ UNCHANGED <<rb, rlive, rpub, rcharged, rc>>
              /\ UNCHANGED <<objects, sclosed, refused, stop>>
\* The decision returns; the C then releases the session and publishes the
\* terminal state last. Mutant "order": terminal store, then release.
Decided(r) == /\ rpc[r] = "deciding"
              /\ IF Bug = "order"
                    THEN /\ \E s \in Terminal : rstate' = [rstate EXCEPT ![r] = s]
                         /\ rpc' = [rpc EXCEPT ![r] = "stored"] /\ event' = "TerminalStored"
                    ELSE /\ rpc' = [rpc EXCEPT ![r] = "returned"] /\ event' = "DecisionReturned"
                         /\ UNCHANGED rstate
              /\ UNCHANGED model /\ UNCHANGED session
              /\ UNCHANGED <<rb, rlive, rpub, rcharged, rc>> /\ UNCHANGED ledger
Released(r) == /\ rpc[r] = (IF Bug = "order" THEN "stored" ELSE "returned")
               /\ srunning' = 0
               /\ rpc' = [rpc EXCEPT ![r] = IF Bug = "order" THEN "idle" ELSE "released"]
               /\ event' = "SessionReleased"
               /\ UNCHANGED model
               /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srequests, clear>>
               /\ UNCHANGED <<rb, rlive, rpub, rcharged, rstate, rc>> /\ UNCHANGED ledger
Publish(r) == /\ rpc[r] = "released"
              /\ \E s \in Terminal : rstate' = [rstate EXCEPT ![r] = s]
              /\ rpc' = [rpc EXCEPT ![r] = "idle"] /\ event' = "TerminalStored"
              /\ UNCHANGED model /\ UNCHANGED session
              /\ UNCHANGED <<rb, rlive, rpub, rcharged, rc>> /\ UNCHANGED ledger
\* request_close (a request call): refused while RUNNING.
CloseR(r) == /\ rpub[r] /\ rc[r] = "idle" /\ RequestFree(r)
             /\ IF RequestCloseAllowed(rstate[r]) = 1 \/ Bug = "running"
                   THEN /\ rc' = [rc EXCEPT ![r] = "free"] /\ event' = "RequestClose"
                        /\ UNCHANGED refused
                   ELSE /\ refused' = TRUE /\ event' = "RequestCloseRefused" /\ UNCHANGED rc
             /\ UNCHANGED model /\ UNCHANGED session
             /\ UNCHANGED <<rb, rlive, rpub, rcharged, rstate, rpc>>
             /\ UNCHANGED <<objects, sclosed, restored, stop>>
RFree(r) == /\ rc[r] = "free"
            /\ rlive' = [rlive EXCEPT ![r] = FALSE] /\ rpub' = [rpub EXCEPT ![r] = FALSE]
            /\ objects' = objects - 1 /\ rc' = [rc EXCEPT ![r] = "uncharge"] /\ event' = "RequestFreed"
            /\ UNCHANGED model /\ UNCHANGED session
            /\ UNCHANGED <<rb, rcharged, rstate, rpc>>
            /\ UNCHANGED <<sclosed, refused, restored, stop>>
RUncharge(r) == /\ rc[r] = "uncharge"
                /\ srequests' = (IF Bug = "count" THEN srequests ELSE srequests - 1)
                /\ rcharged' = [rcharged EXCEPT ![r] = FALSE] /\ rc' = [rc EXCEPT ![r] = "idle"]
                /\ rb' = [rb EXCEPT ![r] = "closed"] /\ event' = "RequestUncharged"
                /\ UNCHANGED model
                /\ UNCHANGED <<sb, slive, snative, spub, scharged, ss, srunning, clear>>
                /\ UNCHANGED <<rlive, rpub, rstate, rpc>> /\ UNCHANGED ledger
Stop == /\ ~stop /\ stop' = TRUE /\ event' = "StopRequested"
        /\ UNCHANGED model /\ UNCHANGED session /\ UNCHANGED request
        /\ UNCHANGED <<objects, sclosed, refused, restored>>

Steps == MFree \/ SNative \/ SCharge \/ SFreeNative \/ SFree \/ SUncharge \/ ClearDrop
         \/ \E r \in R : RCharge(r) \/ Acquire(r) \/ Decided(r) \/ Released(r) \/ Publish(r) \/ RFree(r)
                         \/ RUncharge(r)
Calls == Load \/ CloseM \/ SCreate \/ CloseS \/ Clear
         \/ \E r \in R : RCreate(r) \/ Run(r) \/ CloseR(r)
Next == Steps \/ Calls \/ Stop
Spec == Init /\ [][Next]_vars
Fair == /\ Spec /\ WF_vars(MFree) /\ WF_vars(SNative) /\ WF_vars(SCharge)
        /\ WF_vars(SFreeNative) /\ WF_vars(SFree) /\ WF_vars(SUncharge) /\ WF_vars(ClearDrop)
        /\ WF_vars(CloseM) /\ WF_vars(CloseS)
        /\ \A r \in R : /\ WF_vars(RCharge(r)) /\ WF_vars(Acquire(r)) /\ WF_vars(Decided(r))
                        /\ WF_vars(Released(r)) /\ WF_vars(Publish(r)) /\ WF_vars(RFree(r)) /\ WF_vars(RUncharge(r))
                        /\ WF_vars(CloseR(r))

TypeOK == /\ mlive \in BOOLEAN /\ mstate \in 0..2 /\ msessions \in 0..1
          /\ mpc \in {"idle", "free"} /\ sb \in {"idle", "native", "charge"}
          /\ ss \in 0..3 /\ srequests \in Nat /\ srunning \in 0..1
          /\ clear \in {"idle", "drop"}
          /\ rb \in [R -> {"none", "charge", "live", "closed"}]
          /\ rstate \in [R -> 0..4] /\ rpc \in [R -> {"idle", "claimed", "deciding", "returned", "released", "stored"}]
          /\ rc \in [R -> {"idle", "free", "uncharge"}]
\* A session, and every step of its constructor and close, needs its model.
SessionParent == (slive \/ sb # "idle" \/ ss # 0) => mlive
\* A request, and every step of its constructor and close, needs its session.
RequestParent == \A r \in R : (rlive[r] \/ rb[r] = "charge" \/ rc[r] # "idle") => slive
\* The counts are exactly the counted live children.
ChildConservation == /\ msessions = (IF scharged THEN 1 ELSE 0)
                     /\ srequests = Cardinality({r \in R : rcharged[r]})
\* A handle the caller holds is complete, except while its own close runs.
PublishedLive == (spub /\ ss = 0 => slive /\ snative) /\ \A r \in R : rpub[r] => rlive[r]
\* A run touches its request and session until it publishes the terminal
\* state, even when the caller closes the request as soon as it sees it.
RunLive == \A r \in R : rpc[r] # "idle" => rlive[r] /\ slive /\ mlive
\* The close guard alone protects the decision itself.
DecisionLive == \A r \in R : rpc[r] = "deciding" => rlive[r] /\ slive /\ mlive
OneRunPerSession == Cardinality({r \in R : rpc[r] \in Holding}) <= 1
PrefixExclusive == ~(clear = "drop" /\ \E r \in R : rpc[r] = "deciding")
\* The terminal state is published last: once visible, the run is done.
TerminalLast == \A r \in R : rstate[r] \in Terminal => rpc[r] = "idle"
\* Net allocations (handles, library sessions) are exactly the live objects.
AllocationBalance == objects = (IF slive THEN 1 ELSE 0) + (IF snative THEN 1 ELSE 0)
                               + Cardinality({r \in R : rlive[r]})
Progress == stop ~> ~mlive

\* Witnesses: each must be violated, i.e. the state is reachable.
SeenRun == \A r \in R : rpc[r] # "deciding"
SeenRefusal == ~refused
SeenBusyRestore == ~restored
SeenLoadFailed == ~(mstate = 2 /\ ~mlive)
\* clear_cache refused because a run holds the session.
SeenClearRefused == ~(event = "ClearRefused")
==============================================================
