------------------------ MODULE Cancellation ------------------------
\* Models: src/infer/provider.c jb_infer_request_run and jb_infer_request_cancel;
\* include/jb_infer.h request states and cancel dispositions; the cancellation
\* contract in docs/inference-abi.md.
\* One request on one session. Callers cancel it from other threads; if Holder,
\* another request of the session is running when this one starts. Every atomic
\* access of the C is its own step: the run's state CAS, its session claim, the
\* flag pre-check, the flag check before every layer, the native return, the
\* terminal store and the session release; a cancel's state load and its flag
\* exchange. The run releases the session before it publishes the terminal
\* state. All are sequentially consistent atomics in the C, so interleaving
\* these steps is exact. There is no seal: a cancel whose load saw a live state
\* may exchange the flag after the decision finished, so ACCEPTED means
\* "requested" and the outcome is the terminal state. Request and session close
\* are the handles scope; callers coordinate pointer lifetime.
\* The guard decisions come from the real C (CancelData, generated).
EXTENDS Naturals, FiniteSets, CancelData
CONSTANTS Callers, Layers, Reruns, Holder, Bug
VARIABLES state, flag, running, holder, poisoned, pc, native, layer, decisions,
          reruns, restored, cpc, seen, fseen, reply, early, event
vars == <<state, flag, running, holder, poisoned, pc, native, layer, decisions,
          reruns, restored, cpc, seen, fseen, reply, early, event>>

\* JB_REQUEST_*: 0 PREPARED, 1 RUNNING, 2 COMPLETED, 3 CANCELLED, 4 FAILED.
\* JB_CANCEL_*: 1 ACCEPTED, 2 ALREADY_REQUESTED, 3 TOO_LATE; 0 no reply yet.
Terminal == {2, 3, 4}
Holding == {"acquired", "layer", "returned", "stored"}
Outcome(n) == CASE n = "ok" -> 0 [] n = "cancelled" -> 1 [] n = "request" -> 2
                [] n = "internal" -> 3 [] OTHER -> 0
runner == <<state, flag, running, holder, poisoned, pc, native, layer, decisions,
            reruns, restored>>
cancels == <<cpc, seen, fseen, reply, early>>

Init == /\ state = 0 /\ flag = 0 /\ running = (IF Holder THEN 1 ELSE 0)
        /\ holder = Holder /\ poisoned = FALSE /\ pc = "idle" /\ native = "none"
        /\ layer = 0 /\ decisions = 0 /\ reruns = 0 /\ restored = FALSE
        /\ cpc = [c \in Callers |-> "read"] /\ seen = [c \in Callers |-> 0]
        /\ fseen = [c \in Callers |-> 0] /\ reply = [c \in Callers |-> 0]
        /\ early = FALSE /\ event = "Init"

\* request_run: CAS PREPARED -> RUNNING, else INVALID_STATE (a request runs
\* once). The caller may call again after a terminal return (Reruns).
Claim == /\ pc = "idle" /\ (state = 0 \/ reruns < Reruns)
         /\ reruns' = (IF state = 0 THEN reruns ELSE reruns + 1)
         /\ IF Claims(state) = 1 \/ Bug = "runonce"
               THEN /\ state' = 1 /\ pc' = "claimed" /\ event' = "Claim"
               ELSE /\ event' = "ClaimRefused" /\ UNCHANGED <<state, pc>>
         /\ UNCHANGED <<flag, running, holder, poisoned, native, layer, decisions, restored>>
         /\ UNCHANGED cancels
\* CAS session running 0 -> 1, else store PREPARED back and return INVALID_STATE.
Acquire == /\ pc = "claimed"
           /\ IF Acquires(running) = 1 \/ Bug = "exclusive"
                 THEN /\ running' = 1 /\ pc' = "acquired" /\ event' = "Acquire"
                      /\ UNCHANGED <<state, restored>>
                 ELSE /\ state' = 0 /\ pc' = "idle" /\ restored' = TRUE
                      /\ event' = "SessionBusy" /\ UNCHANGED running
           /\ UNCHANGED <<flag, holder, poisoned, native, layer, decisions, reruns>>
           /\ UNCHANGED cancels
\* A set flag skips the library call entirely.
PreCheck == /\ pc = "acquired"
            /\ IF Decides(flag) = 1 \/ Bug = "precheck"
                  THEN /\ decisions' = decisions + 1 /\ layer' = 0 /\ pc' = "layer"
                       /\ event' = "DecisionStarted" /\ UNCHANGED native
                  ELSE /\ native' = "cancelled" /\ pc' = "returned"
                       /\ event' = "PreCheckCancelled" /\ UNCHANGED <<decisions, layer>>
            /\ UNCHANGED <<state, flag, running, holder, poisoned, reruns, restored>>
            /\ UNCHANGED cancels
\* The engine reads the flag before every transformer layer.
LayerCheck == /\ pc = "layer" /\ layer < Layers
              /\ IF flag = 1
                    THEN /\ native' = "cancelled" /\ pc' = "returned"
                         /\ event' = "LayerCancelled" /\ UNCHANGED layer
                    ELSE /\ layer' = layer + 1 /\ event' = "LayerChecked"
                         /\ UNCHANGED <<native, pc>>
              /\ UNCHANGED <<state, flag, running, holder, poisoned, decisions, reruns,
                             restored>>
              /\ UNCHANGED cancels
\* After the last layer no check remains: the decision completes.
Complete == /\ pc = "layer" /\ layer = Layers
            /\ native' = "ok" /\ pc' = "returned" /\ event' = "DecisionComplete"
            /\ UNCHANGED <<state, flag, running, holder, poisoned, layer, decisions, reruns,
                           restored>>
            /\ UNCHANGED cancels
\* A request error is found before inference and leaves the session usable.
Reject == /\ pc = "layer" /\ layer = 0
          /\ native' = "request" /\ pc' = "returned" /\ event' = "RequestRejected"
          /\ poisoned' = (poisoned \/ Poisons(Outcome("request")) = 1)
          /\ UNCHANGED <<state, flag, running, holder, layer, decisions, reruns, restored>>
          /\ UNCHANGED cancels
\* An inference failure poisons the session.
Fault == /\ pc = "layer" /\ layer > 0
         /\ native' = "internal" /\ pc' = "returned" /\ event' = "InferenceFault"
         /\ poisoned' = (poisoned \/ Poisons(Outcome("internal")) = 1)
         /\ UNCHANGED <<state, flag, running, holder, layer, decisions, reruns, restored>>
         /\ UNCHANGED cancels
\* The C releases the session, then publishes the terminal state last, so a
\* caller that observes it may close the request. Mutant "order": the old
\* order, terminal store first.
Classified == IF Bug = "classify" /\ native # "ok" THEN 3 ELSE Classify(Outcome(native))
Store == /\ IF Bug = "order" THEN pc = "returned" ELSE pc = "released"
         /\ state' = Classified
         /\ pc' = (IF Bug = "order" THEN "stored" ELSE "idle")
         /\ native' = (IF Bug = "order" THEN native ELSE "none")
         /\ event' = "TerminalStored"
         /\ UNCHANGED <<flag, running, holder, poisoned, layer, decisions, reruns, restored>>
         /\ UNCHANGED cancels
Release == /\ IF Bug = "order" THEN pc = "stored" ELSE pc = "returned"
           /\ running' = (IF Bug = "release" /\ native # "ok" THEN running ELSE 0)
           /\ pc' = (IF Bug = "order" THEN "idle" ELSE "released")
           /\ native' = (IF Bug = "order" THEN "none" ELSE native)
           /\ event' = "SessionReleased"
           /\ UNCHANGED <<state, flag, holder, poisoned, layer, decisions, reruns, restored>>
           /\ UNCHANGED cancels
\* The other request's run ends and releases the session.
HolderDone == /\ holder /\ holder' = FALSE /\ running' = 0 /\ event' = "HolderReleased"
              /\ UNCHANGED <<state, flag, poisoned, pc, native, layer, decisions, reruns,
                             restored>>
              /\ UNCHANGED cancels

\* request_cancel: load the state; TOO_LATE once terminal, otherwise exchange
\* the flag. Accepting before the run's pre-check means no decision runs.
Early(d) == early \/ (d = 1 /\ (state = 0 \/ pc \in {"claimed", "acquired"}))
CRead(c) == /\ cpc[c] = "read"
            /\ seen' = [seen EXCEPT ![c] = state]
            /\ cpc' = [cpc EXCEPT ![c] = IF Bug = "exchange" THEN "load" ELSE "write"]
            /\ event' = "CancelLoad"
            /\ UNCHANGED <<fseen, reply, early>> /\ UNCHANGED runner
CWrite(c) == /\ cpc[c] = "write"
             /\ LET s == IF Bug = "late" /\ seen[c] = 1 THEN 2 ELSE seen[c]
                    d == Disposition(s, flag)
                IN /\ reply' = [reply EXCEPT ![c] = d]
                   /\ flag' = FlagAfter(s, flag)
                   /\ early' = Early(d)
                   /\ event' = (IF d = 3 THEN "CancelTooLate" ELSE "CancelExchange")
             /\ cpc' = [cpc EXCEPT ![c] = "done"]
             /\ UNCHANGED <<seen, fseen>>
             /\ UNCHANGED <<state, running, holder, poisoned, pc, native, layer, decisions,
                            reruns, restored>>
\* Mutant "exchange": the flag is loaded, then stored.
CLoad(c) == /\ cpc[c] = "load"
            /\ IF Disposition(seen[c], flag) = 3
                  THEN /\ reply' = [reply EXCEPT ![c] = 3] /\ cpc' = [cpc EXCEPT ![c] = "done"]
                       /\ event' = "CancelTooLate" /\ UNCHANGED fseen
                  ELSE /\ fseen' = [fseen EXCEPT ![c] = flag]
                       /\ cpc' = [cpc EXCEPT ![c] = "store"] /\ event' = "CancelFlagLoad"
                       /\ UNCHANGED reply
            /\ UNCHANGED <<seen, early>> /\ UNCHANGED runner
CStore(c) == /\ cpc[c] = "store"
             /\ LET d == IF fseen[c] = 1 THEN 2 ELSE 1
                IN /\ reply' = [reply EXCEPT ![c] = d] /\ early' = Early(d)
             /\ flag' = 1 /\ cpc' = [cpc EXCEPT ![c] = "done"] /\ event' = "CancelFlagStore"
             /\ UNCHANGED <<seen, fseen>>
             /\ UNCHANGED <<state, running, holder, poisoned, pc, native, layer, decisions,
                            reruns, restored>>
Cancel(c) == CRead(c) \/ CWrite(c) \/ CLoad(c) \/ CStore(c)

Runner == Claim \/ Acquire \/ PreCheck \/ LayerCheck \/ Complete \/ Reject \/ Fault
          \/ Store \/ Release
Done == /\ state \in Terminal /\ pc = "idle" /\ reruns = Reruns /\ ~holder
        /\ \A c \in Callers : cpc[c] = "done"
Next == Runner \/ HolderDone \/ (\E c \in Callers : Cancel(c)) \/ (Done /\ UNCHANGED vars)
Spec == /\ Init /\ [][Next]_vars /\ WF_vars(Runner) /\ WF_vars(HolderDone)
        /\ \A c \in Callers : WF_vars(Cancel(c))

TypeOK == /\ state \in 0..4 /\ flag \in 0..1 /\ running \in 0..1
          /\ holder \in BOOLEAN /\ poisoned \in BOOLEAN
          /\ pc \in {"idle", "claimed", "acquired", "layer", "returned", "released", "stored"}
          /\ native \in {"none", "ok", "cancelled", "request", "internal"}
          /\ layer \in 0..Layers /\ decisions \in Nat /\ reruns \in 0..Reruns
          /\ restored \in BOOLEAN /\ early \in BOOLEAN
          /\ cpc \in [Callers -> {"read", "write", "load", "store", "done"}]
          /\ seen \in [Callers -> 0..4] /\ fseen \in [Callers -> 0..1]
          /\ reply \in [Callers -> 0..3]
\* JB_REQUEST_CANCELLED only after a cancel set the flag.
CancelledImpliesFlag == state = 3 => flag = 1
\* TOO_LATE only once the request is terminal (terminal states are stable).
TooLateOnlyAfterTerminal == \A c \in Callers : reply[c] = 3 => state \in Terminal
\* The flag is set at most once: at most one ACCEPTED.
AtMostOneAccepted == Cardinality({c \in Callers : reply[c] = 1}) <= 1
\* A cancel accepted before the run's pre-check means no decision runs.
EarlyCancelNoDecision == early => decisions = 0
RunOnce == decisions <= 1
\* Every path that claimed the session releases it.
RunningReleased == (pc = "idle" /\ ~holder) => running = 0
\* A cancelled run leaves the session usable; only inference faults poison it.
CancelledReusable == state = 3 => ~poisoned
OneRunPerSession == ~(holder /\ pc \in Holding)
\* Terminal state published last: once it is visible the run is done with the
\* request and the session.
TerminalLast == state \in Terminal => pc = "idle"
TerminalStable == [][(state \in Terminal) => state' = state]_vars
FlagMonotone == [][flag = 1 => flag' = 1]_vars
EventuallyDone == <>Done

\* Witnesses: each must be violated, i.e. the outcome is reachable.
NoAcceptedCompleted == ~(Done /\ state = 2 /\ \E c \in Callers : reply[c] = 1)
NoAcceptedCancelled == ~(Done /\ state = 3 /\ decisions = 1 /\ \E c \in Callers : reply[c] = 1)
NoAcceptedFailed == ~(Done /\ state = 4 /\ \E c \in Callers : reply[c] = 1)
NoEarlyCancel == ~(Done /\ early /\ state = 3)
NoTooLate == ~(Done /\ \E c \in Callers : reply[c] = 3)
NoAlreadyRequested == ~(Done /\ \E c \in Callers : reply[c] = 2)
NoBusyRestore == ~(Done /\ restored /\ state = 2)
=====================================================================
