----------------------- MODULE Admission -----------------------
\* Models: src/serving/core.c submit/cancel/tick/dispatch/worker_step.
\* Loop operations are serialized. Scan and claim admit clock/worker interleaving,
\* not a second loop writer. Native calls are returning public-ABI abstractions.
EXTENDS Naturals, Integers, FiniteSets, AdmissionData
CONSTANTS Requests, Slots, QueueCap, PrincipalCap, PrincipalGroups, BugExpiry, BugCount, BugStale, BugAdmission
VARIABLES phase, slot, terminal, done, stopped, blocked, created, ran, next, q, active, busy, work, goCreate, goRun, scan, scannedAt, now, drain, releases, staleSeen, staleTouched, badExpiry, rejected, badAdmission, event
vars == <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission,event>>
J == 1..Requests
S == 1..Slots
Q == {j \in J : phase[j] = 1}
R == {j \in J : phase[j] \in {1,2,3}}
P(j) == 1 + ((j-1) % PrincipalGroups)
Charge(p) == Cardinality({j \in R : P(j) = p})
Free == S \ {slot[j] : j \in R}
Mask == 1 + (IF drain THEN 4 ELSE 0) + 2 + (IF active # 0 THEN 8 ELSE 0) + (IF busy THEN 16 ELSE 0) + (IF active # 0 /\ active \in stopped THEN 64 ELSE 0)
CanClaim == DispatchDecision(Mask) = 1 /\ Q # {}
\* jb_serving_ready, read from the exported dispatch table: NOT_READY (2) for
\* this bound, healthy mask exactly when the core is not ready. submit and
\* dispatch share the gate; busy and expiry bits never make it NOT_READY.
Ready == DispatchDecision(1 + (IF drain THEN 4 ELSE 0) + 2 + (IF active # 0 THEN 8 ELSE 0) + (IF active # 0 /\ active \in stopped THEN 64 ELSE 0)) # 2
Init == phase = [j \in J |-> 0] /\ slot = [j \in J |-> 0] /\ terminal = [j \in J |-> FALSE] /\ done = [j \in J |-> FALSE] /\ stopped = {} /\ blocked = {} /\ created = {} /\ ran = {} /\ next = 0 /\ q = 0 /\ active = 0 /\ busy = FALSE /\ work = "idle" /\ goCreate = FALSE /\ goRun = FALSE /\ scan = FALSE /\ scannedAt = 0 /\ now = 0 /\ drain = FALSE /\ releases = [j \in J |-> 0] /\ staleSeen = FALSE /\ staleTouched = FALSE /\ badExpiry = FALSE /\ rejected = FALSE /\ badAdmission = FALSE /\ event = "Init"
Admit == /\ ~scan /\ (Ready \/ BugAdmission) /\ now = 0 /\ next < Requests /\ q < QueueCap /\ Free # {} /\ Charge(P(next+1)) < PrincipalCap
 /\ phase' = ([phase EXCEPT ![next+1] = 1])
 /\ slot' = ([slot EXCEPT ![next+1] = CHOOSE a \in Free : TRUE])
 /\ next' = (next+1)
 /\ q' = (q+1)
 /\ badAdmission' = (badAdmission \/ drain)
 /\ event' = ("Admitted")
 /\ UNCHANGED <<terminal,done,stopped,blocked,created,ran,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected>>
Clock == /\ now < 2
 /\ now' = (now+1)
 /\ event' = ("Clock")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
CancelQueued(j) == /\ ~scan /\ j \in Q
 /\ phase' = ([phase EXCEPT ![j] = 3])
 /\ terminal' = ([terminal EXCEPT ![j] = TRUE])
 /\ done' = ([done EXCEPT ![j] = TRUE])
 /\ stopped' = (stopped \cup {j})
 /\ blocked' = (blocked \cup {j})
 /\ q' = (IF BugCount THEN q ELSE q-1)
 /\ event' = ("QueuedCancelled")
 /\ UNCHANGED <<slot,created,ran,next,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
RepeatCancel(j) == /\ ~scan /\ j \in R /\ terminal[j]
 /\ event' = ("AlreadyTerminal")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
CancelActive == /\ ~scan /\ active # 0 /\ ~terminal[active] /\ active \notin stopped
 /\ stopped' = (stopped \cup {active})
 /\ event' = ("ActiveCancelled")
 /\ UNCHANGED <<phase,slot,terminal,done,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Scan == /\ ~scan
 /\ phase' = ([j \in J |-> IF j \in (IF now >= 1 /\ ~BugExpiry THEN Q ELSE {}) THEN 3 ELSE phase[j]])
 /\ terminal' = ([j \in J |-> terminal[j] \/ j \in (IF now >= 1 /\ ~BugExpiry THEN Q ELSE {})])
 /\ done' = ([j \in J |-> done[j] \/ j \in (IF now >= 1 /\ ~BugExpiry THEN Q ELSE {})])
 /\ stopped' = (stopped \cup (IF now >= 1 /\ ~BugExpiry THEN Q ELSE {}) \cup (IF active # 0 /\ now >= 2 THEN {active} ELSE {}))
 /\ blocked' = (blocked \cup (IF now >= 1 /\ ~BugExpiry THEN Q ELSE {}))
 /\ q' = (q-Cardinality(IF now >= 1 /\ ~BugExpiry THEN Q ELSE {}))
 /\ scan' = (TRUE)
 /\ scannedAt' = (now)
 /\ event' = ("Scanned")
 /\ UNCHANGED <<slot,created,ran,next,active,busy,work,goCreate,goRun,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Claim == /\ scan /\ CanClaim
 /\ phase' = ([phase EXCEPT ![CHOOSE j \in Q : \A k \in Q : j <= k] = 2])
 /\ active' = (CHOOSE j \in Q : \A k \in Q : j <= k)
 /\ q' = (q-1)
 /\ scan' = (FALSE)
 /\ badExpiry' = (badExpiry \/ scannedAt >= 1)
 /\ event' = ("Claimed")
 /\ UNCHANGED <<slot,terminal,done,stopped,blocked,created,ran,next,busy,work,goCreate,goRun,scannedAt,now,drain,releases,staleSeen,staleTouched,rejected,badAdmission>>
Return == /\ scan /\ ~CanClaim
 /\ scan' = (FALSE)
 /\ event' = ("DispatchReturned")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Shutdown == /\ ~scan /\ ~drain
 /\ drain' = (TRUE)
 /\ phase' = ([j \in J |-> IF j \in Q THEN 3 ELSE phase[j]])
 /\ terminal' = ([j \in J |-> terminal[j] \/ j \in Q])
 /\ done' = ([j \in J |-> done[j] \/ j \in Q])
 /\ stopped' = (stopped \cup R)
 /\ blocked' = (blocked \cup Q)
 /\ q' = (q-Cardinality(Q))
 /\ event' = ("Shutdown")
 /\ UNCHANGED <<slot,created,ran,next,active,busy,work,goCreate,goRun,scan,scannedAt,now,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Reject == /\ ~scan /\ drain /\ ~rejected
 /\ rejected' = (TRUE)
 /\ event' = ("Rejected")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,badAdmission>>
WorkerStart == /\ active # 0 /\ work = "idle" /\ ~busy
 /\ busy' = (TRUE)
 /\ work' = ("prepare")
 /\ event' = ("WorkerStarted")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
CheckCreate == /\ work = "prepare"
 /\ goCreate' = (active \notin stopped /\ now < 2)
 /\ stopped' = (stopped \cup (IF now >= 2 THEN {active} ELSE {}))
 /\ work' = ("create")
 /\ event' = ("CreateChecked")
 /\ UNCHANGED <<phase,slot,terminal,done,blocked,created,ran,next,q,active,busy,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Create == /\ work = "create"
 /\ created' = (created \cup (IF goCreate THEN {active} ELSE {}))
 /\ work' = (IF goCreate THEN "check-run" ELSE "cleanup")
 /\ event' = ("CreationReturned")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,ran,next,q,active,busy,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
CheckRun == /\ work = "check-run"
 /\ goRun' = (active \notin stopped /\ now < 2)
 /\ stopped' = (stopped \cup (IF now >= 2 THEN {active} ELSE {}))
 /\ work' = ("run")
 /\ event' = ("RunChecked")
 /\ UNCHANGED <<phase,slot,terminal,done,blocked,created,ran,next,q,active,busy,goCreate,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Run == /\ work = "run"
 /\ ran' = (ran \cup (IF goRun THEN {active} ELSE {}))
 /\ work' = ("cleanup")
 /\ event' = ("RunReturned")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,next,q,active,busy,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Complete == /\ work = "cleanup"
 /\ terminal' = ([terminal EXCEPT ![active] = TRUE])
 /\ done' = ([done EXCEPT ![active] = TRUE])
 /\ active' = (0)
 /\ work' = ("tail")
 /\ event' = ("WorkerReleased")
 /\ UNCHANGED <<phase,slot,stopped,blocked,created,ran,next,q,busy,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Tail == /\ work = "tail"
 /\ busy' = (FALSE)
 /\ work' = ("idle")
 /\ event' = ("WorkerTail")
 /\ UNCHANGED <<phase,slot,terminal,done,stopped,blocked,created,ran,next,q,active,goCreate,goRun,scan,scannedAt,now,drain,releases,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
Retire(j) == /\ ~scan /\ j \in R /\ terminal[j] /\ done[j] /\ active # j
 /\ phase' = ([phase EXCEPT ![j] = 4])
 /\ releases' = ([releases EXCEPT ![j] = @+1])
 /\ event' = ("Retired")
 /\ UNCHANGED <<slot,terminal,done,stopped,blocked,created,ran,next,q,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,staleSeen,staleTouched,badExpiry,rejected,badAdmission>>
StaleCancel(a,b) == /\ ~scan /\ phase[a] = 4 /\ b \in Q /\ slot[a] = slot[b]
 /\ phase' = (IF BugStale \/ CancelDecision(1) # 2 THEN [phase EXCEPT ![b] = 3] ELSE phase)
 /\ terminal' = (IF BugStale \/ CancelDecision(1) # 2 THEN [terminal EXCEPT ![b] = TRUE] ELSE terminal)
 /\ done' = (IF BugStale \/ CancelDecision(1) # 2 THEN [done EXCEPT ![b] = TRUE] ELSE done)
 /\ stopped' = (IF BugStale \/ CancelDecision(1) # 2 THEN stopped \cup {b} ELSE stopped)
 /\ blocked' = (IF BugStale \/ CancelDecision(1) # 2 THEN blocked \cup {b} ELSE blocked)
 /\ q' = (IF BugStale \/ CancelDecision(1) # 2 THEN q-1 ELSE q)
 /\ staleSeen' = (TRUE)
 /\ staleTouched' = (BugStale \/ CancelDecision(1) # 2)
 /\ event' = ("StaleCancel")
 /\ UNCHANGED <<slot,created,ran,next,active,busy,work,goCreate,goRun,scan,scannedAt,now,drain,releases,badExpiry,rejected,badAdmission>>
Next == (Admit) \/ (Clock) \/ (\E j \in J : CancelQueued(j)) \/ (\E j \in J : RepeatCancel(j)) \/ (CancelActive) \/ (Scan) \/ (Claim) \/ (Return) \/ (Shutdown) \/ (Reject) \/ (WorkerStart) \/ (CheckCreate) \/ (Create) \/ (CheckRun) \/ (Run) \/ (Complete) \/ (Tail) \/ (\E j \in J : Retire(j)) \/ (\E a,b \in J : StaleCancel(a,b))
NoAdmissionAfterShutdown == ~badAdmission
\* A stopping active job does not make the core unready (only shutdown does here).
ReadyWhileStopping == ~drain => Ready
QueueBalance == q = Cardinality(Q)
Capacity == q <= QueueCap /\ Cardinality(R) <= Slots /\ (\A p \in {1,2} : Charge(p) <= PrincipalCap)
SlotIsolation == \A a,b \in R : slot[a] = slot[b] => a = b
ReleaseOnce == \A j \in J : releases[j] <= 1 /\ (releases[j] = 1 <=> phase[j] = 4)
NoQueuedNative == (ran \cup created) \cap blocked = {}
ExpiryGate == ~badExpiry
StaleIsolation == ~staleTouched
ActiveOwner == active # 0 => phase[active] = 2 /\ active \notin blocked
TailGuard == work = "tail" => busy /\ active = 0
Quiescent == q = 0 /\ active = 0 /\ ~busy
DrainProgress == drain ~> Quiescent
SeenRun == ran = {}
SeenStale == ~staleSeen
SeenReject == ~rejected
SeenStoppingAdmit == ~(event = "Admitted" /\ active # 0 /\ active \in stopped)
SeenQuota == ~(next < Requests /\ Cardinality(R) < Slots /\ q < QueueCap /\ Charge(P(next+1)) >= PrincipalCap)
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Claim) /\ WF_vars(Return) /\ WF_vars(WorkerStart) /\ WF_vars(CheckCreate) /\ WF_vars(Create) /\ WF_vars(CheckRun) /\ WF_vars(Run) /\ WF_vars(Complete) /\ WF_vars(Tail)
==============================================================
