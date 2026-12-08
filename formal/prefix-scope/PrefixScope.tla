---------------------- MODULE PrefixScope ----------------------
\* Principal-scoped prefix entry over bind, steps and rebinding. Every bind and
\* step takes its decision from PrefixScopeData, exported from the real
\* jb_serving_worker_bind and jb_serving_worker_step (src/serving/core.c).
\* entry is whose run produced the session's prefix entry: "Empty" after a
\* clear, "Unknown" when a clear failed or a previous binding left it.
EXTENDS Naturals, PrefixScopeData
CONSTANTS PrefixCache, Requests, SkipClearOnChange, RecordBeforeClear,
          FailedClearRejects, SkipBindClear
P == {"A", "B"}
None == "None"
VARIABLES bound, healthy, owner, entry, served, badRun, clearFailed, reused, switched, event
vars == <<bound,healthy,owner,entry,served,badRun,clearFailed,reused,switched,event>>
PC == IF PrefixCache THEN 1 ELSE 0
Init == /\ bound = FALSE /\ healthy = FALSE /\ owner = None
        /\ entry = IF PrefixCache THEN "Unknown" ELSE "Empty"
        /\ served = 0 /\ badRun = FALSE /\ clearFailed = FALSE /\ reused = FALSE
        /\ switched = FALSE /\ event = "Init"
Bind(fail) == LET b == BindRow(PC, fail, IF owner = None THEN 0 ELSE 1)
                  cleared == b.clears = 1 /\ ~SkipBindClear IN
  /\ ~bound
  /\ IF b.ok = 1
     THEN /\ bound' = TRUE /\ healthy' = TRUE /\ clearFailed' = FALSE
          /\ entry' = IF cleared THEN "Empty" ELSE entry
          /\ event' = "Bound"
     ELSE /\ UNCHANGED <<bound,healthy,clearFailed>>
          /\ entry' = IF cleared THEN "Unknown" ELSE entry
          /\ event' = "BindFailed"
  /\ owner' = IF b.ownerReset = 1 THEN None ELSE owner
  /\ UNCHANGED <<served,badRun,reused,switched>>
Unbind == /\ bound /\ bound' = FALSE /\ healthy' = FALSE /\ event' = "Unbound"
  /\ UNCHANGED <<owner,entry,served,badRun,clearFailed,reused,switched>>
Request(p, cf, st, cr) ==
  LET own == IF owner = None THEN 0 ELSE IF owner = p THEN 1 ELSE 2
      x == StepRow(PC, own, cf, st, cr)
      \* Mutant: the clear is skipped, so the step behaves as for the owner.
      y == IF SkipClearOnChange THEN StepRow(PC, 1, cf, st, cr) ELSE x
      cleared == y.clears = 1
      failed == cleared /\ cf # 0
      seen == IF cleared THEN (IF cf = 0 THEN "Empty" ELSE "Unknown") ELSE entry
  IN /\ bound /\ healthy /\ served < Requests
     /\ served' = served + 1
     /\ badRun' = (badRun \/ (y.runs = 1 /\ seen \notin {"Empty", p}))
     /\ reused' = (reused \/ (y.runs = 1 /\ seen = p))
     /\ switched' = (switched \/ (y.runs = 1 /\ cleared /\ entry \in P \ {p}))
     /\ entry' = IF y.runs = 1 THEN (IF PrefixCache THEN p ELSE "Empty") ELSE seen
     /\ owner' = IF RecordBeforeClear /\ cleared THEN p
                 ELSE IF SkipClearOnChange THEN owner
                 ELSE CASE y.owner = 0 -> None [] y.owner = 1 -> p [] OTHER -> owner
     /\ healthy' = (healthy /\ (y.healthy = 1 \/ (FailedClearRejects /\ failed)))
     /\ clearFailed' = (clearFailed \/ failed)
     /\ event' = IF failed THEN "ClearFailed" ELSE IF y.runs = 1 THEN "Ran" ELSE "Stopped"
     /\ UNCHANGED bound
Next == (\E f \in 0..1: Bind(f)) \/ Unbind
  \/ \E p \in P, cf \in 0..3, st \in 0..3, cr \in 0..1: Request(p, cf, st, cr)
Spec == Init /\ [][Next]_vars
NoForeignPrefix == ~badRun
OwnerSound == bound /\ owner # None => entry \in {"Empty", owner}
FailedClearIsFault == clearFailed => ~healthy
BoundEntryKnown == bound /\ healthy => entry # "Unknown"
NoReuseWitness == ~reused
NoSwitchWitness == ~switched
NoClearFailureWitness == ~clearFailed
==================================================================
