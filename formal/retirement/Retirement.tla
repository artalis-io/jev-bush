------------------------ MODULE Retirement ------------------------
\* Models: src/serving/core.c submit, queued_end, worker_step/finish, poll, lookup.
\* Loop actions are serialized and callbacks cannot reenter. done release/acquire
\* publishes the final worker access; terminal alone does not grant ownership.
EXTENDS Naturals, Sequences, TLC, RetireData
CONSTANTS Generations, BuggyEarly, BuggyStale
VARIABLES used, generation, phase, detached, terminal, done, handle,
          releases, rings, last, cleanupFailures, event, staleEffects
vars == <<used, generation, phase, detached, terminal, done, handle,
          releases, rings, last, cleanupFailures, event, staleEffects>>
Init == /\ used = FALSE /\ generation = 0 /\ phase = "empty"
        /\ detached = FALSE /\ terminal = FALSE /\ done = FALSE /\ handle = FALSE
        /\ releases = [g \in 1..Generations |-> 0]
        /\ rings = releases /\ last = 0 /\ cleanupFailures = 0
        /\ event = "Init" /\ staleEffects = 0
Admit == /\ ~used /\ generation < Generations
         /\ generation' = generation + 1 /\ used' = TRUE /\ phase' = "queued"
         /\ detached' = FALSE /\ terminal' = FALSE /\ done' = FALSE /\ handle' = FALSE
         /\ event' = "Admit"
         /\ UNCHANGED <<releases,rings,last,cleanupFailures,staleEffects>>
Dispatch == /\ used /\ phase = "queued" /\ phase' = "running" /\ handle' = TRUE
            /\ event' = "Dispatch"
            /\ UNCHANGED <<used,generation,detached,terminal,done,releases,rings,last,cleanupFailures,staleEffects>>
Detach == /\ used /\ ~detached /\ detached' = TRUE /\ event' = "Detach"
          /\ IF phase = "queued"
                THEN /\ phase' = "terminal" /\ terminal' = TRUE /\ done' = TRUE
                ELSE UNCHANGED <<phase,terminal,done>>
          /\ UNCHANGED <<used,generation,handle,releases,rings,last,cleanupFailures,staleEffects>>
CloseFailure == /\ used /\ handle /\ cleanupFailures < 2
                /\ terminal' = TRUE /\ phase' = "terminal"
                /\ cleanupFailures' = cleanupFailures + 1 /\ event' = "CloseFailure"
                /\ UNCHANGED <<used,generation,detached,done,handle,releases,rings,last,staleEffects>>
CloseSuccess == /\ used /\ handle /\ handle' = FALSE
                /\ terminal' = TRUE /\ phase' = "terminal" /\ event' = "CloseSuccess"
                /\ UNCHANGED <<used,generation,detached,done,releases,rings,last,cleanupFailures,staleEffects>>
Finish == /\ used /\ terminal /\ ~handle /\ ~done /\ done' = TRUE
          /\ event' = "Finish"
          /\ UNCHANGED <<used,generation,phase,detached,terminal,handle,releases,rings,last,cleanupFailures,staleEffects>>
Poll == /\ used /\ detached
        /\ (IF BuggyEarly THEN terminal ELSE ReleaseDecision(1 + 2 + (IF done THEN 4 ELSE 0)) = 1)
        /\ used' = FALSE /\ last' = generation /\ event' = "Poll"
        /\ releases' = [releases EXCEPT ![generation] = @ + 1]
        /\ rings' = [rings EXCEPT ![generation] = @ + 1]
        /\ UNCHANGED <<generation,phase,detached,terminal,done,handle,cleanupFailures,staleEffects>>
Stale == /\ used /\ generation > 1 /\ staleEffects = 0
         /\ (IF BuggyStale THEN TRUE ELSE LookupDecision(1) = 1)
         /\ staleEffects' = staleEffects + 1 /\ event' = "StaleEffect"
         /\ UNCHANGED <<used,generation,phase,detached,terminal,done,handle,releases,rings,last,cleanupFailures>>
Idle == /\ ~used /\ generation = Generations /\ UNCHANGED vars
Next == Idle \/ Admit \/ Dispatch \/ Detach \/ CloseFailure \/ CloseSuccess \/ Finish \/ Poll \/ Stale
Spec == Init /\ [][Next]_vars /\ WF_vars(CloseSuccess) /\ WF_vars(Finish) /\ WF_vars(Poll)
Ownership == /\ \A g \in 1..Generations: releases[g] <= 1 /\ rings[g] = releases[g]
             /\ (used => releases[generation] = 0)
CleanupBeforeRelease == last = 0 \/ last # generation \/ (done /\ ~handle)
StaleIsolation == staleEffects = 0
EventuallyRetired == (used /\ detached) ~> ~used
NoReuseWitness == generation < 2
NoFailureRetirementWitness == ~(last > 0 /\ cleanupFailures > 0)
==================================================================
