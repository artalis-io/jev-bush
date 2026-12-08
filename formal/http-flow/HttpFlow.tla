------------------------ MODULE HttpFlow ------------------------
\* Models: HTTP pump bounded visits/write disposition, closed callback, retirement.
\* Loop callbacks serialize; cleanup may complete between loop visits.
\* Jev Bush: one collected answer per request. The pump renders it only after
\* the result and native cleanup, begins headers only then, and writes it in
\* Frames slices of at most 64 KiB; a failed result before headers is answered
\* with its status. A begun response whose answer or transport bytes make no
\* progress for the stall limit is aborted (StallDecision, from the C table).
\* A response fails once: a stall tick after an abort or error reply whose close
\* is still deferred does nothing (jb_http_fail's failed flag; Reabort undoes it).
EXTENDS Naturals, Sequences, FlowData
CONSTANTS Clients, Frames, Errors, Failures, DropBlocked, ReplayError, EarlyRelease,
          EarlyBegin, Stuck, StallAnswer, Reabort
VARIABLES cursor, outcome, begun, errored, issued, buffer, sent, drained, blocked, attempted,
          closed, finishing, retiring, done, released, partial, replayed, completed, aborting,
          aborts, event
vars == <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,attempted,closed,
          finishing,retiring,done,released,partial,replayed,completed,aborting,aborts,event>>
C == 1..Clients
Zero == [c \in C |-> 0]
FalseMap == [c \in C |-> FALSE]
Init == /\ cursor = 1 /\ outcome = [c \in C |-> "none"] /\ begun = FalseMap
        /\ errored = FalseMap /\ issued = Zero /\ buffer = Zero /\ sent = [c \in C |-> <<>>]
        /\ drained = Zero /\ blocked = [c \in C |-> c = 1] /\ attempted = FalseMap
        /\ closed = FalseMap /\ finishing = FalseMap /\ retiring = FalseMap
        /\ done = FalseMap /\ released = Zero /\ partial = Zero /\ replayed = Zero
        /\ completed = FalseMap /\ aborting = FalseMap /\ aborts = Zero /\ event = "Init"
Collected(c) == outcome[c] = "ok" /\ done[c]
WriteReady(c) == ~closed[c] /\ ~finishing[c] /\ Collected(c) /\ (buffer[c] > 0 \/ issued[c] < Frames)
FailReady(c) == ~closed[c] /\ ~finishing[c] /\ outcome[c] = "fail"
AnswerPending(c) == begun[c] /\ Collected(c) /\ (buffer[c] > 0 \/ issued[c] < Frames)
TransportPending(c) == drained[c] < Len(sent[c])
StallReady(c) == /\ begun[c] /\ ~closed[c]
                 /\ StallDecision((IF StallAnswer /\ AnswerPending(c) THEN 1 ELSE 0)
                                  + (IF TransportPending(c) THEN 2 ELSE 0)) = 1
Current(c) == IF buffer[c] = 0 THEN issued[c] + 1 ELSE buffer[c]
Write(c,k) ==
 /\ WriteReady(c)
 /\ k \in (IF blocked[c] THEN {1} ELSE IF Errors THEN {0,4} ELSE {0})
 /\ \E closeNow \in BOOLEAN: LET f == Current(c)
        idx == k*2 + (IF f = Frames THEN 1 ELSE 0)
        failed == AbortDecision(idx) = 1
    IN /\ issued' = [issued EXCEPT ![c] = f]
       /\ buffer' = [buffer EXCEPT ![c] =
             IF k = 1 /\ DropBlocked THEN 0 ELSE IF KeepDecision(idx) = 1 THEN f ELSE 0]
       /\ sent' = [sent EXCEPT ![c] = IF k = 0 THEN Append(@,f) ELSE @]
       /\ finishing' = [finishing EXCEPT ![c] =
             (FinishDecision(idx) = 1 \/ (failed /\ ~ReplayError))]
       /\ closed' = [closed EXCEPT ![c] = failed /\ ~ReplayError /\ closeNow]
       /\ aborting' = [aborting EXCEPT ![c] = failed /\ ~ReplayError]
       /\ aborts' = [aborts EXCEPT ![c] = IF failed /\ ~ReplayError THEN @ + 1 ELSE @]
       /\ partial' = [partial EXCEPT ![c] = IF k = 4 THEN f ELSE @]
       /\ replayed' = [replayed EXCEPT ![c] = IF partial[c] > 0 THEN @ + 1 ELSE @]
       /\ attempted' = [attempted EXCEPT ![c] = @ \/ k = 1]
       /\ begun' = [begun EXCEPT ![c] = TRUE]
       /\ event' = IF partial[c] > 0 THEN "Replay" ELSE IF k = 4 THEN "WriteError"
                     ELSE IF k = 1 THEN "Blocked" ELSE "Accepted"
 /\ UNCHANGED <<outcome,errored,drained,blocked,retiring,done,released,completed>>
\* A failed result: an error reply with its status before headers, else an abort.
Fail(c) == /\ FailReady(c)
           /\ \E closeNow \in BOOLEAN:
              /\ finishing' = [finishing EXCEPT ![c] = TRUE]
              /\ errored' = [errored EXCEPT ![c] = ~begun[c]]
              /\ aborting' = [aborting EXCEPT ![c] = begun[c]]
              /\ aborts' = [aborts EXCEPT ![c] = IF begun[c] THEN @ + 1 ELSE @]
              /\ closed' = [closed EXCEPT ![c] = begun[c] /\ closeNow]
              /\ begun' = [begun EXCEPT ![c] = TRUE]
              /\ event' = IF begun[c] THEN "FailAbort" ELSE "ErrorReply"
           /\ UNCHANGED <<outcome,issued,buffer,sent,drained,blocked,attempted,retiring,done,
                          released,partial,replayed,completed>>
Retire(c) == /\ closed[c] /\ ~retiring[c] /\ retiring' = [retiring EXCEPT ![c] = TRUE]
             /\ event' = "Retire"
             /\ UNCHANGED <<outcome,begun,errored,issued,buffer,sent,drained,blocked,attempted,
                            closed,finishing,done,released,partial,replayed,completed,aborting,
                            aborts>>
Reclaim(c) == /\ retiring[c] /\ released[c] = 0 /\ (done[c] \/ EarlyRelease)
              /\ released' = [released EXCEPT ![c] = @ + 1] /\ event' = "Reclaim"
              /\ UNCHANGED <<outcome,begun,errored,issued,buffer,sent,drained,blocked,attempted,
                             closed,finishing,retiring,done,partial,replayed,completed,aborting,
                             aborts>>
Skip(c) == /\ ~WriteReady(c) /\ ~FailReady(c)
           /\ ~(closed[c] /\ ~retiring[c])
           /\ ~(retiring[c] /\ released[c] = 0 /\ (done[c] \/ EarlyRelease))
           /\ event' = "Skip"
           /\ UNCHANGED <<outcome,begun,errored,issued,buffer,sent,drained,blocked,attempted,
                          closed,finishing,retiring,done,released,partial,replayed,completed,
                          aborting,aborts>>
Visit == /\ \E k \in {0,1,4}: Write(cursor,k) \/ Fail(cursor) \/ Retire(cursor) \/ Reclaim(cursor)
                               \/ Skip(cursor)
         /\ cursor' = IF cursor = Clients THEN 1 ELSE cursor + 1
\* The worker settles the result; native cleanup completes afterwards.
Settle(c) == /\ outcome[c] = "none"
             /\ outcome' \in {[outcome EXCEPT ![c] = o] : o \in IF Failures THEN {"ok","fail"} ELSE {"ok"}}
             /\ event' = "Settled"
             /\ UNCHANGED <<cursor,begun,errored,issued,buffer,sent,drained,blocked,attempted,
                            closed,finishing,retiring,done,released,partial,replayed,completed,
                            aborting,aborts>>
Cleanup(c) == /\ ~done[c] /\ outcome[c] # "none" /\ done' = [done EXCEPT ![c] = TRUE]
              /\ event' = "Cleanup"
              /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,
                             attempted,closed,finishing,retiring,released,partial,replayed,
                             completed,aborting,aborts>>
\* Fault: headers begun before the result is known (a streaming-style head).
BeginEarly(c) == /\ EarlyBegin /\ ~begun[c] /\ ~closed[c] /\ outcome[c] = "none"
                 /\ begun' = [begun EXCEPT ![c] = TRUE] /\ event' = "EarlyBegin"
                 /\ UNCHANGED <<cursor,outcome,errored,issued,buffer,sent,drained,blocked,
                                attempted,closed,finishing,retiring,done,released,partial,
                                replayed,completed,aborting,aborts>>
Failed(c) == aborting[c] \/ errored[c]
Stall(c) == /\ StallReady(c) /\ (~Failed(c) \/ Reabort)
            /\ \E closeNow \in BOOLEAN: closed' = [closed EXCEPT ![c] = closeNow]
            /\ finishing' = [finishing EXCEPT ![c] = TRUE]
            /\ aborting' = [aborting EXCEPT ![c] = TRUE]
            /\ aborts' = [aborts EXCEPT ![c] = IF @ < 2 THEN @ + 1 ELSE @] \* saturates: finite
            /\ event' = "Stalled"
            /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,
                           attempted,retiring,done,released,partial,replayed,completed>>
Unblock(c) == /\ blocked[c] /\ attempted[c] /\ ~(Stuck /\ c = 1)
              /\ blocked' = [blocked EXCEPT ![c] = FALSE] /\ event' = "Unblock"
              /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,attempted,
                             closed,finishing,retiring,done,released,partial,replayed,completed,
                             aborting,aborts>>
Drain(c) == /\ drained[c] < Len(sent[c]) /\ ~closed[c]
            /\ drained' = [drained EXCEPT ![c] = @ + 1] /\ event' = "Drain"
            /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,blocked,attempted,
                           closed,finishing,retiring,done,released,partial,replayed,completed,
                           aborting,aborts>>
Close(c) == /\ ~closed[c] /\ finishing[c] /\ ~aborting[c] /\ drained[c] = Len(sent[c])
            /\ closed' = [closed EXCEPT ![c] = TRUE]
            /\ completed' = [completed EXCEPT ![c] = TRUE] /\ event' = "Complete"
            /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,
                           attempted,finishing,retiring,done,released,partial,replayed,aborting,
                           aborts>>
AbortClose(c) == /\ aborting[c] /\ ~closed[c]
                 /\ closed' = [closed EXCEPT ![c] = TRUE] /\ event' = "AbortClosed"
                 /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,
                                attempted,finishing,retiring,done,released,partial,replayed,
                                completed,aborting,aborts>>
Disconnect(c) == /\ ~closed[c] /\ closed' = [closed EXCEPT ![c] = TRUE]
                 /\ event' = "Disconnect"
                 /\ UNCHANGED <<cursor,outcome,begun,errored,issued,buffer,sent,drained,blocked,
                                attempted,finishing,retiring,done,released,partial,replayed,
                                completed,aborting,aborts>>
Next == \/ Visit
        \/ \E c \in C: Settle(c) \/ Cleanup(c) \/ BeginEarly(c) \/ Stall(c) \/ Unblock(c)
                       \/ Drain(c) \/ Close(c) \/ AbortClose(c) \/ Disconnect(c)
Spec == Init /\ [][Next]_vars /\ WF_vars(Visit)
        /\ \A c \in C: WF_vars(Settle(c)) /\ WF_vars(Cleanup(c)) /\ WF_vars(Stall(c))
                       /\ WF_vars(Unblock(c)) /\ WF_vars(Drain(c)) /\ WF_vars(Close(c))
                       /\ WF_vars(AbortClose(c))
NoLoss == \A c \in C: (~closed[c] /\ partial[c] = 0) =>
           issued[c] = Len(sent[c]) + (IF buffer[c] > 0 THEN 1 ELSE 0)
NoReplay == \A c \in C: replayed[c] = 0 /\
              (\A i,j \in 1..Len(sent[c]): i # j => sent[c][i] # sent[c][j])
NoReordering == \A c \in C: sent[c] = [i \in 1..Len(sent[c]) |-> i]
CleanupBeforeRelease == \A c \in C: released[c] <= 1 /\
                         (released[c] > 0 => done[c] /\ retiring[c] /\ closed[c])
NoFalseSuccess == \A c \in C: /\ (completed[c] /\ ~errored[c] =>
                                  Len(sent[c]) = Frames /\ drained[c] = Frames /\ partial[c] = 0)
                              /\ (errored[c] => Len(sent[c]) = 0)
\* Headers carry 200 only for a collected answer; otherwise they are the error reply.
HeadersAfterResult == \A c \in C: begun[c] => Collected(c) \/ errored[c]
FailureHasStatus == \A c \in C: outcome[c] = "fail" /\ finishing[c] => errored[c]
EventuallyReleased == <> (\A c \in C: released[c] = 1)
NoBlockedWitness == ~(attempted[1] /\ ~blocked[1] /\ Len(sent[1]) = Frames)
NoOtherClientWitness == Clients < 2 \/ ~(~closed[1] /\ attempted[1] /\ blocked[1] /\ Len(sent[2]) > 0)
NoDeferredAbortWitness == ~(\E c \in C: aborting[c] /\ ~closed[c] /\ partial[c] > 0)
NoCleanupWitness == ~(retiring[1] /\ ~done[1] /\ released[1] = 0)
NoErrorReplyWitness == ~(\E c \in C: errored[c] /\ completed[c])
NoStallWitness == ~(\E c \in C: aborting[c] /\ buffer[c] > 0 /\ Len(sent[c]) = 0 /\ partial[c] = 0)
\* One abort, one cancel and one recorded error cause per response.
FailOnce == \A c \in C: aborts[c] <= 1
==================================================================
