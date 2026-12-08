---------------------------- MODULE Logger ----------------------------
\* Single loop producer; one diagnostics writer. Atomic publication edges
\* abstract release/acquire visibility, not arbitrary C11/compiler behavior.
EXTENDS Naturals, Integers, Sequences, FiniteSets
CONSTANTS Capacity, Modulus, Initial, Events, Returning, CancelResponsive,
          DrainBeforeStop, WriteFailures, BugPublish, BugReclaim, BugFull, BugWrap, BugDrop,
          BugWake, BugDestroy
ASSUME Capacity>0 /\ Modulus>Capacity /\ Modulus%Capacity=0 /\ Initial<Modulus
VARIABLES coalesced, w, r, wn, rn, next, pp, cp, slots, accepted, rejected, dequeued,
          private, ordinal, bytes, written, discarded, notified, stop, cancel,
          exited, joined, settled, flushed, destroyed, event
vars == <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
          bytes,written,discarded,notified,stop,cancel,exited,joined,settled,
          flushed,destroyed,event>>
Ids(s) == {s[i] : i \in 1..Len(s)}
Distance == IF BugWrap THEN w-r ELSE (w+Modulus-r)%Modulus
Init == /\ coalesced=FALSE /\ w=Initial /\ r=Initial /\ wn=0 /\ rn=0 /\ next=1
 /\ pp="idle" /\ cp="idle" /\ slots=[i \in 0..(Capacity-1) |-> 0]
 /\ accepted= <<>> /\ rejected= <<>> /\ dequeued= <<>> /\ private=0
 /\ ordinal=0 /\ bytes=0 /\ written= <<>> /\ discarded={}
 /\ notified=FALSE /\ stop=FALSE /\ cancel=FALSE /\ exited=FALSE
 /\ joined=FALSE /\ settled=FALSE /\ flushed=FALSE /\ destroyed=FALSE
 /\ event="Init"
Reserve == /\ ~stop /\ pp="idle" /\ next<=Events
 /\ (Distance<Capacity \/ BugFull) /\ pp'="copy" /\ event'="Reserved"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,cp,slots,accepted,rejected,dequeued,private,
    ordinal,bytes,written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
Reject == /\ ~stop /\ pp="idle" /\ next<=Events
 /\ (Distance=Capacity \/ BugDrop)
 /\ rejected'=Append(rejected,<<next,wn-rn>>) /\ next'=next+1
 /\ event'="Rejected"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,pp,cp,slots,accepted,dequeued,private,ordinal,bytes,
    written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
CopySlot == /\ pp="copy"
 /\ slots'=[slots EXCEPT ![w%Capacity]=next] /\ pp'="publish"
 /\ event'="Copied"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,cp,accepted,rejected,dequeued,private,ordinal,bytes,
    written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
Publish == /\ (pp="publish" \/ (BugPublish /\ pp="copy"))
 /\ w'=(w+1)%Modulus /\ wn'=wn+1 /\ accepted'=Append(accepted,next)
 /\ next'=next+1 /\ pp'="idle"
 \* A signal before wait can be missed; multiple signals coalesce.
 /\ coalesced'=(coalesced \/ (notified /\ cp="waiting"))
 /\ notified'=(notified \/ cp="waiting") /\ event'="Accepted"
 /\ UNCHANGED <<r,rn,cp,slots,rejected,dequeued,private,ordinal,bytes,written,
    discarded,stop,cancel,exited,joined,settled,flushed,destroyed>>
Observe == /\ cp="idle" /\ r # w /\ ordinal'=rn+1 /\ cp'="copy"
 /\ r'=(IF BugReclaim THEN (r+1)%Modulus ELSE r)
 /\ rn'=(IF BugReclaim THEN rn+1 ELSE rn) /\ event'="Observed"
 /\ UNCHANGED <<coalesced,w,wn,next,pp,slots,accepted,rejected,dequeued,private,bytes,written,
    discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
CopyPrivate == /\ cp="copy"
 /\ private'=slots[(Initial+ordinal-1)%Capacity]
 /\ dequeued'=Append(dequeued,slots[(Initial+ordinal-1)%Capacity])
 /\ r'=(IF BugReclaim THEN r ELSE (r+1)%Modulus)
 /\ rn'=(IF BugReclaim THEN rn ELSE rn+1)
 /\ cp'="write" /\ bytes'=0 /\ event'="Dequeued"
 /\ UNCHANGED <<coalesced,w,wn,next,pp,slots,accepted,rejected,ordinal,written,discarded,
    notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
WritePart == /\ cp="write" /\ bytes<2 /\ Returning
 /\ bytes'=bytes+1 /\ event'="WritePart"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,
    ordinal,written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
WriteComplete == /\ cp="write" /\ bytes=2
 /\ written'=Append(written,private) /\ private'=0 /\ cp'="idle"
 /\ event'="Written"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,ordinal,bytes,
    discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
WriteFailure == /\ cp="write" /\ bytes<2 /\ Returning /\ WriteFailures
 /\ discarded'=discarded \cup {private} /\ private'=0 /\ cp'="idle"
 /\ event'="WriteDiscard"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,ordinal,bytes,
    written,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
ArmWait == /\ cp="idle" /\ r=w /\ ~stop /\ cp'="arming"
 /\ event'="WaitPredicate"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
Wait == /\ cp="arming" /\ cp'="waiting" /\ event'="Waiting"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,cancel,exited,joined,settled,flushed,destroyed>>
Wake == /\ cp="waiting" /\ (notified \/ stop) /\ cp'="idle"
 /\ notified'=FALSE /\ event'="Wake"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,stop,cancel,exited,joined,settled,flushed,destroyed>>
Timeout == /\ cp="waiting" /\ ~BugWake /\ cp'="idle"
 /\ notified'=FALSE /\ event'="TimedRecheck"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,stop,cancel,exited,joined,settled,flushed,destroyed>>
Stop == /\ next>Events /\ pp="idle" /\ ~stop
 /\ (~DrainBeforeStop \/ (rn=wn /\ cp # "write"))
 /\ stop'=TRUE /\ event'="QuiescentStop"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,cancel,exited,joined,settled,flushed,destroyed>>
Exit == /\ stop /\ cp="idle" /\ r=w /\ ~exited
 /\ exited'=TRUE /\ flushed'=TRUE /\ cp'="exit" /\ event'="QueueFlushed"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,cancel,joined,settled,destroyed>>
CancelRequest == /\ stop /\ ~exited /\ ~cancel /\ cancel'=TRUE
 /\ event'="CancelRequested"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,exited,joined,settled,flushed,destroyed>>
CancelWrite == /\ cancel /\ cp="write" /\ bytes<2 /\ CancelResponsive
 /\ discarded'=discarded \cup {private} /\ private'=0 /\ cp'="exit"
 /\ exited'=TRUE /\ event'="CancelAcknowledged"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,slots,accepted,rejected,dequeued,ordinal,bytes,
    written,notified,stop,cancel,joined,settled,flushed,destroyed>>
Join == /\ exited /\ ~joined /\ joined'=TRUE /\ event'="Joined"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,cancel,exited,settled,flushed,destroyed>>
\* Pre-free disposition: all accepted but unwritten records are shutdown discards.
\* This is logical ownership accounting, not an extra production drain/write.
DiscardRemaining == /\ joined /\ ~settled /\ settled'=TRUE
 /\ discarded'=discarded \cup (Ids(accepted) \ Ids(written))
 /\ event'="ShutdownDiscard"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,notified,stop,cancel,exited,joined,flushed,destroyed>>
Destroy == /\ ~destroyed /\ ((joined /\ settled) \/ (BugDestroy /\ stop))
 /\ destroyed'=TRUE /\ event'="Destroyed"
 /\ UNCHANGED <<coalesced,w,r,wn,rn,next,pp,cp,slots,accepted,rejected,dequeued,private,ordinal,
    bytes,written,discarded,notified,stop,cancel,exited,joined,settled,flushed>>
Next == ~destroyed /\ (Reserve \/ Reject \/ CopySlot \/ Publish \/ Observe \/ CopyPrivate \/
 WritePart \/ WriteComplete \/ WriteFailure \/ ArmWait \/ Wait \/ Wake \/ Timeout \/
 Stop \/ Exit \/ CancelRequest \/ CancelWrite \/ Join \/ DiscardRemaining \/ Destroy)
CapacityBound == 0<=rn /\ rn<=wn /\ wn-rn<=Capacity
CounterIdentity == w=(Initial+wn)%Modulus /\ r=(Initial+rn)%Modulus
Occupancy == (w+Modulus-r)%Modulus=wn-rn
Published == \A n \in (rn+1)..wn: slots[(Initial+n-1)%Capacity]=accepted[n]
NoPrematureReuse == cp="copy" => slots[(Initial+ordinal-1)%Capacity]=accepted[ordinal]
FIFO == dequeued=SubSeq(accepted,1,Len(dequeued)) /\
 (\A i,j \in 1..Len(written): i<j => written[i]<written[j])
Unique == Cardinality(Ids(accepted))=Len(accepted) /\ Cardinality(Ids(dequeued))=Len(dequeued)
 /\ Cardinality(Ids(written))=Len(written)
NoFalseDrop == \A i \in 1..Len(rejected): rejected[i][2]=Capacity
Dispositions == Ids(written) \subseteq Ids(dequeued) /\ discarded \subseteq Ids(accepted)
 /\ Ids(written) \cap discarded={}
NoSilentLoss == (~settled => Ids(accepted) =
 {accepted[n] : n \in (rn+1)..wn} \cup (IF private=0 THEN {} ELSE {private}) \cup
 Ids(written) \cup discarded)
FlushMeaning == flushed => exited /\ rn=wn /\ private=0
DestroySafe == destroyed => joined /\ settled /\ exited /\ private=0 /\
 Ids(accepted)=Ids(written) \cup discarded
HealthyFlush == destroyed => Ids(accepted)=Ids(written) /\ flushed
SeenFlushDiscard == ~(flushed /\ discarded # {})
SeenWrap == w>=Initial
SeenCoalesced == ~coalesced
SeenLostWake == ~(cp="waiting" /\ rn<wn /\ ~notified)
SeenPartialFailure == ~(event="WriteDiscard" /\ bytes=1)
SeenCanceled == ~(joined /\ ~flushed /\ discarded # {})
SeenRetained == ~(stop /\ cancel /\ ~exited /\ cp="write")
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Reserve) /\ WF_vars(Reject) /\ WF_vars(CopySlot) /\
 WF_vars(Publish) /\ WF_vars(Observe) /\ WF_vars(CopyPrivate) /\
 WF_vars(WritePart) /\ WF_vars(WriteComplete) /\ WF_vars(WriteFailure) /\
 WF_vars(ArmWait) /\ WF_vars(Wait) /\ WF_vars(Wake) /\ WF_vars(Timeout) /\
 WF_vars(Stop) /\ WF_vars(Exit) /\ WF_vars(CancelRequest) /\ WF_vars(CancelWrite) /\
 WF_vars(Join) /\ WF_vars(DiscardRemaining) /\ WF_vars(Destroy)
Progress == <>destroyed
=======================================================================
