----------------------- MODULE Ring -----------------------
\* One producer, one serialized consumer. Publication edges abstract C11
\* visibility; this is not a hardware memory-model enumeration.
EXTENDS Naturals, Sequences
CONSTANTS Capacity, Events, Epochs, BugPublish, BugReclaim, BugFull, BugEmpty
VARIABLES w, r, pp, cp, pw, cr, header, body, copied, terminal, epoch, event
vars == <<w,r,pp,cp,pw,cr,header,body,copied,terminal,epoch,event>>
Init == /\ w=0 /\ r=0 /\ pp="reserve" /\ cp="observe" /\ pw=0 /\ cr=0
 /\ header=[i \in 0..(Capacity-1) |-> <<0,0>>] /\ body=header
 /\ copied= <<>> /\ terminal=FALSE /\ epoch=1 /\ event="Admitted"
Reserve == /\ pp="reserve" /\ w<Events /\ (w-r<Capacity \/ BugFull)
 /\ pw'=w /\ pp'="header" /\ event'="Reserved"
 /\ UNCHANGED <<w,r,cp,cr,header,body,copied,terminal,epoch>>
Header == /\ pp="header"
 /\ header'=[header EXCEPT ![pw % Capacity]= <<epoch,pw>>]
 /\ pp'="body" /\ event'="HeaderWritten"
 /\ UNCHANGED <<w,r,cp,pw,cr,body,copied,terminal,epoch>>
Body == /\ pp="body" /\ body'=[body EXCEPT ![pw % Capacity]= <<epoch,pw>>]
 /\ pp'="publish" /\ event'="PayloadWritten"
 /\ UNCHANGED <<w,r,cp,pw,cr,header,copied,terminal,epoch>>
Publish == /\ pp="publish" \/ (BugPublish /\ pp="body")
 /\ w'=w+1 /\ pp'="reserve" /\ event'="Published"
 /\ UNCHANGED <<r,cp,pw,cr,header,body,copied,terminal,epoch>>
Stop == /\ pp="reserve" /\ (w=Events \/ w-r=Capacity)
 /\ terminal'=TRUE /\ pp'="done" /\ event'="TerminalAvailable"
 /\ UNCHANGED <<w,r,cp,pw,cr,header,body,copied,epoch>>
Observe == /\ cp="observe" /\ (r<w \/ (BugEmpty /\ terminal))
 /\ cr'=r /\ cp'="copy" /\ r'=(IF BugReclaim THEN r+1 ELSE r)
 /\ event'="Observed" /\ UNCHANGED <<w,pp,pw,header,body,copied,terminal,epoch>>
Copy == /\ cp="copy" /\ copied'=Append(copied,body[cr % Capacity])
 /\ cp'="reclaim" /\ event'="PayloadCopied"
 /\ UNCHANGED <<w,r,pp,pw,cr,header,body,terminal,epoch>>
Reclaim == /\ cp="reclaim" /\ r'=(IF BugReclaim THEN r ELSE r+1)
 /\ cp'="observe" /\ event'="Reclaimed"
 /\ UNCHANGED <<w,pp,pw,cr,header,body,copied,terminal,epoch>>
SmallBuffer == /\ cp="observe" /\ r<w /\ event'="SmallBuffer"
 /\ UNCHANGED <<w,r,pp,cp,pw,cr,header,body,copied,terminal,epoch>>
Reuse == /\ terminal /\ pp="done" /\ cp="observe" /\ r=w /\ epoch<Epochs
 /\ epoch'=epoch+1 /\ w'=0 /\ r'=0 /\ copied'= <<>> /\ terminal'=FALSE
 /\ pp'="reserve" /\ event'="QuiescentReuse"
 /\ UNCHANGED <<cp,pw,cr,header,body>>
Next == Reserve \/ Header \/ Body \/ Publish \/ Stop \/ Observe \/ Copy \/ Reclaim \/ SmallBuffer \/ Reuse
CapacityBound == r<=w /\ w-r<=Capacity
PublishedPayload == cp="copy" => header[cr % Capacity]= <<epoch,cr>> /\ body[cr % Capacity]= <<epoch,cr>>
NoOverwrite == cp="copy" => header[cr % Capacity]= <<epoch,cr>>
FIFO == \A i \in 1..Len(copied): copied[i]= <<epoch,i-1>>
SeenWrap == w<=Capacity
SeenFullTerminal == ~(terminal /\ w-r=Capacity)
SeenReuse == epoch=1
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Reserve) /\ WF_vars(Header) /\ WF_vars(Body) /\ WF_vars(Publish) /\ WF_vars(Stop) /\ WF_vars(Observe) /\ WF_vars(Copy) /\ WF_vars(Reclaim) /\ WF_vars(Reuse)
Progress == <>(epoch=Epochs /\ terminal /\ r=w /\ cp="observe")
==============================================================
