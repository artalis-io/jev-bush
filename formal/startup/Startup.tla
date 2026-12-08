----------------------- MODULE Startup -----------------------
\* Models: apps/serve/serve.c jb_serve_worker and main publication/join/teardown;
\* src/serving/core.c worker_bind. Gates/call returns are action boundaries.
\* The provider is linked: Release is main's clean teardown (HTTP destroy, exit 0).
EXTENDS Naturals
CONSTANTS Failure, Hang, EarlyReady, UnsafeRelease, CloseAfterFailure
VARIABLES stage, model, session, failed, boot, published, stop, observedStop, handoff, bindingDone, bound, ready, closedSession, closedModel, exited, joined, released, event
vars == <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released,event>>
Init == stage = 0 /\ model = FALSE /\ session = FALSE /\ failed = FALSE /\ boot = FALSE /\ published = FALSE /\ stop = FALSE /\ observedStop = FALSE /\ handoff = FALSE /\ bindingDone = FALSE /\ bound = FALSE /\ ready = FALSE /\ closedSession = FALSE /\ closedModel = FALSE /\ exited = FALSE /\ joined = FALSE /\ released = FALSE /\ event = "Init"
Advance == /\ stage < 5 /\ ~failed /\ ~Hang
 /\ stage' = (stage+1)
 /\ model' = (model \/ (stage+1 = 3 /\ Failure # 3))
 /\ session' = (session \/ (stage+1 = 5 /\ Failure # 5))
 /\ failed' = (Failure = stage+1)
 /\ event' = (IF Failure = stage+1 THEN "StageFailed" ELSE "StageCompleted")
 /\ UNCHANGED <<boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released>>
Boot == /\ ~boot /\ (stage = 5 \/ failed)
 /\ boot' = (TRUE)
 /\ event' = ("Booted")
 /\ UNCHANGED <<stage,model,session,failed,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released>>
Stop == /\ ~stop /\ ~exited
 /\ stop' = (TRUE)
 /\ event' = ("StopRequested")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released>>
Publish == /\ boot /\ ~failed /\ ~stop /\ ~published
 /\ published' = (TRUE)
 /\ event' = ("Published")
 /\ UNCHANGED <<stage,model,session,failed,boot,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released>>
Handoff == /\ boot /\ ~handoff /\ (failed \/ published \/ stop)
 /\ handoff' = (TRUE)
 /\ observedStop' = (stop)
 /\ event' = ("StopSnapshot")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,bindingDone,bound,ready,closedSession,closedModel,exited,joined,released>>
SkipBind == /\ handoff /\ observedStop /\ ~bindingDone
 /\ bindingDone' = (TRUE)
 /\ event' = ("BindingSkipped")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bound,ready,closedSession,closedModel,exited,joined,released>>
Bind == /\ handoff /\ ~observedStop /\ ~failed /\ ~bindingDone
 /\ bindingDone' = (TRUE)
 /\ bound' = (Failure # 6)
 /\ failed' = (Failure = 6)
 /\ event' = (IF Failure = 6 THEN "BindFailed" ELSE "Bound")
 /\ UNCHANGED <<stage,model,session,boot,published,stop,observedStop,handoff,ready,closedSession,closedModel,exited,joined,released>>
Ready == /\ published /\ ~observedStop /\ ~failed /\ ~ready /\ (bound \/ EarlyReady)
 /\ ready' = (TRUE)
 /\ event' = ("Ready")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,closedSession,closedModel,exited,joined,released>>
Unbind == /\ stop /\ bound
 /\ bound' = (FALSE)
 /\ ready' = (FALSE)
 /\ event' = ("Unbound")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,closedSession,closedModel,exited,joined,released>>
CloseSession == /\ handoff /\ bindingDone /\ stop /\ ~bound /\ ~failed /\ session /\ ~closedSession
 /\ session' = (Failure = 7)
 /\ closedSession' = (Failure # 7)
 /\ failed' = (Failure = 7)
 /\ event' = (IF Failure = 7 THEN "SessionCloseFailed" ELSE "SessionClosed")
 /\ UNCHANGED <<stage,model,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedModel,exited,joined,released>>
CloseModel == /\ handoff /\ bindingDone /\ stop /\ ~bound /\ model /\ ~closedModel /\ ((~failed /\ ~session) \/ (CloseAfterFailure /\ Failure = 7 /\ failed))
 /\ model' = (Failure = 8)
 /\ closedModel' = (Failure # 8)
 /\ failed' = (failed \/ Failure = 8)
 /\ event' = (IF Failure = 8 THEN "ModelCloseFailed" ELSE "ModelClosed")
 /\ UNCHANGED <<stage,session,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,exited,joined,released>>
Exit == /\ handoff /\ ~bound /\ ~exited /\ (failed \/ (bindingDone /\ stop /\ ~model /\ ~session))
 /\ exited' = (TRUE)
 /\ ready' = (FALSE)
 /\ event' = ("WorkerExited")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,closedSession,closedModel,joined,released>>
Join == /\ exited /\ ~joined
 /\ joined' = (TRUE)
 /\ event' = ("Joined")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,released>>
Release == /\ exited /\ ~released /\ ((joined /\ ~failed /\ ~model /\ ~session) \/ (joined /\ UnsafeRelease))
 /\ released' = (TRUE)
 /\ event' = ("Released")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined>>
Next == Advance \/ Boot \/ Stop \/ Publish \/ Handoff \/ SkipBind \/ Bind \/ Ready \/ Unbind \/ CloseSession \/ CloseModel \/ Exit \/ Join \/ Release
SafeReady == ready => (stage = 5 /\ boot /\ published /\ bound /\ ~failed /\ ~observedStop)
SafeRelease == released => (joined /\ exited /\ ~failed /\ ~model /\ ~session)
SafeClose == closedModel => (~session /\ closedSession)
Terminal == exited => ~ready /\ ~bound
SeenReady == ~ready
SeenFailure == ~failed
SeenStop == ~stop
SeenRelease == ~released
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Advance) /\ WF_vars(Boot) /\ WF_vars(Stop) /\ WF_vars(Publish) /\ WF_vars(Handoff) /\ WF_vars(SkipBind) /\ WF_vars(Bind) /\ WF_vars(Ready) /\ WF_vars(Unbind) /\ WF_vars(CloseSession) /\ WF_vars(CloseModel) /\ WF_vars(Exit) /\ WF_vars(Join) /\ WF_vars(Release)
Progress == <>exited
CleanRelease == <>released
==============================================================
