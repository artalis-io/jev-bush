# Serving lifecycle core

<!-- Adapted from inkleberry 1354ea0 docs/serving-lifecycle.md; shared-component candidate. -->

This is the contract of `src/serving/core.c` (`include/serving/jb_serving.h`),
the request lifecycle under [`jb-serve`](serving.md). The formal models in
`formal/` bind to this document and the core by hash. The
[HTTP transport contract](serving-transport.md) composes it with a replaceable
network table.

The core is a C11 library on top of the negotiated `jb_infer_api_v1` provider
table. It has no HTTP, JSON, Keel, model mathematics or thread creation, and
`libjb` does not depend on it.

The caller supplies one serialized loop and one worker. The worker loads the
model and creates a session, then binds the borrowed handles. Binding requires:

- provider ABI major 1;
- a ready model with the `JSON_REQUEST` and `CANCEL` capabilities;
- a ready session whose prefix policy matches the core's;
- a nonzero run limit.

A missing capability fails before admission. The table and provider stay
loaded until the worker is joined and the core destroyed.

## Ownership and scheduling

1. **Configure.** Pass an aligned allocator, a thread-safe monotonic clock and a
   bounded, nonblocking notification hook. The core chooses no resource
   defaults.
2. **Build the envelope.** It is immutable and **owned**: the request JSON must
   survive until retirement. `owned_bytes` is the caller's attestation. The
   transport enforces body and envelope budgets first.
3. **Submit.** `submit` atomically reserves a registry slot, a principal charge,
   a FIFO queue entry and a fixed output ring, then takes ownership of the
   envelope. Principal bytes are copied. On failure the caller keeps the
   envelope.
4. **Dispatch and run.** The loop calls `dispatch`; the worker calls
   `worker_step`. One job at a time occupies the native slot. The provider
   creates the request and runs it on the worker.
5. **Drain.** Notifications are hints. The loop drains the result with `read`,
   observes the terminal record with `result_get`, and calls `ack`
   (clear-and-recheck) until caught up.
6. **Retire and release.** `retire` detaches the transport and cancels
   unfinished work. `poll` releases the ring and envelope only after native
   cleanup. The envelope's `release` receives `(owner, owner)` and runs exactly
   once on the loop; it must not reenter the core.

Completed-but-draining jobs stay charged to their principal and the global
registry. Every admission gets a new generation, so a stale ID cannot affect a
reused slot.

### The result event

A decision emits exactly one result event: the complete result JSON. The
event is copied into the ring under single-producer/single-consumer
release/acquire publication, keeping its kind, sequence and bytes. A
small-buffer read does not consume it. The event never borrows provider
callback memory.

The result is kept even when a stop was recorded during the callback, because
the decision is already complete; the terminal reason decides whether it is
used. A result larger than the event buffer is the request's limit
(`BACKPRESSURE`), not a provider fault. A successful run with anything other
than exactly one event is a provider fault.

## Cancellation, failure and shutdown

**Cancellation.** It holds the published native request under a short private
mutex, so it cannot race close or free. Before publication, a stop flag
prevents the run from starting. A native `TOO_LATE` cannot rewrite a successful
completion. Copied run, close and cancellation errors survive the destruction of
the native handle.

**Deadlines.** Queue and total deadlines are absolute; dispatch never refreshes
them. The worker checks the total deadline before it prepares the request, and
again after creating and publishing it, just before the run, so an expired
request never runs. A principal-change clear between those checks can let a
request be created after its deadline; it is then stopped before the run
(formal/prefix-scope). A cancelled queued job never enters the provider.

**Readiness.** `jb_serving_ready` is bound, healthy and not draining; `submit`
and `dispatch` use the same gate. A stopping active job does not make the core
unready: while a cancelled run unwinds (up to one transformer layer), new work
is admitted, subject to the queued, retained and per-principal limits, and
waits in the queue; `dispatch` answers `BUSY` until the slot is free. If the
unwinding leaves the session unusable (a failed native cancel, or a run that
ends in anything but a cancellation), healthy is cleared before the slot is
released, so the queued work fails as `PROVIDER` at the next tick without
entering the provider (formal/admission).

**Outcomes.**

| Outcome | Disposition |
| --- | --- |
| Completed decision, close succeeds | Slot reusable; the response is retained until retired |
| Invalid or unsupported request, or request-allocation failure, before the run | Rejected; no replay; the session stays usable |
| `JB_ERROR_REQUEST` from the run with the session still ready | Rejected; the session stays usable |
| Any other run or result failure, a request error after which the session reports failed, a malformed event or result, a broken notification, an unexpected status | Admission and readiness fail; no automatic replay or recovery |
| Cooperative cancellation, successful cleanup | Same session reusable; cancelled work is not resumed |
| Failed native close with a retained handle | Slot stays occupied; the next step retries **close only**, keeping the original errors |
| Failed close without a recoverable handle, unresponsive provider | Slot cannot be reused; an external supervisor must fence the process |

Only a request error can come from a session that inference has just made
unusable, so only then does the worker ask the provider for the session state.
A session that fails some other way is caught by the next run, as a provider
fault (formal/classification).

**Prefix cache.** With `prefix_cache`, the worker keeps the session's one prefix
entry only while consecutive requests come from the same principal. It clears
the entry before running another principal's request, and once at bind. A
failed clear is a provider fault, never a rejection.

**Poison.** After a provider fault, queued jobs fail closed when the loop ticks
or polls. A caller may unbind only after active work ends; recovery means
creating and checking the native handles again, and in `jb-serve` that means
a process restart.

**Shutdown.** `shutdown` stops admission and cancels queued and active work. The
HTTP coordinator calls it only when its drain cancels (the drain limit, a
second stop or an unusable session); until then a stop closes admission at the
HTTP layer and admitted work keeps dispatching. Keep
pumping the loop, cleaning up on the worker and retiring notifications; then
join and unbind the worker, retire every job, acknowledge hints and destroy.
Never force-free a live request or session, or cancel a native thread. A
process supervisor owns the cleanup grace period; the library does not kill
processes or create a watchdog.

The transport separately enforces stalled-output timeouts, write budgets,
header and body limits, and the retirement of its own watchers and callbacks.

## Validation

`make serving-check` runs the lifecycle tests with a barrier-controlled fake
provider and a bounded unresponsive-worker drill. Its supervisor kills the
owned descendants and spares an unrelated sentinel process.
`make serving-sanitize` and `make serving-thread-sanitize` repeat them under
ASan/UBSan and TSan. The formal scopes in `formal/` (`make formal-check`)
model the guards, exported from this code. These are lifecycle and ownership
evidence, not model, numerical or network qualification.
