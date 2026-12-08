# Request correlation and lifecycle observations

<!-- Adapted from inkleberry 23eecb5 docs/design/request-observability.md; shared-component candidate. -->

The provider ABI, decision arithmetic, request scheduling and concrete transport
are unchanged by observability. It has three separate responsibilities:

1. The serving core optionally publishes a typed retirement result on its
   existing serialized loop, after cleanup and accounting and before owner
   release. It creates no thread, performs no logging or I/O and retains no
   observer-owned storage.
2. HTTP assigns correlation IDs, classifies HTTP/OpenJev outcomes and emits a
   payload-free `jb_http_observation` (`include/serving/jb_http.h`). It copies
   only scalar fields from the native result. A `finished` observation waits for
   both HTTP detachment and native retirement, including late cleanup after a
   disconnect. A caller-supplied core retirement callback is preserved.
3. The executable selects a replaceable sink. `jb-serve`'s JSONL sink
   (`apps/serve/serve_log.{c,h}`) uses a fixed 64-record single-producer,
   single-consumer queue and a diagnostics writer thread. Another embedding can
   supply an unrelated sink without changing HTTP, Keel, the scheduler or the
   provider.

## Identity and privacy

Every request receives a server-generated `X-Request-ID` of the form
`req-<namespace>-<counter>`; incoming correlation headers are not trusted or
echoed. `jb-serve` draws a fresh 128-bit namespace from the OS at startup.
Embedders must supply a distinct namespace for cross-instance uniqueness; the
default `local` namespace gives only instance-local correlation.

Build and model labels are copied and validated as bounded safe ASCII. The CLI
uses its version, or `JB_SERVE_BUILD_ID` for an operator-supplied label; that
label is not a build attestation. The model label is the startup-verified shard
checksum, or `unverified` when no hashes were given.

The observation carries no principal, credentials, headers, request body,
state, questions, answers, keys or provider diagnostic text, so none of these
can be logged. The JSONL formatter is an explicit whitelist and rejects (writes
nothing for) a record whose labels are not safe ASCII. IDs never become metric
labels. `jb_http_observation_dropped_total` counts records the sink rejected; it
is not a guarantee of downstream delivery.

## Record fields

Each line is one JSON object, `schema_version` 1, `type` `request`:

- `event`: `admitted` (accepted by the serving queue), `rejected` (refused
  before admission, so no native usage or completion claim) or `finished`
  (once, after native cleanup and HTTP detachment). Polling and reused slots
  cannot duplicate or redirect it. A crash or unresponsive provider may leave
  an `admitted` without a `finished`; logs never fabricate cleanup.
- `route` (`systemone`, `decisions`), `request_id`, `build_id`, `model_id`.
- `outcome` (completed, rejected, cancelled, deadline, result_limit,
  backend_failure, disconnected, failed, shutdown), stable `error_code` (also
  returned in JSON errors) and `http_status`, the status selected for the
  response, not proof that a peer received it. `response_complete` is `null`
  unless the event is `finished`.
- Native scalars, kept separate: `native_called`, `cleanup_complete`,
  `native_reason`, `native_status`, `close_status`, `native_state`.
- Monotonic nanoseconds: `elapsed_ns` from request head arrival;
  `queue_ns`, `first_output_ns` and `run_ns` from the serving result;
  `first_response_ns`, the first complete body frame accepted by the transport.
- Usage: `input_tokens`, `prefill_tokens`, `result_bytes`.

Missing measurements and usage serialize as `null`, not zero. A zero native run
time is left unknown rather than claiming execution occurred.

## Sink lifetime and pressure

The sink callback is optional, loop-only, nonblocking and cannot reenter the
server. Its context outlives HTTP destruction. A failing sink never changes
admission, execution or the HTTP outcome.

The serialized request loop copies a record into the next slot and
release-publishes the `written` counter, without taking the writer's wait mutex.
Only a full (64 outstanding) or stopped queue rejects a record; writer
contention never consumes capacity. The writer acquire-loads `written`, copies
the record into private storage, then release-publishes `read`; the producer
acquire-loads `read` before reusing a slot. Counters are unsigned and modular.
The condition variable is only a wake hint: a 10 ms timed recheck keeps a lost
hint from stranding records.

The writer serializes JSONL on stderr, never on an inference thread. It blocks
`SIGPIPE` for itself only and does not change inherited descriptor flags. A
`write` that succeeds means the descriptor accepted bytes; `EINTR` is retried,
and an error or zero-length write abandons the rest of that record. Diagnostics
are best effort, never authority.

Stop is called only once the producer is quiescent. It sets `stop`, permits a
100 ms best-effort flush, then cancels only the logging thread at its `write`
cancellation point (cancellation is disabled while it holds the wait mutex or
consumes queue state) and joins it before freeing. A writer that drains the
queue exits on its own, even if writes failed. A cancelled writer may leave a
copied in-flight record and queued records; these are discarded at shutdown,
not written. If the join fails, the state is retained, never freed under a live
writer. No provider or request handle enters this thread, and inference threads
are never cancelled. Unsent logs can be lost: this is diagnostics, not an audit
ledger.

The `logger` formal scope (`formal/logger`) models this publication, modular
counters, wake hints and write/shutdown dispositions, bound to these files by
`source-map.json`.
