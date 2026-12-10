# Replaceable HTTP transport

<!-- Adapted from inkleberry 1354ea0 docs/serving-transport.md; shared-component candidate. -->

The serving stack under [`jb-serve`](serving.md) has three independent layers:

1. **Lifecycle core** (`src/serving/core.c`): admission, the execution-slot
   lease, cancellation, copied output and native-handle lifetime. It uses only
   the public provider ABI. Its contract is in
   [the lifecycle document](serving-lifecycle.md).
2. **HTTP coordinator** (`src/serving/http/server.c` with the OpenJev protocol in
   `openjev.c`): request validation, JSON, HTTP errors and bounded response
   assembly. It consumes the lifecycle API and the `jb_transport_api_v1` table,
   never a concrete event loop or network object.
3. **Network implementation** (`src/serving/transports/keel`). All Keel
   includes, async operations, body readers, response pointers, watchers,
   timers, wakeups and stream-status translation live here. The composition
   root selects the table.

The public boundary in `include/serving/jb_transport.h` contains only opaque
instance and request IDs, byte spans, scalar limits and callbacks. It is a
versioned C v-table, independent of the inference ABI. Another network backend
can implement the same table and pass the same tests; no provider or scheduler
change is required. Socket descriptors, async-operation handles, connection
pointers, thread pools and allocator types never escape the adapter.

## Ownership and progress

**Request spans.** Method, path, header and body spans last only for the request
callback. The adapter captures headers before reading a fragmented body, bounds
the input, and suspends before handing the request up. The coordinator copies
everything it keeps before returning.

**IDs.** Response IDs carry a generation and are invalidated before `closed` is
delivered. Cancel and disconnect callbacks may reenter the coordinator; they
mark detachment and never free a running worker's data.

**Threading.** Every method and callback belongs to the loop, except the bounded,
thread-safe `wake`. `wake` queues a hint and never calls application code
synchronously. Notification coalescing is independent of the core's
authoritative rings and results. Timer ticks keep request deadlines and stall
detection alive when no output is produced.

**Writes.** `write` either accepts an entire copied buffer, or returns
`BLOCKED` with no bytes accepted and arranges a writable hint. `LIMIT` is
permanent. `ERROR` may have made wire progress: abort and never replay. The
coordinator keeps the remaining answer bytes until accepted or aborted.

**Finishing.** "Pending" means bytes not yet handed to the kernel, not peer
delivery. Finishing drains owned bytes before retiring the async operation. The
core's terminal record is independent of network buffering.

The coordinator writes one collected JSON response per request, in slices of at
most 64 KiB per write. Headers are not committed before the result is rendered,
so an invalid or oversized result still gets an error status. Once headers are
sent, a failure can only abort the connection. A response that makes no
progress for the stall limit while bytes are pending is aborted.

## Keel pin

Keel **3.6.0**, tag `v3.6.0`, commit
`bedc7c63b9cb8f41ef56271981c33661e6aff804`, MIT. The vendored subset is unmodified
and builds through Keel's own Make (`mk/serving.mk`). It binds loopback only and
serves HTTP/1.1. Sequential keep-alive is supported; Keel 3.6.0 does not support
pipelining and closes safely after the first response when pipelined input
arrives. No TLS or HTTP/2 is implied.

## Request deadlines

The serving deadline belongs to the core. The transport's request timeout is a
safety cutoff behind it; see
[deadline and transport cutoff ordering](deadline-timer-ordering.md).

## Shutdown

SIGINT and SIGTERM reach a signal-wait thread in `jb-serve`, which requests a
stop. The coordinator stops admitting but keeps dispatching what it already
admitted, and the loop keeps pumping until every response is retired. At the
drain limit (`shutdown_ns`), on a second signal or when the session becomes
unusable, it shuts the core down, which cancels queued and active work; the
cancelled work then has min(`shutdown_ns`, 5 s) to retire. Then the transport
stops, the worker unbinds and closes its session and model, and the server is
destroyed.

The provider is linked into `jb-serve`, so no code module is unloaded under a
live worker. An unusable session or a provider fault clears the core's
`healthy`: the coordinator stops admitting, the core fails what it holds with
503, and once every response is retired the loop returns a failure, so
`jb-serve` exits 1 and its supervisor (`Restart=on-failure` under the
`jev-bush@` unit) starts a new process. It never force-frees handles underneath
a running worker. See [operations](serving-operations.md).

## Validation

- `test/serving_http.py` runs over real sockets against the Keel adapter and the
  CPU provider double. It covers the recorded OpenJev exchanges, overload,
  engine failure, deadlines, result limits, content types, ambiguous bodies,
  authentication, disconnect cancellation, the body limit, unrouted paths and
  concurrent requests.
- The formal scopes `http-flow`, `shutdown` and `deadlines` (`formal/`) model
  the write, backpressure, disconnect, drain and teardown guards exported from
  this code.

These are CPU lifecycle and protocol checks. Model-backed HTTP qualification
is separate: see `tools/qualify_http.py`.
