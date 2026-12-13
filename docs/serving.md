# Serving decisions over HTTP

`jb-serve` is an optional OpenJev-compatible HTTP server. It answers OpenJev's
`POST /v1/systemone` and OpenAI's `POST /v1/decisions` with Jev Bush's CPU
engine. TypeSafe and OpenAI SDKs work against it by pointing their base URL at
it. The server lives outside the library: `libjb` and `dist/jb.c` never link
it, Keel, yyjson or a thread library.

It is built from Inkleberry Finn's serving stack (lifecycle core, HTTP
coordinator, Keel transport, composition root and service package), copied and
adapted as listed in the
[shared serving components register](design/shared-serving-components.md).
POSIX only: Linux (GCC or Clang) is the service target; macOS builds and runs
it with Apple Clang for development. Keel 3.6.0 does not build with GCC on
macOS (a `max_align_t` assertion in its HTTP server), so `make check` with
`CC=gcc` there stops at Keel.

## Build and run

```sh
make jb-serve
export JB_TOKENIZER_SHA256=$(shasum -a 256 /models/dg/tokenizer.json | cut -c1-64)
export JB_WEIGHTS_SHA256=<shard 1 digest>,<shard 2 digest>,...
OMP_NUM_THREADS=32 ./jb-serve /models/dg 8080   # prints {"port":8080} when ready
```

Without `JB_TOKENIZER_SHA256` and `JB_WEIGHTS_SHA256`, development mode loads
the checkpoint unverified and says so on stderr. `JB_API_KEY` sets a bearer key
in development mode. The listener is loopback only (`127.0.0.1`); put a proxy in
front of it for anything else.

`make install-serving` installs `jb-serve`, the Keel, yyjson and llhttp
licenses, and the service templates under `share/jev-bush/`. `make install`
does not include the server.

To deploy, size, monitor and upgrade it, see
[operating jb-serve](serving-operations.md). Runnable clients (curl, Python
with retries, the OpenAI SDK) are in [`examples/http/`](../examples/http/README.md).
Coding agents (Claude Code, Codex, Pi) reach it through
[`jb-mcp`](../apps/mcp/README.md), an MCP server over stdio that
`make install-serving` installs beside it.

## Routes

| Route | Auth | Behaviour |
| --- | --- | --- |
| `POST /v1/systemone` | Yes | OpenJev System One request and response |
| `POST /v1/decisions` | Yes | OpenAI Decisions request and response, translated as `openjev/decisions.py` does |
| `GET /v1/models` | Yes | `openjev-latest` and the served model |
| `GET /health` | No | `{"status":"ok"}`; 503 `{"status":"draining"}` during a SIGTERM drain, or `{"status":"engine_dead"}` once the worker can no longer serve |
| `GET /health/live`, `GET /health/ready` | No | Process liveness and readiness (from Inkleberry): ready while the worker is bound, healthy and not draining |
| `GET /metrics` | Yes | Prometheus text: admission, outcomes, queue/run histograms, tokens, prefix reuse, HTTP errors |

There is no `/v1/chat/completions`: Jev Bush reads decisions and does not
generate text. Unknown paths get the transport's 404.

Requests may name the model `diffusiongemma-26b` (the default served name,
`JB_SERVE_MODEL_NAME`), `openjev-latest`, `openjev-0.1`, `jev-latest` or
`jev-preview`. Responses carry the served name, as OpenJev's do.

### Answers

A valid System One body runs exactly as sent, so the server and `jb decide`
give the same answers for the same request. The response is OpenJev's shape:

```json
{"model": "diffusiongemma-26b",
 "answers": {"urgent": {"type": "noul", "noul": 0.82},
             "team": {"type": "choice", "choice": "billing", "probabilities": {...}, "confidence": 0.61},
             "anger": {"type": "score", "score": 1.2, "legend": {...}, "probabilities": {...}, "confidence": 0.4}},
 "usage": {"input_tokens": 211, "output_tokens": 0}}
```

`jb decide` additionally reports kernels, timings and noul probabilities; the
server drops those fields to match OpenJev. Timing is in `Server-Timing`
(`model;dur=…, server;dur=…, total;dur=…`).

`/v1/decisions` takes `input` (a string or `user` messages of `input_text`
parts, joined by blank lines), questions of type `predicate`, `choice` (with
`choices[{value, description}]`, values strings or booleans) and `score`
(with `levels[{label, description}]`). It builds the System One request
OpenJev would build, runs it, and returns answers in question order with
`name` when given, the original choice values and OpenAI's `usage` block.

### Options

| Field | Accepted | Effect |
| --- | --- | --- |
| `samples` | 1–32 | Noise-averaged reads, as in the library |
| `steps` | 1 | Other values: 400 (one-step reads only) |
| `think` | 0 | Other values: 400 (no thinking pass) |
| `images` | absent, null or `[]` | Others: 400 (no image tower) |
| `sequential` | boolean | Accepted and ignored |
| `priority` | 64-bit integer | Accepted and ignored: the queue is FIFO |
| `id` | string | Passed to the library; not echoed |

At most `JB_SERVE_MAX_QUESTIONS` questions (default 256, as OpenJev's).

### Errors

Errors follow OpenJev's shapes:

| Case | Status | Body |
| --- | --- | --- |
| Field validation | 422 | FastAPI's `{"detail": [{type, loc, msg, input, ctx?}]}` |
| Unknown question type | 400 | `{"detail": {"error_type": "api_usage_error", "message": "Invalid request."}}` |
| Unknown model | 400 | `api_usage_error`, `Unknown model: …` |
| Too many questions, unsupported option, library request error | 400 | `{"detail": "<message>"}` |
| No `Authorization` with a key configured | 403 | `authentication_error`, OpenJev's message |
| Wrong key | 401 | `authentication_error`, OpenJev's message |
| Queue or retained responses full | 529 | `overloaded_error`, `Retry-After: 1` |
| Engine unavailable or failed | 503 | `api_error`, `Retry-After: 2` |
| Request deadline | 504 | `api_error` |

`/v1/decisions` reports the same cases in OpenAI's
`{"error": {"message", "type", "param", "code"}}` shape (field errors are 400
with the first error's message and dotted `param`), except authentication,
which OpenJev answers before the route in the System One shape.

Every response carries `X-Request-ID` and `X-TypeSafe-Request-ID` (equal) and,
except authentication refusals, `Server-Timing`.

### Compatibility evidence

`test/fixtures/openjev/fixtures.json` holds 50 exchanges recorded from OpenJev
1.1.0 (`razorback16/openjev` `779a804`) with a stub engine, by
`tools/record_openjev_fixtures.py`. `test/serving_http.py` replays each one
against `jb-serve`'s coordinator over real sockets and compares status,
identity headers, `Retry-After` and body: exactly for answers and errors,
and by type, location, message, input and context for 422 lists.

Five cases depend on OpenJev's own engine or web stack and are tested
separately instead (`DIVERGENT` in the test):

- 529 and 503 are produced by a full queue and a failed engine rather than by
  a stub exception. Status, error type and `Retry-After` match; the message
  names Jev Bush.
- The request body limit is the transport's (1 MiB in `jb-serve`, OpenJev's
  default is 64 MiB) and its 413 body is the transport's.
- Unrouted paths get the transport's 404 body, not FastAPI's.

Other known differences: a JSON syntax error's 422 position and message come
from yyjson, not Python's `json`; duplicate object keys and nesting deeper
than 64 are rejected (Python keeps the last key, the library the first); a
`/v1/models` description is Jev Bush's own; Jev Bush's noise seeds hash the
request as sent, while OpenJev hashes its re-serialized model, so `samples > 1`
answers are reproducible per server rather than equal across the two.

### Event backends

`jb-serve` runs on Keel, built with Keel's default readiness backend: epoll on
Linux, kqueue on macOS. That is the backend every qualification receipt used,
and the only one supported for service. `BACKEND=pollcomp` builds Keel's
portable completion backend instead; `make serving-completion-sanitize` (in CI
on Linux) runs the serving, HTTP, example and `jb-mcp` suites over it under
ASan/UBSan, so the completion path stays equivalent, but it is not qualified
for service. io_uring and IOCP are neither built nor tested.

One difference is by design: Keel detects a client's hangup promptly on epoll,
kqueue and Linux poll or pollcomp. On pollcomp elsewhere it checks suspended
connections once a second, so a short decision may finish before a
disconnected client is seen; it is still released, at the latest by its
deadline.

`jb-serve` reports what answers at startup, as one JSON line on stderr
(`{"type":"build","kernels":…,"device":…,"math":…,"event_backend":…}`), and in
`/metrics` as `jb_serving_device{kind,uuid,math}` and
`jb_serving_build_info{kernels,event_backend}`.

## Lifecycle

One worker thread owns one library session and runs one decision at a time;
scale with processes (see `deploy/`). Requests are admitted into a bounded
queue (`JB_SERVE_QUEUED`, `JB_SERVE_RETAINED`, `JB_SERVE_PER_PRINCIPAL`) and
served FIFO. A queued request expires after `JB_SERVE_QUEUE_MS`; a running one
is cancelled at its deadline (`JB_SERVE_DEADLINE_MS`) within one transformer
layer and answered with 504. A client that disconnects cancels its decision
the same way. While a cancelled decision unwinds, the server stays ready: new
requests are admitted and queue behind it. The transport's own cutoff sits 2 s
behind the deadline as a safety net.

A request error the library raises before inference began is the client's
(400) and the worker keeps serving. Any other failure leaves the session
unusable: the worker stops admitting, fails what it holds with 503 and exits 1,
and the supervisor restarts the process.

On SIGTERM the server stops admitting (503 `server draining`) and lets admitted
decisions finish; what remains at `JB_SERVE_SHUTDOWN_MS`, or on a second
signal, is cancelled with 503.

The session's schema-prefix cache is off by default. With
`JB_SERVE_PREFIX_CACHE=1` (which requires a key), the worker keeps the entry
only while consecutive requests come from the same authenticated principal
and clears it before anyone else's request runs, so no caller can observe
another's schema through timing.

Logs are one JSON line per admission, rejection and completion on stderr:
route, outcome, status, timings, token counts and result size. No request
body, state, questions, answers or key is ever logged.

## Service package

`deploy/` holds a systemd user-service template, an optional hardening
drop-in, an environment example and `activate.sh`, all copied from Inkleberry
Finn.

| Variable | Default | Meaning |
| --- | --- | --- |
| `JB_SERVE_MODEL` | required | Absolute checkpoint directory |
| `JB_TOKENIZER_SHA256` | required | `tokenizer.json` digest |
| `JB_WEIGHTS_SHA256` | required | Shard digests in shard order, comma-separated |
| `JB_API_KEY_FILE` or systemd credential `api-key` | required | Private (0600) key file; an inline `JB_API_KEY` is refused |
| `JB_SERVE_MODEL_NAME` | `diffusiongemma-26b` | Served model name |
| `JB_SERVE_PORT` | 8080 | Loopback port |
| `JB_SERVE_CONNECTIONS` | 64 | Open connections |
| `JB_SERVE_RETAINED`, `JB_SERVE_QUEUED`, `JB_SERVE_PER_PRINCIPAL` | 16, 8, 8 | Admission bounds |
| `JB_SERVE_QUEUE_MS`, `JB_SERVE_DEADLINE_MS` | 30000, 120000 | Queue wait and request deadline |
| `JB_SERVE_STALL_MS`, `JB_SERVE_SHUTDOWN_MS` | 5000, 30000 | Slow-reader and drain limits |
| `JB_SERVE_MAX_QUESTIONS` | 256 | Questions per request |
| `JB_SERVE_PREFIX_CACHE` | 0 | Principal-scoped prefix reuse |
| `JB_SERVE_BUILD_ID` | version | Build label in logs |
| `OMP_NUM_THREADS`, `OMP_PROC_BIND`, `OMP_PLACES` | | Worker thread placement |

Unknown `JB_SERVE_*` variables are refused. `jb-serve --check-config`
validates the environment without loading anything. The service notifies
systemd when it listens, keeps the watchdog while ready, and drains on SIGTERM.

## Verification

| Check | Covers |
| --- | --- |
| `make serving-check` (in `make check`) | Lifecycle core with a barrier-controlled fake provider; supervisor fencing; the OpenJev fixtures and behaviours over real sockets; configuration and credentials; the `examples/http/` clients (`make http-examples-check`) |
| `make serving-sanitize`, `make serving-thread-sanitize` | The same under ASan/UBSan and TSan |
| `make serving-install-check` (in `make install-check`) | Installed server, licenses and templates |
| `make lint` | Transport/library boundaries, dependency pins and the copy register |

These are CPU lifecycle and protocol checks with a fake provider. They do not
qualify a model, throughput or a deployed service; that is
[serving qualification](serving-qualification.md) (`make qualify-http`,
`make qualify-service`, `make benchmark-serving`), whose status is in
[release readiness](release-readiness.md).
