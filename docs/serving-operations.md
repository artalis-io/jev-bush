# Operating jb-serve

How to install, run, size, watch and upgrade [`jb-serve`](serving.md) on a
Linux host. The numbers come from two receipts on one host:
[the eight-hour soak](validation/serving-soak-2026-12-09.md) and
[the process-scaling sweep](validation/serving-scaling-2026-12-09.md). They
describe that host and that request mix; they are not a guarantee for yours.
Runnable clients are in [`examples/http/`](../examples/http/README.md).

## Shape of a deployment

- One `jb-serve` process loads the checkpoint, owns one library session and
  runs **one decision at a time**. Scale with processes, not threads.
- It listens on `127.0.0.1` only (fixed in `apps/serve/serve.c`). Remote
  clients, TLS and load balancing belong to a proxy on the same host.
- Each process is a systemd **user** service instance, `jev-bush@NAME`, with
  its own environment file, key, port, CPU placement and release directory.
- Processes on one host share the checkpoint's page cache; everything else is
  private to each process.

## Setup

Run these as the unprivileged user that will own the service, never as root.
The prerequisites are the ones `deploy/activate.sh` checks: `systemctl --user`,
`systemd-run`, `flock`, `sha256sum`, `realpath`, `curl` and `sed`.

### 1. Stage a release

```sh
make install-serving DESTDIR=$PWD/.build/stage PREFIX=/release
inst=w0 rel=0.5.0
base=$HOME/.local/share/jev-bush/$inst
mkdir -p "$base/releases"
cp -R .build/stage/release "$base/releases/$rel"
(cd "$base/releases/$rel" &&
 find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort |
 xargs sha256sum > SHA256SUMS)
sha256sum "$base/releases/$rel/SHA256SUMS"   # the trusted digest for activate.sh
```

`make install-serving` installs `bin/jb-serve`, the Keel, yyjson and llhttp
licenses, and `share/jev-bush/` (`jev-bush@.service`, `hardening.conf`,
`service.env.example`, `activate.sh`). `make install` does not include the
server. `activate.sh` accepts only a release under the instance's own
`releases/` directory, so each instance gets its own copy.

### 2. Environment and key

```sh
cfg=${XDG_CONFIG_HOME:-$HOME/.config}/jev-bush
mkdir -p "$cfg" && chmod 700 "$cfg"
cp "$base/releases/$rel/share/jev-bush/service.env.example" "$cfg/$inst.env"
(umask 077 && openssl rand -hex 32 > "$cfg/$inst.key")
```

Edit `$inst.env` (systemd `EnvironmentFile` syntax, never sourced by a shell):
`JB_SERVE_MODEL` (absolute checkpoint directory), `JB_TOKENIZER_SHA256`, and
`JB_WEIGHTS_SHA256` (one digest per safetensors shard, in shard order,
comma-separated), the port, limits and OpenMP placement.

| Variable | Default | Accepted | Notes |
| --- | --- | --- | --- |
| `JB_SERVE_PORT` | 8080 | 1–65535 | Loopback only |
| `JB_SERVE_CONNECTIONS` | 64 | 1–1024 | Open connections |
| `JB_SERVE_RETAINED` | 16 | 1–1024 | Jobs held at once: running, queued, and finished awaiting delivery |
| `JB_SERVE_QUEUED` | 8 | 1–1024, ≤ `RETAINED` | Jobs waiting for the worker |
| `JB_SERVE_PER_PRINCIPAL` | 8 | 1–1024, ≤ `RETAINED` | Per key; one configured key is one principal |
| `JB_SERVE_QUEUE_MS` | 30000 | 1–600000, ≤ `DEADLINE_MS` | Longest wait in the queue |
| `JB_SERVE_DEADLINE_MS` | 120000 | 1–3600000 | From arrival to answer |
| `JB_SERVE_STALL_MS` | 5000 | 1–600000 | A client that stops reading its response |
| `JB_SERVE_SHUTDOWN_MS` | 30000 | 1–60000 | After SIGTERM, how long admitted decisions may run before the rest is cancelled |
| `JB_SERVE_MAX_QUESTIONS` | 256 | 1–1024 | Questions per request |
| `JB_SERVE_MODEL_NAME` | `diffusiongemma-26b` | `[A-Za-z0-9._-]`, under 128 | Name in responses |
| `JB_SERVE_BUILD_ID` | version | `[A-Za-z0-9._-]`, up to 64 | `build_id` in logs |
| `JB_SERVE_PREFIX_CACHE` | 0 | 0 or 1 | See [serving](serving.md#lifecycle) |
| `JB_SERVE_DEVICE` | `cpu` | `cpu` or `cuda` | See [running on a GPU](#running-on-a-gpu) |
| `JB_SERVE_CUDA_MATH` | `strict` | `strict` or `fast`, with `cuda` | Must name the build's math mode |
| `JB_SERVE_GPU_MARGIN_MIB` | 2048 | 1–1048576, with `cuda` | Free GPU memory required beyond the checkpoint |

Zero, empty or out-of-range values, an unknown `JB_SERVE_*` variable, and any
of the relationships above being violated fail the configuration. Fixed in the
binary: request body 1 MiB (larger gets 413), answer 2 MiB, request read
timeout 10 s, and a transport cutoff 2 s after the deadline.

### 3. Credentials

The unit passes `$inst.key` as the systemd credential `api-key`
(`LoadCredential=`); `jb-serve` reads `$CREDENTIALS_DIRECTORY/api-key`, or
`JB_API_KEY_FILE` if set. The key file must be a regular file (no symlink),
not group- or other-accessible, owned by the service user or root, and hold
1–256 printable ASCII characters without spaces, optionally followed by one
newline. A `JB_API_KEY` environment variable is refused in service mode.

Clients send `Authorization: Bearer KEY`. No header gets 403, a wrong key 401.
Every `/v1/` route and `/metrics` need the key; `/health*` do not. There is one
key per process, so every client is the same principal: there are no
per-tenant limits.

### 4. Unit, check and start

```sh
units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
mkdir -p "$units"
install -m 0644 "$base/releases/$rel/share/jev-bush/jev-bush@.service" "$units/"
systemctl --user daemon-reload

systemd-run --user --quiet --wait --pipe --collect \
    --property="EnvironmentFile=$cfg/$inst.env" \
    --property="LoadCredential=api-key:$cfg/$inst.key" \
    "$base/releases/$rel/bin/jb-serve" --check-config
# {"status":"valid","port":8081,"model":"diffusiongemma-26b","shards":2,"prefix_cache":0,"device":"cpu","gpu":""}

# DIGEST: the SHA256SUMS digest printed in step 1
sh "$base/releases/$rel/share/jev-bush/activate.sh" "$inst" "$base/releases/$rel" DIGEST
systemctl --user enable "jev-bush@$inst"
loginctl enable-linger "$USER"   # start at boot without a login session
```

`--check-config` validates the environment and the key and checks that
`tokenizer.json` exists. It does not load or hash the checkpoint: a digest
mismatch shows up at start, which then fails. `activate.sh` refuses to run if
the installed unit differs from the release's template; drop-ins (below) do not
count as a difference. `hardening.conf` is an optional drop-in that needs
working unprivileged user namespaces; validate it on the target before use.

The unit, from `deploy/jev-bush@.service`:

| Setting | Value | Effect |
| --- | --- | --- |
| `Type=notify` | | Active only once the listener is bound (`READY=1`) |
| `TimeoutStartSec` | 600 s | Model load; about 46–50 s on the sweep host with a warm page cache |
| `WatchdogSec`, `WatchdogSignal` | 30 s, SIGTERM | Pinged while ready and while a drain finishes admitted decisions; the backstop for a hung worker |
| `Restart`, `RestartSec` | on-failure, 5 s | Not on exit 2 (`RestartPreventExitStatus=2`: bad configuration) |
| `StartLimitBurst`, `StartLimitIntervalSec` | 3, 600 s | Then the unit stays failed |
| `TimeoutStopSec` | 75 s | Above the longest drain (60 s `JB_SERVE_SHUTDOWN_MS` cap plus 5 s to retire cancellations); then SIGKILL to the control group |

## Health

| Route | 200 | 503 | Use |
| --- | --- | --- | --- |
| `GET /health/live` | `{"status":"live"}` while the event loop answers | never | Process liveness only |
| `GET /health/ready` | `{"status":"ready"}` | `{"status":"draining"}` after SIGTERM, else `{"status":"unready"}` | Routing and readiness |
| `GET /health` | `{"status":"ok"}` | `{"status":"draining"}` after SIGTERM, else `{"status":"engine_dead"}` | OpenJev's health check |

`/health/ready` and `/health` use the same condition: not shutting down, and the
worker is bound, healthy and not draining. A decision that is being cancelled
does not make the server unready; new requests queue behind it. Both turn 503
while SIGTERM drains the instance, with the body `draining`, and once the
session is unusable, with `unready` and `engine_dead`; the process then exits
on its own (see [recovery](#recovery-after-an-unusable-session)). OpenJev has no
drain state, so `draining` is a Jev Bush addition; clients that check only the
status code see no change. `/health/live` stays 200 throughout. Nothing listens
until the model is loaded, so probes get connection refused during startup.

## Metrics

`GET /metrics` (bearer key required) returns Prometheus text. For Prometheus,
use `authorization: {type: Bearer, credentials_file: ...}`. Counters reset when
the process restarts.

| Series | Type | Meaning |
| --- | --- | --- |
| `jb_serving_ready` | gauge | 1 while bound, healthy and not draining, as `/health/ready` |
| `jb_serving_active_jobs`, `jb_serving_queued_jobs`, `jb_serving_retained_jobs` | gauge | Running (0 or 1), waiting, held |
| `jb_serving_queue_capacity`, `jb_serving_retained_capacity` | gauge | `JB_SERVE_QUEUED`, `JB_SERVE_RETAINED` |
| `jb_http_retained_responses` | gauge | Response slots in use |
| `jb_serving_jobs_admitted_total`, `jb_serving_jobs_retired_total` | counter | Equal when idle |
| `jb_serving_jobs_total{outcome}` | counter | `ok`, `cancelled`, `deadline`, `backpressure`, `shutdown`, `provider`, `notification`, `rejected` |
| `jb_http_errors_total{status}` | counter | 400, 401, 403, 415, 422, 503, 504, 529 |
| `jb_http_requests_total`, `jb_http_decision_requests_total` | counter | All requests; `/v1/systemone` and `/v1/decisions` |
| `jb_http_responses_completed_total`, `jb_http_responses_aborted_total` | counter | Decision responses delivered; closed early (disconnects) |
| `jb_http_result_limits_total` | counter | Answers over the 2 MiB limit (400) |
| `jb_http_observation_dropped_total` | counter | Log records dropped because the log writer fell behind |
| `jb_serving_queue_wait_seconds`, `jb_serving_first_output_seconds`, `jb_serving_run_seconds` | histogram | Buckets 0.001, 0.01, 0.1, 1, 5, 30, 120 s |
| `jb_serving_input_tokens_total`, `jb_serving_prefill_tokens_total`, `jb_serving_prefill_seconds_total` | counter | Work done |
| `jb_serving_prefix_*` | gauge, counters | Prefix cache, only with `JB_SERVE_PREFIX_CACHE=1` |
| `jb_serving_device{kind,uuid,math}` | gauge | Always 1: `cpu` or `cuda`, the GPU UUID, `strict` or `fast` |
| `jb_serving_build_info{kernels,event_backend}` | gauge | Always 1: the library's CPU kernel tier (`avx512-exact`, `neon`, …) and Keel's event backend (`epoll`, `kqueue`, …) |

### Alerts

| Alert | Condition | Action |
| --- | --- | --- |
| Instance down | scrape fails, or `/health/ready` 503 for longer than a restart takes (watchdog 30 s, `RestartSec` 5 s, model load about 50 s) | Check `systemctl --user status`, the journal |
| Session fault | `increase(jb_serving_jobs_total{outcome=~"provider\|notification"}[5m]) > 0` | The process must restart; see recovery |
| Restart loop | the unit is `failed`, or `NRestarts` grows | Start limit reached; read the journal |
| Overload | `rate(jb_http_errors_total{status="529"}[5m]) / rate(jb_http_decision_requests_total[5m])` above your tolerance | Add processes or lower client concurrency |
| Deadline misses | `increase(jb_http_errors_total{status="504"}[15m]) > 0` | Queue or deadline too short for the load; see [deadlines](#deadlines-and-queue-wait) |
| Unavailable | `rate(jb_http_errors_total{status="503"}[5m]) > 0` outside a deploy | Draining or faulted instance |
| Authentication | `rate(jb_http_errors_total{status=~"401\|403"}[5m]) > 0` | A client with a wrong or missing key |
| Lost logs | `increase(jb_http_observation_dropped_total[1h]) > 0` | Journal or stderr too slow |

The histogram buckets are coarse: they show waits beyond 5, 30 and 120 s, not
percentiles. Use client-side latency for SLOs.

## Capacity and sizing

### What was measured

The sweep ran on an AMD Ryzen Threadripper 9980X (64 cores, 128 logical CPUs,
AVX-512) with the pinned NVFP4 checkpoint fully in the page cache. Its CPU
budget was the 60 physical cores on logical CPUs 4–63 (cores 0–3 and every SMT
sibling idle), beside a vLLM service using two GPUs. Each process got its own
contiguous cores, `OMP_PLACES` with one logical CPU per core,
`OMP_PROC_BIND=close`, and the same CPU affinity. The load was closed-loop
clients sending the soak mix (50% small, 35% medium, 15% large requests of
about 1,800 prompt tokens with `samples: 4`), 600 s per point after a 60 s
warm-up, with the server's default limits (`QUEUED=8`, `RETAINED=16`,
`QUEUE_MS=30000`, `DEADLINE_MS=120000`).

The best point of each shape at which every request was answered:

| Processes × threads | Clients per process | Decisions/s | p50 s | p95 s | p99 s |
| --- | --- | --- | --- | --- | --- |
| 1 × 60 | 1 | 0.275 | 3.1 | 9.6 | 10.5 |
| 2 × 30 | 2 | 0.422 | 8.3 | 20.7 | 22.8 |
| 4 × 15 | 2 | 0.515 | 13.6 | 34.4 | 37.3 |
| 6 × 10 | 1 | 0.543 | 3.1 | 35.4 | 37.5 |

More clients per process did not add throughput: at 4 clients per process,
2 × 30 had 11 deadline 504s, and 4 × 15 and 6 × 10 had 50 or more. 6 × 10 at 2
clients per process reached 0.577/s but with 35 deadline 504s. Narrower
processes trade single-request latency for throughput: one large request takes
longer on 10 threads than on 60. Same-schema microbatching gained 1.017×
(threshold 1.3×) and is not offered.

The soak ran one process with 32 threads and 4 closed-loop clients for 8 hours:
6,313 answered decisions (6,073 from the clients at 0.211/s, 240 in bursts),
client p50 16.4 s, p95 34.4 s, p99 79.9 s, with queueing; no failures, and the
server stayed ready throughout.

### Recommended shape on that host

From the sweep: **6 processes × 10 threads**, 1 concurrent request per process,
and per process `JB_SERVE_QUEUED=2`, `JB_SERVE_RETAINED=4`,
`JB_SERVE_PER_PRINCIPAL=4`. `QUEUED` is twice the saturating concurrency, so a
short burst waits instead of getting 529; `RETAINED` adds the running decision
and one finished answer awaiting delivery. Measured: 0.543 decisions/s for the
whole host, p95 35.4 s.

### Memory

| Per process | Size | Source |
| --- | --- | --- |
| Anonymous (private) memory | 18.6 GiB | sweep, every shape; 17.5–18.9 GiB over the 8 h soak |
| Checkpoint file mapping | 17.5 GiB, shared by all processes | sweep `Shared_Clean` |
| PSS at 1, 2, 4, 6 processes | 36.2, 27.4, 23.0, 21.5 GiB | sweep |
| RSS | 36.2 GiB | counts the shared mapping in every process: do not add RSS up |

Host memory needed ≈ P × 18.6 GiB + 17.5 GiB (once) + the rest of the host.
Keep enough free that the checkpoint stays in the page cache. In the soak the
kernel reclaimed most of the file-backed pages (RSS fell from 36.5 to 21.9 GiB)
while anonymous memory stayed between 17.5 and 18.9 GiB; that is page cache,
not a leak. Evicted pages are read back from disk as decisions touch them.
`fincore` on the shard files shows how much is resident.

### Worked example

Same host model, the soak mix, 60 cores available:

1. **Processes and cores.** 6 × 10 threads, one logical CPU per physical core:
   instance `w0` on CPUs 4–13, `w1` on 14–23, …, `w5` on 54–63.
2. **Memory.** 6 × 18.6 + 17.5 = 129 GiB, plus the operating system and
   anything else on the host. PSS per process ≈ 21.5 GiB.
3. **Throughput.** About 0.54 decisions/s in total (about 0.09/s per process,
   a mean of about 11 s of worker time per decision). Plan for less if your
   requests are larger.
4. **Client concurrency.** 6 in flight across the host (1 per process). More
   adds queueing, not throughput.
5. **Limits per process.** `QUEUED=2`, `RETAINED=4`, `PER_PRINCIPAL=4`.
6. **Queue wait and deadline.** The sweep's slowest decisions at 10 threads took
   about 37 s (p99 at one client per process), and a queued request can wait
   behind two of them. The default 30 s `JB_SERVE_QUEUE_MS` is shorter than
   one; for example `JB_SERVE_QUEUE_MS=80000` and
   `JB_SERVE_DEADLINE_MS=120000` (arithmetic, not measured).
7. **Startup.** About 46–50 s per process with a warm page cache; a cold read
   of the checkpoint is slower and was not measured.

### Caveats

- One host, one checkpoint, one request mix, a CPU budget that left four cores
  and all SMT siblings idle. A different CPU, memory bandwidth, cache,
  checkpoint or mix changes every number.
- Latencies are client wall clock over loopback, without a proxy or network.
- Points with 504s report latency over answered requests only.
- These are measurements, not a guarantee. Requalify on your host with
  `make scaling-sweep` and `make soak-serving`
  ([serving qualification](serving-qualification.md)).

## Overload and retries

| Status | When | `Retry-After` | Client |
| --- | --- | --- | --- |
| 529 `overloaded_error` | Queue, retained responses or per-key limit full | `1` | Retry with backoff |
| 503 `api_error` | Draining after SIGTERM, unusable session, worker not ready, or a server-side failure | `2` | Retry with backoff, preferably on another instance |
| 504 `api_error` | Queue wait or deadline passed, or the client stopped reading (`Output stalled`) | none | Do not retry automatically |
| 400, 401, 403, 413, 415, 422 | The request or key | none | Fix the request |

`/v1/decisions` uses OpenAI's error shape: `error.type` is `server_error` for
529, 503 and 504, with `error.code` `overloaded_error` or `api_error`. Status
and `Retry-After` are the same on both routes.

Client guidance:

- Retry only 529, 503 and connection failures before a response. A decision has
  no side effects, so a retry is safe.
- Wait at least `Retry-After`. Above it, use exponential backoff with full
  jitter, for example `max(Retry-After, uniform(0, min(30, 0.5 × 2^n)))`
  seconds after the n-th failure.
- Give every request a total time budget, and do not start a wait that would
  overrun it.
- Do not retry 504 in a loop: the server already spent the deadline. Retrying
  adds load to an instance that is behind.
- Closing the connection cancels the decision, queued or running, within one
  transformer layer.

[`examples/http/client.py`](../examples/http/client.py) implements this. The
OpenAI SDK retries 408, 409, 429 and every 5xx (including 504) twice by
default and honours `Retry-After`.

## Deadlines and queue wait

- A request's deadline is `JB_SERVE_DEADLINE_MS` after it arrived. A request
  that is already past it when admitted gets 504.
- A queued request expires after `JB_SERVE_QUEUE_MS` in the queue and gets 504
  with `Request deadline exceeded`, the same message as a running decision
  that passes its deadline. The `deadline` outcome in `/metrics` and the logs
  covers both.
- A running decision is cancelled at its deadline between transformer layers
  and answered with 504. The transport's own cutoff is 2 s later.
- Requests are served FIFO; `priority` is accepted and ignored.
- Set `QUEUE_MS` from the slowest decision you expect times the queue depth, and
  `DEADLINE_MS` at least `QUEUE_MS` plus that decision. The 504s in the sweep's
  saturated points came from the 30 s default queue wait, not the 120 s
  deadline: no answered request there took more than 67 s, and the slowest
  small requests (about 3 s of work) took 31–33 s, a full queue wait.

## Shutdown and drain

On SIGTERM or SIGINT (`systemctl --user stop`, or the watchdog):

1. systemd is told `STOPPING=1`; readiness and `/health` turn 503 with the body
   `draining`.
2. Admission stops: new decision requests get 503 (`server draining`,
   `Retry-After: 2`).
3. Decisions already admitted, running or queued, keep running in FIFO order
   and their clients get their 200s. Queue waits still expire after
   `JB_SERVE_QUEUE_MS`.
4. When every response is retired the process exits 0.
5. At `JB_SERVE_SHUTDOWN_MS` after the signal (default 30 s, at most 60 s),
   whatever is still queued or running is cancelled and its clients get 503.
   A second SIGTERM or SIGINT does this at once. Cancelled decisions have 5 s
   (or `JB_SERVE_SHUTDOWN_MS`, if shorter) to retire; the process then exits 0,
   or 1 if any remain.

Size `JB_SERVE_SHUTDOWN_MS` for the queue you allow: with `JB_SERVE_QUEUED=8`
and 5 s decisions, a full queue needs about 45 s, so the default 30 s cancels
its tail. Raise it (at most 60 s; `TimeoutStopSec=75s` covers that plus the
cancellation grace), or stop routing to the instance at the proxy and wait for
`jb_serving_retained_jobs` to reach 0 before stopping it. Until 0.5.0, SIGTERM
cancelled every admitted decision.

## Recovery after an unusable session

A request error the library reports with the session still ready (400) and a
clean cancellation leave the session usable. Any other failure inside the
library marks it unusable: the worker stops admitting, the request and anything
queued fail with 503, and `jb_serving_jobs_total{outcome="provider"}` counts
them. There is no in-process recovery; the process must be replaced.

`jb-serve` replaces itself: it stops admitting (503 `worker not ready`),
answers and retires every remaining response, logs `Provider session
unusable; exiting so the process is restarted` and exits 1. Under the unit,
`Restart=on-failure` starts it again after 5 s; after three starts in 600 s the
unit stays failed. Outside systemd, any supervisor that restarts on a non-zero
exit does the same. Until 0.5.0 the process stayed up and unready until the
watchdog stopped it. The watchdog remains the backstop for a worker that hangs.
On a live unit ([receipt](validation/service-live-2026-12-12.md)), a SIGSTOPped worker
timed out 18 s later (between half of `WatchdogSec` and all of it, since
`jb-serve` pings every half interval); systemd sent SIGTERM with SIGCONT, the
worker drained and exited 0 without needing SIGKILL, and the unit restarted it
5 s later with `Result=watchdog`. Both the unusable-session exit and the
watchdog were exercised under the shipped unit
([live checks](serving-qualification.md#live-service-checks-manual)).

Exit codes: 0 clean shutdown; 1 startup failure (model, digests, listener), an
unusable session, or an incomplete shutdown (`Serving stopped with
incomplete/failed lifecycle; process restart required`); 2 invalid
configuration, which is not restarted.

## Logs

`jb-serve` writes to stderr (the journal under the unit). It never logs request
bodies, state, questions, answers or the key.

One JSON line per request event, `"type":"request"`, `"schema_version":1`:

| Field | Values |
| --- | --- |
| `event` | `admitted`, `rejected`, `finished` |
| `route` | `systemone`, `decisions` |
| `request_id` | `req-<process namespace>-<n>`, also the `X-Request-ID` response header |
| `build_id`, `model_id` | `JB_SERVE_BUILD_ID` or the version; the first shard digest |
| `outcome` | `pending`, `completed`, `rejected`, `cancelled`, `deadline`, `result_limit`, `backend_failure`, `disconnected`, `failed`, `shutdown` |
| `error_code` | `none`, `invalid_request`, `unauthorized`, `unsupported_media_type`, `admission_limited`, `unavailable`, `deadline_exceeded`, `transport_error`, `invalid_output`, `result_limit`, `backend_failure` |
| `http_status`, `response_complete` | Status sent; whether the response reached the socket |
| `native_called`, `cleanup_complete`, `native_reason`, `native_status`, `close_status`, `native_state` | Library-side detail |
| `elapsed_ns`, `queue_ns`, `first_output_ns`, `first_response_ns`, `run_ns` | Timings, `null` when not reached |
| `input_tokens`, `prefill_tokens`, `result_bytes` | Usage, `null` when not reached |

Library diagnostics appear as `{"type":"library","level":N,"message_bytes":N}`,
without the message. Startup and configuration failures are plain text lines,
such as `Invalid or missing service configuration: NAME` and `Provider startup
failed: status=N stage=N`. The log writer holds 64 records; beyond that, records
are dropped and counted in `jb_http_observation_dropped_total`.

```sh
journalctl --user -u jev-bush@w0 -o cat | grep '^{"schema_version"' | jq -c '{outcome, http_status, run_ns}'
```

## Upgrades and rollback

`share/jev-bush/activate.sh INSTANCE RELEASE_DIRECTORY TRUSTED_SHA256`:

1. Takes a per-instance lock and checks the release's `SHA256SUMS` against the
   trusted digest, and every file against `SHA256SUMS`.
2. Refuses if the installed unit differs from the release's template.
3. Runs `jb-serve --check-config` from the new release under `systemd-run`
   with the instance's environment and credential.
4. Stops the unit (a drain, as above), points `current` at the new release,
   starts it, and checks that the main PID runs the new binary, that systemd
   reports `Serving 127.0.0.1:PORT`, and that `/health/ready` answers.
5. On any failure it stops the unit, restores the previous `current` and starts
   it again if it was running.

Rollback is activating the previous release directory; releases are never
deleted. Each activation stops the instance and costs a model load (about
50 s). With several instances, activate one at a time: take it out of the
proxy, wait for `jb_serving_retained_jobs` 0, activate, and let readiness
return it. A unit-template change needs `daemon-reload` first, and
`activate.sh` refuses until the installed template matches.

## Running on a GPU

`JB_SERVE_DEVICE=cuda` serves from one GPU, and fails closed: a server asked
for a GPU never answers from the CPU
([design](design/cuda-serving.md)).

- **A CUDA build.** The release packages are CPU builds. Build `jb-serve` with
  `make CFLAGS='-O3 -DJB_CUDA' OMPFLAGS=-fopenmp LDLIBS='-lm -ldl -lpthread'`
  on Linux; it loads the CUDA driver and NVRTC at run time. A CPU build refuses
  `cuda` with exit 2, at `--check-config` too.
- **One GPU, by UUID.** `CUDA_VISIBLE_DEVICES` must be exactly one UUID
  (`GPU-…`, from `nvidia-smi -L`), or the configuration fails (exit 2). Several
  processes may share a GPU where its memory allows; each still has one worker.
- **Math mode.** `JB_SERVE_CUDA_MATH` names the build's math mode and must match
  it: the library fixes strict or fast at compile time (`-ffast-math` gives
  fast). Strict answers equal the CPU's bit for bit. Fast is an opt-in build,
  qualified for agreement with strict, not identity.
- **Startup checks.** Before the model loads, `jb-serve` checks that the visible
  device is that UUID, that NVRTC is not newer than the driver supports (NVRTC
  13.2 kernels do not load on a CUDA 13.0 driver), and that free GPU memory
  covers the checkpoint's `*.safetensors` bytes plus `JB_SERVE_GPU_MARGIN_MIB`.
  It logs one `{"type":"device",…}` line with the driver, NVRTC, compute
  capability and memory figures. A failed check exits 1 before loading.
- **After the load.** If the CUDA kernels did not compile or load on that device,
  the library would run on the CPU; `jb-serve` exits 1 instead. `jb --selftest`
  on the host reports the reason.
- **`cpu` stays on the CPU.** With `JB_SERVE_DEVICE=cpu` (the default) a CUDA
  build is told not to use a GPU (`JB_CUDA=0`).
- **Development mode** (`jb-serve MODEL PORT`) keeps the library's own choice
  unless `JB_SERVE_DEVICE` is set, which then applies as above.

`/metrics` reports the device as `jb_serving_device{kind,uuid,math}`, and the
CPU kernel tier and Keel event backend as
`jb_serving_build_info{kernels,event_backend}`; the same appear in the startup
`{"type":"build",…}` line on stderr.

## Several processes behind a proxy

### Instances

Each instance needs its own port, environment file, key file (the same key may
be copied into each) and release copy, and all must point `JB_SERVE_MODEL` at
the same checkpoint files so the page cache is shared. The template takes
OpenMP placement from the environment file, so per-instance threads go there:

```ini
# ~/.config/jev-bush/w0.env (excerpt)
JB_SERVE_PORT=8081
JB_SERVE_QUEUED=2
JB_SERVE_RETAINED=4
JB_SERVE_PER_PRINCIPAL=4
OMP_NUM_THREADS=10
OMP_PROC_BIND=close
OMP_PLACES={4}:10:1
```

`OMP_PLACES={4}:10:1` is ten places, logical CPUs 4 to 13. Pick one logical CPU
per physical core (`lscpu -e=CPU,CORE,SOCKET`); on the sweep host CPUs 0–63
are distinct cores and 64–127 their SMT siblings. `OMP_PLACES` binds only the
OpenMP threads. The sweep also set the process affinity, which the template
cannot take from the environment; add it as a per-instance drop-in:

```sh
systemctl --user edit jev-bush@w0     # creates jev-bush@w0.service.d/override.conf
```

```ini
[Service]
CPUAffinity=4-13
```

`CPUAffinity=` sets the scheduler affinity of the service's processes, which
needs no privilege, so it works in a user unit. Check it with
`systemctl --user show -p CPUAffinity jev-bush@w0` and
`taskset -acp $(systemctl --user show -p MainPID --value jev-bush@w0)` (every
thread). With `OMP_PROC_BIND=close` the OpenMP team, the main thread included,
pins itself to one CPU each while the model loads, so `taskset -cp` on the main
PID alone shows a single CPU. The places start at the first CPU of the unit's
set, so without the drop-in every instance's team would start at CPU 0
(measured in the [live checks](validation/service-live-2026-12-12.md)).
`AllowedCPUs=` (a cgroup cpuset) needs cpuset delegation to the user manager
and is not needed here. Outside systemd, `taskset -c 4-13` with the same
`OMP_*` variables does the same.

### Proxy

Run the proxy on the same host. It terminates TLS and passes the bearer key
through; `jb-serve` checks it. Balance with:

- **Least outstanding requests.** One decision runs at a time per process, so
  round-robin sends work to a busy instance while another is idle.
- **Readiness-gated.** Route only to instances whose `GET /health/ready` is 200.
  It needs no key.
- **Timeouts.** The server timeout must exceed `JB_SERVE_DEADLINE_MS` plus 2 s.
- **Pass 529, 503 and `Retry-After` through** unchanged, and do not count them as
  backend failures for passive health checks.

An HAProxy example, as the [live checks](validation/service-live-2026-12-12.md) run it
(HAProxy 3.2.28; a rolling restart of two units under four clients, every
answer 200):

```
backend jev_bush
    balance leastconn
    option httpchk GET /health/ready
    http-check expect status 200
    timeout server 125s
    default-server check inter 2s fall 2 rise 2 maxconn 3
    server w0 127.0.0.1:8081
    server w1 127.0.0.1:8082
    # ... w2 to w5
```

`maxconn 3` (one running plus `QUEUED`) keeps further requests in the proxy's
queue instead of turning them into 529s; `timeout queue` then bounds that wait.
`maxconn 1` would give one queue for the whole host, so no request waits
behind a large decision on one instance while another is idle; neither choice
was measured. Remove an instance from rotation before stopping or upgrading it
(in HAProxy, set its state to `drain`).

## Not supported

- TLS, HTTP/2 and pipelining: HTTP/1.1 over loopback only; Keel closes the
  connection after the first response when it sees pipelined input.
- Streaming: one collected JSON response per request.
- Multiple tenants: one key per process, one principal, no per-tenant quotas or
  isolation.
- Binding a non-loopback address.
- A service on Windows or macOS. macOS builds and runs `jb-serve` for
  development; the unit and `activate.sh` are Linux only.
- CUDA serving: implemented and failing closed ([above](#running-on-a-gpu)),
  but not yet qualified on a GPU; that is 0.6.0's reserved-GPU run.

## What is checked

| Check | Covers |
| --- | --- |
| `make serving-check` (in `make check`) | Lifecycle, OpenJev protocol, configuration, and `examples/http/` against the CPU fake (`make http-examples-check`); `JB_SERVE_DEVICE=cuda` refusals and the startup device check against a fake CUDA driver (`make serve-device-check`); the idle-GPU guard against a fake `nvidia-smi` (`make gpu-guard-check`) |
| [Soak receipt](validation/serving-soak-2026-12-09.md) | One process, 8 h: answers, accounting, memory and descriptor trend, SIGTERM under load |
| [Scaling receipt](validation/serving-scaling-2026-12-09.md) | Throughput, latency, memory and startup per shape on one host |
| `make qualify-service` ([procedure](serving-qualification.md#service-qualification-manual)) | One unit: activation, SIGKILL restart, upgrade and rollback |
| `make qualify-service-live` ([procedure](serving-qualification.md#live-service-checks-manual), [receipt](validation/service-live-2026-12-12.md)) | Watchdog expiry, the unusable-session exit, `CPUAffinity=` drop-ins, a rolling restart of two units behind HAProxy |

Not exercised anywhere: the `hardening.conf` drop-in, reboot and start at boot,
and a cold page cache.
