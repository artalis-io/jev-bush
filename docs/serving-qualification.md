# Serving qualification

`make check` tests `jb-serve` against a CPU provider double (a fake): lifecycle,
protocol and OpenJev compatibility, but no model. This page covers the
qualification you run yourself on a real checkpoint, the tools that run it,
what each one proves and how its receipts are committed. It implements step 5
of the [verification design](design/verification.md). The
[release readiness matrix](release-readiness.md) records which claims have a
receipt.

None of the model-backed targets is in `make check` or CI; only the dry runs
against the CPU fake are (`qualify-http-dry-run`, `soak-serving-dry-run`,
`scaling-sweep-dry-run`). None touches an existing endpoint. Each tool starts its own servers in a process group it owns
(`tools/process_tree.py`), talks only to the ports those servers report, uses a
new random key for each run and stops everything it started when it finishes,
fails or is interrupted. Runs are seeded and can be replayed with the same
`--seed`.

| Target | Tool | Needs |
| --- | --- | --- |
| `make qualify-http MODEL=… THREADS=N` | `tools/qualify_http.py` | Checkpoint; `jb`, `jb-serve` |
| `make qualify-http-dry-run` | `tools/qualify_http.py --dry-run` | Nothing; uses `.build/serving/serving-http-host` |
| `make qualify-service MODEL=… THREADS=N QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host` | `tools/qualify_service.py` | Linux, a user systemd manager, checkpoint |
| `make benchmark-serving MODEL=… THREADS=N [PROCESSES=P] [CLIENTS=1,2,4]` | `tools/benchmark_serving.py` | Checkpoint; `jb-serve` |
| `make soak-serving MODEL=… THREADS=N [HOURS=8]` | `tools/soak_serving.py` | Checkpoint; `jb`, `jb-serve`; an otherwise idle host |
| `make soak-serving-dry-run` | `tools/soak_serving.py --dry-run` | Nothing; the fake |
| `make scaling-sweep MODEL=… [BUDGET=64]` | `tools/benchmark_serving.py --sweep` | Checkpoint; `jb`, `jb-serve`; an otherwise idle host with BUDGET physical cores |
| `make scaling-sweep-dry-run` | `tools/benchmark_serving.py --sweep --dry-run` | Nothing; the fake |

`QUALIFY_ARGS='…'` passes further options to the tool, for example
`QUALIFY_ARGS='--seed 7 --clients 8'`. Run a tool with `--help` for every option.

## HTTP qualification

```sh
make qualify-http MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=32
```

The tool hashes `tokenizer.json` and every shard. It records whether they are
the checkpoint pinned in `benchmarks/golden-fixture.json`. Pass
`--tokenizer-sha256` and `--weights-sha256` to require specific digests.
It then:

1. Runs `jb MODEL decide FILE` on every request first, so the CLI and the
   server never hold the model at the same time. Both run with the same
   `OMP_NUM_THREADS`, `OMP_PLACES` and `OMP_PROC_BIND` (`--threads`,
   `--omp-places`, `--omp-proc-bind`).
2. Starts `jb-serve MODEL 0` in development mode. The kernel picks a free
   loopback port and the tool reads it from the `{"port":N}` line. The digests
   are passed as `JB_TOKENIZER_SHA256` and `JB_WEIGHTS_SHA256`, and the key as
   `JB_API_KEY`.
3. Runs the actions below and records each one as passed, failed or skipped.
   A failed action does not stop the later ones.

| Action | Checks |
| --- | --- |
| `cli_reference` | `jb decide` answers every request and refuses the over-context request |
| `health_and_metrics_before` | `/health`, `/health/live`, `/health/ready`, `/v1/models`; a fresh server is ready and has admitted nothing |
| `collected_systemone` | **Every answer equals `jb decide` on the same request bytes.** The CLI result is rendered in OpenJev's shape: `noul` keeps `noul`, `choice` keeps `choice`, `probabilities` and `confidence`, `score` also keeps `legend`, and usage is `input_tokens` with `output_tokens: 0`. Both sides are rendered as compact JSON with key order kept, and the strings must be equal. Probabilities are compared as exact JSON numbers. A repeated request must give the same answer |
| `collected_decisions` | `/v1/decisions` equals `/v1/systemone` on the System One request the route builds (`translate()` mirrors `openjev.c`), and equals `jb decide` on that request |
| `concurrent_clients` | N clients (`--clients`) send the whole set N times in a shuffled order; every answer equals the sequential one |
| `reject_library_400` | A prompt longer than the 4,096-token context gets 400 with the library's message. It is counted as `rejected` and the server stays ready |
| `unauthorized_403_401` | A missing key gets 403 and a wrong key gets 401, on a decision route and on `/metrics`. Both are counted and nothing is admitted |
| `disconnect_before_headers` | A client that resets while its decision runs cancels it (`cancelled` +1); the next request gets the same answer as before |
| `queued_disconnect` | A queued request whose client resets is cancelled once. The running decision ahead of it still answers 200 |
| `metrics_after` | Admitted equals retired, the outcome totals add up to retired, and nothing is left queued, active or retained. Deltas from the first snapshot are recorded |
| `sigterm_drain` | SIGTERM while a decision runs: the client gets a complete HTTP answer (200, or 503 if cancelled by the shutdown) and the server exits 0 |
| `deadline_504` | A second instance, in service mode (`--serve`, key from a 0600 file, `JB_SERVE_DEADLINE_MS=--deadline-ms`, default 50): a long decision gets 504 `api_error`, is counted as `deadline`, and the server stays healthy and exits 0 |

The request set is `examples/request.json` and `--generated` (default 12)
seeded requests: `noul`, `choice` and `score` questions, alone and mixed, with
`samples` 1, 2 and 4. Each body is written to a file and passed to `jb decide`
as exactly the bytes that are posted, so noise seeds, which hash the request
as sent, agree. The long request used for disconnects, drain and the deadline
is about 1,800 tokens with `samples: 8`.

At the end the tool checks that `jb`, `jb-serve` and the model files have not
changed during the run.

### Dry run

```sh
make qualify-http-dry-run
```

This runs every action except `cli_reference` against the fake
(`.build/serving/serving-http-host`, which `make` builds). The fake's
`__slow__`, `__reject__` states stand in for long and over-context requests.
It proves only that the tool and the lifecycle actions work. The fake is not
the model, so CLI equality is **not** checked, and the receipt lists
`cli_reference` as skipped with that reason. It takes about two seconds and
writes `.build/qualification/http-qualification-dry-run.{json,md}`.

### What HTTP qualification does not prove

- Model quality, or agreement with OpenJev's PyTorch reference. That is
  `eval/` and the golden fixture.
- Answers on other thread counts, kernels or hosts. Strict scalar results are
  canonical, but the receipt covers only the recorded build and placement.
- `/v1/decisions` with non-ASCII text or boolean choice values: the
  translation is mirrored for string values only.
- Throughput (see the benchmark and the scaling sweep), long-running stability
  or memory growth (see the soak), or the prefix cache
  (`JB_SERVE_PREFIX_CACHE`, which needs service mode).
- Anything about a network beyond loopback.

## Service qualification (manual)

Decision ([verification design §7](design/verification.md#7-decisions)): this
is a documented procedure that the maintainer runs on a Linux host with a user
systemd session. The receipt is committed afterwards.

Prerequisites: Linux, `systemctl --user` working in the session (log in
normally, or `loginctl enable-linger $USER`), `systemd-run`, `flock`,
`sha256sum`, `realpath` and `curl`, the checkpoint, and a built tree. Run as
the user that will own the service, never as root.

```sh
make qualify-service MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=32 \
     QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host
```

The tool refuses to run without `--yes-i-own-this-host` (which the variable
passes), on anything but Linux, as root, without a user manager, or if any path
or unit of its new instance already exists. The steps:

1. Choose a new instance `qual-<10 hex digits>` and a free loopback port.
2. Build a staged install with
   `make install-serving DESTDIR=<scratch> PREFIX=/release`, or use `--stage DIR`
   for an extracted release that has `bin/jb-serve` and `share/jev-bush/`.
   Copy it twice, into
   `~/.local/share/jev-bush/<instance>/releases/{a,b}`. Each copy gets its own
   `RELEASE` marker and a `SHA256SUMS`, and the trusted digest of that file is
   kept.
3. Write `$XDG_CONFIG_HOME/jev-bush/<instance>.env` (`JB_SERVE_MODEL`, the
   digests, `JB_SERVE_PORT`, `OMP_*`) and the 0600 key file `<instance>.key`.
   Install the unit as the instance-specific file
   `$XDG_CONFIG_HOME/systemd/user/jev-bush@<instance>.service`, copied from the
   release, so the shared `jev-bush@.service` template is never touched.
   `daemon-reload`.
4. Start an independent `systemd-run --on-active=60min` timer that stops the
   instance if the controller dies.
5. Run `jb-serve --check-config` under `systemd-run`, with the environment file
   and the credential, and require `{"status":"valid"}` on the chosen port.
6. Activate release `a` with `share/jev-bush/activate.sh`, then check
   that the unit is active, its main PID runs `releases/a/bin/jb-serve`,
   `STATUS=Serving 127.0.0.1:<port>`, `/health/ready` and `/health` answer,
   and one System One decision (`examples/request.json`) answers 200.
7. SIGKILL the main PID. `Restart=on-failure` must start a new PID with
   `NRestarts >= 1`, it must be ready again, and the decision must be identical.
8. Activate release `b`, which must be ready with the identical decision. Then
   activate `a` again (rollback): `current` must point at `a` and the decision
   must still be identical.
9. Stop the unit and check that no worker remains.
10. Always, even after a failure: stop the unit and the timer, remove the unit
    file, environment, key and instance directory, `daemon-reload` and
    `reset-failed`. If the worker cannot be stopped, the files are left for
    inspection and the timer stays armed. The receipt says so.

Not exercised: host reboot and start at boot, the optional `hardening.conf`
drop-in, a release that fails to start, and a bad checksum. Watchdog expiry is
in the live checks below.

## Live service checks (manual)

The same kind of procedure, with `tools/qualify_service_live.py`: throwaway
instances `live-<8 hex digits>-{a,b,u}`, each installed from a staged
`make install-serving` tree and activated through `activate.sh` under the
shipped template, on loopback ports the kernel picked, all removed at the end
(with cleanup timers armed). It needs Docker for the proxy, and a `jb-serve`
built with OpenMP:

```sh
make OMPFLAGS=-fopenmp jb jb-serve
make OMPFLAGS=-fopenmp qualify-service-live MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 \
     QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host [QUALIFY_ARGS="--cpus-a 0-15 --cpus-b 16-31"]
```

| Check | What happens | Passes when |
| --- | --- | --- |
| `unusable` | Unit `u` runs the fault host (`test/serve_fault_host.c`: `jb-serve`'s own main over the provider double, never packaged) as its `jb-serve`; a `__poison__` request | 503; the process exits 1 by itself (`Result=exit-code`); a new process starts no sooner than `RestartSec`; a decision succeeds |
| `affinity` | Units `a` and `b` with a `CPUAffinity=` drop-in each and `OMP_NUM_THREADS` equal to the set's size; both serve decisions for 60 s while every thread's last CPU is sampled | systemd applied each set; every thread's mask is inside its set and together they cover it; no sample outside |
| `proxy` | HAProxy (the pinned `haproxy:3.2` image, a throwaway container on the host network) with the [operations guide's](serving-operations.md#proxy) backend; four clients send decisions while each unit in turn is set to `drain`, waited idle, restarted, waited ready and set `ready` | Every answer 200 and identical; both units served |
| `watchdog` | Unit `a`'s worker is SIGSTOPped | Timed out between half of `WatchdogSec` and all of it (`Result=watchdog`); restarted no sooner than `RestartSec`; the same answer afterwards |

The unit's state (`SubState`, `Result`, `NRestarts`, `MainPID`) is polled every
0.1 s on the monotonic clock, so the times do not depend on the user journal;
its lines are attached when readable. `--checks` runs a subset. Run from a
`git archive` with `JB_SOURCE_REVISION=<commit>` so the receipt names the
source.

## Benchmark

```sh
make benchmark-serving MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=16 PROCESSES=2 CLIENTS=1,2,4
```

The tool starts one `jb-serve` and runs `--requests` decisions (default 32,
after `--warmup` 4) at each concurrency level in `CLIENTS`. With `PROCESSES` >
1 it then starts that many servers, each on its own kernel-assigned port with
`OMP_NUM_THREADS=THREADS` and `OMP_PLACES={first}:THREADS:1`. Process *i*
starts at CPU `--first-cpu + i × --cpu-stride` (the stride defaults to
`THREADS`), so the ranges do not overlap. It drives all the servers together.
The receipt records throughput and p50/p95/p99 latency (client wall clock), the
server's `Server-Timing` model time, and the placement of each process.

Every request must answer 200 and every repetition must give the same answer.
Otherwise the run fails, and the timings are kept but not claimed. There is no
`--port` option. A server runs one decision at a time, so more clients than
processes measure queueing. Each process loads the model, so check the memory
before raising `PROCESSES`. `--dry-run` measures the fake and only exercises
the tool. A benchmark receipt is optional for v0.4.0.

## Soak

```sh
make soak-serving MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=32   # 8 hours
```

The 0.5.0 soak ([design §1](design/cpu-serving-qualification.md#1-eight-hour-soak)).
The tool first checks for competing load: a 1-minute load average above
`--max-load` (2), another process using more than one core, or a GPU compute
process in `nvidia-smi`. It refuses to start unless `--allow-shared` is given,
and records what it saw either way. Then it:

1. Runs `jb MODEL decide` on its 24 reference requests: the example request
   (small), 15 requests of 8–16 mixed questions (medium) and 8 requests of
   about 1,800 prompt tokens with `samples: 4` (large).
2. Starts one `jb-serve --serve` (service mode, so the limits are explicit):
   `JB_SERVE_RETAINED=16`, `QUEUED=8`, `PER_PRINCIPAL=16`, `DEADLINE_MS` and
   `QUEUE_MS` 600000, `SHUTDOWN_MS=30000` (`--retained`, `--queued`,
   `--deadline-ms`, `--shutdown-ms`), key in a 0600 file, same OpenMP
   placement as the CLI.
3. Drives it for `HOURS` with `--clients` (4) closed-loop clients sending the
   seeded mix (small/medium/large 0.5/0.35/0.15, `--mix`), with disturbances:
   2% disconnects straight after sending, 2% cancellations (a large request
   reset after 10–70% of the recent large-request latency, so it is queued or
   running), 0.5% over-context requests (400, or 529 with `Retry-After: 1`
   if one arrives while the server is full, since context length is checked
   after admission), and a burst of retained + queued large
   requests every 10 minutes. Rates and intervals have options (`--help`).
   A disturbance kind not seen by a quarter of the run is injected once (again
   if a forced cancellation came too late); the receipt lists these.
4. Every minute scrapes `/metrics` and `/health/ready` and samples the
   server's RSS, PSS, descriptors and threads. The JSON receipt is rewritten
   atomically after each sample.
5. Stops the clients, waits for the server to go idle, reconciles the
   accounting, then starts the clients again and sends SIGTERM under load.

**Passes when all of these hold** (the receipt has one gate for each):

| Gate | Condition |
| --- | --- |
| `answers_and_statuses` | Every 200 equals its `jb decide` reference byte for byte (OpenJev rendering, as in HTTP qualification), every 529 has `Retry-After: 1`, every over-context request gets 400 with the library's message, and nothing else (no other status, no connection error) happens. A mismatch is recorded with the request name, the tool's sequence number and the server's `X-Request-Id` |
| `accounting` | Admitted = retired = the sum of outcomes; nothing queued, active or retained; rejected outcomes and 400s equal the client's 400s; the client's 200s ≤ `ok` outcomes, and the surplus plus `cancelled` ≤ the client's resets; 529s between the client's 529s and that plus the resets; decision requests between sent − resets and sent; no deadline, backpressure, shutdown, provider or notification outcome; no 401/403/415/422/503/504. The bounds are needed because a reset can land before admission, while the job runs or after it finished |
| `ready_throughout` | Every `/health/ready` probe answered 200 and `jb_serving_ready` was 1 |
| `bursts` | Every burst got at least one 529 |
| `disturbances_exercised` | Each configured disturbance happened at least once |
| `shutdown` | At least one request was in flight at SIGTERM; each got a complete 200 (equal to its reference) or 503; the server exited 0 within `SHUTDOWN_MS` + `--shutdown-slack` (5 s for process teardown); no other process is left in the tool's process group |
| `resource_trend` | Least-squares slopes after the first hour (20% of the run if shorter than 2 h): RSS under 1 MiB/h and descriptors under 1 per hour |
| `artifacts_unchanged` | Present only if `jb`, `jb-serve` or the model changed during the run (then it fails) |

The receipt also reports throughput and p50/p95/p99 of the clients' answers
per 10-minute window and overall (by request size, and the burst answers
separately), the outcome counts, the bursts, and the resource series (summary
plus every raw sample). A run shorter than 8 hours says so
(`meets_spec_duration`). RSS and threads come from `/proc` on Linux, PSS from
`/proc/PID/smaps_rollup`, descriptors from `/proc/PID/fd`; elsewhere RSS and
threads come from `ps`, descriptors from `lsof`, and PSS is unavailable.

An interrupted soak still leaves its last checkpoint; the tool finalizes it as
`interrupted` (failed). It never overwrites a final receipt, and it moves a
stale checkpoint aside (`NAME.stale-MTIME.json`) rather than deleting it.

**Cancellations and readiness.** A decision that arrives while a cancelled one
is still unwinding is admitted and queued behind it, and `/health/ready` stays
200 ([lifecycle](serving-lifecycle.md), Readiness). A 503 `worker not ready` or
an unready probe in that window fails the soak; the receipt counts them under
`cancel_unready`. Until 0.5.0 the core refused such decisions; the soak found
it.

### Soak dry run

`make soak-serving-dry-run` (part of `make check`) runs nine seconds of load
(`--hours 0.0025`) against the fake: references are the fake's own first
answers (no CLI equality), large requests use its 400 ms `__slow__` state,
the limits are retained 8 and queued 4, and every interval scales with the
run (samples every max(0.5 s, run/30), windows of run/10, bursts every
run/3, trends after 20%). The resource slopes are reported but do not gate a
dry run. It takes about 15 seconds and writes
`.build/qualification/serving-soak-dry-run.{json,md}`.

## Scaling sweep

```sh
make scaling-sweep MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4   # BUDGET=64
```

The 0.5.0 process-scaling benchmark
([design §2](design/cpu-serving-qualification.md#2-process-scaling-benchmark)).
After the same competing-load check as the soak, the tool splits a budget of
`BUDGET` physical cores (`--budget-cores`, default 64) as P processes × T
threads for each shape in `--shapes` (default 1x64, 2x32, 4x16, 8x8):

- **Placement.** Physical cores come from `/sys/devices/system/cpu/*/topology`
  (or `lscpu`), one logical CPU per core, ordered by CPU number, so SMT
  siblings stay idle. Process *i* gets cores *i*·T to (*i*+1)·T − 1, as an
  explicit `OMP_PLACES` list with `OMP_PROC_BIND=close`, and on Linux its
  process affinity is set to the same CPUs. The receipt records the mapping
  and each process's CPUs. The load generator is not pinned.
- **Load.** For each clients-per-process level in `--clients` (1, 2, 4),
  closed-loop clients send the soak mix without disturbances for
  `--warmup-seconds` (60) and then `--seconds` (600). Throughput counts the
  answers that completed inside the measured interval.
- **Measured per point:** throughput, p50/p95/p99, RSS and PSS per process (PSS
  on Linux), startup time of each process, and the page-cache share of the
  checkpoint shards (`mincore` on a read-only shared map; recorded as
  unavailable if that fails).
- **Correctness.** Every answer must be 200 and repeat identically within a
  shape. Agreement across shapes is recorded, not required, because the
  thread counts differ.
- **Microbatching.** With the servers stopped, `jb MODEL eval` runs one
  same-schema JSONL batch (`--microbatch-rows`, 64, the questions of one
  medium request with varying states) with `JB_MICROBATCH=1` and `4`, at the
  recommended shape's thread count on its first process's cores. Rows per
  second are computed from each run's time minus the time to load the model
  and evaluate an empty file. A ratio of at least 1.3 means a
  `JB_SERVE_MICROBATCH` milestone is worth its cost; otherwise the item is
  closed. `--skip-microbatch` leaves it out.
- **Recommendation.** For each shape its best point; among shapes within 5% of
  the best throughput, the fewest processes. Its concurrency *c* is the fewest
  clients per process reaching 95% of that shape's best. Limits per process:
  `JB_SERVE_QUEUED` = 2*c*, `JB_SERVE_RETAINED` = `PER_PRINCIPAL` =
  `QUEUED` + 2. The receipt states the rule with the result.

The sweep passes when every point ran without a failed request, a changed
answer or a non-zero exit. `make scaling-sweep-dry-run` (part of
`make check`) sweeps the fake with a 4-core budget (1x4, 2x2, 4x1) for 0.5 s
per point and skips microbatching; it takes about 15 seconds and writes
`.build/qualification/serving-scaling-dry-run.{json,md}`.

## On a GPU

`qualify_http.py`, `soak_serving.py` and `benchmark_serving.py` take
`--device cuda --gpu GPU-…` (pass them in `QUALIFY_ARGS`) to run `jb-serve`
with `JB_SERVE_DEVICE=cuda` on that one card
([design](design/cuda-serving.md), [operations](serving-operations.md#running-on-a-gpu)).
`jb-serve` and `jb` must be CUDA builds. The `jb decide` references still run on
the CPU (`JB_CUDA=0`), so a strict CUDA run is compared with strict CPU
answers byte for byte.

Each run is behind the idle-GPU guard (`tools/gpu_guard.py`, after Inkleberry
Finn's). Before the first server starts, the card must answer to its UUID, have
no compute process, show 0% utilization and at most 256 MiB in use. During the
run, the guard re-checks after every HTTP-qualification action, at every soak
sample and after every sweep point: a compute process on the card that the
tool did not start ends the run with a failed receipt instead of a skewed one.
The sweep also re-checks that the card is idle before each shape. A busy card
before the start is a refused run (`gpu_preflight` failed, no server started).
Work on other GPUs is recorded but does not count as competing load. The
receipts record the UUID, the preflight reading and, for the soak and sweep,
GPU memory per sample or point.

The soak adds two gates on a GPU: the card's memory in use must stay flat
(slope under 16 MiB/h after the warm-up), and the kernel log (`journalctl -k`)
must show no NVIDIA Xid error for the card during the run. A kernel log that
cannot be read fails the gate.

A fast CUDA build (`-ffast-math`) is qualified for agreement, not identity:

```sh
make qualify-http MODEL=... THREADS=32 \
  QUALIFY_ARGS="--device cuda --gpu GPU-… --cuda-math fast --jb /path/to/strict/jb"
head -n 40 DATASET.jsonl > rows.jsonl
STRICT_JB MODEL eval rows.jsonl > strict.jsonl
CUDA_VISIBLE_DEVICES=GPU-… FAST_JB MODEL eval rows.jsonl > fast.jsonl
tools/compare_answers.py strict.jsonl fast.jsonl \
  --min-label-agreement 0.85 --max-mean-total-variation 0.15
```

The references come from the strict `jb`. Each fast answer must be valid, with
the same decisions and candidates as strict. The labels must agree on at least
85% of the decisions, and the mean total variation must be at most 0.15. The
receipt records the largest single difference. Repeated and concurrent fast
answers must still be identical to the server's own.

`tools/gpu_guard.py --gpu GPU-…` prints the preflight on its own. `make
gpu-guard-check` (in `make serving-check`) tests the guard and the three tools
against a fake `nvidia-smi`; no GPU.

## Receipts

Every tool writes `NAME.json` (complete, machine-readable) and `NAME.md`
(summary) to `.build/qualification/` by default, or to `--report PATH.json`.
Nothing is written into `docs/` automatically, and an existing receipt is never
overwritten.

| Recorded | HTTP | Service | Benchmark | Soak | Sweep |
| --- | --- | --- | --- | --- | --- |
| Checkpoint and tokenizer digests, golden-fixture match | Yes | Yes | Yes | Yes | Yes |
| Git revision and dirty state, `VERSION`, compiler, binary SHA-256 | Yes (`jb-serve --version`, `jb` usage and `--selftest`) | Yes | Yes | Yes | Yes |
| CPU model, logical CPUs, OS | Yes | Yes | Yes | Yes | Yes, with the core topology |
| Thread placement | Yes | Yes | Per process | Yes | Per process |
| Each check, its result, timings, executed versus skipped | Yes | Per step | Per level | Per gate, window and sample | Per point |
| Request digests and seed | Yes | Probe digest | Yes | Yes | Yes |
| Competing load seen before the run | No | No | No | Yes | Yes |

The JSON never contains the key. Request bodies are synthetic. Server stderr
logs, which never carry payloads, stay in a scratch directory that is removed
at the end.

### Committing a receipt

1. Run from a clean tree on the commit being qualified. The receipt records the
   revision and says when the tree was modified.
2. Copy both files to `docs/validation/`, named by what was run and the date:
   `http-qualification-YYYY-MM-DD.{json,md}`,
   `service-qualification-YYYY-MM-DD.{json,md}`,
   `serving-benchmark-YYYY-MM-DD.{json,md}`,
   `serving-soak-YYYY-MM-DD.{json,md}`, `serving-scaling-YYYY-MM-DD.{json,md}`
   (the tools' default names, as the
   [0.5.0 design](design/cpu-serving-qualification.md) expects). Add a suffix such as `-epyc` when
   there are several on the same day.
3. Edit the Markdown only to add context: the host, why it was run, and a link
   to the JSON. Never edit results. A failed run is committed too, and a later
   fix gets a new receipt; earlier receipts are never rewritten.
4. Add the files to `config/package.json` (`source_files`), and update the
   matching row of [release readiness](release-readiness.md) with the link and
   status.
5. Do not commit raw logs, model files or anything with a credential.
