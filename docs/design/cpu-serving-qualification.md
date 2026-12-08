# CPU serving qualification (0.5.0)

Status: **adopted** 8 December 2026. 0.5.0 is a CPU serving qualification
release. It asks two questions:

1. Does `jb-serve` stay correct under sustained load?
2. How far does the worker-per-process design scale?

CUDA serving and its GPU reservation guard stay together as a later
qualification milestone. No inference code, numerics or HTTP behaviour change
here; any defect a run exposes is fixed in a separate, labelled change.

**Host:** `core`, an AMD Ryzen Threadripper 9980X (64 cores, 128 threads,
AVX-512), with the pinned NVFP4 checkpoint and nothing else heavy running. The
CPU is reserved for these runs. The tools check for competing load first and
record it.

## 1. Eight-hour soak

`tools/soak_serving.py` drives one owned `jb-serve` for eight hours and writes
`docs/validation/serving-soak-DATE.{json,md}`.

### Load

Closed-loop clients send a seeded mix of three request sizes:

- small: the example request;
- medium: 8–16 mixed questions;
- large: about 1,800 prompt tokens with `samples=4`.

Disturbances are injected into the mix:

- **Disconnects:** 2% of requests close before the response headers.
- **Cancellations:** 2% close while the decision is queued or running.
- **Queue saturation:** a burst every 10 minutes oversubscribes the retained and
  queued limits. The overflow must get 529 with `Retry-After: 1`.
- **Rejections:** a few over-context requests must get 400.

### Correctness

- **Answers.** Before the soak, the tool records `jb decide` reference answers
  for 24 requests. During the soak, every response to one of those requests
  must equal its reference byte for byte, including responses under load and
  after cancellations.
- **Accounting.** `/metrics` is scraped every minute. At the end:
  - admitted = retired = the sum of outcomes;
  - the client-side counts by status match the server's counters;
  - no job is still retained, and the server stays ready throughout.

### Resources

Every minute the tool samples:

- RSS and PSS (the checkpoint is a shared file mapping, so PSS is the per-process
  cost);
- open file descriptors and thread count;
- `/health/ready`.

**Acceptance:** after the first hour, the RSS and descriptor counts show no
upward trend beyond a stated bound (a least-squares slope under 1 MiB/h and
under 1 fd/h).

### Shutdown

At the end the tool sends SIGTERM under load. The in-flight requests get
complete 200 or 503 responses, the process exits 0 within the shutdown grace,
and nothing is left in the process group.

### Reported

- Throughput (decisions/s) and p50/p95/p99 latency per 10-minute window and
  over the whole run.
- The outcome counts.
- The resource series, as a compact summary with the raw samples attached.

## 2. Process-scaling benchmark

`tools/benchmark_serving.py` gains a sweep at a fixed CPU budget of 64 physical
cores, written as `docs/validation/serving-scaling-DATE.{json,md}`.

**Configurations** (processes × OpenMP threads), each process pinned to a
disjoint core range: 1 × 64, 2 × 32, 4 × 16 and 8 × 8.

**Load:** closed-loop clients at 1, 2 and 4 per process, using the soak mix
without disturbances. Ten minutes per point after warm-up.

**Measured:**

- throughput;
- p50/p95/p99 latency;
- RSS and PSS per process;
- the page-cache share of the mapped checkpoint;
- the startup time.

**Microbatching decision.** At the best configuration, compare
`jb MODEL eval` with `JB_MICROBATCH=1` and `=4` at equal threads.

- If the library's batch path gives at least a 1.3× throughput gain on
  same-schema requests, a `JB_SERVE_MICROBATCH` milestone is worth its cost.
- Otherwise the receipt records the measurement and the item is closed.

The outcome is a recommended deployment shape (processes, threads, placement,
queue limits per process) that the operations guide cites.

## 3. Operations guide and HTTP examples

- **`docs/serving-operations.md`:**
  - setup from `make install-serving`;
  - credentials, health and readiness probes, metrics and alerts;
  - capacity limits and how to size them from the benchmark;
  - overload behaviour (529, 503 and their `Retry-After` hints) and client retry
    guidance;
  - deadlines, graceful shutdown and drain;
  - recovery after an unusable session (supervised restart);
  - logs, upgrades and rollback with `deploy/activate.sh`;
  - running several processes behind a proxy.
- **`examples/http/`**, runnable and dependency-free:
  - `curl.sh` for `/v1/systemone` and `/v1/decisions`;
  - `client.py`, a standard-library client with retry on 529/503;
  - `openai_decisions.py`, which uses the OpenAI SDK when it is installed and
    skips cleanly when it isn't.

  `make check` runs the scripts against the CPU fake host, so the examples
  cannot drift from the API.

## 4. Unattended release gate

The repository is public. A GitHub Actions runner on `core` would execute any
workflow a pull request can add that targets its labels. Approval settings and
interaction limits reduce that risk, but they expire and depend on a human
reading every diff.

The settings applied on 8 December 2026:

- outside contributors' workflows require approval;
- only collaborators may open PRs or issues, until 8 June 2027.

**Proposal (needs the maintainer's approval): a pull-based gate with no runner.**
`deploy/release-gate/` gets a systemd user service and timer for `core`, plus
`tools/release_gate.py`. On each timer tick the script:

1. Lists `v*` tags with no gate receipt on their GitHub release.
2. Fetches the tag and verifies its signature against an allowed-signers file
   holding the maintainer's key. Unsigned or foreign tags are refused.
3. Checks the tag out into a fresh scratch directory and runs the gate steps of
   `model-release.yml`, at idle priority, after checking for competing load.
   The steps are the strict golden, strict invariance, library faults and
   concurrency, provider checks and `qualify-http`.
4. Uploads `model-release-TAG.{json,md}` and the HTTP receipt to the release with
   `gh release upload`. The credential is a fine-grained token limited to this
   repository's contents. A failure uploads a failed receipt instead.

Nothing from GitHub can execute on `core`; only tags the maintainer signed run
there. `model-release.yml` stays as a manually dispatched alternative. Its
`push: tags` trigger goes, so tags stop queueing runs nobody picks up.

**Acceptance:** on a clean scratch directory, the gate resolves the pinned model
and dataset from their digests, runs, and publishes its receipt for a test tag
with no operator action. The test tag is a signed `v0.5.0-rc1` pre-release.

## Order of work

1. The soak and scaling tools. Their dry runs against the CPU fake go into
   `make check`.
2. The soak on `core`, then the scaling sweep. Each is reviewed before the next
   starts.
3. The operations guide and examples, sized from the sweep.
4. The pull-based gate, once approved: installed on `core` and proven with
   `v0.5.0-rc1`.
5. The 0.5.0 release, with the soak, scaling and gate receipts.
