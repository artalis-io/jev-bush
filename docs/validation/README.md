# Validation receipts

Dated, machine-readable evidence. Each file names its inputs by hash;
a receipt describes the code it hashes, not later revisions.

## Formal models, 8 December 2026

Local run on macOS arm64 with the pinned TLC 1.7.4 and Lean 4.19.0 (see
[verification](../design/verification.md)). Each receipt lists every TLC
configuration with its expected disposition and distinct states, the Lean
theorems and the rejected missing-row mutant, and the source-map hashes.

| Scope | Passed | TLC configurations |
| --- | --- | --- |
| [admission](formal-admission-2026-12-08.json) | yes | 12 |
| [cancellation](formal-cancellation-2026-12-08.json) | yes | 18 |
| [classification](formal-classification-2026-12-08.json) | yes | 8 |
| [deadlines](formal-deadlines-2026-12-08.json) | yes | 20 |
| [handles](formal-handles-2026-12-08.json) | yes | 16 |
| [http-flow](formal-http-flow-2026-12-08.json) | yes | 18 |
| [logger](formal-logger-2026-12-08.json) | yes | 19 |
| [notification](formal-notification-2026-12-08.json) | yes | 10 |
| [prefix-scope](formal-prefix-scope-2026-12-08.json) | yes | 9 |
| [retirement](formal-retirement-2026-12-08.json) | yes | 6 |
| [ring](formal-ring-2026-12-08.json) | yes | 10 |
| [shutdown](formal-shutdown-2026-12-08.json) | yes | 12 |
| [startup](formal-startup-2026-12-08.json) | yes | 17 |

## Formal models, 10 December 2026 (0.5.1)

Same tools and host. The shutdown scope gained the 0.5.1 drain: closed admission
separate from cancellation, the C-exported `Drain*` tables, and an unusable
session ending the loop failed. The other scopes' models and tables are
unchanged (their source maps were re-pinned with review notes); their 8 December
receipts stand.

| Scope | Passed | TLC configurations |
| --- | --- | --- |
| [shutdown](formal-shutdown-2026-12-10.json) | yes | 16 |

## Model-backed qualification, 8 December 2026

On `core` (Threadripper 9980X, AVX-512, 32 OpenMP threads) with the pinned
NVFP4 checkpoint:

- [Release gate](model-release-2026-12-08.md): strict golden, strict
  invariance over 40 OpenJev rows, library fault recovery and concurrency,
  provider verification, cancellation and session reuse. All passed.
- [HTTP qualification](http-qualification-2026-12-08.md): every `jb-serve`
  answer equals `jb decide` byte for byte, plus concurrency, rejection,
  authentication, disconnects, metrics, drain and deadline. 13 of 13 actions
  passed.

- [Service qualification](service-qualification-2026-12-08.md): a throwaway
  `jev-bush@` user unit installed from `make install-serving`, `--check-config`,
  READY/STATUS, crash restart, activation of a second release and rollback
  through `deploy/activate.sh`, clean stop and full cleanup. Passed.

- [Live service checks](service-live-2026-12-12.md) (0.6.0, commit `68e6832`):
  under the shipped unit on `core`, the watchdog ends a SIGSTOPped worker
  (18.6 s, `Result=watchdog`) and the unit restarts it; the fault host exits 1
  after a poisoned session and is restarted after 5 s; two units with
  `CPUAffinity=` drop-ins keep every thread inside their sets; a rolling restart
  of both behind HAProxy 3.2.28 under four clients answers all 106 requests 200
  and identically. Passed.

The serving benchmark is optional and has no receipt.

## `jb-mcp` against a real `jb-serve`, 13 December 2026 (milestone 23)

On `core` (CPU, 32 OpenMP threads, built with GCC 13 from `git archive` of
`0064a70`), with the pinned NVFP4 checkpoint; vLLM stayed up on the GPUs.

- [Receipt](mcp-live-2026-12-13.json). `jb-mcp` drove a development-mode
  `jb-serve` over MCP:
  - `decide_with_jev_bush` returned answers and usage equal to `jb decide` on
    the translated System One request.
  - `system_one_with_jev_bush` returned answers and usage equal to `jb decide`.
  - A cancellation closed the connection; `jb-serve` counted the decision
    cancelled 0.22 s later, and the call got no reply.
  - A 1.5 s `timeout_ms` answered `timeout`, and the server cancelled that
    decision too.
  - The next call recovered and gave the first answer again.
  - Both processes exited 0; `jb-mcp` wrote only its two lifecycle lines.
- `make mcp-check` (26 tests) also passed on that host.

## CUDA serving, 12 December 2026 (0.6.0, milestone 19)

On `core`, GPU 1 (`GPU-e5f713d1-…`, RTX PRO 6000 Blackwell Max-Q, driver
620.70.10) reserved for the runs, with the vLLM service on the host stopped
through `hsctl` for the window. Built from `git archive` of the named commit
with `-DJB_CUDA` and OpenMP; strict unless marked fast (`-ffast-math`). The
commits after `ce690cc` on the branch changed only formal metadata, tests and
the sweep's idle check.

- [Strict HTTP qualification](http-qualification-2026-12-12-cuda-strict.md)
  (`ce690cc`): every `jb-serve` answer on the GPU equals `jb decide` byte for
  byte; lifecycle, drain and deadline. 14 of 14 actions passed.
- [Fast HTTP qualification](http-qualification-2026-12-12-cuda-fast.md)
  (`ce690cc`): 15 of 15 actions; fast against strict over 34 decisions, label
  agreement 0.941, mean total variation 0.030, largest difference 0.165.
- [Fast agreement, 40 rows](cuda-fast-agreement-2026-12-12.json) (`ce690cc`):
  `tools/compare_answers.py` on `jb eval` of the first 40 OpenJev test rows,
  strict against fast build on the GPU: 200 decisions, label agreement 0.900,
  mean total variation 0.091, largest difference 0.589 (bounds 0.85 and 0.15).
  The same figures as the 11 December measurement. Passed.
- [Soak, 4 h](serving-soak-2026-12-12-cuda.md) (`ce690cc`): 22,495 client
  decisions at 1.56/s with four clients, all nine gates passed; device memory
  flat (trend 0.000 MiB/h), no Xid errors.
- [Sizing sweep](serving-scaling-2026-12-12-cuda.md) (`cb0e7eb`): 1x64, 2x32
  and 4x16 at 64 cores, 18.9 GB of device memory per process. Throughput is
  1.5–1.7 decisions/s at every shape. Recommended
  2 × 32 threads, one client per process. Passed.
- **Failed, kept.** [Strict](http-qualification-2026-12-12-cuda-strict-3cbc21a.md)
  and [fast](http-qualification-2026-12-12-cuda-fast-3cbc21a.md) HTTP
  qualification from `3cbc21a` failed `sigterm_drain` and `deadline_504`:
  SIGTERM killed the CUDA server instead of draining it, because the driver's
  own thread, started in `cuInit` before `jb-serve` blocked the signal, took
  it. Fixed in `ce690cc`. The [first sweep](serving-scaling-2026-12-12-cuda-ce690cc.md)
  measured 1x64 and 2x32, then refused 4x16 because nvidia-smi still read the
  card 1% busy after the sweep's own servers exited; fixed in `cb0e7eb` with a
  settle period.

## 0.5.0 serving qualification

- [Serving soak, 8 December 2026](serving-soak-2026-12-08.md): **Failed** on
  one gate, `answers_and_statuses`. Two over-context requests sent just as a
  saturation burst began got 529 instead of 400. That is the server's documented
  order: context length is checked after admission. The tool's rule was wrong
  and is fixed. Over the 8 hours there were 6,364 decisions, every 200 equal to
  `jb decide` byte for byte, and no 503s from cancellations. Accounting,
  readiness, bursts, shutdown and the resource trends passed: RSS fell 0.9 MiB/h
  and descriptors stayed flat. A vLLM service shared the host's GPUs.
- [Serving soak, 9 December 2026](serving-soak-2026-12-09.md): **Passed**, all
  seven gates. It ran the corrected tool on the same binaries.
  - 6,313 decisions; every 200 equal to `jb decide`.
  - Disturbances: 110 disconnects, 116 cancellations, 47 bursts, 43
    over-context 400s and 116 over-context 529s at capacity.
  - No 503s from cancellations; ready throughout.
  - Shutdown: exit 0 in 1.4 s.
  - Anonymous memory flat at 18.6 GiB. RSS fell 14 GiB at 2.9 h when the kernel
    reclaimed file-backed checkpoint pages.
  - 0.21 decisions/s with 4 clients on 32 cores: p50 16 s, p95 34 s, p99 80 s.
  - The load clients retried immediately on 529, so the server answered about
    24,000 extra 529s while bursts drained. It counted them exactly. The tool
    now honours `Retry-After: 1`.
- [Process-scaling sweep, 9 December 2026](serving-scaling-2026-12-09.md):
  **Passed** after rescoring. Budget: physical cores 4–63 (60), with cores 0–3
  left to a vLLM service.
  - Throughput rises with processes: 0.27 decisions/s at 1×60, 0.42 at 2×30,
    0.52 at 4×15, 0.54 at 6×10, at the best point with no 504. The sweep ran
    `jb-serve` with its defaults, so the 504s at higher client counts were
    mostly queue-wait expiries (`JB_SERVE_QUEUE_MS`, 30 s), not the 120 s
    deadline. With `QUEUED=2`, raise `QUEUE_MS` above the longest decision;
    [operations](../serving-operations.md#capacity-and-sizing) gives the
    arithmetic.
  - Recommendation: 6 processes × 10 threads, 1 client per process,
    `JB_SERVE_QUEUED=2`, `JB_SERVE_RETAINED=4`.
  - Memory: each process holds about 18.6 GiB of private memory; the 17.5 GiB
    checkpoint mapping is shared, so per-process PSS falls from 36.2 GiB to
    21.5 GiB.
  - Answers identical across shapes.
  - Microbatching: 1.017× (bar 1.3×), so the `JB_SERVE_MICROBATCH` item is
    closed.
  - Rescored with `tools/benchmark_serving.py --rescore`. The run counted
    504s at over-capacity points as failures, and the recommendation
    rule let such points count; they are now measured separately and excluded.
    Its microbatching comparison included `timing_ms`; a 4-row spot check shows
    identical answers.
- The three serving receipts above recorded git's error as their source
  revision, because the build tree on `core` was a `git archive` export. Each
  now states the revision (`8404306`) and the tool versions; the tools take
  `JB_SOURCE_REVISION` for exported trees.
- [Unattended release gate, `v0.5.0-rc1`](model-release-v0.5.0-rc1.md), with
  its [HTTP qualification](http-qualification-v0.5.0-rc1.md): **Passed**.
  - The pull-based gate on `core` found the signed pre-release tag on its own,
    verified the maintainer's signature, built commit `a051f5b` in a fresh
    directory, and checked the model and dataset against the tag's own digests.
  - It ran the strict golden and 40-row invariance, library faults and
    concurrency, provider checks and `qualify-http` (13 of 13).
  - It uploaded these receipts to the release in 21 minutes, with no operator
    action, beside a vLLM service.
  - The pre-release has since been deleted; the signed tag and these copies
    remain.
- [Release gate, `v0.5.0`](model-release-v0.5.0.md), with its
  [HTTP qualification](http-qualification-v0.5.0.md): **Passed**. The gate's
  first run on a release: it deferred once because the host was busy, then
  qualified commit `7324393` and attached the receipts to the release in 18
  minutes.
- [Release gate, `v0.5.1-rc1`](model-release-v0.5.1-rc1.md), with its
  [HTTP qualification](http-qualification-v0.5.1-rc1.md): **Passed**. It
  qualified commit `0e3a9cc` (the 0.5.1 drain and unusable-session changes)
  in 18 minutes with no operator action. In `sigterm_drain`, the in-flight
  decision now finished with 200 before the process exited 0 (15 s); 0.5.0
  cancelled it with 503. The pre-release has since been deleted; the signed
  tag and these copies remain.
- [Release gate, `v0.5.1`](model-release-v0.5.1.md), with its
  [HTTP qualification](http-qualification-v0.5.1.md): **Passed**, on the same
  commit, 13 of 13 HTTP actions.
- [Release gate, `v0.6.0-rc1`](model-release-v0.6.0-rc1.md), with its
  [HTTP qualification](http-qualification-v0.6.0-rc1.md): **Passed**. It
  qualified commit `e10c05b` (0.6.0) in 23 minutes with no operator action.
  CPU steps only: the gate on `core` has no `gpu` card configured, by decision
  for this release; the CUDA evidence is the milestone 19 receipts above.
- [Release gate, `v0.6.0`](model-release-v0.6.0.md), with its
  [HTTP qualification](http-qualification-v0.6.0.md): **Passed**, on the same
  commit, 13 of 13 HTTP actions. It deferred for five hours while 4,800
  leaked busy-loop shells from an unrelated session held the load average near
  4,800; once they were stopped, the next tick ran it in 19 minutes.
