# CUDA serving qualification (0.6.0)

Status: **adopted** 10 December 2026 (see [decisions](#decisions)).

0.6.0 qualifies `jb-serve` on a CUDA GPU, as 0.5.0 qualified it on the CPU:
- answers equal to `jb decide`;
- a soak;
- a sizing sweep;
- the release gate.

It also adds the GPU reservation guard that was deferred from 0.5.0. The live
service checks that 0.5.0 never ran on a host join the same runs: watchdog
expiry, `CPUAffinity=` drop-ins, several units behind a proxy, and the 0.5.1
unusable-session exit under the unit.

No numerics change. Strict CUDA already matches strict scalar bit for bit in
the library ([README](../../README.md)); this release carries that guarantee
through HTTP.

## What exists

- **Library.** A `-DJB_CUDA` build loads the CUDA driver and NVRTC at run time
  (`dlopen`), compiles its kernels on first use and runs the transformer layers
  on the GPU. Strict mode compiles with `--fmad=false` and IEEE division and
  square root, and the self-test checks the result bit for bit.
- **Silent fallback.** Without a driver, NVRTC or a device, when kernels fail to
  compile or load, or when `JB_CUDA=0` is set, the library quietly uses the CPU
  kernels; `dg_accel_failure()` says why. That suits the CLI. A server asked to
  run on a GPU must not do it.
- **Provider.** `jb_infer_api_v1` reports `JB_INFER_CAP_ACCELERATOR` per loaded
  model when a device is in use.
- **Evidence.** The CUDA evidence is library-only: the self-test, and the
  benchmarks in the README (DGX Spark, RTX PRO 6000) that reproduced 2,000
  strict CUDA answers exactly.
  - It records one version trap: NVRTC 13.2 produced kernels that a CUDA 13.0
    driver could not load.
- **Packages.** The release packages and `jb-serve` are CPU builds.
- **Host.** `core` has two RTX PRO 6000 Blackwell Max-Q (98 GB each), driver
  620.70.10, CUDA 13.5 NVRTC. A vLLM service holds about 87 GB on each,
  leaving about 10 GB per card, which is less than the 17.5 GB NVFP4
  checkpoint.
- **Inkleberry.** Inkleberry Finn's `jb-serve` counterpart requires
  `CUDA_VISIBLE_DEVICES` to be exactly one GPU UUID. Its qualification tools run
  only behind an idle-GPU guard:
  - the approved UUID;
  - no compute process on it;
  - 0% utilization;
  - bounded memory;
  - re-checks during long runs.

## Proposal

### 1. CUDA as a startup option, failing closed

- `JB_SERVE_DEVICE=cpu|cuda`, default `cpu`, read by `--check-config` and at
  startup. `cuda` requires:
  - a `-DJB_CUDA` build (a CPU build refuses with exit 2);
  - `CUDA_VISIBLE_DEVICES` set to exactly one GPU UUID (exit 2 otherwise).
- After the model loads, the provider must report `ACCELERATOR` for it.
  Otherwise `jb-serve` logs the accelerator's failure reason and exits 1, never
  serving from the CPU by accident. `cpu` sets `JB_CUDA=0` for the library, so a
  CUDA build asked for the CPU cannot pick up a GPU either.
- **Readiness and identity.** `/metrics` gains `jb_serving_device{kind,uuid}`;
  `Server-Timing` and logs are unchanged.
- **One worker per process, one GPU per process,** as decided for the CPU.
  Several processes may share a GPU where memory allows. The sweep measures it.
- **Math mode.** `JB_SERVE_CUDA_MATH=strict|fast`, default `strict`.
  - Strict answers equal `jb decide` and the CPU bit for bit.
  - Fast is an opt-in. It is qualified against agreement bounds, not identity:
    - every answer is valid;
    - the decision labels agree with strict on at least 85% of the decisions,
      on the 40-row set and on the HTTP corpus;
    - the mean total variation from strict is at most 0.15;
    - results are repeatable run to run on the same host.

    (Proposed first: labels unchanged on the 40 rows. Measured on `core`, fast
    math does not meet that, on the CPU or the GPU; see the implementation
    notes. Relaxed by decision, 2026-12-11.)

    Its receipts say so, and `/metrics` and the logs name the mode.

### 2. GPU reservation guard

Two layers:

- **Startup check in `jb-serve`.** Before it loads the model, the process
  checks:
  - the CUDA device's UUID equals the one configured;
  - free device memory covers the checkpoint plus a margin. Too little is a
    startup failure, exit 1, with the numbers in the log.

  It does not police other processes at run time; a deployment owns its GPU.
- **Qualification guard in the tools** (`qualify_http`, the soak, the sweep and
  the release gate), as Inkleberry's:
  - the approved UUID;
  - no foreign compute process on it;
  - 0% utilization before the start;
  - re-checks every sample during long runs.

  A foreign workload aborts the run with a failed receipt instead of skewing it.
  The release gate's existing `max_gpu_compute_apps` load check becomes this
  per-device guard.

### 3. Evidence

| Evidence | Tool | Gate |
| --- | --- | --- |
| HTTP answers equal `jb decide` (strict CUDA, and against strict CPU) | `qualify_http --device cuda` | All actions pass; answers byte-identical |
| Fast CUDA agreement | `qualify_http --device cuda --cuda-math fast --jb STRICT_JB`, and `compare_answers.py` on the 40 rows against strict | Labels agree on at least 85% of the decisions; mean total variation at most 0.15; the largest difference recorded; repeatable run to run |
| Golden and 40-row invariance on CUDA | release gate steps with `JB_SERVE_DEVICE=cuda` | Exact |
| Soak, 4 h on one GPU | `soak_serving.py --device cuda` | The 0.5.0 gates, plus device memory flat after warm-up and no Xid errors in the kernel log |
| Sizing sweep | `benchmark_serving.py --sweep --device cuda` | Processes per GPU 1..N while memory allows, host threads per process; a recommended shape |
| Versions | every receipt | Driver, NVRTC and compute capability recorded; NVRTC newer than the driver supports refused at startup |

### 4. Live service checks (from 0.5.0's "not claimed")

They run in the same reserved window on `core`, against the CPU or the GPU
unit:

- **Watchdog expiry.** `SIGSTOP` the process; within `WatchdogSec` systemd sends
  SIGTERM, then SIGKILL after `TimeoutStopSec`, then restarts. Record the
  timings.
- **Unusable-session exit (0.5.1).** Run the fake-provider host under the same
  unit with its poison request: exit 1, restart after `RestartSec`. Nothing in
  the production binary is built for fault injection.
- **`CPUAffinity=` drop-in** with two CPU units: the threads stay on their sets.
- **Two units behind HAProxy** with the operations guide's drain: no
  client-visible 503 during a rolling restart.

### 5. Host time

Qualification needs a GPU with no foreign work and room for the checkpoint. On
`core` that means taking one card from vLLM for the runs (question 1). The
receipts name the reservation window.

## Decisions

| Question | Decision |
| --- | --- |
| GPU time | Reserve GPU 1 on `core` for scheduled windows, with vLLM on one card for that time; receipts name the window |
| Fast CUDA | Strict by default; fast as an opt-in (`JB_SERVE_CUDA_MATH=fast`), qualified for agreement bounds, not identity |
| Guard | A startup identity and free-memory check in `jb-serve`, plus the idle guard in the qualification tools |
| Release gate | GPU steps only when the reserved card is idle; otherwise the receipt says "GPU not qualified" and the CPU gate decides |

## Implementation notes (milestones 17, 18 and 20)

Where the code differs from the proposal above, and why:

- **Math mode is a build property.** The library fixes strict or fast when it is
  compiled (`-ffast-math` selects fast), not at run time. So
  `JB_SERVE_CUDA_MATH` cannot switch it; it names the build's mode and must
  match it (exit 2 otherwise, also at `--check-config`), and `jb-serve` checks
  the loaded model's mode as well. Fast CUDA is therefore an opt-in fast build.
  Making the mode a run-time switch would change the library's numerics paths
  and is not proposed.
- **The failure reason.** The library does not expose why CUDA failed through
  its public API (`dg_accel_failure()` is internal and the CLI's). After a load
  that fell back to the CPU, `jb-serve` exits 1 and points at `jb --selftest`,
  which prints the reason, instead of logging it itself.
- **Compiled features.** The provider's `backend_info` now reports
  `JB_INFER_CAP_ACCELERATOR` for a CUDA build, as `model_info` already did, so
  `jb-serve` can refuse `cuda` on a CPU build before loading anything.
- **Development mode.** `jb-serve MODEL PORT` applies `JB_SERVE_DEVICE` when it is
  set, so the qualification tools exercise the same fail-closed path; without
  it, development mode keeps the library's own choice.
- **Startup check.** `apps/serve/serve_device.c` opens the CUDA driver and NVRTC
  by the library's names and checks: one visible device whose UUID is the
  configured one; NVRTC not newer than the driver (the versions row of §3 moved
  here); free memory for the checkpoint's `*.safetensors` bytes plus
  `JB_SERVE_GPU_MARGIN_MIB` (default 2048). It is tested against a fake driver
  (`make serve-device-check`); the real check runs in the reserved-GPU window.
- **The release gate's GPU apps.** With a `gpu` card configured, GPU compute
  applications no longer defer the CPU steps (vLLM keeps running on the
  other card); without one, the old `max_gpu_compute_apps` check is unchanged.

## Milestone 19 notes

- **Fast agreement, measured.** On `core`'s GPU 0 with the NVFP4 checkpoint,
  2026-12-11, against strict on the first 40 rows of the test set (200
  decisions):

  | Build | Labels equal to strict | Mean total variation | Largest probability difference |
  | --- | ---: | ---: | ---: |
  | Fast CUDA | 90% | 0.091 | 0.589 |
  | Fast CPU (the README's fast build) | 92% | 0.078 | 0.543 |

  Two fast CUDA runs were identical (200 of 200 answers), and strict and fast
  took the same reads. Fast math moves CUDA about as far from strict as it
  moves the CPU, so "labels unchanged" was not attainable. The bounds became
  85% label agreement and a mean total variation of at most 0.15, with the
  largest difference recorded but not gating: one decision can swing far when
  its candidates are close.
- **`qualify_http --cuda-math fast`.** Sets `JB_SERVE_CUDA_MATH=fast`; `--jb`
  must be a strict build (each reference's `math` is checked). The CLI
  comparison becomes the `fast_agreement` action (validity, labels, total
  variation; `--min-label-agreement`, `--max-mean-total-variation`), while
  repeated, concurrent and `/v1/decisions`-versus-`/v1/systemone` answers stay
  exact. Every run checks `jb_serving_device`'s labels against the device and
  math it asked for.
- **`compare_answers.py`** takes the same two bounds for the 40-row check.
- **Soak GPU gates.** `gpu_memory_flat`: the card's memory in use at every
  sample, slope under 16 MiB/h after the warm-up (nvidia-smi reports whole
  MiB). `no_gpu_xid`: no Xid error for the card's PCI address in
  `journalctl -k` from the preflight to the end; an unreadable log fails it.
- **Found on the real card.** `qualify_http` re-checked the GPU after
  `server_start` before it had recorded the new server as its own, so its own
  `jb-serve` was called foreign. The fake `nvidia-smi` now lists each tool's
  own servers, as the real one does, and the test caught the bug.
- **SIGTERM killed a CUDA `jb-serve` instead of draining it.** The first
  strict run on GPU 1 (2026-12-12, from `3cbc21a`) failed `sigterm_drain` (the
  in-flight request got no answer) and `deadline_504` (the instance exited
  -15). `main` ran the startup device check before blocking SIGTERM and SIGINT,
  and the driver's `cuInit` starts threads of its own. Those threads kept the
  signals unblocked, so the kernel could deliver SIGTERM to one of them, and
  its default action ended the process before `jb_serve_signals` saw it. The
  CPU receipts could not show it: no thread exists before the mask there.
  Inkleberry blocks the signals before it loads its provider; the device check
  is Jev Bush's (milestone 18). `main` now blocks them first. The fake driver
  starts a thread in `cuInit` (`JB_FAKE_CUDA_THREAD=1`) and the fault host can
  report a CUDA model (`JB_FAULT_HOST_CUDA=1`), so `make serve-fault-check`
  sends SIGTERM to `jb-serve`'s own `main` after a passing device check and
  requires exit 0. It fails with -15 on the old order, on Linux and macOS.

The reserved-GPU runs of milestone 19 ran on 12 December 2026 on `core` GPU 1
([receipts](../validation/README.md#cuda-serving-12-december-2026-060-milestone-19)).
Strict and fast qualification, the 40-row agreement, the 4-hour soak and the
sweep passed. Throughput is 1.5–1.7 decisions/s at every shape, so on one
card more processes add queueing and device memory (18.9 GB each), not
throughput.

- **The sweep's idle check read the tool's own work.** Right after the 2x32
  servers exited, nvidia-smi still read the card 1% busy and the sweep refused
  4x16. The preflight now re-reads for up to 30 s between shapes; a compute
  process is still refused at once.

## Milestone 21 notes

`tools/qualify_service_live.py` (`make qualify-service-live`) runs the four
checks of §4 on CPU units; none needs the GPU, so they ran outside the reserved
window ([receipt](../validation/service-live-2026-12-12.md), `core`).

- **Unusable-session exit.** Not with the production binary: a new test
  program, `test/serve_fault_host.c`, compiles `jb-serve`'s own `serve.c` with
  the provider double as its only provider, and is installed as a throwaway
  release's `bin/jb-serve`. Its notify, watchdog and exit paths are
  `jb-serve`'s. `make serve-fault-check` (in `serving-check`) checks it without
  systemd. Under the unit: 503, exit 1, `Result=exit-code`, restart after 5.0 s.
- **Watchdog.** The worker timed out 18 s after SIGSTOP, not 30 s: `jb-serve`
  pings every half `WatchdogSec`, so the deadline falls between 15 and 30 s
  after the stop. systemd sends SIGCONT with the SIGTERM, so the stopped worker
  drained and exited 0; `TimeoutStopSec` and SIGKILL were not needed.
- **`CPUAffinity=`.** OpenMP binds every thread, the main one included, to one
  CPU while the model loads, so the main PID's own mask is one CPU. The check
  reads systemd's applied `CPUAffinity`, every thread's mask (inside the set,
  covering it) and each thread's last CPU under load. The operations guide's
  `taskset -cp MAINPID` advice was corrected to `taskset -acp`.
- **Proxy.** HAProxy 3.2.28 from the official image pinned by digest, in a
  throwaway container on the host network (decision: no host package). Two
  units, four clients, each unit drained (2–3 s), restarted and readmitted:
  every one of 106 answers 200 and identical.
- **Found on the way.** The first run used a `jb-serve` built without OpenMP
  (`OMPFLAGS` is opt-in), which made decisions slow enough for queued requests
  to expire. The tool now refuses a model unit with fewer threads than its set.

## Questions

1. **GPU time on `core`.** vLLM leaves about 10 GB per card, too little for the
   checkpoint. Reserve one card (GPU 1) for scheduled windows, with vLLM moved
   to one card for that time (proposed)? Or use another host?
2. **Fast CUDA in the server.** Strict only in 0.6.0 (proposed)? Or also fast as
   an opt-in, qualified for agreement bounds rather than identity? *Decided:
   also fast, opt-in.*
3. **Guard placement.** A startup identity and memory check in `jb-serve`, plus
   the idle guard in the qualification tools (proposed)? Or the tools only, as
   Inkleberry does?
4. **Release gate on GPU.** Run the GPU steps only when the reserved card is idle
   and otherwise record "GPU not qualified" in the receipt (proposed)? Or keep
   GPU qualification a manual step per release?
