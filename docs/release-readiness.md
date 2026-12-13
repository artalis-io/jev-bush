# Release readiness and qualification matrix

<!-- Copied from inkleberry 23eecb5 docs/release-readiness.md; shared-component candidate.
     Adapted: one row per Jev Bush claim; no GPU, profile, context or model-quality rows. -->

Evidence index reviewed **13 December 2026**, for the v0.7.0 candidate (roadmap
milestones 8–25). It lists the evidence that exists. It does not qualify every commit,
host or thread placement. Each receipt names its source revision, checkpoint
and tokenizer digests, compiler, CPU and placement. A release candidate must
match those inputs or be qualified again. Phase 7's release record points here.

**Current position:** the library's numerics, the provider ABI and the serving
lifecycle have CPU, CI and formal evidence. On 8 December 2026 the model-backed
release gate and the HTTP qualification passed on `core` with the pinned
checkpoint ([receipts](validation/README.md)). The systemd service drill passed
the same day on `core`. For 0.5.0, `jb-serve` passed an eight-hour soak, a
process-scaling sweep measured throughput and memory per shape, and the
pull-based release gate ran unattended on a signed pre-release. For 0.6.0,
`jb-serve` on a reserved CUDA GPU passed strict and fast HTTP qualification, a
four-hour soak and a sizing sweep on 12 December 2026, and the live service
checks passed under the shipped unit.

## Claims

| Claim | Evidence | Status | Not claimed |
| --- | --- | --- | --- |
| **Library numerics.** Strict scalar results are canonical; NEON, exact AVX-512 and strict CUDA match them bit for bit; the golden fixture's answers are reproduced exactly | `make check` (`jb --selftest`, kernel self-tests); `model-release.yml` on the self-hosted runner: `tools/check_model_golden.py`, `tools/check_strict_invariance.py`, `tools/check_library_concurrency.py` against [`benchmarks/golden-fixture.json`](../benchmarks/golden-fixture.json) | Done: CPU self-tests in CI; model golden, strict invariance, library faults and concurrency in [model-release-2026-12-08](validation/model-release-2026-12-08.md) | Quality beyond the golden and established results; fast-math results equal across thread counts; untested hosts |
| **Provider ABI.** `jb_infer_api_v1`: versioned records, errors, cancellation, artifact verification, session reuse | `make check` (`test-provider`, `abi-contract-check` against `test/fixtures/abi-3.json`, `cxx-check`); model-backed `test-provider` in `model-release.yml`; [contract](inference-abi.md) | Done: model-backed `test-provider` in [model-release-2026-12-08](validation/model-release-2026-12-08.md) | ABI stability across major versions; other providers |
| **Serving lifecycle formal models.** Admission, cancellation, retirement, deadlines, handles, HTTP flow, shutdown, startup, logger, notification, ring, classification, prefix-scope | `formal/` with `make formal-*-check` locally and in `formal.yml`; actual-C data checks in `make check`; [verification design](design/verification.md) | Done: all thirteen scopes in `formal/`, with receipts in `docs/validation/formal-*.json` | Bounded models; no proof of arithmetic, the Keel event loop, the kernel or OpenMP |
| **OpenJev compatibility fixtures.** 50 exchanges recorded from OpenJev 1.1.0 replayed over real sockets; documented divergences tested on their own | `make serving-check` (`test/serving_http.py`, `test/fixtures/openjev/fixtures.json`), also under ASan/UBSan and TSan; [serving](serving.md#compatibility-evidence) | Done (CPU provider double) | OpenJev's engine behaviour; answers from the model (next row) |
| **HTTP qualification.** Every `/v1/systemone` and `/v1/decisions` answer from `jb-serve` on the checkpoint equals `jb decide` on the same request bytes; concurrency, rejection, auth, disconnects, deadline and drain behave as documented | `make qualify-http MODEL=… THREADS=…` (`tools/qualify_http.py`). The tool's dry run against the fake (`make qualify-http-dry-run`) passes every lifecycle action | Done: [http-qualification-2026-12-08](validation/http-qualification-2026-12-08.md), 13 of 13 actions on `core`, 32 threads | Model quality; other thread placements or hosts than the receipt's; non-ASCII `/v1/decisions` translation; long-run stability; event backends other than the default readiness one (pollcomp is tested in CI, not qualified; io_uring and IOCP untested) |
| **Service qualification.** The `jev-bush@` user service installs, passes `--check-config`, notifies READY/STATUS, restarts after a crash, activates a second release and rolls back through `deploy/activate.sh`. Live (0.6.0): a hung worker is ended by the watchdog and restarted; a worker whose session became unusable exits 1 and is restarted; `CPUAffinity=` drop-ins confine each unit's threads; two units behind HAProxy restart in turn with no failed request | `make qualify-service …` (`tools/qualify_service.py`) and `make qualify-service-live …` (`tools/qualify_service_live.py`), run by hand on a Linux host with a user systemd manager | Done: [service-qualification-2026-12-08](validation/service-qualification-2026-12-08.md) and [service-live-2026-12-12](validation/service-live-2026-12-12.md) on `core` | Reboot and boot-time start, the hardening drop-in, failed-start rollback; the unusable-session exit runs `jb-serve`'s main over the provider double, not the production binary |
| **Benchmark.** Decision throughput, latency and memory per process for several processes at a fixed core budget with explicit `OMP_*` placement | `make scaling-sweep MODEL=…` (`tools/benchmark_serving.py --sweep`) | Done: [serving-scaling-2026-12-09](validation/serving-scaling-2026-12-09.md), 60 cores on `core` beside a vLLM service | Figures for other hosts, core budgets or request mixes; points with queue-wait or deadline 504s |
| **Soak.** Eight hours of a disturbed load mix (disconnects, cancellations, overload bursts, over-context requests): every answer equals `jb decide`, accounting is exact, readiness holds, memory and descriptors do not grow, SIGTERM under load is clean | `make soak-serving MODEL=… THREADS=…` (`tools/soak_serving.py`); its dry run is in `make serving-check` | Done: [serving-soak-2026-12-09](validation/serving-soak-2026-12-09.md); the first run is kept as Failed ([serving-soak-2026-12-08](validation/serving-soak-2026-12-08.md), a tool rule) | Longer runs; several processes under soak; other hosts |
| **CUDA serving (0.6.0).** `JB_SERVE_DEVICE=cuda` on a reserved GPU: strict answers equal `jb decide` byte for byte; fast agrees with strict within the bounds of the [CUDA design](design/cuda-serving.md#3-evidence); a 4-hour soak with flat device memory and no Xid errors; a sizing sweep | `make qualify-http`, `soak-serving` and `scaling-sweep` with `--device cuda --gpu UUID`; `tools/compare_answers.py`; `tools/gpu_guard.py` | Done: [CUDA receipts, 12 December 2026](validation/README.md#cuda-serving-12-december-2026-060-milestone-19) on `core` GPU 1; the first strict and fast runs are kept as Failed (SIGTERM killed the server) | Other cards, drivers or hosts; several GPUs; soaks longer than 4 hours; fast answers identical to strict |
| **MCP server (0.7.0).** `jb-mcp` answers MCP tool calls from a loopback `jb-serve`: answers equal `jb decide`, cancellation and the deadline cancel the running decision, retries follow the operations guide | `make mcp-check` (protocol, configuration, provider double, scripted HTTP fake), in `make check` and every sanitizer target | Done: [mcp-live-2026-12-13](validation/mcp-live-2026-12-13.json) on `core` (CPU); Claude Code and Codex registration recorded in [`apps/mcp`](../apps/mcp/README.md) | HTTPS and non-loopback endpoints; Pi; harnesses other than those recorded |
| **Audits (0.7.0).** C audit and architecture axis audit, every finding fixed with a regression; completion event backend kept equivalent | `/c-audit`, `/axis-audit`; `make serving-completion-sanitize` in CI on Linux; `test/internals.c`, `test/guards.py`, `test/math_flags.py` in `make check` | Done: [C audit](audits/2026-12-13-c-audit.md), [axis audit](audits/2026-12-13-axis-audit.md) | io_uring and IOCP; completion backends for service |
| **Unattended release gate.** For tags signed by the maintainer key only: the model-backed gate and `qualify-http` run on the qualification host with no operator, and the receipts are uploaded to the release | `tools/release_gate.py`, [deploy/release-gate](../deploy/release-gate/README.md), `test/release_gate.py` in `make check` | Done: [model-release-v0.5.0-rc1](validation/model-release-v0.5.0-rc1.md), [model-release-v0.5.0](validation/model-release-v0.5.0.md), [model-release-v0.5.1](validation/model-release-v0.5.1.md), [model-release-v0.6.0](validation/model-release-v0.6.0.md) | Host availability; a second qualification host |

## Status meanings

| Status | Meaning |
| --- | --- |
| Done | The checks named in Evidence run and pass for the stated scope |
| Pending model-backed run | Tooling exists and its dry run passes; no committed receipt from the checkpoint yet |
| Not claimed | Nothing is asserted until a receipt exists |
| Failed | A committed receipt shows a failure; it stays listed after a later fix |

## What is not claimed

- Model quality or agreement with OpenJev's PyTorch engine, beyond the golden
  fixture and the established results in `benchmarks/`.
- Serving on anything but loopback HTTP/1.1. There is no TLS, HTTP/2,
  pipelining or tenant isolation; one key is one trust domain.
- CUDA serving beyond one card on `core`: the receipts cover one RTX PRO 6000
  Blackwell with driver 620.70.10, a 4-hour soak of one process, and no GPU
  release-gate run yet. Fast CUDA answers agree with strict within bounds; they
  are not identical.
- Windows or macOS as service targets. macOS runs `jb-serve` for development
  only.
- Host provisioning, reboot recovery and OS policy. These belong to the
  operator.

## Updating this index

Receipts go under `docs/validation/` as described in
[serving qualification](serving-qualification.md#committing-a-receipt). When
one lands, link it from its row and change the status. Keep failed receipts and
their source identities. A later fix adds a new receipt and a link; it does not
rewrite the old one. A newly merged change does not inherit an older receipt:
requalify when the serving code, the provider, the build or the placement
changes.
