---
name: axis-audit
description: Audit Jev Bush's architecture axes: inference (device, math mode and kernel tier), the provider ABI, the serving core, the OpenJev HTTP layer, the transport seam with Keel's readiness and completion backends, composition, and the jb-mcp client. Verify the layers stay orthogonal and behave the same on every supported combination; write a findings report; make only narrowly scoped, low-risk fixes.
user-invocable: true
---

# Jev Bush architecture axis audit

Adapted from Keel's `.claude/skills/axis-audit/SKILL.md` (networking axes:
event model, socket layer, protocols) by way of Inkleberry Finn's serving and
inference axis audit (`docs/audits/2026-12-01-axis-audit.md` there). Keel's
networking checklist applies to the transport row below; the other rows are
Jev Bush's own. Self-contained: sibling repositories are not runtime
dependencies.

**Target:** `$ARGUMENTS` (default: the whole repository).

**Do not begin with a refactor.** Map the axes, trace the paths below with real
function names, then report. Make only narrowly scoped fixes whose intended
design is clear, each with a focused regression; escalate public API, ABI,
numerical or architectural changes to findings. Never change kernels, templates,
seeding, probabilities or goldens to make an audit pass.

Write `docs/audits/YYYY-MM-DD-axis-audit.md` (index it in `docs/audits/README.md`),
with the revision, scope, map, traces, findings, compatibility matrix, contract,
executed versus pending checks, and changes made.

## Axis map (verify against current code; it drifts)

| Axis / owner | Seam and implementation | Must not contain |
| --- | --- | --- |
| Model execution | `include/jb.h`, `src/infer/api.c`, `src/engine`, `src/decision`, `src/model` | HTTP, sockets, Keel, queue or worker policy |
| Kernel tier | `DGKernelOps` in `src/kernels/kernels.h`; `dispatch.c` picks scalar, NEON, AVX2, AVX-512 (exact or fast) | Results that depend on the tier in strict builds (except the documented AVX2 "deterministic" tier) |
| Device | `DGAccelOps` in `src/cuda/cuda.h`; `cuda.c` loads the driver and NVRTC at run time; CPU fallback | Device types or driver calls above `DGAccelOps`; a device that changes strict answers |
| Math mode | `JB_STRICT_MATH` (`foundation.h`), `-ffast-math`, NVRTC options | Strict paths reachable from fast builds or the reverse; flags that silently weaken strict |
| Provider ABI | `include/jb_infer.h`, `src/infer/provider.c` (`jb_infer_api_v1`) | Serving or transport concepts; die() without a frame |
| Scheduling and lifetime | `include/serving/jb_serving.h`, `src/serving/core.c` | JSON, sockets, Keel, model-private types |
| HTTP protocol | `include/serving/jb_http.h`, `src/serving/http/{server,openjev}.c` | Concrete network or event handles, Keel types |
| Transport | `include/serving/jb_transport.h` (create/run/begin/write/finish/abort/wake; slot+generation ids) | Keel objects escaping; model or JSON work |
| Keel adapter | `src/serving/transports/keel/transport.c` over pinned `vendor/keel` | JSON, scheduling, provider calls |
| Event backend (Keel) | readiness: kqueue (macOS), epoll (Linux), poll; completion: pollcomp (portable double), io_uring (Linux), IOCP (Windows), chosen by `BACKEND=` in the environment | Backend assumptions above the adapter |
| Composition | `apps/serve/*.c`, `deploy/` | Library internals beyond the provider table |
| MCP client | `apps/mcp/*.c` (JSON-RPC on stdio, Keel async client upstream) | Library or serving-core coupling; non-loopback upstreams |
| Qualification | `tools/qualify_*.py`, `tools/soak_serving.py`, `tools/benchmark_serving.py`, release gate | Measurement or grading injected into runtime policy |

`make serving-boundary-check` (`tools/check_serving_boundaries.py`) guards the
generic/adapter split lexically; `make check`'s error-boundary and
parallel-region guards cover the library. Both are lexical, not proofs.

## Required traces (real names)

1. **Readiness request:** kqueue/epoll input → Keel connection driver → adapter
   body reader (`jb_keel_body_create`/`_data`) → `jb_keel_request` (slot,
   generation, suspend) → `jb_http_request` → OpenJev parse/validate → admission
   in `core.c` → worker → provider → library.
2. **Completion request:** the same with `BACKEND=pollcomp`: Keel's completion
   accept/recv operations own their buffers until retirement; the same adapter
   callbacks run. No completion concept may cross the adapter.
3. **Output and backpressure:** provider result → serving ring → `jb_http_pump` →
   transport `write` → Keel stream write; what "progress" refreshes the stall
   and deadline clocks on each event model (transport progress only, never
   internal queueing).
4. **Finish, disconnect, deadline, drain:** exactly one close per response;
   cancellation reaching the library between layers; stale ids rejected by
   generation; SIGTERM drain and second-signal cancel.
5. **Device and tier selection:** model load → `dg_kernels()` → `dg_accel()` →
   upload or fallback; how the selected tier, device and math mode become
   observable (self-test JSON, `/metrics` `jb_serving_device`, startup log), and
   what fails closed (`JB_SERVE_DEVICE=cuda` without a GPU).
6. **MCP call:** stdin line → JSON-RPC → tool validation → Keel async client →
   `jb-serve` → result, retry, cancel, deadline, EOF.

## Goals (cite files and symbols)

1. **Each axis independent.** No upward leak (device, tier or event types in
   protocol or ABI code); no downward policy (HTTP decisions in kernels).
   Prove protocol and core independence mechanically with the boundary check
   and greps for `kl_`, `Kl`, `yyjson`, `cu`, `omp`, `_mm` in the wrong layers.
2. **Combinations behave the same.** Strict answers must be bit-identical across
   kernel tiers and devices that claim it; serving behavior must match across
   event backends (status, body, cancellation, metrics, observations), allowing
   only documented capability differences (for example prompt hangup detection).
3. **Ownership and lifetime.** Request envelopes, ring events, response slots,
   Keel operations, provider requests, device buffers and contexts: one owner,
   exactly one release, no use after retirement, generation-checked ids.
4. **Partial work and backpressure.** Partial writes, blocked frames, retained
   results, queue limits, per-principal limits; equivalent bounded retention on
   readiness and completion.
5. **Errors normalized.** Library statuses, provider errors, HTTP errors and MCP
   tool errors map to stable categories without leaking internals.
6. **Cancellation and timeouts explicit.** Exactly one terminal result per
   request; late events discarded; deadline versus completion races defined.
7. **Threading and loop affinity.** Which thread owns the worker, the Keel loop,
   the log thread, the CUDA context; cross-thread wakeups; shutdown order.
8. **Selection is observable and fails closed.** Tier, device, math mode and
   event backend: detected, reported, never silently partial or incompatible.
9. **Future compatibility (assess, do not build).** Another transport (HTTP/2,
   a different event library), another device, a second worker per process:
   name concrete blockers only.

## How to run

1. `make check lint` and `make serving-boundary-check`.
2. Readiness (default) serving under sanitizers: `make serving-sanitize` and
   `make serving-thread-sanitize`.
3. Completion, with Keel's portable double, in an isolated build directory:

   ```sh
   BACKEND=pollcomp make SERVING_DIR=.build/axis-pollcomp CC=clang \
     CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' \
     LDFLAGS='-fsanitize=address,undefined' HARDEN_CFLAGS= \
     .build/axis-pollcomp/serving-test .build/axis-pollcomp/serving-http-host \
     .build/axis-pollcomp/jb-mcp
   python3 test/serving_http.py .build/axis-pollcomp/serving-http-host
   python3 test/http_examples.py .build/axis-pollcomp/serving-http-host
   python3 test/mcp.py .build/axis-pollcomp/jb-mcp .build/axis-pollcomp/serving-http-host
   ```

   Repeat on Linux (`core`, GCC) for epoll and pollcomp; io_uring only if it is
   a supported deployment option. Separate capability-sensitive differences
   (documented hangup detection) from contract failures.
4. Device and tier: self-tests per tier (`jb --selftest`, `-DJB_SCALAR`,
   `-ffast-math`, `-DJB_CUDA` without a GPU); a GPU host only with approval and
   without disturbing other workloads (`make cuda-context-check`).
5. Static greps for layer leaks; read the formal models' scopes
   (`formal/*/source-map.json`) to see what is proven and what is assumed.

## Report

1. Architecture map (files, types, tables, build flags).
2. Traces above, with real names.
3. Findings: severity, files and symbols, the principle, a concrete failure
   scenario, the smallest fix, evidence (reproduced or reasoned).
4. Compatibility matrix: kernel tier × device × math mode, and event backend ×
   platform for serving and jb-mcp; mark implemented, built, tested, qualified
   or unsupported by design. Do not infer qualification from code existing.
5. Contract: ownership, loop affinity, progress, cancellation, errors, close,
   backpressure, selection, as the code defines them today.
6. Roadmap: correctness fixes, tests, small cleanups, deferred work.
7. Changes made, if any, and every check executed versus pending.

## Decision standard

Sound when each axis is replaceable without touching the others, every
supported combination is tested rather than assumed, strict numerics hold
across the combinations that claim them, lifetimes and terminal results are
exactly-once, and selection is observable and fails closed.
