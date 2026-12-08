# Inkleberry parity: gap analysis and target design

Status: **adopted**. The proposed defaults below were accepted on
8 December 2026. Progress is tracked in the [roadmap](../roadmap.md). Reviewed 8 December 2026 against
Jev Bush `85fd51f` and Inkleberry Finn `origin/main` `23eecb5` (v0.2.0 line).

Goal: bring Jev Bush to the engineering maturity of Inkleberry Finn, adopt the
same repository structure, and add an HTTP serving stack built from Inkleberry's
Keel-based serving machinery. Shared machinery is **copied** for now and tracked
in [shared serving components](shared-serving-components.md) so it can later be
extracted into one serving library.

This document does not change model mathematics, kernels, strict-result
contracts, or OpenJev semantics. Every phase must keep strict scalar output
byte-identical to the pinned golden fixture.

## 1. Where Jev Bush already matches or leads

Do not regress these while restructuring:

| Area | Jev Bush today |
| --- | --- |
| CPU platform CI | Linux x64/arm64, macOS, Windows MSVC and MinGW, AVX2, AVX-512 under SDE, NEON/scalar bit-identity |
| Numerical contract | Strict scalar canonical; NEON/AVX-512/CUDA bit-identical; strict invariance tool across cache/batch/canvas shape |
| Public quality evaluation | OpenJev typed-decisions fetch/run/score/summarize, machine-readable established results |
| Library basics | Opaque model/session/result, allocator and logger injection, `struct_size`/API version, allocation-fault and concurrency tests |
| Audit guards | Error-frame reachability, parallel-region and library-concurrency checks (Inkleberry adopted these from Jev Bush) |
| Fuzzing | libFuzzer JSON and safetensors harnesses in CI with corpora and dictionaries |
| Model release gate | Self-hosted golden + manifest capture workflow |

## 2. Gap analysis

Priority: **P0** blocks serving, **P1** needed for maturity parity, **P2** follow-up.

### 2.1 Repository structure and governance

| Gap | Inkleberry reference | Pri |
| --- | --- | --- |
| No `AGENTS.md` engineering contract, `CLAUDE.md`, or per-directory `AGENTS.md` guides | `AGENTS.md`, `CLAUDE.md`, `src/serving/**/AGENTS.md` | P1 |
| No `docs/README.md` index, `docs/project-structure.md` ownership map, `docs/naming.md` | same paths | P1 |
| Flat `src/*.inc` single translation unit; no `include/` | `include/`, `src/{core,platform,model,engine,infer,serving}/` | P1 |
| Generated amalgamation at repo root (`jb.c`) | `dist/ifn.h` + `dist/ifn.c` | P1 |
| No canonical source inventory | `config/sources.mk` | P1 |
| Single Makefile, version hard-coded (`0.3.0` appears in four places) | `VERSION`, `mk/toolchain.mk`, `mk/qualification.mk`, `tools/version.py` | P1 |
| CLI and self-tests share `src/cli_tests.inc` | `cli/`, tests under `test/` | P1 |
| Evaluation tooling mixed into `tools/` | separate `eval/` with its own Makefile, README, AGENTS.md | P2 |
| Roadmap mixes history and plans | `docs/design/`, `docs/validation/`, `docs/audits/`, `reference/` | P2 |
| No repository-local audit skill | `.claude/skills/c-audit/` | P2 |
| No `.gitattributes`, `.github/branch-protection.json` | same | P2 |

### 2.2 Library and ABI

| Gap | Inkleberry reference | Pri |
| --- | --- | --- |
| No request-level cancellation or deadline; a `decide` call cannot be interrupted | request-owned cancellation, `IFN_INFER_ERR_*` dispositions | P0 |
| No versioned provider v-table; serving would have to call `jb.h` directly | `ifn_infer_api_v1` (`include/ifn_infer.h`), negotiated capabilities | P0 |
| No capability discovery or memory plan (host/mapped/peak) | `IFN_INFER_CAP_*`, memory-plan records | P1 |
| No artifact verification (SHA-256 of `tokenizer.json`, shards) at load | `IFN_INFER_CAP_ARTIFACT_VERIFY`, `INKLEBERRY_*_SHA256` | P1 |
| Errors propagate by `setjmp`/`longjmp` frames, with two `abort()` invariants | explicit status returns everywhere | P2 (see Q-errors) |
| Platform calls inline in `foundation.inc` | `src/platform/host_posix.c`, `host_win.c`, `file_map.h`, `host_clock.c` | P1 |
| No ABI layout fixture test | `test/abi_contract.c`, `test/fixtures/abi-1.0.json` | P1 |
| No C++ consumer compile check of the public header | `*-cpp` consumers in `check` | P1 |
| No symbol-export / namespace check beyond the CI ABI surface step | `test/namespace.py`, `test/native_symbols.py`, `infer.exports` | P1 |

### 2.3 Build, install, packaging and provenance

| Gap | Inkleberry reference | Pri |
| --- | --- | --- |
| `install` exists but no `install-check` / `install-contract-check` Make targets (only CI steps) | `install-check`, `install-contract-check`, `test/install_contract.py` | P1 |
| No allowlisted, checksummed packages | `config/package.json`, `source-package`, `embedding-package`, `runtime-package`, `tools/release.py` | P1 |
| No hardening verification (RELRO, NX, FORTIFY present but unchecked) | `harden-check`, `tools/check_hardening.py` | P1 |
| No `fuzz-smoke` / `amalgamation-fuzz-smoke` Make targets (CI-only) | same targets | P1 |
| No `generated-check`, `reference-free-check`, `release-check` | same targets | P1 |
| No dependency provenance files | `NOTICE`, `THIRD_PARTY.md`, `UPSTREAM.json`, `config/serving-dependencies.json` + `tools/check_serving_dependencies.py` | P0 once vendoring Keel |
| No releases, release notes, readiness matrix | `docs/releases.md`, `docs/release-readiness.md`, `docs/mini-release-checklist.md`, release qualification JSON | P1 |

### 2.4 Serving (absent today; README explicitly excludes it)

| Gap | Inkleberry reference | Pri |
| --- | --- | --- |
| Lifecycle core: admission, per-principal quotas, queue deadline, cancellation, retirement, metrics | `src/serving/core.c`, `include/serving/ifn_serving.h` | P0 |
| Generic transport v-table | `include/serving/ifn_transport.h` | P0 |
| Keel HTTP adapter + pinned Keel 3.6.0 | `src/serving/transports/keel/`, `vendor/keel` | P0 |
| HTTP protocol coordinator (JSON validation, auth, health, metrics, observations) | `src/serving/http/server.c`, `include/serving/ifn_http.h`, `vendor/yyjson` | P0 |
| Server composition root, options, bounded log sink | `apps/serve/serve.c`, `serve_options.*`, `serve_log.*` | P0 |
| Linux service package (systemd unit, hardening drop-in, activation/rollback) | `deploy/` | P1 |
| Serving tests (fake provider, fake transport, OOM, host HTTP, supervisor) | `test/serving*.c`, `test/serving_*.py` | P0 |
| Serving qualification and benchmarks | `tools/qualify_http.py`, `qualify_service.py`, `benchmark_serving.py`, `docs/serving-*.md` | P1 |
| Public HTTP client examples | `examples/http/` | P1 |
| Serving boundary guard (no Keel outside adapter, no engine includes in core) | `tools/check_serving_boundaries.py`, `serving-boundary-check` | P0 |

### 2.5 Verification and evidence

| Gap | Inkleberry reference | Pri |
| --- | --- | --- |
| No formal models | `formal/` TLA+/Lean, `tools/formal`, `test/formal_*.{c,py}` | P1 for copied serving scopes |
| ThreadSanitizer is a Make target but not in CI | TSan job in `ci.yml` | P1 |
| No dated validation receipts | `docs/validation/*-YYYY-MM-DD.{md,json}` | P1 |
| No GPU reservation guard for CUDA runs | `INKLEBERRY_TEST_GPU_UUID`, `tools/run_cuda_smoke.py` | P2 |
| No endurance/soak evidence for a long-lived process | `docs/serving-endurance.md`, cohort soak tools | P2 (after serving) |

## 3. Target layout

Mirrors Inkleberry. JB-specific additions are marked *(JB)*.

```text
include/jb.h                    Public library API (installed)
include/jb_infer.h              Versioned provider v-table for serving   (see Q-provider)
include/serving/jb_serving.h    Copied lifecycle core contract            [shared]
include/serving/jb_transport.h  Copied transport contract                 [shared]
include/serving/jb_transport_keel.h                                       [shared]
include/serving/jb_http.h       HTTP coordinator contract (decision API)  [partly shared]
src/core/                       foundation.c, json.c, sha256.c, internal.h
src/platform/                   host_posix.c, host_win.c, file_map.h, host_clock.c
src/model/                      safetensors.c, tokenizer.c, model.c
src/kernels/          (JB)      scalar.c, avx2.c, avx512.c, neon.c, dispatch.c
src/cuda/                       cuda.c  (NVRTC runtime path; no cuda/ C++ tree)
src/engine/                     engine.c (transformer, K/V, attention, FFN, MoE)
src/decision/         (JB)      decision.c (OpenJev semantics, candidate scoring)
src/infer/                      api.c (jb.h facade), provider.c (jb_infer_api_v1)
src/serving/core.c                                                        [shared]
src/serving/http/server.c                                                 [partly shared]
src/serving/transports/keel/                                              [shared]
cli/main.c                      decide / eval / --check-request / --bench-kernels
apps/serve/                     serve.c, serve_options.*, serve_log.*     [partly shared]
dist/jb.h, dist/jb.c            Generated amalgamation (see Q-layout)
config/                         sources.mk, package.json, serving-dependencies.json
mk/                             toolchain.mk, qualification.mk
deploy/                         jev-bush@.service, hardening.conf, service.env.example, activate.sh  [shared]
formal/                         copied serving-lifecycle models           [shared]
eval/                           OpenJev fetch/run/score/summarize (moved from tools/)
test/, fuzz/                    contracts, faults, serving fakes, fuzzers
tools/                          generators, guards, packaging, qualification helpers
docs/{design,validation,audits}/, reference/
vendor/keel, vendor/yyjson      pinned, hash-verified                     [shared]
benchmarks/                     kept as-is (or moved to docs/validation)
```

Dependency direction is the same as Inkleberry:
`apps/serve` → `http` → `serving core` → `jb_infer_api_v1` → `infer/api` →
`decision` → `engine` → `kernels`/`cuda`; `http` → `transport` → `keel`.
The library (`libjb`, `dist/jb.c`) never links serving, Keel, yyjson or pthreads.

## 4. Serving design for a decision engine

Inkleberry's serving core is built around token streams. Jev Bush returns one
complete typed result per input. The adaptation:

- **API (decided: OpenJev-compatible).** Mirror OpenJev's HTTP surface
  (`razorback16/openjev`, `openjev/api.py`, TypeSafe OpenAPI 0.2.0 contract) for
  the routes a decision engine can honour. Collected JSON only, no SSE.

  | Route | Support | Notes |
  | --- | --- | --- |
  | `POST /v1/systemone` | Primary | `{model, state, questions, samples?, sequential?, priority?}` uses the same `noul`/`choice`/`score` question schema Jev Bush already parses. Response `{model, answers, usage:{input_tokens, output_tokens:0}}` with per-type `noul` = P(yes); `choice`/`score` with `probabilities`, `confidence`; `score` adds `legend` |
  | `POST /v1/decisions` | Yes | OpenAI Decisions shape: `input` (text parts only), `predicate`/`choice`/`score` questions with `choices[{value,description}]` / `levels[{label,description}]`. Map onto the same `jb_schema` |
  | `GET /v1/models` | Yes | Lists the loaded checkpoint under OpenJev aliases (`openjev-latest` etc.) plus `diffusiongemma-26b` |
  | `GET /health` | Yes | `{"status":"ok"}`, `503 {"status":"engine_dead"}` when the worker is poisoned. `?routes=1` is not supported (single model) |
  | `POST /v1/chat/completions` | **No** | No generation. Returns 404 |
  | `/health/live`, `/health/ready`, `/metrics` | Inkleberry extensions | Kept from the copied coordinator. Additive, not OpenJev routes |

  Rejected with OpenJev's `400 api_usage_error`: `images` (no image tower),
  `steps` ≠ 1 (one denoising step), `think` > 0, unknown models. `samples`
  1–32 matches Jev Bush's existing limit. Errors, auth (`403` missing /
  `401` wrong bearer, constant-time compare), `413` body limit, `503`
  `retry-after: 2`, `529 overloaded_error` `retry-after: 1` (queue full),
  `Server-Timing`, `x-request-id` and `x-typesafe-request-id` follow OpenJev.
  OpenJev's 422 FastAPI validation list is reproduced in shape (`detail[]`
  with `type`, `loc`, `msg`) but message text is not byte-identical.

  Not yet pinned: the exact `answers` nesting (keyed by question name vs.
  grouped by type), `max_questions`, OpenJev's settings env names, and
  `priority`/`sequential` semantics. Phase 5 starts by pinning an OpenJev
  commit, recording request/response fixtures from it, and making those
  fixtures the compatibility test. `priority` is accepted and ignored at
  first (FIFO core). `sequential` maps onto Jev Bush's existing ≤8-decision
  canvas grouping.
- **Provider.** A `jb_infer_api_v1` table with the same lifecycle verbs the
  copied core uses: model open/close, session open/close, request
  create/run/cancel/close, capabilities, emit callback. A decision emits exactly
  one `result` event, then a terminal event. This keeps `core.c` a near-verbatim
  copy and makes it the seam for the future shared library. See Q-provider.
- **Cancellation and deadlines.** Add a cooperative cancel flag checked at layer
  and canvas boundaries in `engine` (atomic load, no allocation). Cancellation
  never changes a completed result; strict output is unaffected. Without it,
  deadlines and client disconnect can only act while a request is queued.
- **Concurrency.** One worker thread per server process owns one session, as in
  Inkleberry. Throughput scales by running processes/replicas with explicit
  `OMP_NUM_THREADS`/placement (matching the recorded 2×32-thread practice).
  Inkleberry's throughput/cohort/refill/prefill-slice options are **not**
  copied; the core is copied with those paths removed or compiled out.
- **Microbatching.** Optional later: the worker can drain up to
  `JB_MICROBATCH` queued requests with an identical schema into one
  `decide_batch` call. Off by default; strict results are already shape-invariant.
- **Prefix cache.** The session's one-entry exact schema-prefix cache is
  per-principal by construction if each principal has its own session; with one
  worker session it must be scoped to the authenticated principal and default
  off, mirroring Inkleberry's HTTP prefix policy.
- **Security posture.** Same as Inkleberry: loopback bind, bearer credential
  (`JB_API_KEY` / `_FILE`), verified artifact hashes (`JB_TOKENIZER_SHA256`,
  `JB_WEIGHTS_SHA256` per shard), bounded body/output, no payloads in logs.
  Special-token spellings in request text remain the caller's responsibility as
  documented today; the server should reject or escape them by policy.
- **Platforms.** POSIX only (Linux qualified, macOS built), as Inkleberry. The
  CPU library keeps full Windows support.

## 5. Phased plan

1. **Governance and docs skeleton** (no code moves): `AGENTS.md`, `CLAUDE.md`,
   `VERSION`, `NOTICE`, `THIRD_PARTY.md`, `docs/README.md`,
   `docs/project-structure.md`, `docs/naming.md`, move roadmap history to
   `reference/`.
2. **Layout move**: `.inc` → `src/<area>/`, `include/jb.h`, `cli/`,
   `config/sources.mk`, `mk/`, `dist/`. Gate: strict golden and amalgamation
   identical in behavior; all current CI jobs green.
3. **Build/packaging parity**: `install-check`, `install-contract-check`,
   C++ consumer, ABI fixture, namespace/export, hardening, fuzz-smoke targets,
   `package.json` + packages, TSan in CI.
4. **Provider seam + cancellation**: `jb_infer_api_v1`, cooperative cancel,
   artifact hashing, capability/memory info. Gate: strict golden unchanged;
   cancel tests at every boundary.
5. **Serving copy**: vendor Keel 3.6.0 + yyjson with hash pins; copy transport,
   Keel adapter, core, HTTP skeleton, apps/serve, deploy, serving tests and
   boundary guard; implement the decision HTTP protocol. Record every copy in
   the shared-components register.
6. **Verification and qualification**: copy the applicable formal scopes and
   re-pin source maps; HTTP qualification against a real checkpoint; service
   package drill; dated validation receipts; release readiness matrix.
7. **Release**: v0.4.0 with qualification JSON.

## 6. Decisions and open questions

Decided 8 December 2026:

| ID | Decision |
| --- | --- |
| Q-api | OpenJev-compatible HTTP API (section 4). `/v1/systemone` and `/v1/decisions`, no chat completions |
| Q-provider | Add the `jb_infer_api_v1` provider v-table and cooperative in-flight cancellation |
| Q-layout | Full split into translation units under `src/<area>/`, `include/jb.h`, generated `dist/jb.c` + `dist/jb.h`. The README one-file build becomes `cc dist/jb.c` |
| Q-license | Relicense Jev Bush from 0BSD to Apache-2.0 to match Inkleberry. All 130 commits have one author, so no other contributor consent is needed. Add `NOTICE`, SPDX headers, and Keel/yyjson (MIT) notices in `THIRD_PARTY.md`. Copied files keep their Apache-2.0 headers unchanged. Do this in phase 1 |

The remaining defaults were also accepted on 8 December 2026:

| ID | Question | Accepted default |
| --- | --- | --- |
| Q-errors | Replace `setjmp`/`longjmp` error frames with status returns | Defer; keep frames inside the library, never across the provider boundary |
| Q-formal | Which formal scopes to copy | Admission, cancellation, retirement, deadlines, handles, HTTP flow, shutdown, startup, logger; skip prefix, tools, stream, batching |
| Q-env | Environment prefix | Keep `JB_` (already used by `JB_MICROBATCH`, `JB_PROFILE`); serving uses `JB_SERVE_*` |
| Q-cuda | Should the server support the CUDA backend | Yes as a startup option, qualified separately; CPU is the default and the first qualified target |
| Q-scope | README states "no server, HTTP transport" | Update scope: optional server outside the library, library stays network-free |
| Q-openjev-pin | Which OpenJev commit defines "compatible" | Pin a current `main` commit in `config/serving-dependencies.json` as a test-only reference (fixtures only, no code vendored) |
| Q-priority | Honour OpenJev `priority` | Accept and ignore at first; add a priority queue to the copied core only if needed, and record it as a divergence |
