# Jev Bush roadmap

Goal: match Inkleberry Finn's engineering maturity and repository structure,
and add an optional OpenJev-compatible HTTP server built on the same Keel-based
serving machinery. Adopted 8 December 2026.

- Gap analysis, target layout, serving design and decisions:
  [Inkleberry parity](design/inkleberry-parity.md)
- Components copied from Inkleberry that a future shared serving library should
  own: [shared serving components](design/shared-serving-components.md)
- CPU performance research, measurements and experiments (the previous
  roadmap): [CPU performance research plan](design/cpu-performance.md)

## Invariants for every phase

- Strict scalar results stay byte-identical to the pinned golden fixture.
  NEON, exact AVX-512 and strict CUDA stay bit-identical to scalar.
- OpenJev decision semantics do not change.
- The library stays network-free. Serving, Keel, yyjson and threads live
  outside `libjb` and the amalgamation.
- Existing CI coverage (Linux x64/arm64, macOS, Windows MSVC/MinGW, AVX2,
  AVX-512 under SDE, sanitizers, fuzzing) must not shrink.
- Report executed and pending checks separately. Compilation and CPU tests do
  not qualify model output or serving.

## Phases

| # | Phase | Status |
| --- | --- | --- |
| 1 | Governance, license and docs skeleton | **Done** (PR #32) |
| 2 | Layout move to the Inkleberry structure | **Done** (PR #33) |
| 3 | Build, install and packaging parity | **Done** (PR #34) |
| 4 | Provider v-table, cancellation and artifact verification | **Done** (PR #35) |
| 5 | Serving: copied core, Keel transport, OpenJev HTTP API, `apps/serve`, `deploy/` | **Done** (PR #36) |
| 6 | Formal models, HTTP/service qualification, validation receipts | **Done** (PR #37; receipts in phase 7) |
| 7 | Release v0.4.0 with a qualification record | **Done** (PR #38, tag `v0.4.0`) |

### 1. Governance, license and docs skeleton

- Relicensed to Apache-2.0: `LICENSE`, `NOTICE`, `THIRD_PARTY.md`, and SPDX
  headers on maintained sources. The amalgamation carries one header.
- `VERSION` is the single version source. `tools/check_version.py` runs in
  `make check-amalgamation`.
- `AGENTS.md`, `CLAUDE.md`, `docs/README.md`, `docs/project-structure.md`,
  `docs/naming.md`, `.gitattributes`.
- The previous roadmap moved to `docs/design/cpu-performance.md`.

### 2. Layout move

- `src/*.inc` → separate translation units under `src/{core,model,kernels,
  cuda,engine,decision,infer}/`, sharing `src/core/internal.h` and one private
  header per area. Shared internals are `JB_INTERNAL`.
- `jb.h` → `include/jb.h`. CLI and self-tests → `cli/main.c`.
- Generated amalgamation → `dist/jb.c` + `dist/jb.h`; every shipped build uses
  it. `make check` also builds and self-tests `jb-modular`.
- `config/sources.mk` (canonical source order, read by the amalgamator) and
  `mk/toolchain.mk`.
- OpenJev evaluation tools → `eval/`; only `eval/data/` and JSONL are ignored.
- Verified: byte-identical machine code against the previous `jb.c` across
  strict, fast-math, CUDA, OpenMP, scalar, AVX2-only, shared and profiling
  builds on arm64 and x86-64.
- Deferred: `src/platform/` extraction (phase 3–4, with the provider work);
  splitting self-tests out of `cli/main.c` into `test/` (phase 3);
  `mk/qualification.mk` (phase 6, once model-backed Make targets exist).

### 3. Build, install and packaging parity

- Make targets: `generated-check`, `abi-contract-check`, `namespace-check`,
  `cxx-check` (all in `check`), `install-check`, `install-contract-check`,
  `harden-check`, `fuzz-smoke`, `source-package`, `embedding-package`,
  `runtime-package`, `packages`, `release-check`.
- `config/package.json` allowlist with an every-file-decided policy test;
  deterministic archives with `MANIFEST.json` digests and `.sha256` files
  (`tools/release.py`); `test/release.py` builds and runs each extracted archive.
- ABI fixture `test/fixtures/abi-3.json`; export and header namespace check;
  C++11 consumer.
- `make install` installs the CLI; pkg-config metadata is relocatable for the
  default layout and names custom `LIBDIR`/`INCLUDEDIR` correctly.
- CI: ThreadSanitizer job; one install/packages/hardening job driving the Make
  targets; fuzzing through `make fuzz-smoke`; `.github/branch-protection.json`.
- `.claude/skills/c-audit/` and `docs/audits/`; `docs/releases.md`,
  `docs/embedding.md`, `docs/runtime-package.md`.
- Decided: `jb --selftest` stays in the CLI. It qualifies a deployed binary on
  its own hardware and every CI platform runs it, so it is not moved to `test/`.
- Replaced: `reference-free-check`, because `release-check` already builds and
  checks the source archive with nothing outside the allowlist.
- Still deferred: `src/platform/` extraction (phase 4).

### 4. Provider seam

Design: [provider ABI](design/provider-abi.md); contract:
[inference ABI](inference-abi.md).

- `include/jb_infer.h`: `jb_infer_api_v1` 1.0, obtained with
  `jb_infer_get_api`. Model, session and request handles; one result event per
  decision; capabilities; memory information; logger and artifact-manifest
  extensions. Implemented in `src/infer/provider.c` over the public library.
- Cooperative cancellation: a per-request flag checked before every
  transformer layer, outside OpenMP regions. Cancelled calls return the new
  `JB_ERROR_CANCELLED` and leave the session reusable; other failures still
  poison it.
- Artifact verification: SHA-256 of the tokenizer bytes parsed and of each
  mapped shard. SHA-256 moves to `src/core/sha256.c` as a streaming,
  allocation-free implementation checked against `hashlib`.
- `src/platform/host_posix.c`, `host_win.c`: monotonic clock and file mapping.
- `jb.h` keeps every structure and `JB_API_VERSION` 3; the ABI fixture gains
  the provider records and the new status as additive entries.
- `test/provider.c` runs the CPU contract in `make check`, and the
  model-backed checks (verification, run, cancellation before and during a
  run, identical answers afterwards) in the release workflow.

### 5. Serving

Guide: [serving](serving.md).

- Vendored Keel 3.6.0, yyjson 0.13.0 and the llhttp license with the same
  per-file pins as Inkleberry (`config/serving-dependencies.json`).
- Copied the transport contract, Keel adapter, lifecycle core, HTTP
  coordinator skeleton, `apps/serve`, `deploy/`, the serving tests, the
  supervisor fence and the boundary guard. Every copy names its source and is
  registered with its upstream hash in `config/shared-components.json`
  (`tools/check_shared_components.py`). The lifecycle core comes from
  Inkleberry's last revision before cohorts (`19a84b5`); the rest from
  `23eecb5`.
- OpenJev pinned at 1.1.0 (`779a804`). `tools/record_openjev_fixtures.py`
  recorded 50 exchanges with a stub engine; `test/serving_http.py` replays 45
  of them exactly and covers the other five (engine-dependent 529/503, body
  limit, unrouted paths) with dedicated tests.
- Routes: `POST /v1/systemone`, `POST /v1/decisions`, `GET /v1/models`,
  `GET /health`, plus Inkleberry's `/health/live`, `/health/ready` and
  `/metrics`. Product-specific parsing and rendering live in
  `src/serving/http/openjev.c`, the generic skeleton in `server.c`.
- One worker per process, CPU. Request errors raised before inference began
  are 400 and keep the worker; anything else retires it for a supervised
  restart. Deadlines and disconnects cancel a running decision within one
  layer. The prefix cache is opt-in and cleared whenever the principal changes.
- Provider change: `session_info` reports `JB_HANDLE_FAILED` once a session is
  unusable, so the core can tell a rejected request from a broken session.
- `make check` runs `serving-check`; `serving-sanitize`, the TSan job and
  `serving-install-check` cover the rest. `make install-serving` installs the
  server, licenses and service templates.
- Pending (phase 6): a run against a real checkpoint, service-package
  qualification, the formal models and receipts. CUDA serving remains a
  separately qualified option.

### 6. Verification and qualification

Design: [verification](design/verification.md).

- **Formal models.** Thirteen scopes in `formal/` (`make formal-check`; data
  checks in `make check`; TLC 1.7.4 and Lean 4.19.0 pinned in
  `formal/tools.json`; `.github/workflows/formal.yml` runs every proof).
  - Copied from Inkleberry with renaming: ring, retirement, admission and
    notification (from `1354ea0`, the formal tree matching the copied core),
    and logger (from `23eecb5`). Their exported decision tables equal
    Inkleberry's.
  - Copied and adapted: cancellation and handles (Jev Bush's own provider),
    startup, shutdown, deadlines (`23eecb5`) and http-flow.
  - New for Jev Bush: classification (worker-step outcomes) and prefix-scope
    (principal-scoped prefix clearing).
  - Every model is bound to the code by source-map hashes, takes its decisions
    from tables exported by the real C, and has mutants it must reject in TLC
    and as executed C mutations.
- **Defects the models and tools found, fixed separately:**
  - `jb-serve` could not start (its event buffer exceeded the core's limit);
  - the HTTP coordinator re-aborted failed responses;
  - provider `session_clear_cache` could race a run;
  - the provider published a run's terminal state before it finished with the
    request and session;
  - two `jb-serve` error exits skipped the log flush;
  - `/v1/decisions` rejected valid requests mixing named and unnamed
    questions;
  - `install-serving` put the unit template where `activate.sh` does not look.
- **Qualification tooling:**
  - `tools/qualify_http.py` requires server answers to equal `jb decide`
    byte for byte; its dry run is in `make check`.
  - `tools/qualify_service.py` is a manual systemd drill.
  - `tools/benchmark_serving.py` measures latency, throughput and process
    scaling.
  - Guide: [serving qualification](serving-qualification.md); claims and
    evidence: [release readiness](release-readiness.md).
- **Model-backed receipts** (recorded in phase 7): release gate, HTTP and
  service qualification on `core`, 8 December 2026 ([index](validation/README.md)).

### 7. Release

- **Qualification on `core`** (Threadripper 9980X, AVX-512, 32 OpenMP threads,
  pinned NVFP4 checkpoint), 8 December 2026. Receipts are in
  `docs/validation/`.
  - The model-backed release gate passed: strict golden, strict invariance over
    40 OpenJev rows, library faults and concurrency, and provider checks.
  - `qualify-http`: every `jb-serve` answer equals `jb decide` byte for byte.
  - The systemd service drill passed: check-config, READY, crash restart,
    activation and rollback, and cleanup.
- **Fixes found while qualifying:**
  - On Linux the CLI printed empty error messages, because `die()` aliased its
    own buffer.
  - An idle keep-alive client waited one 5 ms transport tick per request.
  - A stalled error reply is now aborted once.
- **Upstream.** The serving fixes went to Inkleberry Finn as
  artalis-io/inkleberry#120 (merged).
- **Release.** `VERSION` 0.4.0;
  [release notes](release-notes/v0.4.0.md); [readiness](release-readiness.md).
  Tag `v0.4.0` after merge, build the packages from the tag, and attach them
  with their `.sha256` files and the receipts.

## 0.5.0: CPU serving qualification

Design: [CPU serving qualification](design/cpu-serving-qualification.md).

| # | Milestone | Status |
| --- | --- | --- |
| 8 | Eight-hour soak of `jb-serve` on `core` (load mix, disturbances, answer equality, accounting, resources, shutdown) | **Done**: [serving-soak-2026-12-09](validation/serving-soak-2026-12-09.md) passed; the first run failed on a tool oracle |
| 9 | Process-scaling benchmark at a fixed 64-core budget; microbatching decision | **Done**: [serving-scaling-2026-12-09](validation/serving-scaling-2026-12-09.md) (60 cores beside vLLM); microbatching closed at 1.017× |
| 10 | Operations guide and runnable HTTP examples, sized from 9 | **Done**: [operating jb-serve](serving-operations.md), [`examples/http/`](../examples/http/README.md) (`make http-examples-check`) |
| 11 | Unattended release gate (pull-based on `core`, signed tags only; approved) | **Done**: installed on `core`; proven with `v0.5.0-rc1` ([receipt](validation/model-release-v0.5.0-rc1.md)) |
| 12 | Release 0.5.0 with soak, scaling and gate receipts | **Done**: released as `v0.5.0` ([release notes](release-notes/v0.5.0.md)); gate [receipt](validation/model-release-v0.5.0.md) |

Later: CUDA serving with its GPU reservation guard, as a separate qualification
milestone.

## 0.5.1: serving behaviour fixes

Design: [serving behaviour fixes](design/serving-0.5.1.md).

| # | Milestone | Status |
| --- | --- | --- |
| 13 | SIGTERM lets admitted decisions finish; a second signal or `JB_SERVE_SHUTDOWN_MS` cancels | **Done**: released as `v0.5.1` ([release notes](release-notes/v0.5.1.md)); gate [receipt](validation/model-release-v0.5.1.md) |
| 14 | An unusable session exits 1 so the supervisor replaces the process | **Done**: released as `v0.5.1` |
| 15 | `/health` and `/health/ready` say `draining` during a drain | **Done**: released as `v0.5.1` |
| 16 | Matching Inkleberry Finn pull request for the drain and unusable exit | **Done**: merged ([inkleberry#137](https://github.com/artalis-io/inkleberry/pull/137)) |

## 0.6.0: CUDA serving qualification

Design: [CUDA serving qualification](design/cuda-serving.md) (adopted).

| # | Milestone | Status |
| --- | --- | --- |
| 17 | `JB_SERVE_DEVICE=cuda`, failing closed; `JB_SERVE_CUDA_MATH=strict\|fast` | **Done**: released as `v0.6.0` |
| 18 | GPU reservation guard: `jb-serve` startup identity and memory check; idle guard in the qualification tools | **Done**: released as `v0.6.0` |
| 19 | CUDA HTTP qualification (strict identity, fast agreement), soak and sweep on reserved GPU 1 | **Done**: released as `v0.6.0` ([receipts](validation/README.md#cuda-serving-12-december-2026-060-milestone-19)) |
| 20 | Release gate GPU steps when the reserved card is idle | **Done**: released as `v0.6.0`; tested against fakes, not yet run on `core` (no `gpu` card configured) |
| 21 | Live service checks: watchdog expiry, unusable exit under the unit, `CPUAffinity=`, two units behind a proxy | **Done**: released as `v0.6.0` ([receipt](validation/service-live-2026-12-12.md)) |
| 22 | Release 0.6.0 with the CUDA serving receipts and a gate receipt | **Done**: released as `v0.6.0` ([release notes](release-notes/v0.6.0.md)); gate [receipt](validation/model-release-v0.6.0.md) |

## 0.7.0: `jb-mcp` and the first audits

Design: [`jb-mcp`: decisions for coding agents over MCP](design/mcp-adapter.md) (agreed).

| # | Milestone | Status |
| --- | --- | --- |
| 23 | `jb-mcp` in `apps/mcp/`: MCP over stdio to a loopback `jb-serve`, on Keel and an error-returning split of the library's JSON tokenizer; fake-host tests in `make check`; Claude Code, Codex and Pi registration | **Done**: [`apps/mcp`](../apps/mcp/README.md); Claude Code and Codex calls recorded, Pi skipped (no built-in MCP in 0.73.1); real CPU `jb-serve` on `core` [receipt](validation/mcp-live-2026-12-13.json) |
| 24 | First recorded C and architecture axis audits, every finding fixed with a regression | **Done**: [C audit](audits/2026-12-13-c-audit.md), [axis audit](audits/2026-12-13-axis-audit.md) |
| 25 | Release 0.7.0 with a gate receipt | In progress: [release notes](release-notes/v0.7.0.md) |

## Decisions

| Topic | Decision |
| --- | --- |
| HTTP API | OpenJev-compatible (`/v1/systemone`, `/v1/decisions`); no chat completions |
| Provider seam | Add `jb_infer_api_v1` with cooperative in-flight cancellation |
| Layout | Full split into translation units; amalgamation in `dist/` |
| License | Apache-2.0 for the whole project |
| Error model | Keep `setjmp`/`longjmp` frames inside the library; the provider never crosses them |
| Public API version | `jb.h` stays at version 3; provider additions are versioned in `jb_infer.h` |
| Formal scope | Serving-lifecycle scopes only (see phase 6) |
| Environment prefix | `JB_`, and `JB_SERVE_*` for the server |
| Concurrency | One worker per server process. Scale with processes |
| CUDA serving | Startup option, qualified separately. CPU first |
| OpenJev reference | Pin a commit for test fixtures only. Vendor no code |
| `priority` | Accepted and ignored at first (FIFO core) |
