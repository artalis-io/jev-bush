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
| 5 | Serving: copied core, Keel transport, OpenJev HTTP API, `apps/serve`, `deploy/` | **Done**, pending review |
| 6 | Formal models, HTTP/service qualification, validation receipts | Not started |
| 7 | Release v0.4.0 with a qualification record | Not started |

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

- Copy formal scopes: admission, cancellation, retirement, deadlines, handles,
  HTTP flow, shutdown, startup, logger, notification, output ring. Re-pin their
  source maps.
- HTTP and service-package qualification against a real checkpoint. Dated
  receipts in `docs/validation/`. Release readiness matrix.

### 7. Release

- Tag v0.4.0 with release notes and a qualification JSON asset.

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
