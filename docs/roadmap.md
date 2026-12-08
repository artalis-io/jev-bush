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
| 1 | Governance, license and docs skeleton | **Done**, pending review |
| 2 | Layout move to the Inkleberry structure | Not started |
| 3 | Build, install and packaging parity | Not started |
| 4 | Provider v-table, cancellation and artifact verification | Not started |
| 5 | Serving: copied core, Keel transport, OpenJev HTTP API, `apps/serve`, `deploy/` | Not started |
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

- `src/*.inc` → separate translation units under `src/{core,platform,model,
  kernels,cuda,engine,decision,infer}/` with a private `internal.h`.
- `jb.h` → `include/jb.h`. CLI → `cli/main.c`. Self-tests and kernel benchmark
  → `test/`.
- Generated amalgamation → `dist/jb.c` + `dist/jb.h`. The README one-file
  build becomes `cc dist/jb.c`.
- `config/sources.mk`, `mk/toolchain.mk`, `mk/qualification.mk`.
- OpenJev evaluation tools → `eval/`. `.gitignore` currently ignores `/eval/`;
  move that ignore to `eval/data/`.
- Gate: strict golden and all existing CI jobs unchanged.

### 3. Build, install and packaging parity

- Make targets: `install-check`, `install-contract-check`, `generated-check`,
  `release-check`, `reference-free-check`, `fuzz-smoke`,
  `amalgamation-fuzz-smoke`, `harden-check`.
- C++ consumer compile, ABI layout fixture, export/namespace check.
- `config/package.json` allowlist; checksummed source, embedding and runtime
  packages; `tools/release.py`, `tools/version.py`.
- ThreadSanitizer job in CI. `.github/branch-protection.json`.
- Repository-local `.claude/skills/c-audit/`.

### 4. Provider seam

- `include/jb_infer.h`: `jb_infer_api_v1` (model/session/request lifecycle,
  capabilities, memory plan, one result event per decision).
- Cooperative cancellation checked at layer and canvas boundaries. A completed
  result never changes.
- SHA-256 verification of `tokenizer.json` and every shard at load.
- Error frames stay inside the library and never cross the provider boundary.

### 5. Serving

- Vendor Keel 3.6.0 and yyjson with per-file hash pins in
  `config/serving-dependencies.json`.
- Copy the transport contract, Keel adapter, lifecycle core, HTTP coordinator
  skeleton, `apps/serve`, `deploy/` and the serving tests and boundary guard, as
  listed in the shared components register.
- OpenJev-compatible routes: `POST /v1/systemone`, `POST /v1/decisions`,
  `GET /v1/models`, `GET /health`. Inkleberry's `/health/live`,
  `/health/ready` and `/metrics` stay as extra routes.
- First pin an OpenJev commit and record request/response fixtures. Those
  fixtures are the compatibility tests.
- One worker per process, CPU by default, CUDA as a separately qualified
  option. Environment variables use `JB_SERVE_*`.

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
| Error model | Keep `setjmp`/`longjmp` frames inside the library for now |
| Formal scope | Serving-lifecycle scopes only (see phase 6) |
| Environment prefix | `JB_`, and `JB_SERVE_*` for the server |
| Concurrency | One worker per server process. Scale with processes |
| CUDA serving | Startup option, qualified separately. CPU first |
| OpenJev reference | Pin a commit for test fixtures only. Vendor no code |
| `priority` | Accepted and ignored at first (FIFO core) |
