# Jev Bush — agent engineering guide

Jev Bush is a correctness-first C11 library and CLI that turns state, a
natural-language predicate and an explicit candidate set into a normalized
probability distribution, using the public DiffusionGemma 26B checkpoints. It is
CPU-first, with an optional CUDA validation backend. It never generates text.

The project is converging on Inkleberry Finn's structure and maturity. See the
[roadmap](docs/roadmap.md). This guide describes the repository **as it is**.
Don't create directories for later roadmap phases early.

## Read first

- `README.md`, `docs/README.md`, `docs/project-structure.md`, `docs/roadmap.md`.
- `include/jb.h` for the public ownership, error and threading contracts.
- `NOTICE` and `THIRD_PARTY.md` before adding or copying third-party material.

`main` is the integration/release branch. Use focused feature branches and keep
Linux CI green before merging.

## Architecture and naming

| Path | Responsibility |
| --- | --- |
| `include/jb.h` | Public C API, types, ownership and ABI-negotiation contracts |
| `include/jb_infer.h` | Versioned provider v-table for serving layers (`docs/inference-abi.md`) |
| `src/core/internal.h` | The private interface; the only `src/` header a source includes |
| `src/core/` | Error frames, cleanup, allocator, arenas (`foundation`); bounded JSON; SHA-256 |
| `src/platform/` | Monotonic clock and file mapping, one file per platform |
| `src/model/` | Tokenizer, safetensors validation, mapping, model ownership |
| `src/kernels/` | Scalar, AVX2, AVX-512, NEON kernels and runtime dispatch |
| `src/cuda/` | Optional NVRTC/driver CUDA backend loaded at run time |
| `src/engine/` | Transformer, K/V, attention, FFN and MoE execution |
| `src/decision/` | OpenJev request semantics and candidate scoring |
| `src/infer/` | Public typed and JSON library API (`api.c`); provider facade (`provider.c`) |
| `cli/` | CLI, self-tests and kernel benchmarks |
| `include/serving/`, `src/serving/`, `apps/serve/`, `deploy/`, `vendor/` | Optional POSIX HTTP server (`docs/serving.md`), copied from Inkleberry Finn. Outside `libjb`; see the per-directory `AGENTS.md` |
| `dist/jb.c`, `dist/jb.h` | **Generated** amalgamation. Never hand-edit |
| `config/sources.mk`, `mk/toolchain.mk` | Canonical source order; compiler, platform and hardening policy |
| `test/`, `fuzz/` | Library API, allocation-fault, installed-consumer and fuzz harnesses |
| `tools/` | Python standard-library and shell build, guard and qualification helpers |
| `eval/` | Optional OpenJev evaluation tools; not part of the library or packages |
| `benchmarks/` | Pinned golden fixture and machine-readable established results |
| `docs/` | Roadmap, project map, designs (`docs/design/`) |

Naming (details in `docs/naming.md`): public functions and types use `jb_`,
public macros `JB_`. Internal helpers use `jb_` or the historical `dg_` prefix.
Don't rename internals in unrelated changes. Environment controls and
compile-time options use `JB_` (`JB_MICROBATCH`, `JB_CUDA`, `JB_SCALAR`,
`JB_PROFILE`). Server controls use `JB_SERVE_*`. The library is
`libjb` and the pkg-config package is `jev-bush`.

## Library contract

- Keep opaque owned handles, typed requests, explicit `jb_status` returns,
  `struct_size`/`api_version` negotiation and documented borrowed spans.
- A model is immutable and shareable across threads. A session permits one
  active call. Results own their memory.
- Route owned allocations through the injected allocator. Check size, offset,
  shape, narrowing and allocation arithmetic before use. Bound parser work.
- Internal failures use `die()` and error frames. Every failure-capable public
  path must cross an error frame (`tools/check_error_boundaries.py`). Nothing
  inside an OpenMP region may fail or allocate (`tools/check_parallel_regions.py`).
- Validate checkpoint tensor names, dtypes and shapes before use. Mapped files
  must stay immutable for the mapping lifetime.
- Cancellation is checked only between layers, outside OpenMP regions, and
  must never change what an uncancelled call computes. A cancelled call leaves
  its session reusable; keep every new inference workspace resettable by its
  next `*_begin`.
- No process termination on external input, no hidden global device ownership,
  no shell commands, no network code in the library. Serving lives outside
  `libjb` and the amalgamation (`tools/check_serving_boundaries.py`).

## Numerical contract

- Strict scalar execution defines canonical results. Strict NEON, exact AVX-512
  and strict CUDA must reproduce them bit for bit. AVX2 is deterministic with a
  different reduction order. Fast math is an explicit, separately measured
  experiment.
- Never change probabilities, OpenJev semantics, templates, canvas seeding or
  goldens as a side effect. A numerical change must be presented and validated
  as one, against the golden fixture and `tools/check_strict_invariance.py`.

## Generated and versioned files

- Edit `src/` and `cli/`, run `make format`, then regenerate `dist/` with
  `make`. `python3 tools/amalgamate.py --check` must pass. New sources go in
  `config/sources.mk` in dependency order; a source includes only
  `core/internal.h`.
- Functions or variables shared between translation units are declared
  `JB_INTERNAL` in their area's header (hidden visibility in the modular build,
  `static` in the amalgamation). Everything else stays `static`. Guard a
  prototype with the same conditions as its definition: an unused `static`
  prototype breaks `-Werror` builds.
- Functions that never return (`die()` and its wrappers) carry `JB_NORETURN`,
  so the modular build sees what the single translation unit infers. The
  amalgamation drops it to keep codegen unchanged.
- Shipped binaries and libraries build from `dist/jb.c`. `make check` also runs
  `jb-modular`, built from the separate translation units.
- `VERSION` is the single version source. `tools/check_version.py` verifies the
  copies in `src/core/foundation.h` and `test/library_api.c`.
- Maintained sources carry
  `SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis`.
  The amalgamator requires it on every module.

## Validation

For host, API or build changes run:

```sh
make check                      # self-tests, modular build, ABI fixture, namespace, C++ consumer, serving
make lint                       # clang-format; stable under 18.1.3 (CI), 18.1.8 and 22
make install-check install-contract-check
make sanitize thread-sanitize debug
make serving-sanitize           # serving core and HTTP under ASan/UBSan (TSan runs in thread-sanitize)
make release-check              # package allowlist; build and run every extracted archive
make harden-check               # Linux ELF hardening
make fuzz-smoke                 # FUZZ_CC=clang with libFuzzer
```

Adding, renaming or removing a tracked file means updating
`config/package.json` (`source_files` or `excluded`) in the same change;
`test/package_policy.py` fails otherwise. A file copied from Inkleberry Finn
names its source in its header and is registered in
`config/shared-components.json` and `docs/design/shared-serving-components.md`.
OpenJev compatibility is defined by `test/fixtures/openjev/`; change a response
shape only with a recorded fixture that shows OpenJev doing the same. An ABI change needs a new
`JB_API_VERSION` and `test/fixtures/abi-N.json`, never an edited fixture.

Changes to kernels, engine, decision semantics or CUDA also need the model-backed
golden (`tools/release_model_check.sh`, `tools/check_model_golden.py`) and
strict invariance checks against a real checkpoint. CPU self-tests and
compilation cannot establish numerical equivalence, output quality or speed.
Report executed and pending checks separately, including the toolchain, model,
device and thread placement used.

Don't disturb unrelated GPU workloads or services. Use explicit
`OMP_NUM_THREADS` and placement for any timing you report.

## Audits

Use `.claude/skills/c-audit/SKILL.md` for `/c-audit`; reports go in
`docs/audits/`. Keep runtime findings separate from tooling changes and do not
auto-fix numerical policy or goldens.

## Style and distribution

C11, four-space indentation, snake_case, explicit bounds and error handling,
clang-format 18. Keep patches focused: no unrelated algorithm, precision or
tuning changes. Never commit model weights, keys, private data, build outputs or
bulk evaluation artifacts. Don't claim correctness, performance or quality
beyond measured results, and keep known gaps visible in docs and PRs.
