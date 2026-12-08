# Jev Bush — agent engineering guide

Jev Bush is a correctness-first C11 library and CLI that turns state, a
natural-language predicate and an explicit candidate set into a normalized
probability distribution, using the public DiffusionGemma 26B checkpoints. It is
CPU-first, with an optional CUDA validation backend. It never generates text.

The project is converging on Inkleberry Finn's structure and maturity. See the
[roadmap](docs/roadmap.md). Until a phase lands, this guide describes the
repository **as it is**. Don't create target-layout directories early.

## Read first

- `README.md`, `docs/README.md`, `docs/project-structure.md`, `docs/roadmap.md`.
- `jb.h` for the public ownership, error and threading contracts.
- `NOTICE` and `THIRD_PARTY.md` before adding or copying third-party material.

`main` is the integration/release branch. Use focused feature branches and keep
Linux CI green before merging.

## Architecture and naming

| Path | Responsibility |
| --- | --- |
| `jb.h` | Public C API, types, ownership and ABI-negotiation contracts |
| `src/foundation.inc` | Platform, error frames, cleanup, allocator, arenas |
| `src/json.inc` | Bounded JSON parsing and emission |
| `src/model.inc` | Tokenizer, safetensors validation, mapping, model ownership |
| `src/kernels_*.inc` | Scalar, AVX2, AVX-512, NEON kernels and runtime dispatch |
| `src/cuda.inc` | Optional NVRTC/driver CUDA backend loaded at run time |
| `src/engine.inc` | Transformer, K/V, attention, FFN and MoE execution |
| `src/decision.inc` | OpenJev request semantics and candidate scoring |
| `src/api.inc` | Public typed and JSON library API |
| `src/cli_tests.inc` | CLI, self-tests and kernel benchmarks |
| `src/jb.c` | Canonical modular translation unit (includes the modules) |
| `jb.c` | **Generated** amalgamation. Never hand-edit |
| `test/`, `fuzz/` | Library API, allocation-fault, installed-consumer and fuzz harnesses |
| `tools/` | Python standard-library and shell build, guard and evaluation helpers |
| `benchmarks/` | Pinned golden fixture and machine-readable established results |
| `docs/` | Roadmap, designs (`docs/design/`) and future validation receipts |

Naming (details in `docs/naming.md`): public functions and types use `jb_`,
public macros `JB_`. Internal helpers use `jb_` or the historical `dg_` prefix.
Don't rename internals in unrelated changes. Environment controls and
compile-time options use `JB_` (`JB_MICROBATCH`, `JB_CUDA`, `JB_SCALAR`,
`JB_PROFILE`). Future server controls use `JB_SERVE_*`. The library is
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
- No process termination on external input, no hidden global device ownership,
  no shell commands, no network code in the library. Serving, when it arrives,
  lives outside `libjb` and the amalgamation.

## Numerical contract

- Strict scalar execution defines canonical results. Strict NEON, exact AVX-512
  and strict CUDA must reproduce them bit for bit. AVX2 is deterministic with a
  different reduction order. Fast math is an explicit, separately measured
  experiment.
- Never change probabilities, OpenJev semantics, templates, canvas seeding or
  goldens as a side effect. A numerical change must be presented and validated
  as one, against the golden fixture and `tools/check_strict_invariance.py`.

## Generated and versioned files

- Edit `src/` modules, run `make format`, then regenerate `jb.c` with `make`.
  `python3 tools/amalgamate.py --check` must pass.
- `VERSION` is the single version source. `tools/check_version.py` verifies the
  copies in `src/foundation.inc` and `test/library_api.c`.
- Maintained sources carry
  `SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis`.
  The amalgamator requires it on every module.

## Validation

For host, API or build changes run:

```sh
make check
make lint          # clang-format; sources are stable under 18.1.3 (CI), 18.1.8 and 22
make sanitize
make thread-sanitize
make debug
```

Changes to kernels, engine, decision semantics or CUDA also need the model-backed
golden (`tools/release_model_check.sh`, `tools/check_model_golden.py`) and
strict invariance checks against a real checkpoint. CPU self-tests and
compilation cannot establish numerical equivalence, output quality or speed.
Report executed and pending checks separately, including the toolchain, model,
device and thread placement used.

Don't disturb unrelated GPU workloads or services. Use explicit
`OMP_NUM_THREADS` and placement for any timing you report.

## Style and distribution

C11, four-space indentation, snake_case, explicit bounds and error handling,
clang-format 18. Keep patches focused: no unrelated algorithm, precision or
tuning changes. Never commit model weights, keys, private data, build outputs or
bulk evaluation artifacts. Don't claim correctness, performance or quality
beyond measured results, and keep known gaps visible in docs and PRs.
