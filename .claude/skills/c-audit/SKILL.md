---
name: c-audit
description: Audit Jev Bush's C API, parsers, ownership, error frames, OpenMP and session concurrency, CUDA loader, numerical contracts, packaging and evidence.
user-invocable: true
---

# Jev Bush C audit

Adapted from bitnet.c's `.claude/skills/c-audit/SKILL.md` by way of Inkleberry
Finn's version, which itself drew on Jev Bush's error-frame, parallel-region,
concurrency, invariance and run-manifest checks. See `docs/audits/README.md`.
This skill is self-contained; sibling repositories are not runtime dependencies.

`/c-audit [paths]` audits without modifying runtime code. Default scope is
`include/`, `src/`, `cli/`, their build contracts (`Makefile`, `mk/`, `config/`)
and validation tools. `dist/` is generated; fix sources, never the amalgamation.

## Procedure

1. Read `AGENTS.md`, `THIRD_PARTY.md`, `include/jb.h` and
   `docs/project-structure.md`. Record the exact revision, dirty state and scope.
2. Run `make check lint`. Its guards (`tools/check_error_boundaries.py`,
   `tools/check_parallel_regions.py`, namespace, ABI fixture) are lexical or
   layout checks, not a complete C analyzer: macros and function pointers (the
   kernel and accelerator tables) are not followed.
3. Memory safety: checked size arithmetic (`jb_size_add`, `jb_size_mul`) before
   allocation, offsets and alignment; arena plans matching their use; allocator
   pairing through the injected allocator; initialization; cleanup on every
   `die()` path; borrowed and mapped lifetimes; bounds on strings, tokens,
   positions, canvases and scratch.
4. Untrusted inputs: safetensors headers (size, dtype, rank, shape, byte ranges,
   duplicate or overlapping tensors, `__metadata__`), `tokenizer.json`, request
   JSON (depth, size, duplicate keys, UTF-8, NUL, surrogates, special-token
   spellings) and resource limits. Compare with the fuzz harnesses and their
   seed corpora; a new parser path needs a seed.
5. Error frames: every failure-capable public path crosses a frame; nothing
   inside an OpenMP region may fail or allocate; tracked allocations are released
   on failure and untracked when ownership moves to a session or result;
   destructors never fail. `abort()` is only for internal contract violations.
6. Concurrency: an immutable, shared model; one active call per session (the
   `busy` flag); thread-local error state; allocator and log callbacks that may
   re-enter; the CUDA call mutex and context save/restore. Concurrent sessions
   are supported on the CPU; do not assume Inkleberry's one-owner model.
7. Numerics: strict scalar defines results; NEON, exact AVX-512 and strict CUDA
   must be bit-identical, AVX2 deterministic. Check `FP_CONTRACT`, reduction
   order, fast-math gating and runtime dispatch. Never change kernels, templates,
   seeding, probabilities or goldens to make an audit pass.
8. CUDA loader: `dlopen`/`dlsym` names, `pthread_once` initialization, NVRTC
   options (`--fmad=false`), failure fallback to the CPU, process-lifetime
   retention, device memory ownership and cleanup without an error frame.
9. Build, package and ABI: modular and amalgamated agreement (`jb-modular`),
   `JB_INTERNAL` and guarded prototypes, the ABI fixture, exported symbols,
   C/C++ installed consumers, Linux hardening, MSVC and MinGW builds, sanitizers,
   fuzzing and the package allowlist.
10. Evidence: exact model files and hashes, executable identity, toolchain,
    thread count and placement, strict versus fast math, read policy. Use
    `tools/capture_run_manifest.py`; a historical result does not qualify a new
    revision.
11. Report confirmed findings by severity, exact file:line, triggering input,
    evidence, impact and the smallest fix. Separate analyzer candidates, rejected
    false positives, known limitations and checks not executed. A grep match is
    not a confirmed defect.

## Execution limits

Model-backed checks need a local checkpoint the operator provides; never
download models or datasets as part of an audit. Don't disturb other GPU or CPU
workloads; report timings only with explicit `OMP_NUM_THREADS` and placement.
If a check cannot run, say so and leave it pending.

`--fix` additionally authorizes small reviewed fixes after recording findings,
each with a focused regression, regenerating `dist/` and running the checks.
Numerical, architectural or ABI changes need an explicit design and review.

## Report

Write `docs/audits/YYYY-MM-DD-c-audit.md`, with a compact JSON companion when
useful: revision and scope; findings table; category coverage; tool outputs and
false-positive triage; executed versus pending checks; numerical and golden
preservation; next steps. Do not copy model weights, secrets or bulk logs into Git.

The adapted bitnet.c checklist keeps its MIT notice in `LICENSE.bitnet`; Jev
Bush additions follow the repository license.
