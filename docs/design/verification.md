# Verification and qualification design (roadmap phase 6)

Status: **implemented** (decisions in §7; results in the [roadmap](../roadmap.md), phase 6). Phase 6 brings Inkleberry Finn's evidence for the
serving stack to Jev Bush:

- formal models of the serving lifecycle, tied to the copied C code;
- model-backed HTTP and service qualification;
- dated receipts and a release-readiness matrix.

It changes no inference code, numerics or HTTP behaviour. A model, once copied,
may expose a defect; any fix goes through a separate, labelled change.

## 1. How Inkleberry ties its models to its code

Each scope in `formal/<scope>/` holds several kinds of file:

| File | Role |
| --- | --- |
| `*.tla`, `*.cfg` | TLA+ models checked by TLC |
| `checks.json` | Expected outcomes for TLC: `ok` for the real model; for each `MC_Buggy_*` mutant, the invariant it must break; for each `MC_Witness_*`, the state it must reach |
| `*.lean` | Lean 4 lemmas over the same decision tables (no `sorry`, `admit` or `axiom`, by check) |
| `*Data.tla`, `*Data.lean` | Decision tables generated from the real C guards |
| `source-map.json` | SHA-256 of every source and doc file the model describes, plus a review note |
| `tools.json` | Checksum-pinned TLC 1.7.4 and Lean 4.19.0 |

The generated tables come from a C driver, `test/formal_<scope>.c`. It
`#include`s the real `src/serving/core.c` (or `server.c`, `serve.c`), drives
every combination of a guard's inputs, and prints the decisions as JSON
(`--export`).

`tools/formal/<scope>.py` then runs the pipeline:

1. Regenerate the data files from that export and require them to be identical.
2. Require every source-map hash to match, so any code change forces a review.
3. Run TLC on every configuration and compare each outcome with `checks.json`.
4. Run Lean on the lemmas.
5. Write a JSON receipt.

The driver also carries ordinary C regressions for the same guards. CI fetches
the pinned tools on Ubuntu and runs all scopes.

The binding is mechanical. A model describes the copied code only if the
exported tables match, and the hashes force a re-review on every edit.

## 2. Which revision to copy

Jev Bush's lifecycle core is Inkleberry's `19a84b5`, the version before cohort
batching. Inkleberry's lifecycle models were all written between `462a5bf` and
`1354ea0` (2 December). `core.c` and `ifn_serving.h` did not change in that
range, so **`1354ea0` is the formal tree that describes exactly the core we
copied**. The later models (cohort, refill, prefill lanes) describe paths Jev
Bush does not have.

Exceptions:

- **logger** (`090dd0d`, 6 December). It is independent of cohorts, and
  `serve_log.c` was copied from current `main`.
- **deadlines.** The transport cutoff fix `57fa7ae` reordered the safety
  timer, and that fix is part of the transport adapter we copied. Take the
  `main` revision of the deadline model.

## 3. Scopes

### Copy with renaming only

These model the lifecycle core and the log sink, which were copied unchanged
apart from renaming. Re-pin the source maps and port the C driver to `jb_`.

| Scope | Binds | Covers |
| --- | --- | --- |
| admission | `core.c` | Queue admission, quotas, expiry, worker hand-off |
| retirement | `core.c` | Slot reuse, generation checks, cleanup-gated release |
| notification | `core.c` | Coalesced wake and acknowledgement |
| ring | `core.c` | SPSC output publication and reclamation |
| logger | `serve_log.c` | Diagnostics queue publication, rollover, shutdown |

### Copy and adapt

Each of these binds code that was changed on copy, or Inkleberry's own
provider, which Jev Bush reimplemented.

| Scope | Binds | What changes in Jev Bush |
| --- | --- | --- |
| cancellation | `src/infer/provider.c` | Inkleberry's model covers its provider's cancel control word against the run's atomic seal. Jev Bush's provider uses an exchanged cancel flag and a state CAS (`PREPARED` to `RUNNING`), checked between layers. Re-derive the race on that code. Without a seal, an accepted cancel may still end completed or failed (the run finished before its next layer check); a cancel after the terminal state is `TOO_LATE`, and a cancel before the run starts means no decision runs |
| handles | `src/infer/provider.c` | Model, session and request counts and close guards of Jev Bush's provider |
| shutdown | `core.c`, `server.c`, `serve.c` | Drain, join and teardown are unchanged, but `jb-serve` links the provider directly, so the module-retention branches go |
| deadlines | `core.c`, `server.c`, `transport.c`, `serve.c` | The emit callback keeps a complete result even after a stop. The transport cutoff sits 2 s behind the deadline instead of 1 ms. Re-derive the clock-ordering argument for that margin |
| http-flow | `server.c`, `core.c` | One collected result, then a write; no streaming, so the stream and tool states disappear. Stall detection covers the pending answer bytes |
| startup | `serve.c`, `core.c`, `server.c` | Direct link: no `dlopen`, no module retention, no tokenizer. The boot/publication/bind handshake is unchanged |

### New, Jev Bush only

These cover behaviour the copied models do not.

| Scope | Obligation |
| --- | --- |
| classification | A failure becomes `REJECTED` only before inference, or for `JB_ERROR_REQUEST` while the session is still ready. Everything else is `PROVIDER`, and a provider fault never dispatches again. Exported from the real worker-step guards, together with the "a successful decision emitted exactly one result" check |
| prefix-scope | A request never runs against a prefix entry produced for another principal. The entry is cleared before any principal change, and a failed clear is a provider fault, never a rejection |

### Not copied

| Scope | Why |
| --- | --- |
| prefix | Models Inkleberry's per-request cache scope; replaced by prefix-scope |
| preparation | The deferred tool-input preparation hook is unused in Jev Bush |
| budget | Models Inkleberry's provider allocator reservations |
| stream, tools | SSE finalization and tool framing do not exist in Jev Bush |
| extents | Inkleberry's artifact extent checks |
| cohort, refill, prefill, lanes | Not copied (phase 5) |

### Lifecycle documents

The source maps hash the documents a model relies on. Copy Inkleberry's
`docs/serving-lifecycle.md`, `docs/serving-transport.md`,
`docs/deadline-timer-ordering.md` and `docs/design/request-observability.md`
as Jev Bush versions. That splits the
contract-level text out of `docs/serving.md`.

## 4. Proof tooling

- **Pinned tools:** TLC 1.7.4 and Lean 4.19.0, by URL and SHA-256 in
  `formal/tools.json`. Fetched at run time, never committed.
- **Make:** one `formal-<scope>-check` target per scope and a `formal-check`
  aggregate, in `mk/formal.mk`. Not part of `make check`, because they need
  Java and Lean.
- **CI:** a `formal.yml` workflow on Ubuntu fetches and verifies the tools, then
  runs every scope, copied from Inkleberry's `formal-cancellation.yml`.
- **Make check:** stays fast. It runs the C drivers' regressions and the
  table/source-map checks without TLC or Lean, so a code change that
  invalidates a model fails locally.
- **Receipts:** `docs/validation/formal-<scope>-<date>.json` (tool versions,
  hashes, every check's outcome), one per scope, written by the CI run that
  passed.

## 5. Model-backed qualification

Run on the self-hosted Linux runner (`model-release.yml`, `workflow_dispatch`).
Never in `make check`.

| Tool | Copied from | Qualifies |
| --- | --- | --- |
| `tools/qualify_http.py` | Inkleberry, same name | Starts its own `jb-serve` on the checkpoint in an owned process group. Runs both routes, concurrency, rejection, missing and wrong keys, disconnect before headers, queued disconnect, deadline and drain. **Requires every answer to be byte-identical to `jb decide` on the same request.** This is the claim that sets Jev Bush apart |
| `tools/qualify_service.py` | Inkleberry, same name | systemd user-service install, `--check-config`, notify/ready, crash restart, activation and rollback through `deploy/activate.sh`. Linux with a user systemd session only |
| `tools/benchmark_serving.py` | Inkleberry, same name | Latency and throughput per process and for N processes with explicit `OMP_*` placement |
| `mk/qualification.mk` | Pattern | `qualify-http`, `qualify-service`, `benchmark-serving`; the receipt path; guards against touching an existing endpoint |

Each run writes `docs/validation/<name>-<date>.{json,md}` recording:

- checkpoint and tokenizer digests;
- build and toolchain;
- CPU and thread placement;
- every check and its result;
- for benchmarks, timings.

`docs/release-readiness.md` gives one row per claim: what is claimed, the
evidence (test, model, receipt), its status, and what is not claimed.
Phase 7's release record points at it.

## 6. Order of work

1. **Tools and the first scope.** Proof tooling, plus `mk/formal.mk` and CI with
   one rename-only scope (ring) end to end, including receipts.
2. **Rename-only scopes.** The other four (§3).
3. **Adapted scopes.** Cancellation, handles, shutdown, deadlines, http-flow,
   startup.
4. **New scopes.** Classification and prefix-scope.
5. **Qualification.** Tools and make targets; the user runs them on the
   checkpoint; receipts and the readiness matrix are committed afterwards.

Steps 1 to 4 can land as one or several PRs. Step 5 lands as tooling first;
its receipts come from runs only you can do.

## 7. Decisions

| Question | Decision |
| --- | --- |
| Scope set | Thirteen scopes: the copied and adapted ones in §3 plus two new (classification, prefix-scope); the rest skipped. On closer reading, cancellation and shutdown bind adapted code, so they moved from "copy" to "adapt"; the set is unchanged |
| Where the proofs run | CI (`formal.yml`, Ubuntu, pinned tools) **and** locally: Java is present, and Lean 4.19.0 is installed into a scratch directory, so every proof runs before a push |
| Service qualification | A documented manual procedure with `tools/qualify_service.py`, run by the maintainer on a Linux host with a user systemd session; the receipt is committed afterwards |
| Benchmark | `tools/benchmark_serving.py` and its make target ship in phase 6. A receipt is optional and not required for v0.4.0 |
