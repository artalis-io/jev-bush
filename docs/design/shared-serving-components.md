# Shared serving components register

Status: **copied** in roadmap phase 5 (runtime, deployment and serving tests);
the formal models follow in phase 6. This register lists every component Jev
Bush copies from Inkleberry Finn. Each one is a candidate for a future shared
serving library. Until that library exists, copies are kept as close to the
source as possible so they can be re-diffed and merged later.

Source of copies: `artalis-io/inkleberry` `origin/main` at `23eecb5`, except the
lifecycle core and its tests, which come from `19a84b5`: the last revision
before throughput cohorts, refill and bounded prefill were added. Deleting
those paths from `23eecb5` would have rewritten most of `core.c`; starting
from the revision without them keeps the copy a near-verbatim subset. The
changes after `19a84b5` that touch the single-worker path (table-extent checks
before extension fields) only guard the batch extensions Jev Bush does not
use.

`config/shared-components.json` records, for each copied file, its upstream
path, commit, class and the upstream file's SHA-256, plus the divergence.
`tools/check_shared_components.py` (in `make generated-check`) requires every
copy to name its source in its header and every file claiming to be a copy to
be registered; `--upstream PATH` re-checks the upstream hashes against an
Inkleberry checkout. Vendored dependencies stay pinned per file in
`config/serving-dependencies.json` (Inkleberry 20e5987 without the vision-only stb_image dependency).

## Copy rules

0. Both projects are Apache-2.0 (Jev Bush relicenses in phase 1), so copied
   files keep their SPDX header and Artalis copyright unchanged.
1. Copy, then rename only the namespace: `ifn_`→`jb_`, `IFN_`→`JB_`,
   `INKLEBERRY_`→`JB_`, `inkleberry`→`jev-bush`. Keep a one-line header comment
   `Copied from inkleberry <commit> <path>; shared-component candidate`.
2. Do not refactor copied code for style. Behavior changes go in separate,
   labeled commits so the eventual three-way merge stays readable.
3. When removing Inkleberry-only features (cohorts, refill, prefill slices,
   tools, SSE), delete whole blocks; don't rewrite surrounding logic.
4. Fixes found in either repo get raised in the other one. The register lists
   every divergence.

## Classification

- **Verbatim**: namespace rename only. Should become shared code as-is.
- **Adapted**: generic skeleton plus model-specific parts. Shared after a split.
- **Pattern**: tooling or policy copied as a template, not as a library.
- **Not copied**: Inkleberry-specific; listed so nobody copies it by accident.

## Runtime components

| Component | Inkleberry source | Class | Coupling to remove before sharing | Jev Bush changes on copy |
| --- | --- | --- | --- | --- |
| Transport contract | `include/serving/ifn_transport.h` | Verbatim | Depends only on `ifn_infer_bytes` and `ifn_infer_allocator` from `ifn_infer.h`. Move those two types into a small shared `*_common.h` | None |
| Keel transport adapter | `src/serving/transports/keel/{transport.c,deadline.h}`, `include/serving/ifn_transport_keel.h` | Verbatim | Same two types | Jev Bush checks for Keel 3.6.9 |
| Keel 3.6.0 vendor tree | `vendor/keel` (tag `v3.6.0`, commit `bedc7c63`) | Verbatim | Already a separate pinned dependency | Jev Bush now pins v3.6.9 (f3dc96c5) with updated per-file hashes |
| yyjson vendor | `vendor/yyjson` | Verbatim | None | Used by serving only. The library keeps `src/core/json.c` |
| Dependency pin manifest + checker | `config/serving-dependencies.json`, `tools/check_serving_dependencies.py` | Adapted | Paths | Omit stb_image from the serving manifest |
| Serving license install | `vendor/serving-licenses`, `install-serving-http` rule | Verbatim | Install prefix name | `share/jev-bush/serving-licenses` |
| Lifecycle core | `src/serving/core.c`, `include/serving/ifn_serving.h` | Adapted | Typed against `ifn_infer_api_v1`, `ifn_infer_input_v1` and token counters. A shared version needs an opaque payload plus a provider-neutral run/cancel/emit contract | Remove throughput/cohort/refill/prefill-slice/execution-profile paths. Rename token counters to generic units (inputs/decisions). Keep admission, quotas, queue deadline, cancel, retire, ring, metrics, notify/ack |
| HTTP coordinator | `src/serving/http/server.c`, `include/serving/ifn_http.h` | Adapted | Route table, auth, health/ready/live, metrics rendering, error/observation records, pump/stall/shutdown are generic. Chat parsing, SSE framing, tool chunks, `/tokenize` are Inkling-specific | Keep the generic skeleton. Replace parse/final with OpenJev `/v1/systemone` and `/v1/decisions` request/response JSON. Replace the error body with OpenJev's `detail` format. Add the `Server-Timing` and `x-typesafe-request-id` headers. No SSE, no tools, no `/tokenize` |
| Error/auth status mapping | inside `server.c` (`ifn_http_error*`, `ifn_http_status_code`) | Adapted | A per-product error renderer is the natural plug-in point for a shared library | OpenJev codes: 401/403 auth, 413 body, 503 + `retry-after: 2`, 529 + `retry-after: 1` for queue full (Inkleberry uses 429/503) |
| Observation records | `ifn_http_observation`, `ifn_http_*_name` | Adapted | Field names refer to tokens | `generated_tokens` becomes `decisions` |
| Server options | `apps/serve/serve_options.{c,h}` | Adapted | Credential/key-file loading, bounded numeric env parsing, connection/queue/deadline/shutdown knobs are generic. Policy/profile/MTP/tools knobs are not | Keep generic knobs under `JB_SERVE_*`. Add `JB_SERVE_MICROBATCH` later |
| Log sink | `apps/serve/serve_log.{c,h}` | Adapted | Observation struct name | JSONL record fields follow `jb_http_observation` (route, native state, input/prefill tokens, result bytes); the queue protocol is unchanged |
| Composition root | `apps/serve/serve.c` | Adapted | Worker thread, signal handling, bind/bootstrap order, supervision glue are generic. Provider loading and artifact verification are model-specific | Link `libjb` directly or load the provider table. Verify every safetensors shard + `tokenizer.json` |
| Tokenizer count route helper | `apps/serve/serve_tokenizer.*` | Not copied | Inkling chat template | Not needed |
| Model tool adapter | `src/serving/tools/`, `ifn_tools*.h` | Not copied | Inkling tool framing | Not needed |
| Provider batch/refill extensions | `include/ifn_infer_batch.h` | Not copied | GPU cohort execution | Not needed |
| Provider ABI shape | `include/ifn_infer.h` (`ifn_infer_api_v1`) | Pattern | The lifecycle core consumes this table; a shared library would need one neutral provider contract | Re-implemented as `jb_infer_api_v1` (phase 4) with the same entry points, record headers and error records; decision results are one event instead of a token stream. See `docs/inference-abi.md` |

## Deployment components

| Component | Inkleberry source | Class | Notes |
| --- | --- | --- | --- |
| systemd unit template | `deploy/inkleberry@.service` | Adapted | Rename the unit and binary. Drop GPU device policy. Add CPU affinity and `OMP_*` environment |
| Hardening drop-in | `deploy/hardening.conf` | Verbatim | Same sandboxing |
| Environment template | `deploy/service.env.example` | Adapted | `JB_*` variables, CPU thread placement |
| Activation/rollback | `deploy/activate.sh` | Verbatim | Paths and names only |
| Service package docs | `docs/serving-package.md`, `docs/serving-operations.md` | Adapted | Rewrite the model-specific sections |

## Verification and test components

| Component | Inkleberry source | Class | Notes |
| --- | --- | --- | --- |
| Fake provider / fake transport | `test/serving_provider.h`, `test/serving_transport_fake.c` | Adapted | Fake provider emits one decision result |
| Lifecycle tests | `test/serving.c` | Adapted | Drop batch/refill cases |
| HTTP host and OOM tests | `test/serving_http_host.c`, `test/serving_http_oom.c` | Adapted | Decision routes |
| Log contention, options tests | `test/serve_log*.c`, `test/serve_options.c` | Verbatim / Adapted | |
| Supervisor and service qualification | `test/serving_supervisor.py`, `test/service_package.py`, `tools/qualify_service.py` | Adapted | |
| HTTP client/qualification | `test/http_client.py`, `tools/qualify_http.py`, `tools/benchmark_serving.py` | Adapted | Decision payloads |
| Idle-GPU guard | `tools/gpu_guard.py` (from `tools/run_cuda_smoke.py`) | Adapted | A library for the qualification tools with a run-time re-check that allows the tool's own servers, a settle period for the utilization reading after them, and the card's Xid errors from the kernel log; no Windows reservation |
| Serving boundary guard | `tools/check_serving_boundaries.py`, `test/serving_boundaries.py` | Verbatim | Rules for which includes are allowed where |
| Formal models | `formal/{admission,cancellation,retirement,deadlines,handles,http-flow,shutdown,startup,logger,notification,ring}` + `tools/formal` + `test/formal_*.c/py` | Adapted | Re-pin `source-map.json` to the copied files. Skip `prefix`, `tools`, `stream`, `preparation`, `budget`, `extents` unless their code is copied |
| Process-tree / worker lifetime | `tools/process_tree.py`, `tools/check_worker_lifetime.py` | Pattern | |
| Release readiness index | `docs/release-readiness.md` | Adapted | One row per Jev Bush claim; same status vocabulary |

## Build and governance patterns (copied as templates, not shared code)

| Pattern | Inkleberry source |
| --- | --- |
| Source inventory | `config/sources.mk` |
| Toolchain and qualification Make fragments | `mk/toolchain.mk`, `mk/qualification.mk` |
| Package allowlist and release tooling | `config/package.json`, `tools/release.py`, `tools/version.py`, `test/package_policy.py` |
| Install contract and hardening checks | `test/install_contract.py`, `tools/check_hardening.py`, `test/hardening.py` |
| Namespace and export checks | `test/namespace.py`, `test/native_symbols.py` |
| Amalgamation generator tests | `test/amalgamate_generator.py`, `test/amalgamation.py` |
| Audit skill and boundary checker | `.claude/skills/c-audit/`, `tools/check_audit_boundaries.py` |
| Agent guides | `AGENTS.md`, `CLAUDE.md`, per-directory `AGENTS.md` |
| Docs layout | `docs/README.md`, `docs/project-structure.md`, `docs/{design,validation,audits}/` |
| CI structure | `.github/workflows/ci.yml` jobs (GCC, Clang, ASan/UBSan+fuzz, TSan, lint, formal), `.github/branch-protection.json` |

## Divergences introduced on copy

Behaviour changes, beyond renaming and deleting Inkleberry-only paths:

| Where | Change | Why |
| --- | --- | --- |
| `core.c` emit | A decision emits one result event. It is kept even when a stop reason was recorded during the callback; the final reason decides | A cancel that loses the race to completion (`TOO_LATE`) must not lose the finished answer. Inkleberry's token stream can drop an event instead |
| `core.c` emit | A result larger than `event_bytes` is `BACKPRESSURE`, not `PROVIDER` | The provider makes no promise about result size, so it is the request's limit, not a provider fault |
| `core.c` run | `JB_ERROR_REQUEST` is a rejection only if `session_info` still reports the session ready | Jev Bush validates during the run; a request error after inference began leaves the session unusable |
| `core.c` prefix | The worker clears the session's prefix entry whenever the principal changes, instead of passing a cache scope | `jb_infer_api_v1` has one prefix entry per session and no scopes |
| `core.c` bind | Requires `JSON_REQUEST` and `CANCEL`, and a session whose prefix policy matches the core's | Jev Bush capabilities |
| `core.c` readiness | `jb_serving_ready` is bound, healthy and not draining; a stopping active job no longer makes it false, so work arriving while a cancellation unwinds is admitted and queued | Found by `tools/soak_serving.py`: decisions arriving in that window got 503 `worker not ready`. Safety rests on `healthy` and the dispatch `BUSY` guard. Prepared for Inkleberry's `ifn_serving_ready` (its cohort policy already bypassed the clause) |
| `server.c` | OpenJev routes, auth semantics (403 missing, 401 wrong; Authorization ignored without a key), 529 for a full queue, `X-TypeSafe-Request-ID` and `Server-Timing`; no 415 | OpenJev compatibility |
| `server.c` drain | A stop closes admission and admitted work keeps dispatching; the core is shut down (cancelling what remains) only at `shutdown_ns`, on a second stop or when the session is unusable, then gets min(`shutdown_ns`, 5 s) to retire. An unusable session (`jb_serving_failed`, a read-only core accessor) ends the loop with failure. `/health` and `/health/ready` say `draining` during a stop | 0.5.1 ([design](serving-0.5.1.md)): clients of admitted decisions get their answers, and an unusable process is replaced at once instead of after the watchdog. formal/shutdown `Drain*` tables and C mutants. To be proposed to Inkleberry, as the readiness fix was |
| `serve.c` signals | A second SIGTERM or SIGINT cancels; an unusable session exits 1 with its own message | Same change |
| `serve.c` | Transport cutoff 2 s behind the serving deadline | A running decision is cancelled at its deadline and still answered with 504; with equal deadlines the transport closes first |
| `serve_options.c` | Per-shard weight digests; no GPU UUID requirement | CPU-first, multi-shard checkpoint |

Fixes raised upstream and merged as artalis-io/inkleberry#120 (found by the
copied formal models and qualification in Jev Bush):

- `server.c`: `jb_http_fail` had no once-only guard, so a failed response whose
  close was deferred was aborted and re-cancelled on every stall tick, and its
  logged cause was rewritten. Jev Bush adds a `failed` flag (formal/http-flow
  `FailOnce`). Inkleberry's `ifn_http_fail` has the same shape.
- `src/serving/transports/keel/transport.c`: `progress` completed finished
  responses before calling the tick callback, so a response the pump finished
  completed only at the next tick; an idle keep-alive client waited about 5 ms
  per request (0.17 ms after the fix). Jev Bush runs the completion pass again
  after the callback.
- `apps/serve/serve.c`: the error exits after the HTTP server exists returned
  without `serve_log_stop`, so queued observations could be lost. Same in
  Inkleberry's `serve.c`.

## Formal models

`formal/` holds thirteen scopes (see [verification](verification.md)). Eleven
are copied: ring, retirement, admission, notification, cancellation, handles,
startup, shutdown and http-flow from `1354ea0`; logger and deadlines from
`23eecb5`. They are registered in `config/shared-components.json`
(`formal_scopes`, plus each copied driver, runner and test). Classification and
prefix-scope are Jev Bush's own (`native_formal_scopes`). Each copied model
names its adaptations in its `source-map.json` review note.

## Future extraction notes

The main blocker for a shared serving library is that the lifecycle core and the
HTTP coordinator are typed against Inkleberry's provider ABI. A future
`libserving` would need:

- a small common header for bytes, allocator, error record and status;
- a provider-neutral job contract: opaque owned payload, `run`, `cancel`,
  `close`, and a typed event sink (stream chunk or single result);
- a route/protocol plug-in so each product owns its own request parsing and
  response rendering, while auth, health, metrics, admission and shutdown are shared;
- shared formal models whose source maps point at the shared code.

Jev Bush's single-result decisions and Inkleberry's token streams are the two
cases that contract has to support.
