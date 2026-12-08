# Provider ABI (`jb_infer_api_v1`)

`include/jb_infer.h` is a versioned facade over the library for serving
layers. Its shape follows Inkleberry Finn's `ifn_infer_api_v1`, so a lifecycle
core written against one can drive the other with mechanical renaming. The
design and the decisions behind it are in
[provider ABI design](design/provider-abi.md).

## Obtaining the table

```c
const void *table = NULL;
if (jb_infer_get_api(JB_INFER_ABI_MAJOR, 0, &table) != JB_OK)
    /* JB_INFER_ABI_MISMATCH: the library is too old or too new */;
const jb_infer_api_v1 *api = table;
```

`jb_infer_get_api` is the provider's only exported symbol. The table is static
and read-only; minor versions only append entries, and every entry is non-NULL.

## Records and errors

Input records start with `jb_infer_in` and output records with `jb_infer_out`;
set `struct_size` to `sizeof` the record, with `JB_INFER_INIT`. An output
record smaller than the provider's is rejected rather than overrun.
`jb_infer_bytes` and `jb_infer_array` are fixed-layout and never change.

Every entry point takes an optional `jb_infer_error_v1`. On failure it holds
the status, the stage (`VALIDATE`, `LOAD`, `RUN`, `CLOSE`) and a message. Error
storage is caller-owned. Statuses are `jb_status` values; the facade adds
`JB_INFER_ABI_MISMATCH`, `JB_INFER_INVALID_STATE`, `JB_INFER_NOT_READY` and
`JB_INFER_UNSUPPORTED`.

## Lifecycle

```
model_create(config) -> model_load(source) -> session_create -> request_create(input)
    -> request_run(emit) -> request_result -> request_close -> session_close -> model_close
```

| Handle | Ownership and threading |
| --- | --- |
| Model | Created with an allocator (all-NULL means the system allocator) and optional extensions. Loaded once. After loading it is immutable and may serve sessions on several threads. Close it after its sessions. |
| Session | A dynamic JSON session with its own K/V, workspace and schema-prefix cache. One request runs at a time; a second concurrent `request_run` returns `JB_INFER_INVALID_STATE`. `prefix_cache = 0` drops the prefix entry after every run. Close it after its requests. |
| Request | Owns a copy of one complete OpenJev request JSON. Runs once. |

Calls on a handle must not overlap, except that `request_cancel` and
`request_progress` may be called from any thread while `request_run` runs.
`model_close` must not overlap any call on the model or its sessions, including
`session_create`. `session_info` must not overlap a run on that session.
`session_clear_cache` claims the session like a run does: while a request runs
it returns `JB_INFER_INVALID_STATE`. A run publishes its terminal state last;
once `request_progress` reports it, the run no longer touches the request or
the session, and the request may be closed.

## Running and cancelling

`request_run` runs the decision on the calling thread. On success it calls
`emit` exactly once with a `JB_INFER_EVENT_RESULT` whose `json` is the complete
result, borrowed for the callback only, and then returns `JB_OK`. Validation
errors return `JB_ERROR_REQUEST`; no event is emitted on failure.

`request_cancel` sets the request's flag and reports `JB_CANCEL_ACCEPTED`,
`JB_CANCEL_ALREADY_REQUESTED`, or `JB_CANCEL_TOO_LATE` once the request has
finished. A request cancelled before it runs returns `JB_ERROR_CANCELLED`
without starting. A running decision checks the flag before every
transformer layer, so it stops within one layer of prefill or decode and
returns `JB_ERROR_CANCELLED`. Acceptance means the cancel was requested; the
outcome is in `request_result`, since a run can finish before reaching the
next check.

A cancelled run leaves its session reusable, with K/V and prefix state
unchanged or empty, never partial. Other inference failures poison the
session as in the library: later requests fail with `JB_ERROR_INTERNAL`, and
`session_info` reports `JB_HANDLE_FAILED`. A request error raised before
inference began (`JB_ERROR_REQUEST` with the session still `JB_HANDLE_READY`)
is the caller's and leaves the session usable.
A run that is not cancelled computes exactly what the library computes;
strict results are unchanged.

`request_result` is available after the run: status, final state, whether a
cancel was requested, input and prefill token counts, result size, and run,
prefill and candidate-scoring times.

## Models

| Extension | Payload |
| --- | --- |
| `JB_INFER_EXT_LOGGER` | `jb_infer_logger_v1`: the library's log callback and context |
| `JB_INFER_EXT_ARTIFACT_MANIFEST` | `jb_infer_artifact_manifest_v1`: SHA-256 of `tokenizer.json` and of each shard, in shard order, as 64 lowercase hex digits; empty entries are skipped |

With a manifest, `model_load` hashes the bytes it actually consumes: the
tokenizer buffer it parses and each shard as mapped. The shard count must
match the checkpoint. A mismatch fails the load with `JB_ERROR_MODEL`. Hashing
reads the whole checkpoint once.

`model_info` reports state, strict math, enabled features, mapped checkpoint
bytes, owned weight-image bytes (strict AVX-512 builds), limits, whether
artifacts were verified, and the model family, CPU backend and accelerator.
`model_plan` reports the same sizes after load and marks them unknown before.

## Capabilities

| Bit | Meaning |
| --- | --- |
| `JSON_REQUEST` | Complete OpenJev request JSON input |
| `PREFIX_CACHE` | Exact schema-prefix reuse within a session |
| `CANCEL` | Cancellation within one transformer layer |
| `ARTIFACT_VERIFY` | Artifact-manifest extension |
| `MEMORY_INFO` | Mapped and owned sizes |
| `ACCELERATOR` | A CUDA device is in use (enabled per loaded model) |

## Verification

`make check` runs `test/provider.c`'s contract checks: version negotiation,
records, defaults, extension validation, load failure, handle states and
allocator balance. With a checkpoint, the same program also verifies
artifacts (matching and mismatching), runs a decision, cancels before and
during a run, and requires identical answers afterwards and after clearing the
prefix cache. The model-backed release workflow runs it against the pinned
NVFP4 checkpoint.
