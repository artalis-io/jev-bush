# Provider ABI, cancellation and artifact verification (roadmap phase 4)

Status: **adopted**, implemented with roadmap phase 4.

The serving lifecycle core copied from Inkleberry Finn (phase 5) drives a
versioned provider v-table, `ifn_infer_api_v1`. Jev Bush adds the same seam,
`jb_infer_api_v1` in `include/jb_infer.h`, so that core stays a near-verbatim
copy. The table is a thin facade over the existing library; it adds no second
inference path.

## Cancellation

A running decision can be cancelled from another thread.

- Each call can carry an internal cancellation flag. The engine checks it
  before every transformer layer of prefill and decode, outside OpenMP
  regions, and the decision loop checks it before each decode. A set flag ends
  the call with the new status `JB_ERROR_CANCELLED` (7).
- A cancelled call releases its tracked allocations through the error frame
  as any failure does, then resets the session's inference arenas. Unlike
  other inference failures it does **not** poison the session: the workspace
  layout is bump allocation, and the prefix cache only installs complete
  entries, so the session is reusable. Session K/V and prefix state are
  unchanged or empty, never partial.
- Checks only read the flag, so a call that is not cancelled computes exactly
  what it did before. Strict results are unchanged.
- Cancellation is exposed through the provider (`request_cancel`), which owns
  per-request flags. `jb.h` gains only the status. A session-wide
  `jb_session_cancel` was rejected: without request objects, a cancel racing a
  call's start can hit the wrong call.

Latency to honour a cancel is at most one transformer layer of the current
step: roughly a thirtieth of a prefill or decode.

## Artifact verification

The provider's model configuration accepts an artifact-manifest extension:
the SHA-256 of `tokenizer.json` and of each safetensors shard, in lowercase
hex. Loading hashes the exact bytes it consumes: the tokenizer buffer it
parses and each shard as mapped. Any mismatch fails with `JB_ERROR_MODEL` before
a tensor is used. SHA-256 moves from `decision` to `src/core/sha256.c`.
Verification reads every shard once at load, about 50 GB for BF16; it is
opt-in and never per decision.

## Memory information

The provider's `model_info` and `model_plan` report mapped checkpoint bytes
and owned host bytes beyond the mapping, such as strict AVX-512 weight
images. Before load, `model_plan` marks every size unknown.

## Public `jb.h` compatibility

`jb.h` keeps every existing structure and `JB_API_VERSION` 3. Appending
fields to `jb_model_options` or `jb_model_info` was rejected: existing
binaries pass version 3 and the version-3 sizes, which the library checks
exactly, so new fields would need version negotiation in every entry point
for no benefit to the provider. The only addition is the status value
`JB_ERROR_CANCELLED`, which only provider calls return. The ABI fixture records
it as an additive entry.

## Provider v-table

Mirrors `ifn_infer_api_v1`'s shape and conventions: fixed-layout records with
`struct_size` headers, caller-owned error records, a static read-only table
obtained through the single exported `jb_infer_get_api(major, min_minor, &t)`.

| Entry | Jev Bush behavior |
| --- | --- |
| `backend_info` | `artalis.jev-bush`, version, capabilities, `max_active_runs` per session = 1 |
| `defaults` | Model, session and request records with defaults |
| `model_create` / `model_load` / `model_plan` / `model_info` / `model_close` | `jb_model_load_ex` with allocator, logger and artifact-manifest extensions |
| `session_create` / `session_info` / `session_clear_cache` / `session_close` | A dynamic JSON session (`jb_session_create_json(NULL)`); clearing drops the prefix entry |
| `request_create` | Copies an OpenJev request JSON; validation happens at run |
| `request_run` | Runs the decision on the calling thread and emits exactly one `JB_INFER_EVENT_RESULT` with the result JSON, borrowed for the callback |
| `request_cancel` | Thread-safe; `ACCEPTED`, `ALREADY_REQUESTED` or `TOO_LATE` |
| `request_progress` / `request_result` | State, cancel flag; status, token counts and timings |
| `request_close` | Releases the request and its result |
| `query_extension` | No optional tables yet |

Capabilities: `JSON_REQUEST`, `PREFIX_CACHE`, `CANCEL`, `ARTIFACT_VERIFY`,
`MEMORY_INFO`, and `ACCELERATOR` when a CUDA device is in use.

Differences from Inkleberry, by design: no token streams, sampling, stops,
chat messages, speculation or batching extensions; a decision has one result
event. Status values are `jb_status`, and the facade adds
`JB_INFER_ABI_MISMATCH`, `JB_INFER_INVALID_STATE` and `JB_INFER_NOT_READY`
after the library's values.

## Versioning

The provider ABI starts at 1.0 and evolves independently of `JB_API_VERSION`.
`test/abi_contract.py` lets a fixture gain entries only through an explicit
`--write`, and never lets a recorded entry change.

## Platform extraction

File mapping and the monotonic clock move from `src/core/foundation.c` to
`src/platform/` (`host_posix.c`, `host_win.c`), as in Inkleberry. Each file
compiles to nothing on the other platform.
