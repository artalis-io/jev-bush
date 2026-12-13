# Architecture axis audit, 13 December 2026

Procedure: [`/axis-audit`](../../.claude/skills/axis-audit/SKILL.md), new in
this change. It adapts Keel's networking axis audit (event model, socket layer,
protocols) by way of Inkleberry Finn's serving and inference axis audit
(`docs/audits/2026-12-01-axis-audit.md` in Inkleberry) to Jev Bush's own axes.
No runtime code was changed.

| | |
| --- | --- |
| Revision | `main` at `5bdf638` (PRs #54 and #55 merged), clean tree |
| Scope | Inference (kernel tier, device, math mode), provider ABI, serving core, OpenJev HTTP layer, transport and Keel adapter over Keel's readiness and completion backends, composition, `jb-mcp` |
| Hosts | macOS arm64 (Homebrew LLVM 22, ASan/UBSan); `core` (Ubuntu 24.04, GCC 13, ASan/UBSan) for Linux epoll and pollcomp. No GPU was used: device evidence is the 0.6.0 receipts and the 13 December `cuda_context` run on spark-7468 |

## Architecture map

| Axis / owner | Seam and implementation | Boundary verified |
| --- | --- | --- |
| Model execution | `include/jb.h`; `src/infer/api.c`, `src/engine`, `src/decision`, `src/model` | No HTTP, Keel, queue or worker policy |
| Kernel tier | `DGKernelOps` (`src/kernels/kernels.h`), chosen once by `dg_kernels()` (`dispatch.c:40`): scalar, NEON, AVX2, AVX-512 exact or fast | No intrinsics or vector types outside `src/kernels` and `src/cuda` |
| Device | `DGAccelOps` (`src/cuda/cuda.h`); `dg_accel()` (`cuda.c:2092`) loads the driver and NVRTC once, falls back to the CPU | No CUDA types outside `src/cuda` |
| Math mode | `JB_STRICT_MATH` (`foundation.h`); NVRTC `--fmad=false` and IEEE flags in strict | No mode tests outside kernels except reporting it in `jb_model_info` (`api.c:182`); partial unsafe-math flags refused at build time |
| Provider ABI | `include/jb_infer.h`, `src/infer/provider.c` (`jb_infer_api_v1`) | No serving, HTTP or Keel concepts; its table is a root of the error-boundary guard |
| Scheduling and lifetime | `include/serving/jb_serving.h`, `src/serving/core.c` | No JSON, sockets, Keel or model types |
| HTTP protocol | `include/serving/jb_http.h`, `src/serving/http/{server,openjev}.c` | No Keel, CUDA, OpenMP or library-internal includes or calls |
| Transport | `include/serving/jb_transport.h`: create/run/begin/write/finish/abort/wake; ids carry slot and generation | No Keel object crosses it |
| Keel adapter | `src/serving/transports/keel/transport.c` over pinned Keel 3.6.0 | Owns the server, body readers, async operations, response slots, wakeup and timer; no JSON or scheduling |
| Event backend | Keel, selected at build time by `BACKEND`: kqueue/epoll (default, readiness), poll, pollcomp (portable completion double), io_uring, IOCP | Not visible above the adapter |
| Composition | `apps/serve/*.c`, `deploy/` | Selects provider, transport and device; owns threads, signals and logs |
| MCP client | `apps/mcp/*.c` | Only `src/core/json_scan.c` from the library; Keel's async client for its one upstream |

Mechanical checks:
- **`make serving-boundary-check`:** passed (9 modules and headers, plus its mutation tests).
- **Library guards (`make check`):** the error-boundary and parallel-region guards passed.
- **Greps:**
  - for Keel symbols, `cu*` driver calls, `omp_`, x86 and NEON intrinsics and library-internal includes in the serving core and HTTP layer: none;
  - for CUDA types and vector intrinsics in the engine, decision, inference, model and core directories: none;
  - for library calls from `jb-mcp`: none beyond `mcp_json.c`'s use of the scanner.

## Traces

1. **Readiness request (kqueue, epoll).**
   - Keel's connection driver reads the request.
   - `jb_keel_body_create` (`transport.c:154`) copies the method, path, `Content-Type` and `Authorization` whole, and collects the body up to the configured limit.
   - `jb_keel_request` (`:194`) takes a free response slot, stamps a new generation, suspends the connection with an async operation and a deadline, then calls the generic `request` callback.
   - `jb_http_request` (`server.c:506`) authenticates. `jb_openjev_request` (`openjev.c:1247`) validates and translates the body, and the request is admitted through `jb_serving_submit` (`core.c:221`).
   - The worker's `jb_serving_worker_step` (`core.c:487`) calls the provider's `jb_infer_request_run` (`provider.c:493`), which calls `jb_session_run_json` (`api.c:633`) and then `dg_systemone` (`decision.c:1314`).
2. **Completion request (pollcomp).**
   - Keel's completion accept and receive operations own their buffers until they retire.
   - The same body reader and adapter callbacks run.
   - No completion, CQE or native-handle concept crosses `jb_transport.h`. Both backends pass the same core, HTTP, example and `jb-mcp` suites, apart from the findings below.
3. **Output and backpressure.**
   - The provider's result is copied into the serving ring.
   - `jb_http_pump` (`server.c:784`) encodes it and calls the transport's `write`.
   - `jb_keel_write` (`transport.c:452`) reports one of four outcomes: all accepted, blocked with nothing taken, too large, or closed.
   - A blocked response is kept and retried on the next writable or tick.
   - The stall clock moves only on bytes that leave Keel's queues, never on queued output.
4. **Finish, disconnect and deadline.**
   - `finish` marks the response as finishing. `jb_keel_complete` (`:260`) waits until the stream holds nothing pending, writes the terminal chunk, then calls `kl_async_complete`, which runs `jb_keel_resume`.
   - A disconnect or deadline runs `kl_async_cancel`, which leads to `jb_keel_cancel`.
   - Both paths go through `jb_keel_retired` (`:83`). It frees the slot, then calls `closed(id, completed)` exactly once.
   - `jb_http_closed` (`server.c:458`) forwards a cancellation to `jb_serving_cancel` (`core.c:291`). The library sees it between transformer layers.
   - Ids from an earlier generation are ignored.
5. **Device and tier selection.**
   - At load: `dg_kernels()` chooses the tier from the build and CPU features; `dg_accel()` (NVFP4 models) loads CUDA or records why it could not.
   - Reported in three places: the CLI's `--selftest`, `jb_model_info` (`cpu_backend`, `accelerator`, `strict_math`), and `jb-serve`'s `/metrics` `jb_serving_device{kind,uuid,math}`.
   - Fails closed: `JB_SERVE_DEVICE=cuda` refuses to start without a matching GPU, and exits 1 if the model loaded on the CPU.
6. **MCP call.**
   - A stdin line becomes a JSON-RPC request and its tool arguments are validated.
   - The Keel async client POSTs to loopback `jb-serve`.
   - The call then gets the result, or a retry with backoff, or cancellation on `notifications/cancelled`, the deadline or stdin EOF.

## Findings

| # | Severity | Where | Finding | Evidence |
| --- | --- | --- | --- | --- |
| AX1 | Medium | `src/serving/transports/keel/transport.c` (`jb_keel_complete`, `jb_keel_cancel`) with Keel's completion backend | On Linux pollcomp, responses the client fully received are recorded as `disconnected` rather than `completed`. This shows in `jb_http_responses_aborted_total`, the request log's outcome, and the HTTP observations; the client sees nothing wrong. A client that reads its answer and closes makes Keel report the hangup before the final send's completion has retired. `jb_keel_complete` waits for `kl_http_response_stream_pending` to reach zero, so the cancel wins and `jb_keel_retired(r, 0)` runs. On readiness backends the write finishes synchronously and the response completes first. Inkleberry recorded the same symptom as AX44-2 with the same adapter design | Reproduced on `core` (GCC 13, ASan/UBSan). Six sequential requests all return 200: epoll records six `completed`, pollcomp three `completed` and three `disconnected`. `test/serving_http.py` fails four tests on Linux pollcomp (`test_overload`, `test_sigterm_lets_admitted_decisions_finish`, `test_admitted_while_cancellation_unwinds`, `test_concurrent_requests_complete_in_order`), all on the `completed` count, none on status or body |
| AX2 | Low | `test/serving_http.py` `test_disconnect_cancels` | The test expects a client close to cancel a running decision promptly. Keel's pollcomp watches for hangups only on Linux (`event_pollcomp.c`, `KL_PC_HANGUP`), as `http_server.h` documents. On macOS pollcomp the close is seen only after the 0.4 s decision completed, so the test fails without any lifecycle defect. The test is not capability-aware | Reproduced: macOS pollcomp fails only this test; Linux pollcomp passes it |
| AX3 | Low | `apps/serve/serve.c`, `src/serving/http/server.c` (`/metrics`) | Two of the axes are not observable on a running server. `/metrics` names the device and math mode but not the CPU kernel tier, which `jb_model_info.cpu_backend` already has. Nothing names Keel's event backend, chosen only by the build. An operator cannot confirm which tier or event model answers | Code reading |
| AX4 | Low | `docs/serving.md`, `docs/release-readiness.md` | The docs do not say which event backends are supported. CI and every qualification receipt use the default readiness backend; completion backends (pollcomp, io_uring, IOCP) are untested in CI and, per AX1, not equivalent | Code and doc reading |

### Rejected candidates

- **A protocol leak through `jb_http_config`'s device fields:** they are strings that composition fills in. HTTP formats them without knowing CUDA.
- **`jb-mcp` linking library internals:** only the scanner (`json_scan.c`), which uses only the C library. It needs no error frame and no library allocator.
- **Pollcomp's capability-limited hangup as a cancellation defect:** a documented capability (AX2), not a lifecycle error. Linux pollcomp passes the same test.

## Compatibility matrices

Inference (tier × math × device):

| Combination | Evidence |
| --- | --- |
| Scalar, strict | CI self-test; macOS `-DJB_SCALAR` self-test passed |
| NEON, strict and fast | CI (ubuntu-arm, macOS); macOS self-tests passed; strict bit-identical to scalar in the self-test |
| AVX2, strict (deterministic) and fast | CI, AVX2 kernels jobs |
| AVX-512 exact and fast | CI under Intel's emulator (SDE). The exact tier ran on `core` hardware after M1 of the C audit, with the mixed-magnitude RMS row |
| CUDA, strict and fast | 0.6.0 receipts on `core` GPU 1: strict HTTP answers equal to `jb decide`; fast within its agreement bounds. Context handling checked on spark-7468 (GB10) |
| CUDA build without a GPU | CI and macOS self-tests: falls back to the CPU kernels; `JB_SERVE_DEVICE=cuda` fails closed (`make serve-device-check`) |

Serving and `jb-mcp` (platform × event backend):

| Combination | Evidence |
| --- | --- |
| macOS / kqueue | Full suites in `make check`, `serving-sanitize` and `serving-thread-sanitize`. Qualified for development only; macOS is not a service target |
| macOS / pollcomp | Built and run under ASan/UBSan. Core, examples and `jb-mcp` pass; HTTP 22 of 23 (AX2). Not qualified |
| Linux / epoll | Under ASan/UBSan on `core`: serving core, 23 HTTP, 7 example and 28 `jb-mcp` tests pass. The production default, and the one every qualification receipt used |
| Linux / pollcomp | Under ASan/UBSan on `core`: core, examples and `jb-mcp` pass; HTTP 19 of 23 (AX1). Not qualified |
| Linux / io_uring | Not executed; not a supported deployment option |
| Windows | Serving is POSIX-only by design; the library and CLI build and self-test on Windows |

No sanitizer report appeared in any run.

## Contract, as the code defines it

- **Ownership.** The adapter owns body copies and response slots until `closed`. The HTTP layer owns request envelopes and retained results. The serving core owns the queue and ring. The provider owns its requests until they reach a terminal state. The library owns sessions, and the model is shared by reference count.
- **Loop affinity.** Keel's loop thread runs the adapter, HTTP and core admission. One worker thread runs the provider and library. The log thread runs only the log ring. CUDA calls are serialized by the call mutex, and the caller's context is restored.
- **Progress.** Bytes leaving Keel's queues; never internal queueing.
- **Terminal results.** Exactly one `closed` per response, and exactly one terminal state per provider request. Cancellation reaches the library between layers.
- **Selection.** Tier and device are chosen at load and reported by `jb_model_info` and `/metrics` (device only, AX3). The event backend is a build choice that is not reported (AX3, AX4).

## Roadmap

1. **AX1:**
   - Classify a response that was already finishing, whose terminal chunk Keel accepted, as completed when the close beats the send's completion.
   - If that cannot be told apart in the adapter, take the question upstream to Keel and to Inkleberry, which has the same adapter.
   - Add a pollcomp run of the HTTP suite to CI on Linux once it passes.
2. **AX2:** make `test_disconnect_cancels` capability-aware. Expect prompt cancellation where Keel reports hangups, and otherwise a bounded completion by the deadline.
3. **AX3:**
   - Add the CPU kernel tier to `jb_serving_device`, or to a separate `jb_serving_build` metric.
   - Record the Keel event backend at build time and report it at startup.
4. **AX4:** state in `docs/serving.md` and the release-readiness matrix that only the default readiness backends are qualified.

## Executed versus pending

**Executed:**
- `make serving-boundary-check`, the layer greps, and the tier and math self-tests.
- Event backends, all with ASan/UBSan:
  - macOS pollcomp: core, HTTP, examples and `jb-mcp`;
  - Linux epoll and pollcomp on `core`, under GCC 13: the same four suites;
  - a focused six-request probe for AX1.
- Earlier the same day, `make check`, `serving-sanitize` and `serving-thread-sanitize` on macOS kqueue, for the C audit fixes.

**Pending:**
- io_uring and IOCP.
- A GPU run of the serving stack beyond the 0.6.0 receipts.
- Root-causing AX1 inside Keel.

## Follow-up, 13 December 2026

**AX1 is the adapter's, not Keel's.** The adapter was instrumented on `core`
(Linux pollcomp). Every cancel that misreported a response arrived with
`finishing=1 ended=1 pending=0`. The response was finished, its terminal chunk
accepted, and Keel held no output. Only the adapter's own `kl_async_complete`,
which runs on the next tick, was still to come. Keel behaved as documented.
Inkleberry's adapter has the same shape (its AX44-2) and needs the same fix.

| Finding | Fix | Evidence |
| --- | --- | --- |
| AX1 | `jb_keel_cancel` retires a response that is finishing, ended and drained as completed. That is `jb_keel_complete`'s own test, and still exactly one `closed` per response | On `core`, Linux pollcomp under GCC ASan/UBSan: HTTP 23 of 23 (19 before), and the probe records `completed: 6` (3 before). Epoll unchanged |
| AX2 | `test_disconnect_cancels` reads the event backend from `/metrics`. It expects prompt cancellation where Keel advertises prompt hangup detection; elsewhere it expects the decision to retire and the next request to succeed | macOS pollcomp: HTTP 23 of 23 (22 before) |
| AX3 | `jb_http_config` gains `kernels` and `event_backend`. `/metrics` reports `jb_serving_build_info{kernels,event_backend}`. `jb-serve` logs `{"type":"build",…}` at startup. The Makefile records Keel's backend (`BACKEND`, else epoll on Linux, kqueue elsewhere) | `test/serving_http.py` checks the metric |
| AX4 | `docs/serving.md` ("Event backends"), `docs/serving-operations.md` and the release-readiness matrix say readiness is the qualified backend. `make serving-completion-sanitize`, now in CI on Linux, runs the serving, HTTP, example and `jb-mcp` suites over pollcomp | macOS: passes under ASan/UBSan |

The formal source maps record the review: no modelled state, transition, guard
or exported table changed.

