# HTTP qualification (model) — 2026-12-08

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 122 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 86.183805 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 46.206614 | {"port": 43441, "startup_seconds": 46.2056198369246} |
| health_and_metrics_before | passed | 0.025116 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 34.741958 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1393.0, server;dur=0.1, total;dur=1393.1"} |
| collected_decisions | passed | 9.848949 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 69.608217 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.401161 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.0263 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.433102 | {"cancelled": 1} |
| queued_disconnect | passed | 15.855803 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.010789 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 114.0, " |
| sigterm_drain | passed | 1.481589 | {"exit_code": 0, "seconds": 1.465896872105077, "in_flight_status": 503} |
| deadline_504 | passed | 47.738773 | {"status": 504, "seconds": 0.4535510439891368, "deadline_ms": 50} |

## Identity

- Source: `fatal: not a git repository (or any parent up to mount point /)
Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).` (modified working tree)
- Version: 0.3.0; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.3.0`, sha256 `b2f110678659455aa030440f88c4c312dfb77806f84b9601ec86946939396f9c`
- CLI: `Jev Bush 0.3.0 -- Please clap.`, sha256 `fd442844726736af2af3bb32e41e1606c1daa17d6a0c743e5951731f1d870d50`, selftest `{"selftest":"ok","kernels":"avx512-exact"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.0940 | 5.4959 | 5.4959 |
| systemone_seconds | 13 | 1.3035 | 1.7467 | 1.7467 |
| concurrent_seconds | 52 | 5.2690 | 5.9367 | 6.0318 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
