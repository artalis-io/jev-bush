# HTTP qualification (model) — 2026-12-10

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 119 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 91.166408 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 47.26294 | {"port": 38217, "startup_seconds": 47.262059333967045} |
| health_and_metrics_before | passed | 0.025541 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 34.898058 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1390.0, server;dur=0.1, total;dur=1390.0"} |
| collected_decisions | passed | 9.912011 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 69.901321 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.404678 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.027379 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.420519 | {"cancelled": 1} |
| queued_disconnect | passed | 15.906857 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.0044 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 111.0, " |
| sigterm_drain | passed | 1.581229 | {"exit_code": 0, "seconds": 1.566434022039175, "in_flight_status": 503} |
| deadline_504 | passed | 48.800551 | {"status": 504, "seconds": 0.46632455103099346, "deadline_ms": 50} |

## Identity

- Source: `7324393cda85a2c4d525686176b0cc0adc6d8c2c`
- Version: 0.5.0; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.5.0`, sha256 `e320f8a8e7a2c7962a4b8f74f25766e28141da7a40cbb88b6e1190132daec2f8`
- CLI: `Jev Bush 0.5.0 -- Please clap.`, sha256 `3f1544a978aaf46ea2a0d2676b5383ac88099e3604cac5d88c02c89c768b2153`, selftest `{"selftest":"ok","kernels":"avx512-exact"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.4034 | 5.7998 | 5.7998 |
| systemone_seconds | 13 | 1.3104 | 1.7559 | 1.7559 |
| concurrent_seconds | 52 | 5.3084 | 5.9703 | 6.0351 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
