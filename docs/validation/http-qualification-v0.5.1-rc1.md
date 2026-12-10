# HTTP qualification (model) — 2026-12-10

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 121 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 77.786103 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 46.08426 | {"port": 44313, "startup_seconds": 46.083449833095074} |
| health_and_metrics_before | passed | 0.02514 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 35.211282 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1406.6, server;dur=0.1, total;dur=1406.7"} |
| collected_decisions | passed | 10.091884 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 70.610812 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.413437 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.028186 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.427566 | {"cancelled": 1} |
| queued_disconnect | passed | 16.157766 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.014645 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 113.0, " |
| sigterm_drain | passed | 15.105474 | {"exit_code": 0, "seconds": 15.089910278096795, "in_flight_status": 200} |
| deadline_504 | passed | 47.359518 | {"status": 504, "seconds": 0.46508007892407477, "deadline_ms": 50} |

## Identity

- Source: `0e3a9ccf246a86ea99801fe73d1b4080ad7238f3`
- Version: 0.5.1; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.5.1`, sha256 `2dd3b5f6cdcde4597c1376fd283378856f899e2aaf83ef795ed0cb74a209e8c4`
- CLI: `Jev Bush 0.5.1 -- Please clap.`, sha256 `c421aafd56649f7a144c253734450d18b6543ac9f613b8b698a5131a00b4f905`, selftest `{"selftest":"ok","kernels":"avx512-exact"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 4.6358 | 5.0184 | 5.0184 |
| systemone_seconds | 13 | 1.3240 | 1.7791 | 1.7791 |
| concurrent_seconds | 52 | 5.3746 | 6.0509 | 6.0742 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
