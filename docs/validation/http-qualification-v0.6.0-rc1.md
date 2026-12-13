# HTTP qualification (model) — 2026-12-13

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 122 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 205.570703 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 66.521282 | {"port": 34015, "startup_seconds": 66.52029239689} |
| health_and_metrics_before | passed | 0.025474 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 38.425891 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1567.0, server;dur=0.1, total;dur=1567.1"} |
| collected_decisions | passed | 10.981422 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 76.953907 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.578087 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.030258 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.608144 | {"cancelled": 1} |
| queued_disconnect | passed | 18.023811 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.011615 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 114.0, " |
| sigterm_drain | passed | 17.861232 | {"exit_code": 0, "seconds": 17.845015994971618, "in_flight_status": 200} |
| deadline_504 | passed | 69.439846 | {"status": 504, "seconds": 0.9186161637771875, "deadline_ms": 50} |

## Identity

- Source: `e10c05b7d2ad5cabec727d92b98b6443129786a0`
- Version: 0.6.0; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.6.0`, sha256 `b3589b8e9dd4a5bda9e2b0bfb47ef6be9dabb9c38de26bb12f3e8aaf02125bc6`
- CLI: `Jev Bush 0.6.0 -- Please clap.`, sha256 `360fc812b27f9e8b051d49bbf4f4d5eb6a8598b2a988d5c21f3a45243c52705f`, selftest `{"selftest":"ok","kernels":"avx512-exact"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Device: cpu
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 7.3093 | 36.3727 | 36.3727 |
| systemone_seconds | 13 | 1.4425 | 1.9550 | 1.9550 |
| concurrent_seconds | 52 | 5.8288 | 6.5904 | 6.7323 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
