# HTTP qualification (model) — 2026-12-13

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 119 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 89.65164 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 46.864807 | {"port": 36193, "startup_seconds": 46.86389563791454} |
| health_and_metrics_before | passed | 0.024456 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 34.721089 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1389.5, server;dur=0.1, total;dur=1389.5"} |
| collected_decisions | passed | 9.845091 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 69.591074 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.407321 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.027281 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.415704 | {"cancelled": 1} |
| queued_disconnect | passed | 15.881464 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.011678 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 111.0, " |
| sigterm_drain | passed | 15.50277 | {"exit_code": 0, "seconds": 15.488215785939246, "in_flight_status": 200} |
| deadline_504 | passed | 48.452728 | {"status": 504, "seconds": 0.4590651369653642, "deadline_ms": 50} |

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
| cli_seconds | 16 | 5.3262 | 5.7247 | 5.7247 |
| systemone_seconds | 13 | 1.3035 | 1.7435 | 1.7435 |
| concurrent_seconds | 52 | 5.2844 | 5.9444 | 6.0203 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
