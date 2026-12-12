# HTTP qualification (model) — 2026-12-12

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (14 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 135 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 90.891686 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| gpu_preflight | passed | 0.101252 | {"uuid": "GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a", "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"} |
| server_start | passed | 45.955075 | {"port": 32865, "startup_seconds": 45.95432872395031} |
| health_and_metrics_before | passed | 0.022497 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 6.745502 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=284.7, server;dur=0.1, total;dur=284.8"} |
| collected_decisions | passed | 1.874117 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 13.301233 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 0.274355 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.030405 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 0.452489 | {"cancelled": 1} |
| queued_disconnect | passed | 2.150855 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.002514 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 127.0, " |
| sigterm_drain | passed | 2.231861 | {"exit_code": 0, "seconds": 2.217283349018544, "in_flight_status": 200} |
| deadline_504 | passed | 46.313162 | {"status": 504, "seconds": 0.1370512160938233, "deadline_ms": 50} |

## Identity

- Source: `ce690cc`
- Version: 0.5.1; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.5.1`, sha256 `19f91cc68980fe81ecffff605471855ca8ca2634972fcb440651f57603f0b0ce`
- CLI: `Jev Bush 0.5.1 -- Please clap.`, sha256 `1be3c60a9ca7086435a249e2774d2c70fc1db25af371a4c004c4500acc645231`, selftest `{"selftest":"ok","kernels":"avx512-exact","accelerator":"cuda"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Device: cuda, strict math on `GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`, idle at the start, 13 re-checks with no foreign process
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.3859 | 5.8535 | 5.8535 |
| systemone_seconds | 13 | 0.2569 | 0.3222 | 0.3222 |
| concurrent_seconds | 52 | 1.0190 | 1.1138 | 1.1573 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
