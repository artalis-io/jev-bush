# HTTP qualification (model) — 2026-12-12

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: FAILED** (14 executed, 0 skipped, 2 failed). Seed 6006; 4 concurrent clients; 136 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 90.740619 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| gpu_preflight | passed | 0.097888 | {"uuid": "GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a", "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"} |
| server_start | passed | 46.003099 | {"port": 46309, "startup_seconds": 46.00227111997083} |
| health_and_metrics_before | passed | 0.024543 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 6.748314 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=292.8, server;dur=0.1, total;dur=292.9"} |
| collected_decisions | passed | 1.874583 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 13.300016 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 0.266889 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.026715 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 0.474674 | {"cancelled": 1} |
| queued_disconnect | passed | 2.16253 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.004511 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 128.0, " |
| sigterm_drain | failed | 0.476605 | ValueError: In-flight request got no HTTP answer during drain: Remote end closed connection without response |
| deadline_504 | failed | 46.569708 | ValueError: Deadline instance exited -15 |

## Identity

- Source: `3cbc21a`
- Version: 0.5.1; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.5.1`, sha256 `3b07f29c6f8a75fd42716d353e3c9e0ae3b606712c28e973ddec12e6c7f9f5b8`
- CLI: `Jev Bush 0.5.1 -- Please clap.`, sha256 `1be3c60a9ca7086435a249e2774d2c70fc1db25af371a4c004c4500acc645231`, selftest `{"selftest":"ok","kernels":"avx512-exact","accelerator":"cuda"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Device: cuda, strict math on `GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`, idle at the start, 13 re-checks with no foreign process
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.3882 | 5.7703 | 5.7703 |
| systemone_seconds | 13 | 0.2576 | 0.3212 | 0.3212 |
| concurrent_seconds | 52 | 1.0184 | 1.1112 | 1.1568 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
