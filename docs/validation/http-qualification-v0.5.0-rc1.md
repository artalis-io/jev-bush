# HTTP qualification (model) — 2026-12-09

Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain.

**Result: passed** (13 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 121 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 89.31696 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| server_start | passed | 48.344507 | {"port": 37771, "startup_seconds": 48.343552337028086} |
| health_and_metrics_before | passed | 0.026382 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 36.632359 | {"requests": 13, "repeated": 13, "cli_identical": 13, "server_timing_example": "model;dur=1513.9, server;dur=0.1, total;dur=1514.0"} |
| collected_decisions | passed | 10.366915 | {"requests": 3, "cli_identical": 3} |
| concurrent_clients | passed | 73.410446 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 1.494087 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.02823 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 1.498476 | {"cancelled": 1} |
| queued_disconnect | passed | 17.087126 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.011936 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 113.0, " |
| sigterm_drain | passed | 1.731477 | {"exit_code": 0, "seconds": 1.7164352301042527, "in_flight_status": 503} |
| deadline_504 | passed | 56.722551 | {"status": 504, "seconds": 1.0183310459833592, "deadline_ms": 50} |

## Identity

- Source: `a051f5b7975a639e1fa1f6093f84eed3a9eb3b14`
- Version: 0.4.0; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.4.0`, sha256 `795eaec3296b6e79aa28b489274a1cc4df4f366e0d09d712603c34ccacfd77cd`
- CLI: `Jev Bush 0.4.0 -- Please clap.`, sha256 `bdbd8204f004f09244feb58f0d9e79d99f8dd3c3580e41baf2a29b6f55222a41`, selftest `{"selftest":"ok","kernels":"avx512-exact"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.2577 | 5.8133 | 5.8133 |
| systemone_seconds | 13 | 1.3607 | 1.8497 | 1.8497 |
| concurrent_seconds | 52 | 5.4971 | 6.2056 | 6.5441 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
