# HTTP qualification (model) — 2026-12-12

Model-backed HTTP qualification: fast answers in agreement with jb decide (strict), lifecycle and drain.

**Result: passed** (15 executed, 0 skipped, 0 failed). Seed 6006; 4 concurrent clients; 135 HTTP requests; 2 server loads.

| Action | Status | Seconds | Detail |
| --- | --- | --- | --- |
| cli_reference | passed | 91.209165 | {"requests": 16, "rejected_by_cli": "jb: prompt exceeds DiffusionGemma context"} |
| gpu_preflight | passed | 0.095298 | {"uuid": "GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a", "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"} |
| server_start | passed | 46.66965 | {"port": 45461, "startup_seconds": 46.66889038681984} |
| health_and_metrics_before | passed | 0.026858 | {"models": ["openjev-latest", "diffusiongemma-26b"]} |
| collected_systemone | passed | 3.190205 | {"requests": 13, "repeated": 13, "cli_identical": 0, "server_timing_example": "model;dur=194.7, server;dur=0.1, total;dur=194.7"} |
| collected_decisions | passed | 0.830787 | {"requests": 3, "cli_identical": 0} |
| fast_agreement | passed | 1.1e-05 | {"decisions": 34, "label_agreement": 0.9411764705882353, "mean_total_variation": 0.03029485312604367, "max_abs_probability_difference": 0.1652593895759074, "lar |
| concurrent_clients | passed | 6.242508 | {"clients": 4, "requests": 52} |
| reject_library_400 | passed | 0.17068 | {"status": 400, "detail": "prompt exceeds DiffusionGemma context"} |
| unauthorized_403_401 | passed | 0.026536 | {"missing:/v1/systemone": 403, "missing:/metrics": 403, "wrong:/v1/systemone": 401, "wrong:/metrics": 401} |
| disconnect_before_headers | passed | 0.374936 | {"cancelled": 1} |
| queued_disconnect | passed | 0.749722 | {"running_status": 200, "cancelled": 1} |
| metrics_after | passed | 0.005586 | {"admitted": 91.0, "retired": 91.0, "deltas": {"jb_serving_jobs_admitted_total": 91.0, "jb_serving_jobs_retired_total": 91.0, "jb_http_requests_total": 128.0, " |
| sigterm_drain | passed | 0.916985 | {"exit_code": 0, "seconds": 0.9149767071940005, "in_flight_status": 200} |
| deadline_504 | passed | 46.35642 | {"status": 504, "seconds": 0.14338394394144416, "deadline_ms": 50} |

## Identity

- Source: `ce690cc`
- Version: 0.5.1; compiler: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server: `Jev Bush serving 0.5.1`, sha256 `93bd9fe239273ff9cb3a53ca835e701f00687ecc9794116c3c38253263096d41`
- CLI: `Jev Bush 0.5.1 -- Please clap.`, sha256 `1be3c60a9ca7086435a249e2774d2c70fc1db25af371a4c004c4500acc645231`, selftest `{"selftest":"ok","kernels":"avx512-exact","accelerator":"cuda"}`
- Host: Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement: `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Device: cuda, fast math on `GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`, idle at the start, 14 re-checks with no foreign process
- Model: `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (the golden fixture's pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Shards: `model-00001-of-00002.safetensors` `24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554`, `model-00002-of-00002.safetensors` `5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e`

## Fast agreement with strict

34 decisions against strict `jb decide`: labels agree on 94.12% (at least 85%), mean total variation 0.0303 (at most 0.15), largest probability difference 0.1653 (generated-6 is_complaint). Agreement, not identity: fast answers are not claimed equal to strict.

## Timings (seconds)

| Series | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| cli_seconds | 16 | 5.3890 | 5.8023 | 5.8023 |
| systemone_seconds | 13 | 0.1187 | 0.1953 | 0.1953 |
| concurrent_seconds | 52 | 0.4745 | 0.5236 | 0.5480 |

Timings are wall clock on the recorded host and include HTTP and JSON; they are not a throughput claim. See tools/benchmark_serving.py.
