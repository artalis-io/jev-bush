# Serving soak (model) — 2026-12-08

Model-backed soak of one jb-serve: answers, accounting, resources, shutdown.

**Result: FAILED.** 8.0 h (28800 s); seed 6006; 4 closed-loop clients; mix {"small": 0.5, "medium": 0.35, "large": 0.15}; limits {"retained": 16, "queued": 8, "per_principal": 16, "deadline_ms": 600000, "queue_ms": 600000, "shutdown_ms": 30000, "connections": 64}.

| Gate | Result |
| --- | --- |
| answers_and_statuses | FAIL |
| accounting | pass |
| ready_throughout | pass |
| bursts | pass |
| disturbances_exercised | pass |
| shutdown | pass |
| resource_trend | pass |

## Throughput and latency

Overall: 6129 client decisions, 0.213/s; p50 16.3330 s, p95 33.6777 s, p99 78.6104 s. Burst answers: 235.

| Window (s) | Decisions | Per second | p50 s | p95 s | p99 s |
| --- | --- | --- | --- | --- | --- |
| 0–600 | 122 | 0.203 | 18.4406 | 32.8998 | 40.2491 |
| 600–1200 | 109 | 0.182 | 18.2904 | 36.8540 | 86.6682 |
| 1200–1800 | 126 | 0.210 | 18.3938 | 31.8658 | 77.9961 |
| 1800–2400 | 131 | 0.218 | 15.3019 | 32.7546 | 72.6588 |
| 2400–3000 | 111 | 0.185 | 18.0909 | 48.4102 | 74.4139 |
| 3000–3600 | 151 | 0.252 | 12.8466 | 28.4961 | 75.0210 |
| 3600–4200 | 138 | 0.230 | 14.8877 | 28.6851 | 74.0839 |
| 4200–4800 | 123 | 0.205 | 17.0484 | 33.8661 | 66.0464 |
| 4800–5400 | 118 | 0.197 | 17.9864 | 34.2277 | 65.4209 |
| 5400–6000 | 128 | 0.213 | 16.5699 | 29.4928 | 82.6490 |
| 6000–6600 | 130 | 0.217 | 16.7012 | 29.9212 | 78.9928 |
| 6600–7200 | 129 | 0.215 | 16.6875 | 29.5683 | 85.2062 |
| 7200–7800 | 114 | 0.190 | 18.1582 | 41.1321 | 91.5352 |
| 7800–8400 | 135 | 0.225 | 16.3825 | 30.7274 | 71.1273 |
| 8400–9000 | 126 | 0.210 | 16.3569 | 32.5440 | 83.9468 |
| 9000–9600 | 132 | 0.220 | 14.7004 | 36.1240 | 70.1097 |
| 9600–10200 | 136 | 0.227 | 15.0221 | 31.8036 | 73.6258 |
| 10200–10800 | 124 | 0.207 | 16.6129 | 31.2367 | 76.7226 |
| 10800–11400 | 138 | 0.230 | 14.7958 | 33.4580 | 82.4308 |
| 11400–12000 | 146 | 0.243 | 14.7958 | 28.1963 | 63.5862 |
| 12000–12600 | 148 | 0.247 | 12.9993 | 26.7976 | 78.0925 |
| 12600–13200 | 124 | 0.207 | 16.8306 | 37.2581 | 71.0509 |
| 13200–13800 | 147 | 0.245 | 14.0372 | 32.3577 | 76.8732 |
| 13800–14400 | 139 | 0.232 | 14.7996 | 30.8248 | 78.9990 |
| 14400–15000 | 126 | 0.210 | 14.6388 | 40.6276 | 86.0518 |
| 15000–15600 | 131 | 0.218 | 14.6624 | 37.2563 | 83.8710 |
| 15600–16200 | 123 | 0.205 | 17.9283 | 36.1808 | 81.7400 |
| 16200–16800 | 143 | 0.238 | 14.1513 | 33.3496 | 67.5327 |
| 16800–17400 | 143 | 0.238 | 14.5473 | 30.9181 | 71.1107 |
| 17400–18000 | 119 | 0.198 | 17.9421 | 33.0336 | 73.2333 |
| 18000–18600 | 112 | 0.187 | 18.2850 | 41.4175 | 77.5947 |
| 18600–19200 | 119 | 0.198 | 19.0009 | 35.1385 | 71.1958 |
| 19200–19800 | 124 | 0.207 | 16.4925 | 29.9426 | 70.4139 |
| 19800–20400 | 126 | 0.210 | 16.9712 | 32.2498 | 71.2301 |
| 20400–21000 | 123 | 0.205 | 17.1142 | 32.6525 | 79.9950 |
| 21000–21600 | 122 | 0.203 | 17.8847 | 37.8360 | 80.9168 |
| 21600–22200 | 125 | 0.208 | 16.3450 | 34.3586 | 70.5018 |
| 22200–22800 | 102 | 0.170 | 19.6880 | 37.3236 | 73.8682 |
| 22800–23400 | 131 | 0.218 | 16.6567 | 30.4538 | 81.0017 |
| 23400–24000 | 124 | 0.207 | 16.3431 | 38.7572 | 69.4115 |
| 24000–24600 | 118 | 0.197 | 18.3008 | 40.6819 | 85.4121 |
| 24600–25200 | 137 | 0.228 | 14.3611 | 33.1120 | 74.4008 |
| 25200–25800 | 139 | 0.232 | 15.3215 | 32.5584 | 69.0674 |
| 25800–26400 | 126 | 0.210 | 16.3614 | 30.9143 | 78.1746 |
| 26400–27000 | 113 | 0.188 | 17.9354 | 34.5742 | 86.3774 |
| 27000–27600 | 120 | 0.200 | 16.3272 | 33.9818 | 70.3298 |
| 27600–28200 | 119 | 0.198 | 17.2741 | 33.6513 | 66.6344 |
| 28200–28800 | 135 | 0.225 | 14.9210 | 31.8902 | 69.4185 |

## Outcomes

- Client statuses (main phase): `{"200": 6364, "400": 33, "529": 1100}`
- Request kinds: `{"burst": 1128, "cancel": 117, "client": 6338, "disconnect": 105, "reject": 35}`
- Bursts: 47; #0 5×200 19×529, #1 5×200 19×529, #2 5×200 19×529, #3 5×200 19×529, #4 5×200 19×529, #5 5×200 19×529, #6 5×200 19×529, #7 5×200 19×529, #8 5×200 19×529, #9 5×200 19×529, #10 5×200 19×529, #11 5×200 19×529 …
- Failures: 2 (first: {"what": "over-context request not refused with 400", "t": 12601.828, "phase": "main", "status": 529, "sequence": 3357, "request_id": "req-6008aa290ee2330283dd3a9f17de4397-3780", "body": "{\"detail\":{\"error_type\":\"overloaded_error\",\"message\":\"Jev Bush is at capacity. Retry shortly.\"}}"})
- Readiness failures: 0
- 503 "worker not ready" while a cancellation retired: 0 answers, 0 unready samples
- Forced disturbances (not seen by a quarter of the run): none

| Reconciliation | Result | Values |
| --- | --- | --- |
| admitted = retired = sum of outcomes | pass | `{"admitted": 6619.0, "retired": 6619.0, "outcomes": 6619.0}` |
| no job queued, active or retained | pass | `{"jb_serving_retained_jobs": 0.0, "jb_serving_active_jobs": 0.0, "jb_serving_queued_jobs": 0.0, "jb_http_retained_responses": 0.0}` |
| ready | pass | `{"ready": 1.0}` |
| rejected outcomes = client 400s | pass | `{"server": 33.0, "client": 33}` |
| HTTP 400 errors = client 400s | pass | `{"server": 33.0, "client": 33}` |
| client 200s <= ok outcomes; surplus ok + cancelled <= resets | pass | `{"ok_outcomes": 6364.0, "client_200": 6364, "cancelled": 222.0, "resets": 222}` |
| client 529s <= HTTP 529 errors <= client 529s + resets | pass | `{"server": 1100.0, "client": 1100, "resets": 222}` |
| sent - resets <= decision requests <= sent | pass | `{"server": 7719.0, "sent": 7719, "resets": 222}` |
| no deadline/backpressure/shutdown/provider/notification outcome | pass | `{}` |
| no 401/403/415/422/503/504 | pass | `{}` |

## Resources

481 samples (/proc). RSS 35890.5–37352.4 MiB, PSS 35888.4–37350.2 MiB, descriptors 9.0–17.0, threads 35.0–35.0.

Trend over 421 samples after 3600 s: RSS -0.892 MiB/h (bound 1.0, pass), descriptors -0.010/h (bound 1.0, pass).

## Shutdown under load

SIGTERM with 4 request(s) in flight: responses `{"503": 4}`, exit 0 after 1.066 s (grace 30.0 s + 5.0 s teardown slack), leftover processes 0.

## Identity and host

- Source `840430601c5301f96978f6a69e1642e03b22f2ab` (Binaries built on core from `git archive 8404306` (no .git, so the tool recorded git's error); tools/soak_serving.py as at 8404306. Revision stated by the operator, 9 December 2026.); version 0.4.0; cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server `Jev Bush serving 0.4.0`, sha256 `795eaec3296b6e79aa28b489274a1cc4df4f366e0d09d712603c34ccacfd77cd`
- Host Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Competing load before the run: load average [1.51, 3.72, 4.72], 0 other process(es) over one core, GPU 2 — **run with --allow-shared**
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- References: `jb decide`, 24 requests

Latency is client wall clock over loopback HTTP, including queueing behind other clients and bursts. The raw samples are in the JSON receipt.
