# Serving soak (model) — 2026-12-09

Model-backed soak of one jb-serve: answers, accounting, resources, shutdown.

**Result: passed.** 8.0 h (28800 s); seed 6006; 4 closed-loop clients; mix {"small": 0.5, "medium": 0.35, "large": 0.15}; limits {"retained": 16, "queued": 8, "per_principal": 16, "deadline_ms": 600000, "queue_ms": 600000, "shutdown_ms": 30000, "connections": 64}.

| Gate | Result |
| --- | --- |
| answers_and_statuses | pass |
| accounting | pass |
| ready_throughout | pass |
| bursts | pass |
| disturbances_exercised | pass |
| shutdown | pass |
| resource_trend | pass |

## Throughput and latency

Overall: 6073 client decisions, 0.211/s; p50 16.3519 s, p95 34.3503 s, p99 79.8810 s. Burst answers: 240.

| Window (s) | Decisions | Per second | p50 s | p95 s | p99 s |
| --- | --- | --- | --- | --- | --- |
| 0–600 | 122 | 0.203 | 18.2651 | 32.8391 | 40.0421 |
| 600–1200 | 123 | 0.205 | 15.8554 | 32.9586 | 73.8885 |
| 1200–1800 | 115 | 0.192 | 17.1343 | 34.2010 | 75.1741 |
| 1800–2400 | 123 | 0.205 | 17.6686 | 31.7320 | 73.9192 |
| 2400–3000 | 129 | 0.215 | 14.9874 | 36.6576 | 73.8421 |
| 3000–3600 | 124 | 0.207 | 14.8460 | 37.4505 | 75.7912 |
| 3600–4200 | 125 | 0.208 | 17.1224 | 30.8416 | 80.6938 |
| 4200–4800 | 146 | 0.243 | 14.7096 | 25.7646 | 66.0228 |
| 4800–5400 | 133 | 0.222 | 15.3449 | 31.0669 | 76.3340 |
| 5400–6000 | 145 | 0.242 | 13.4525 | 31.7061 | 79.4732 |
| 6000–6600 | 106 | 0.177 | 17.9060 | 43.2951 | 88.4386 |
| 6600–7200 | 130 | 0.217 | 15.4187 | 32.8096 | 79.4111 |
| 7200–7800 | 138 | 0.230 | 14.8772 | 32.9897 | 80.6435 |
| 7800–8400 | 129 | 0.215 | 16.3978 | 30.3309 | 83.5130 |
| 8400–9000 | 123 | 0.205 | 18.1439 | 35.0034 | 73.0118 |
| 9000–9600 | 122 | 0.203 | 17.2199 | 35.5680 | 79.4029 |
| 9600–10200 | 138 | 0.230 | 14.5278 | 30.5350 | 83.8632 |
| 10200–10800 | 132 | 0.220 | 15.3622 | 30.4601 | 93.7728 |
| 10800–11400 | 123 | 0.205 | 17.8639 | 32.8198 | 76.5867 |
| 11400–12000 | 130 | 0.217 | 16.3204 | 29.7658 | 87.8870 |
| 12000–12600 | 124 | 0.207 | 16.0029 | 42.8737 | 81.8322 |
| 12600–13200 | 138 | 0.230 | 14.9294 | 23.9559 | 84.8671 |
| 13200–13800 | 152 | 0.253 | 13.2021 | 33.2364 | 76.3339 |
| 13800–14400 | 126 | 0.210 | 17.1001 | 31.5074 | 74.7699 |
| 14400–15000 | 114 | 0.190 | 19.1920 | 36.1572 | 73.6052 |
| 15000–15600 | 125 | 0.208 | 16.5907 | 33.2675 | 91.2731 |
| 15600–16200 | 123 | 0.205 | 16.3341 | 35.7226 | 97.9314 |
| 16200–16800 | 129 | 0.215 | 16.3591 | 34.6706 | 75.8675 |
| 16800–17400 | 137 | 0.228 | 15.7158 | 30.2763 | 75.6069 |
| 17400–18000 | 126 | 0.210 | 16.4300 | 33.0561 | 75.0445 |
| 18000–18600 | 122 | 0.203 | 16.3439 | 39.5175 | 79.4131 |
| 18600–19200 | 118 | 0.197 | 17.1279 | 37.6364 | 75.9077 |
| 19200–19800 | 133 | 0.222 | 13.6431 | 34.3378 | 79.4879 |
| 19800–20400 | 124 | 0.207 | 17.6460 | 29.9001 | 76.0620 |
| 20400–21000 | 136 | 0.227 | 15.7451 | 28.5920 | 69.6572 |
| 21000–21600 | 122 | 0.203 | 16.3293 | 32.4140 | 89.2337 |
| 21600–22200 | 136 | 0.227 | 14.2769 | 32.0928 | 73.8113 |
| 22200–22800 | 125 | 0.208 | 16.3700 | 39.8182 | 83.6169 |
| 22800–23400 | 127 | 0.212 | 16.5338 | 32.0382 | 76.4387 |
| 23400–24000 | 136 | 0.227 | 15.5625 | 29.6211 | 68.0609 |
| 24000–24600 | 105 | 0.175 | 21.2687 | 42.3378 | 63.2285 |
| 24600–25200 | 112 | 0.187 | 18.3056 | 46.5968 | 84.7461 |
| 25200–25800 | 133 | 0.222 | 15.0512 | 32.0160 | 81.0549 |
| 25800–26400 | 121 | 0.202 | 16.7567 | 36.6415 | 68.4328 |
| 26400–27000 | 122 | 0.203 | 15.3602 | 35.3317 | 72.6913 |
| 27000–27600 | 111 | 0.185 | 19.6609 | 31.6980 | 82.3527 |
| 27600–28200 | 116 | 0.193 | 18.0576 | 31.9370 | 84.5303 |
| 28200–28800 | 120 | 0.200 | 17.7013 | 35.2518 | 82.8456 |

## Outcomes

- Client statuses (main phase): `{"200": 6316, "400": 43, "529": 25439}`
- Request kinds: `{"burst": 1128, "cancel": 116, "cancel_late": 3, "client": 30512, "disconnect": 110, "reject": 43, "reject_overloaded": 116}`
- Bursts: 47; #0 5×200 19×529, #1 6×200 18×529, #2 5×200 19×529, #3 5×200 19×529, #4 5×200 19×529, #5 5×200 19×529, #6 5×200 19×529, #7 6×200 18×529, #8 5×200 19×529, #9 5×200 19×529, #10 6×200 18×529, #11 5×200 19×529 …
- Failures: 0
- Readiness failures: 0
- 503 "worker not ready" while a cancellation retired: 0 answers, 0 unready samples
- Forced disturbances (not seen by a quarter of the run): none

| Reconciliation | Result | Values |
| --- | --- | --- |
| admitted = retired = sum of outcomes | pass | `{"admitted": 6585.0, "retired": 6585.0, "outcomes": 6585.0}` |
| no job queued, active or retained | pass | `{"jb_serving_retained_jobs": 0.0, "jb_serving_active_jobs": 0.0, "jb_serving_queued_jobs": 0.0, "jb_http_retained_responses": 0.0}` |
| ready | pass | `{"ready": 1.0}` |
| rejected outcomes = client 400s | pass | `{"server": 43.0, "client": 43}` |
| HTTP 400 errors = client 400s | pass | `{"server": 43.0, "client": 43}` |
| client 200s <= ok outcomes; surplus ok + cancelled <= resets | pass | `{"ok_outcomes": 6316.0, "client_200": 6316, "cancelled": 226.0, "resets": 226}` |
| client 529s <= HTTP 529 errors <= client 529s + resets | pass | `{"server": 25439.0, "client": 25439, "resets": 226}` |
| sent - resets <= decision requests <= sent | pass | `{"server": 32024.0, "sent": 32024, "resets": 226}` |
| no deadline/backpressure/shutdown/provider/notification outcome | pass | `{}` |
| no 401/403/415/422/503/504 | pass | `{}` |

## Resources

481 samples (/proc). RSS 22443.2–37352.5 MiB, PSS 22441.0–37350.3 MiB, descriptors 9.0–16.0, threads 35.0–35.0.

Trend over 421 samples after 3600 s: RSS -2500.465 MiB/h (bound 1.0, pass), descriptors -0.002/h (bound 1.0, pass).

## Shutdown under load

SIGTERM with 4 request(s) in flight: responses `{"503": 4}`, exit 0 after 1.366 s (grace 30.0 s + 5.0 s teardown slack), leftover processes 0.

## Identity and host

- Source `840430601c5301f96978f6a69e1642e03b22f2ab` (Binaries built on core from `git archive 8404306` (no .git, so the tool recorded git's error); tools/soak_serving.py as at c1e26d3. Revision stated by the operator, 9 December 2026.); version 0.4.0; cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server `Jev Bush serving 0.4.0`, sha256 `795eaec3296b6e79aa28b489274a1cc4df4f366e0d09d712603c34ccacfd77cd`
- Host Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Competing load before the run: load average [0.2, 2.3, 12.37], 0 other process(es) over one core, GPU 2 — **run with --allow-shared**
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- References: `jb decide`, 24 requests

Latency is client wall clock over loopback HTTP, including queueing behind other clients and bursts. The raw samples are in the JSON receipt.
