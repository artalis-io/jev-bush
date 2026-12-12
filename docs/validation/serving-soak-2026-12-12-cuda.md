# Serving soak (model) — 2026-12-12

Model-backed soak of one jb-serve: answers, accounting, resources, shutdown.

**Result: passed.** 4.0 h (14400 s) — shorter than the 8-hour acceptance run; seed 6006; 4 closed-loop clients; mix {"small": 0.5, "medium": 0.35, "large": 0.15}; limits {"retained": 16, "queued": 8, "per_principal": 16, "deadline_ms": 600000, "queue_ms": 600000, "shutdown_ms": 30000, "connections": 64}.

| Gate | Result |
| --- | --- |
| answers_and_statuses | pass |
| accounting | pass |
| ready_throughout | pass |
| bursts | pass |
| disturbances_exercised | pass |
| shutdown | pass |
| resource_trend | pass |
| gpu_memory_flat | pass |
| no_gpu_xid | pass |

## Throughput and latency

Overall: 22495 client decisions, 1.562/s; p50 2.3767 s, p95 4.2240 s, p99 5.1242 s. Burst answers: 115.

| Window (s) | Decisions | Per second | p50 s | p95 s | p99 s |
| --- | --- | --- | --- | --- | --- |
| 0–600 | 958 | 1.597 | 2.3426 | 4.1092 | 4.9511 |
| 600–1200 | 923 | 1.538 | 2.4118 | 4.3433 | 5.0870 |
| 1200–1800 | 987 | 1.645 | 2.2192 | 4.1301 | 4.9084 |
| 1800–2400 | 978 | 1.630 | 2.2840 | 4.0965 | 5.4223 |
| 2400–3000 | 915 | 1.525 | 2.4329 | 4.2766 | 5.4387 |
| 3000–3600 | 955 | 1.592 | 2.3401 | 4.1622 | 4.9745 |
| 3600–4200 | 901 | 1.502 | 2.4281 | 4.4381 | 5.5355 |
| 4200–4800 | 951 | 1.585 | 2.3499 | 4.1483 | 5.0945 |
| 4800–5400 | 932 | 1.553 | 2.3693 | 4.2206 | 4.9851 |
| 5400–6000 | 957 | 1.595 | 2.3308 | 4.1775 | 5.0951 |
| 6000–6600 | 908 | 1.513 | 2.4266 | 4.5863 | 5.3016 |
| 6600–7200 | 986 | 1.643 | 2.3116 | 3.9863 | 4.9161 |
| 7200–7800 | 968 | 1.613 | 2.3255 | 3.9366 | 4.8915 |
| 7800–8400 | 939 | 1.565 | 2.3990 | 4.3075 | 5.1669 |
| 8400–9000 | 921 | 1.535 | 2.4308 | 4.3406 | 5.0931 |
| 9000–9600 | 900 | 1.500 | 2.4450 | 4.3489 | 5.3850 |
| 9600–10200 | 902 | 1.503 | 2.5924 | 4.2559 | 5.0957 |
| 10200–10800 | 912 | 1.520 | 2.4346 | 4.2670 | 5.0957 |
| 10800–11400 | 981 | 1.635 | 2.2851 | 4.0745 | 5.0430 |
| 11400–12000 | 938 | 1.563 | 2.3559 | 4.2232 | 4.9422 |
| 12000–12600 | 936 | 1.560 | 2.3377 | 4.2583 | 4.9125 |
| 12600–13200 | 950 | 1.583 | 2.3315 | 4.1764 | 4.8706 |
| 13200–13800 | 886 | 1.477 | 2.5748 | 4.4386 | 5.5195 |
| 13800–14400 | 907 | 1.512 | 2.5288 | 4.1929 | 5.2203 |

## Outcomes

- Client statuses (main phase): `{"200": 22615, "400": 107, "529": 437}`
- Request kinds: `{"burst": 552, "cancel": 461, "cancel_late": 5, "client": 22499, "disconnect": 423, "reject": 107}`
- Bursts: 23; #0 5×200 19×529, #1 5×200 19×529, #2 5×200 19×529, #3 5×200 19×529, #4 5×200 19×529, #5 5×200 19×529, #6 5×200 19×529, #7 5×200 19×529, #8 5×200 19×529, #9 5×200 19×529, #10 5×200 19×529, #11 5×200 19×529 …
- Failures: 0
- Readiness failures: 0
- 503 "worker not ready" while a cancellation retired: 0 answers, 0 unready samples
- Forced disturbances (not seen by a quarter of the run): none

| Reconciliation | Result | Values |
| --- | --- | --- |
| admitted = retired = sum of outcomes | pass | `{"admitted": 23606.0, "retired": 23606.0, "outcomes": 23606.0}` |
| no job queued, active or retained | pass | `{"jb_serving_retained_jobs": 0.0, "jb_serving_active_jobs": 0.0, "jb_serving_queued_jobs": 0.0, "jb_http_retained_responses": 0.0}` |
| ready | pass | `{"ready": 1.0}` |
| rejected outcomes = client 400s | pass | `{"server": 107.0, "client": 107}` |
| HTTP 400 errors = client 400s | pass | `{"server": 107.0, "client": 107}` |
| client 200s <= ok outcomes; surplus ok + cancelled <= resets | pass | `{"ok_outcomes": 22615.0, "client_200": 22615, "cancelled": 884.0, "resets": 884}` |
| client 529s <= HTTP 529 errors <= client 529s + resets | pass | `{"server": 437.0, "client": 437, "resets": 884}` |
| sent - resets <= decision requests <= sent | pass | `{"server": 24043.0, "sent": 24043, "resets": 884}` |
| no deadline/backpressure/shutdown/provider/notification outcome | pass | `{}` |
| no 401/403/415/422/503/504 | pass | `{}` |

## Resources

241 samples (/proc). RSS 18226.8–20100.2 MiB, PSS 18150.0–20023.2 MiB, descriptors 45.0–49.0, threads 8.0–39.0.

Trend over 181 samples after 3600 s: RSS -5.310 MiB/h (bound 1.0, pass), descriptors -0.044/h (bound 1.0, pass).

GPU `GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`: memory in use 17404.0–18900.0 MiB, trend 0.000 MiB/h (bound 16.0, pass); kernel-log Xid errors for the card: 0.

## Shutdown under load

SIGTERM with 4 request(s) in flight: responses `{"200": 4}`, exit 0 after 2.718 s (grace 30.0 s + 5.0 s teardown slack), leftover processes 0.

## Identity and host

- Source `ce690cc`; version 0.5.1; cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Server `Jev Bush serving 0.5.1`, sha256 `19f91cc68980fe81ecffff605471855ca8ca2634972fcb440651f57603f0b0ce`
- Host Linux 7.2.15-76070215-generic x86_64, AMD Ryzen Threadripper 9980X 64-Cores, 128 logical CPUs
- Thread placement `{"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "32"}`
- Competing load before the run: load average [0.11, 0.17, 0.64], 0 other process(es) over one core, GPU 0
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4` (pinned `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`); tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- References: `jb decide`, 24 requests

Latency is client wall clock over loopback HTTP, including queueing behind other clients and bursts. The raw samples are in the JSON receipt.
