# Serving scaling sweep (model) — 2026-12-09

Process-scaling sweep of jb-serve at a fixed CPU budget.

**Result: passed**. Budget 60 physical cores; shapes 1x60, 2x30, 4x15, 6x10; 60 s warm-up and 600 s measured per point; soak mix 0.5,0.35,0.15 without disturbances; seed 6006.

| P × T | Clients/process | Decisions | Deadline 504s | Per second | p50 s | p95 s | p99 s | Startup s (max) | RSS MiB/process (max) | PSS MiB/process (max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1x60 | 1 | 165 | 0 | 0.275 | 3.1445 | 9.6410 | 10.4729 | 46.51 | 37027.7 | 37025.5 |
| 1x60 | 2 | 156 | 0 | 0.260 | 6.4517 | 14.4188 | 20.1485 | 46.51 | 37027.9 | 37025.8 |
| 1x60 | 4 | 162 | 0 | 0.270 | 14.3113 | 26.1956 | 31.8783 | 46.51 | 37028.1 | 37026.0 |
| 2x30 | 1 | 230 | 0 | 0.383 | 5.3800 | 15.1061 | 15.9828 | 49.52 | 37027.5 | 28048.9 |
| 2x30 | 2 | 253 | 0 | 0.422 | 8.3434 | 20.6841 | 22.8390 | 49.52 | 37027.8 | 28049.1 |
| 2x30 | 4 | 236 | 11 | 0.393 | 18.7932 | 34.3783 | 40.3275 | 49.52 | 37028.0 | 28049.4 |
| 4x15 | 1 | 237 | 0 | 0.395 | 3.9511 | 31.9934 | 34.2865 | 50.11 | 37027.2 | 23560.4 |
| 4x15 | 2 | 309 | 0 | 0.515 | 13.6389 | 34.4171 | 37.2774 | 50.11 | 37027.5 | 23560.7 |
| 4x15 | 4 | 285 | ≥50 | 0.475 | 25.5347 | 45.7871 | 51.9341 | 50.11 | 37027.8 | 23560.9 |
| 6x10 | 1 | 326 | 0 | 0.543 | 3.1458 | 35.4092 | 37.4831 | 50.20 | 37027.2 | 22064.3 |
| 6x10 | 2 | 346 | 35 | 0.577 | 16.6579 | 40.7793 | 48.8295 | 50.20 | 37027.3 | 22064.4 |
| 6x10 | 4 | 348 | ≥50 | 0.580 | 24.7388 | 52.5136 | 64.3105 | 50.20 | 37027.5 | 22064.6 |

Page cache of the checkpoint: 100.0% resident before the sweep; per point in the JSON.

## Recommended deployment shape

6 process(es) × 10 OpenMP threads, 1 concurrent client(s) per process (0.543 decisions/s, p95 35.4092 s); limits per process `{"JB_SERVE_QUEUED": 2, "JB_SERVE_RETAINED": 4, "JB_SERVE_PER_PRINCIPAL": 4}`.

Placement (logical CPUs, one per physical core): process 0: 4,5,6,7,8,9,10,11,12,13; process 1: 14,15,16,17,18,19,20,21,22,23; process 2: 24,25,26,27,28,29,30,31,32,33; process 3: 34,35,36,37,38,39,40,41,42,43; process 4: 44,45,46,47,48,49,50,51,52,53; process 5: 54,55,56,57,58,59,60,61,62,63.

Rule: Only points where every request was answered (no deadline 504, no failure) count. Shape: the highest-throughput such point of each P x T; among shapes within 5% of the best, the fewest processes (less memory, fewer model loads). Concurrency c: the fewest clients per process reaching 95% of that shape's best throughput. Limits per process: QUEUED = 2c (a burst of twice the saturating concurrency waits instead of getting 529, while one decision runs at a time), RETAINED = QUEUED + 2 (the running decision and one finished answer awaiting delivery), PER_PRINCIPAL = RETAINED. Placement: each process on its own physical cores, as measured.

## Microbatching

`jb MODEL eval`, 64 same-schema rows, 10 threads: 0.398 rows/s with JB_MICROBATCH=1, 0.405 with 4 — ratio 1.017 (threshold 1.3): **closed: the batch path gains less than 1.3x**. The sweep compared whole output lines, including timing_ms, so 0/64 is not an answer comparison. Corrected tool compares rows without timing_ms. Spot check on core, same binary, 9 December 2026: 4 medium rows at JB_MICROBATCH=1 and 4, 10 threads, every field but timing_ms identical (4/4). wall time of each run minus the wall time of loading the model and evaluating an empty file.

## Placement and identity

- Topology: 60 physical cores, 128 logical CPUs (sysfs topology (physical_package_id, core_id) within the affinity mask); process i of P x T gets cores [i*T, (i+1)*T) of the ordered physical-core list; OMP_PLACES lists one logical CPU per core, OMP_PROC_BIND=close, and the process affinity is set to the same CPUs.
- Source `840430601c5301f96978f6a69e1642e03b22f2ab` (Binaries built on core from `git archive 8404306` (no .git, so the tool recorded git's error); tools/benchmark_serving.py and tools/soak_serving.py as at 0b675cd. Revision stated by the operator, 9 December 2026.); cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; Linux x86_64, AMD Ryzen Threadripper 9980X 64-Cores.
- Competing load before the run: load average [0.1, 0.18, 0.17], 0 other process(es) over one core — **run with --allow-shared**.
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4`, tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`.

Latency is client wall clock over loopback HTTP. One decision runs at a time per process, so more clients than processes measure queueing. The load generator itself is not pinned.
