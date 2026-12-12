# Serving scaling sweep (model) — 2026-12-12

Process-scaling sweep of jb-serve at a fixed CPU budget.

**Result: passed**. Budget 64 physical cores; shapes 1x64, 2x32, 4x16; 60 s warm-up and 600 s measured per point; soak mix 0.5,0.35,0.15 without disturbances; seed 6006.

| P × T | Clients/process | Decisions | Deadline 504s | Per second | p50 s | p95 s | p99 s | Startup s (max) | RSS MiB/process (max) | PSS MiB/process (max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1x64 | 1 | 922 | 0 | 1.537 | 0.5582 | 1.6017 | 1.7002 | 46.12 | 19780.1 | 19703.0 |
| 1x64 | 2 | 905 | 0 | 1.508 | 1.1709 | 2.4617 | 3.2068 | 46.12 | 19780.1 | 19702.9 |
| 1x64 | 4 | 949 | 0 | 1.582 | 2.4358 | 4.1124 | 4.8190 | 46.12 | 19780.1 | 19703.0 |
| 2x32 | 1 | 991 | 0 | 1.652 | 1.0034 | 2.9183 | 3.3121 | 48.51 | 19779.7 | 10701.3 |
| 2x32 | 2 | 969 | 0 | 1.615 | 2.2143 | 4.5687 | 5.5894 | 48.51 | 19779.7 | 10701.4 |
| 2x32 | 4 | 982 | 0 | 1.637 | 4.7715 | 7.8441 | 8.9093 | 48.51 | 19779.8 | 10701.4 |
| 4x16 | 1 | 958 | 0 | 1.597 | 2.1419 | 5.5919 | 6.2852 | 48.91 | 19779.7 | 6200.6 |
| 4x16 | 2 | 1018 | 0 | 1.697 | 4.3512 | 8.4323 | 9.7730 | 48.91 | 19779.7 | 6200.6 |
| 4x16 | 4 | 989 | 0 | 1.648 | 9.3489 | 14.5094 | 16.4750 | 48.91 | 19779.7 | 6200.7 |

Page cache of the checkpoint: 100.0% resident before the sweep; per point in the JSON.

## Recommended deployment shape

2 process(es) × 32 OpenMP threads, 1 concurrent client(s) per process (1.652 decisions/s, p95 2.9183 s); limits per process `{"JB_SERVE_QUEUED": 2, "JB_SERVE_RETAINED": 4, "JB_SERVE_PER_PRINCIPAL": 4}`.

Placement (logical CPUs, one per physical core): process 0: 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31; process 1: 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63.

Rule: Only points where every request was answered (no deadline 504, no failure) count. Shape: the highest-throughput such point of each P x T; among shapes within 5% of the best, the fewest processes (less memory, fewer model loads). Concurrency c: the fewest clients per process reaching 95% of that shape's best throughput. Limits per process: QUEUED = 2c (a burst of twice the saturating concurrency waits instead of getting 529, while one decision runs at a time), RETAINED = QUEUED + 2 (the running decision and one finished answer awaiting delivery), PER_PRINCIPAL = RETAINED. Placement: each process on its own physical cores, as measured.

## Microbatching

`jb MODEL eval`, 64 same-schema rows, 32 threads: 3.516 rows/s with JB_MICROBATCH=1, 4.473 with 4 — ratio 1.272 (threshold 1.3): **closed: the batch path gains less than 1.3x**. 64/64 rows identical (timing_ms excluded). wall time of each run minus the wall time of loading the model and evaluating an empty file.

## Placement and identity

- Topology: 64 physical cores, 128 logical CPUs (sysfs topology (physical_package_id, core_id) within the affinity mask); process i of P x T gets cores [i*T, (i+1)*T) of the ordered physical-core list; OMP_PLACES lists one logical CPU per core, OMP_PROC_BIND=close, and the process affinity is set to the same CPUs.
- Source `cb0e7eb`; cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; Linux x86_64, AMD Ryzen Threadripper 9980X 64-Cores.
- Competing load before the run: load average [0.29, 0.67, 0.41], 0 other process(es) over one core.
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4`, tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`.

Latency is client wall clock over loopback HTTP. One decision runs at a time per process, so more clients than processes measure queueing. The load generator itself is not pinned.
