# Serving scaling sweep (model) — 2026-12-12

Process-scaling sweep of jb-serve at a fixed CPU budget.

**Result: FAILED** — Refused: the GPU is 1% busy. Budget 64 physical cores; shapes 1x64, 2x32, 4x16; 60 s warm-up and 600 s measured per point; soak mix 0.5,0.35,0.15 without disturbances; seed 6006.

| P × T | Clients/process | Decisions | Deadline 504s | Per second | p50 s | p95 s | p99 s | Startup s (max) | RSS MiB/process (max) | PSS MiB/process (max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1x64 | 1 | 932 | 0 | 1.553 | 0.5349 | 1.6020 | 1.7003 | 45.80 | 19779.9 | 19703.0 |
| 1x64 | 2 | 906 | 0 | 1.510 | 1.1667 | 2.4583 | 3.2018 | 45.80 | 19779.9 | 19702.9 |
| 1x64 | 4 | 955 | 0 | 1.592 | 2.4299 | 4.1414 | 4.9157 | 45.80 | 19780.0 | 19703.0 |
| 2x32 | 1 | 992 | 0 | 1.653 | 0.9701 | 2.9032 | 3.2082 | 49.10 | 19779.8 | 10701.4 |
| 2x32 | 2 | 966 | 0 | 1.610 | 2.2189 | 4.6025 | 5.6151 | 49.10 | 19779.9 | 10701.4 |
| 2x32 | 4 | 985 | 0 | 1.642 | 4.8439 | 7.7145 | 8.6036 | 49.10 | 19779.9 | 10701.5 |

Page cache of the checkpoint: 100.0% resident before the sweep; per point in the JSON.

## Microbatching


## Placement and identity

- Topology: 64 physical cores, 128 logical CPUs (sysfs topology (physical_package_id, core_id) within the affinity mask); process i of P x T gets cores [i*T, (i+1)*T) of the ordered physical-core list; OMP_PLACES lists one logical CPU per core, OMP_PROC_BIND=close, and the process affinity is set to the same CPUs.
- Source `ce690cc`; cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; Linux x86_64, AMD Ryzen Threadripper 9980X 64-Cores.
- Competing load before the run: load average [1.17, 1.72, 1.88], 0 other process(es) over one core.
- Model `/data/models/safetensors/diffusiongemma/26b_a4b_it/nvfp4`, tokenizer `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`.

Latency is client wall clock over loopback HTTP. One decision runs at a time per process, so more clients than processes measure queueing. The load generator itself is not pinned.
