# Model-backed release gate, v0.6.0-rc1 (2026-12-13)

**Result: passed.** Tag `v0.6.0-rc1` (object `ea17632c53c2`, signed by `3D441DD7D59720F49CEC8E34F0F8DBD206844EC1`), commit `e10c05b` on `core` (AMD Ryzen Threadripper 9980X 64-Cores (128 logical CPUs); Pop!_OS 24.04 LTS, cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; `OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores`),
checkpoint nvidia/DiffusionGemma-26B-A4B-IT-NVFP4, digests equal benchmarks/golden-fixture.json. Machine-readable: [model-release-v0.6.0-rc1.json](model-release-v0.6.0-rc1.json).

| Step | Result | Seconds |
| --- | --- | --- |
| inputs | passed: 4 model files and the dataset match | 8 |
| build | passed | 28 |
| selftest | passed: {"selftest":"ok","kernels":"avx512-exact"} | 0 |
| golden-invariance | passed: sequential canvases and reads: all 40 rows identical | 597 |
| library-faults | passed: model-backed allocation failure recovery: ok (load=117 session=2 decision=696 total=2882 allocator calls) | 10 |
| library-concurrency | passed: concurrency: 8 calls across 4 sessions identical; same-session contention rejected | 100 |
| provider | passed: provider contract passed with model-backed checks | 104 |
| qualify-http | passed: 13 actions, see http-qualification-v0.6.0-rc1.json | 527 |
