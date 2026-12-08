# Model-backed release gate, 8 December 2026

Commit `dcf8224` on `core` (AMD Ryzen Threadripper 9980X (64 cores, 128 threads, AVX-512); Ubuntu 24.04, gcc 13.3.0; `OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores`),
checkpoint nvidia/DiffusionGemma-26B-A4B-IT-NVFP4, digests equal benchmarks/golden-fixture.json. Machine-readable: [model-release-2026-12-08.json](model-release-2026-12-08.json).

| Step | Result |
| --- | --- |
| build | passed |
| selftest | passed: kernels avx512-exact |
| golden-invariance | passed: fixture digests, answers c1c71b45ed93789f35bc2621bae9f3c06abd7ea89f7e1483500a9cc2d28391b2, usage eda840cf..., typed C API equals JSON API; 40 OpenJev rows identical under microbatch 4, monolithic prefill and sequential canvases |
| library-faults | passed: allocation failure recovery at every one of 2882 allocator calls (load 117, session 2, decision 696) |
| library-concurrency | passed: 8 calls across 4 sessions identical; same-session contention rejected |
| provider | passed: artifact verification (matching and mismatching), decision, cancellation before and during a run, identical answers afterwards and after clearing the prefix cache |
| qualify-http | passed: 13 actions, see http-qualification-2026-12-08.json |

Notes:

- The first qualify-http run failed one action: jb decide printed an empty error message on Linux (die(jb_last_error()) aliased its own buffer; glibc snprintf emptied it). Fixed in the following commit; qualify-http then passed on dcf8224 plus that fix. The fix touches only the CLI/library error path.
- The host was otherwise idle: an Inkleberry GPU soak finished before the run started (the script waited for it).
