# Jev Bush embedding distribution

This archive is the generated two-file distribution, `dist/jb.c` and
`dist/jb.h`, with a typed library example. It needs only a C11 compiler and
`libm`; OpenMP is optional. The CLI, self-tests and library are all in
`dist/jb.c`.

```sh
# The CLI, including --selftest
cc -O3 -std=c11 dist/jb.c -lm -o jb
./jb --selftest

# Embedded in an application: exclude the CLI's main()
cc -O3 -std=c11 -DJB_NO_MAIN -Idist examples/library.c dist/jb.c -lm -o library
./library MODEL_DIR
```

Add `-fopenmp` for multi-threaded inference. `-DJB_SCALAR` builds the portable
scalar reference; `-DJB_CUDA` (Linux) adds the run-time loaded CUDA backend.
`-ffast-math` trades exact reproducibility for throughput; strict builds are
canonical. A strict build refuses partial unsafe-math flags
(`-fassociative-math`, `-freciprocal-math`, `-fno-signed-zeros`,
`-ffinite-math-only`). With GCC it also needs ISO mode (`-std=c11`), because
GCC's default GNU mode fuses multiply-adds; a GNU-mode build may instead pass
`-ffp-contract=off -DJB_FP_CONTRACT_OFF`. Bit identity holds within one C
library: the reference uses libm's `exp`, `log`, `powf`, `sinf` and `cosf`.

`dist/jb.h` is the public API. It compiles as C and C++. A model is immutable
and shareable between threads; a session permits one call at a time; results
own their memory. See the comments in `dist/jb.h` for ownership, error and
callback contracts.

Model weights and tokenizer files are not included. Use a local copy of
`google/diffusiongemma-26B-A4B-it` (BF16) or
`nvidia/DiffusionGemma-26B-A4B-IT-NVFP4`; they keep their own licenses.

`MANIFEST.json` lists the SHA-256 digest of every file. Keep `LICENSE`,
`NOTICE` and `THIRD_PARTY.md` with redistributions.
