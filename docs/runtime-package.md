# Jev Bush runtime package

A prebuilt CLI and library for one platform, named in the archive and in
`MANIFEST.json`.

| Path | Contents |
| --- | --- |
| `bin/jb` | CLI: `decide`, `eval`, `--check-request`, `--selftest`, `--bench-kernels` |
| `lib/libjb.a`, `lib/libjb.so.*` / `lib/libjb.*.dylib` | Static and shared library, with version symlinks |
| `include/jb.h` | Public C API (C and C++) |
| `lib/pkgconfig/jev-bush.pc` | Relocatable pkg-config metadata |
| `DEPENDENCIES.json` | Runtime requirements; nothing else is bundled |

```sh
./bin/jb --selftest
./bin/jb MODEL_DIR decide request.json

export PKG_CONFIG_PATH="$PWD/lib/pkgconfig"
cc -std=c11 app.c $(pkg-config --cflags --libs jev-bush) -Wl,-rpath,"$PWD/lib" -o app
```

On macOS the shared library records its configured install directory
(`/usr/local/lib` by default); from an unpacked archive, run consumers with
`DYLD_LIBRARY_PATH="$PWD/lib"` or link `lib/libjb.a`. Static linking needs the
private libraries pkg-config reports with `--static`.

The package requires only the C runtime and `libm`, plus the OpenMP runtime
if it was built with OpenMP. CUDA support, when built in, loads the driver and
NVRTC at run time and falls back to the CPU without them. No Python, model
weights or NVIDIA libraries are included. `MANIFEST.json` lists the SHA-256
digest of every file.
