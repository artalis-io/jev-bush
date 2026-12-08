# Naming

| Item | Convention | Examples |
| --- | --- | --- |
| Project | Jev Bush; package and repository `jev-bush` | `jev-bush.pc`, `jev-bush@.service` (planned) |
| Library | `libjb` | `libjb.a`, `libjb.so.0`, `libjb.dylib` |
| CLI | `jb` | `jb MODEL_DIR decide request.json` |
| Server (planned) | `jev-bush-serve` | |
| Public functions and types | `jb_` | `jb_model_load`, `jb_session`, `jb_result` |
| Public macros and enum constants | `JB_` | `JB_OK`, `JB_DECISION_CHOICE`, `JB_API_VERSION` |
| Internal helpers | `jb_` for library plumbing; historical `dg_` for model, engine and decision code | `jb_error_frame`, `dg_sha256` |
| Compile-time options | `JB_` | `JB_SCALAR`, `JB_AVX2_ONLY`, `JB_CUDA`, `JB_PROFILE`, `JB_MICROBATCH_KV_LIMIT` |
| Environment controls | `JB_` | `JB_MICROBATCH`, `JB_CUDA=0` |
| Server environment (planned) | `JB_SERVE_*`, plus `JB_API_KEY`, `JB_API_KEY_FILE`, `JB_TOKENIZER_SHA256`, `JB_WEIGHTS_SHA256` | |
| Copied Inkleberry code | `ifn_` → `jb_`, `IFN_` → `JB_`, `INKLEBERRY_` → `JB_` | see [shared components](design/shared-serving-components.md) |

Don't rename `dg_` internals in unrelated changes. If the layout move (roadmap
phase 2) renames them, do it as a separate mechanical commit with no behavior
change.

Local variables, struct members, and identifiers required by the C library,
OpenMP, CUDA, `main` or libFuzzer keep their external conventions.
