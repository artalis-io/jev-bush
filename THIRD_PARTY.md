# Source and dependency provenance

The project license is Apache-2.0. [LICENSE](LICENSE) and [NOTICE](NOTICE)
contain the terms and attribution. This inventory covers the library, the CLI,
the generated amalgamation, and the repository tooling.

| Material | Source | Treatment |
| --- | --- | --- |
| C library, CLI, kernels, tests, fuzzers, tools | Artalis | Apache-2.0. Revisions up to 0.3.0 (`85fd51f`) were also published as 0BSD |
| Decision semantics and templates | OpenJev, `razorback16/openjev`, Apache-2.0 | Behavior reimplemented in C for compatibility. No OpenJev code is vendored |
| MT19937 canvas seeding | Python `random` algorithm | Reimplemented for Python-compatible output. No CPython code is included |
| SHA-256, JSON parser, safetensors reader, tokenizer | Artalis | Original implementations |
| CUDA driver and NVRTC | Operator's installed NVIDIA driver/toolkit | Loaded at run time. Not vendored or redistributed; NVIDIA terms apply separately |
| OpenMP runtime | Operator's compiler toolchain | Optional. Linked only when `OMPFLAGS` enables it |
| DiffusionGemma checkpoints and tokenizer | `google/diffusiongemma-26B-A4B-it`, `nvidia/DiffusionGemma-26B-A4B-IT-NVFP4` | External operator-supplied inputs. Never committed or packaged |
| OpenJev typed-decisions evaluation data | `LocalLLaMA/typed-decisions` | Downloaded by `eval/fetch_openjev.py` on demand. Not committed |

## Optional serving stack (not linked into the library)

| Material | Source | Treatment |
| --- | --- | --- |
| Serving lifecycle core, HTTP coordinator skeleton, Keel adapter, `jb-serve` composition root, service package, serving tests and guards | Inkleberry Finn, `artalis-io/inkleberry` `23eecb5` and `19a84b5`, Apache-2.0, Artalis | Copied and adapted; every file is listed with its source and upstream hash in `config/shared-components.json` and the [register](docs/design/shared-serving-components.md) |
| Keel 3.6.0 | `artalis-io/keel` `bedc7c63b9cb8f41ef56271981c33661e6aff804`, MIT | Unmodified build subset in `vendor/keel` |
| llhttp 9.3.1 (bundled in Keel) | MIT | License retained in `vendor/serving-licenses/llhttp.LICENSE` |
| yyjson 0.13.0 | `ibireme/yyjson` `6447536015f3d600f3d65323b10976103b337ca7`, MIT | Unmodified in `vendor/yyjson` |
| OpenJev HTTP request/response shapes and recorded fixtures | OpenJev 1.1.0, `razorback16/openjev` `779a804`, Apache-2.0 | Behaviour reimplemented in C. `test/fixtures/openjev/` holds responses recorded from it with a stub engine; no OpenJev code is vendored |

The vendored trees are pinned file by file in `config/serving-dependencies.json`
(identical to Inkleberry Finn's) and checked by `make generated-check`.
`make install-serving` installs their licenses under
`share/jev-bush/serving-licenses`. Neither Keel nor yyjson is linked into
`libjb` or the amalgamation.
