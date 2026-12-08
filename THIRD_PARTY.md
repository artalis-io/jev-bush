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
| OpenJev typed-decisions evaluation data | `LocalLLaMA/typed-decisions` | Downloaded by `tools/fetch_openjev.py` on demand. Not committed |

No third-party source is vendored today. Serving (see
[the parity roadmap](docs/roadmap.md)) will add pinned Keel and yyjson trees
under `vendor/`, both MIT. Their notices and per-file hashes must be recorded
here and in `config/serving-dependencies.json` when they land.
