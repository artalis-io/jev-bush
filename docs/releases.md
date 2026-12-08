# Packages and releases

## Archives

`tools/release.py` builds three deterministic `.tar.gz` archives into
`.build/releases/`, each with a `.sha256` file:

| Target | Archive | Contents |
| --- | --- | --- |
| `make source-package` | `jev-bush-source-VERSION` | `config/package.json` `source_files` |
| `make embedding-package` | `jev-bush-embedding-VERSION` | `dist/jb.c`, `dist/jb.h`, examples, [embedding guide](embedding.md) |
| `make runtime-package` | `jev-bush-runtime-VERSION-PLATFORM` | CLI, libraries, header, pkg-config, [runtime guide](runtime-package.md) |

`make packages` builds all three. Every archive contains `LICENSE`, `NOTICE`,
`THIRD_PARTY.md` and `MANIFEST.json`, which lists each file's SHA-256 digest.
Entries are sorted, owned by root, and timestamped with `SOURCE_DATE_EPOCH`
(default 0), so identical inputs produce byte-identical archives. Symlinked
inputs, paths escaping the repository, and model or JSONL data are refused.

## Allowlist

Every tracked file is either listed in `config/package.json` `source_files`
or matched by its `excluded` patterns (CI configuration, the optional `eval/`
tools, the mascot image). `test/package_policy.py` fails on a file with no
decision, so adding or renaming a file means updating the allowlist in the
same change.

## Checks

```sh
make check install-check install-contract-check
make release-check      # package policy, then build and run every archive extracted
make harden-check       # Linux: RELRO/NOW, NX stack, PIE, stack protector, FORTIFY, SONAME
make fuzz-smoke         # libFuzzer over the seed corpora (FUZZ_CC=clang, FUZZ_SECONDS=30)
```

`release-check` builds each archive twice and compares the bytes, runs
`make check install-check` inside the extracted source archive with no git
checkout, builds the CLI and library example from the embedding archive with
only a C compiler, and links a consumer against the runtime archive through
its relocatable pkg-config file.

## Cutting a release

1. Update `VERSION`, `JB_VERSION` in `src/core/foundation.h` and the expected
   version in `test/library_api.c`; `tools/check_version.py` enforces this.
   Regenerate with `make`.
2. Change `JB_API_VERSION` and record a new `test/fixtures/abi-N.json`
   (`test/abi_contract.py --write`) only for an ABI change.
3. Run the checks above plus the model-backed release gate
   (`tools/release_model_check.sh`, the `Model-backed release gate` workflow)
   on reference hardware.
4. Tag `vVERSION`, build the packages from the tag, and attach the archives,
   their `.sha256` files and the release-gate evidence to the GitHub release.

Results from older revisions or other hardware do not qualify a new release.
