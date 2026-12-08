# Audits

Dated audit reports live here as `YYYY-MM-DD-<kind>.md`, with an optional JSON
companion. A report records the revision and scope it examined; later fixes
are noted in follow-ups and never rewrite the original findings.

Run `/c-audit` in Claude Code to follow the repository's
[C audit procedure](../../.claude/skills/c-audit/SKILL.md). It adapts bitnet.c's
checklist (MIT, see `LICENSE.bitnet` beside it) through Inkleberry Finn's
version to Jev Bush's contracts: error frames instead of status-only returns,
OpenMP parallel regions, concurrent CPU sessions, strict bit-identical
numerics and the run-time loaded CUDA backend.

Automated guards that an audit builds on:

| Check | Make target |
| --- | --- |
| Failure paths cross an error frame | `check` (`tools/check_error_boundaries.py`) |
| Nothing in an OpenMP region fails or allocates | `check` (`tools/check_parallel_regions.py`) |
| Public ABI layout and discriminants | `abi-contract-check` |
| Exported symbols and header namespace | `namespace-check` |
| Installed C/C++ consumers, pkg-config, uninstall | `install-check`, `install-contract-check` |
| ELF hardening | `harden-check` (Linux) |
| Parser fuzzing | `fuzz-smoke` |
| Package allowlist and extracted archives | `release-check` |

No audit has been recorded yet.
