# Audits

Dated audit reports live here as `YYYY-MM-DD-<kind>.md`, with an optional JSON
companion. A report records the revision and scope it examined; later fixes
are noted in follow-ups and never rewrite the original findings.

Run `/axis-audit` for the [architecture axes](../../.claude/skills/axis-audit/SKILL.md)
(adapted from Keel by way of Inkleberry). Run `/c-audit` in Claude Code to follow the repository's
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

## Reports

| Date | Kind | Revision | Summary |
| --- | --- | --- | --- |
| 13 December 2026 | [Axis audit](2026-12-13-axis-audit.md) | `5bdf638` | 1 medium (completion-backend outcomes, AX1), 3 low; no runtime changes |
| 13 December 2026 | [C audit](2026-12-13-c-audit.md) | `4f333a0` | 2 high, 4 medium, 13 low; no runtime changes |
