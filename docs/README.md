# Jev Bush documentation

| Task | Start here |
| --- | --- |
| Build, use the CLI or embed the library | [Project README](../README.md) · [`include/jb.h`](../include/jb.h) · [`examples/library.c`](../examples/library.c) |
| Drive Jev Bush from a serving layer | [Provider ABI](inference-abi.md) · [design](design/provider-abi.md) |
| Run the OpenJev-compatible HTTP server | [Serving](serving.md) · [Operations](serving-operations.md) · [HTTP examples](../examples/http/README.md) |
| Ask `jb-serve` from Claude Code, Codex or Pi (MCP, proposed) | [MCP adapter design](design/mcp-adapter.md) |
| Qualify serving on a checkpoint, see what is released | [Serving qualification](serving-qualification.md) · [Release readiness](release-readiness.md) |
| Understand ownership and layout | [Project structure](project-structure.md) · [Naming](naming.md) · [Agent guide](../AGENTS.md) |
| See what is planned | [Roadmap](roadmap.md) |
| Package, install or release | [Packages and releases](releases.md) · [Embedding archive](embedding.md) · [Runtime archive](runtime-package.md) |
| Audit the C code | [Audits](audits/README.md) |
| Inkleberry parity and serving design | [Inkleberry parity](design/inkleberry-parity.md) · [Shared serving components](design/shared-serving-components.md) |
| CPU performance research | [CPU performance research plan](design/cpu-performance.md) |
| Evaluate against OpenJev | [`eval/`](../eval/README.md) |
| Established results and golden fixture | [`benchmarks/established-results.json`](../benchmarks/established-results.json) · [`benchmarks/golden-fixture.json`](../benchmarks/golden-fixture.json) |
| Licensing and provenance | [LICENSE](../LICENSE) · [NOTICE](../NOTICE) · [Third-party provenance](../THIRD_PARTY.md) |

## Documentation roles

- `docs/` holds current contracts and reproduction instructions.
- `docs/design/` holds proposals and adopted designs.
- `docs/validation/` (from roadmap phase 6) will hold dated, immutable result
  receipts as `NAME-YYYY-MM-DD.{md,json}`. A later fix never rewrites an earlier
  failure receipt.
- `docs/audits/` holds dated audit reports.

Documentation is not executable proof. Claims about numerical equivalence,
quality or speed must point to a reproducible check or a dated record.
