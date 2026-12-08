# Validation receipts

Dated, machine-readable evidence. Each file names its inputs by hash;
a receipt describes the code it hashes, not later revisions.

## Formal models, 8 December 2026

Local run on macOS arm64 with the pinned TLC 1.7.4 and Lean 4.19.0 (see
[verification](../design/verification.md)). Each receipt lists every TLC
configuration with its expected disposition and distinct states, the Lean
theorems and the rejected missing-row mutant, and the source-map hashes.

| Scope | Passed | TLC configurations |
| --- | --- | --- |
| [admission](formal-admission-2026-12-08.json) | yes | 12 |
| [cancellation](formal-cancellation-2026-12-08.json) | yes | 18 |
| [classification](formal-classification-2026-12-08.json) | yes | 8 |
| [deadlines](formal-deadlines-2026-12-08.json) | yes | 20 |
| [handles](formal-handles-2026-12-08.json) | yes | 16 |
| [http-flow](formal-http-flow-2026-12-08.json) | yes | 18 |
| [logger](formal-logger-2026-12-08.json) | yes | 19 |
| [notification](formal-notification-2026-12-08.json) | yes | 10 |
| [prefix-scope](formal-prefix-scope-2026-12-08.json) | yes | 9 |
| [retirement](formal-retirement-2026-12-08.json) | yes | 6 |
| [ring](formal-ring-2026-12-08.json) | yes | 10 |
| [shutdown](formal-shutdown-2026-12-08.json) | yes | 12 |
| [startup](formal-startup-2026-12-08.json) | yes | 17 |

## Model-backed qualification

Pending: `tools/qualify_http.py`, `tools/qualify_service.py` and
`tools/benchmark_serving.py` receipts are added here after the maintainer runs
them on the reference checkpoint (see [serving qualification](../serving-qualification.md)).
