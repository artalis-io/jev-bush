# OpenJev evaluation

Standard-library Python tools that run Jev Bush over the public OpenJev
`LocalLLaMA/typed-decisions` set and score the results. They are optional
assessment tooling, not part of the library, CLI or packages.

| Script | Purpose |
| --- | --- |
| `fetch_openjev.py` | Download the pinned all/test split as evaluator-ready JSONL |
| `run_openjev_eval.py` | Resumable, process-parallel runner over a JSONL file |
| `score_openjev.py` | Accuracy, log loss, Brier, ECE against gold labels |
| `summarize_eval.py` | Timing and throughput summary from prediction JSONL |
| `make_predicate_benchmark.py` | One-state, many-predicate requests from an OpenJev row |

```sh
python3 eval/fetch_openjev.py eval/data/typed-decisions.jsonl

OMP_NUM_THREADS=32 OMP_PROC_BIND=spread OMP_PLACES=cores \
  python3 eval/run_openjev_eval.py ./jb MODEL_DIR eval/data/typed-decisions.jsonl \
  eval/data/predictions.jsonl --jobs 2 --samples 1

python3 eval/score_openjev.py eval/data/typed-decisions.jsonl eval/data/predictions.jsonl
python3 eval/summarize_eval.py eval/data/predictions.jsonl
```

`eval/data/` and JSONL files under `eval/` are ignored by Git. Set worker and
OpenMP thread counts explicitly and avoid oversubscribing cores. Record
published results, with their conditions, in
[`benchmarks/established-results.json`](../benchmarks/established-results.json).
