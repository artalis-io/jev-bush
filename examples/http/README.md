# HTTP examples

Runnable clients for [`jb-serve`](../../docs/serving.md). Each one reads the
base URL and a bearer key file, sends the ticket from
[`examples/request.json`](../request.json), and prints the answer.

| File | What it shows | Needs |
| --- | --- | --- |
| `curl.sh` | `GET /health/ready`, `POST /v1/systemone`, `POST /v1/decisions` | `sh`, `curl` 7.76 or later |
| `client.py` | A client that retries 529 and 503, honouring `Retry-After`, with backoff, jitter and a time budget | Python 3.8+ standard library |
| `openai_decisions.py` | `POST /v1/decisions` through the OpenAI Python SDK's generic `client.post` | `openai` (prints `skipped: openai not installed` and exits 0 without it) |
| `systemone.json` | `examples/request.json` with `"model": "jev-latest"` | |
| `decisions.json` | The same ticket as an OpenAI Decisions request | |

## Run

```sh
export JB_BASE_URL=http://127.0.0.1:8080
export JB_API_KEY_FILE=$HOME/.config/jev-bush/w0.key   # the key on its first line

examples/http/curl.sh
examples/http/client.py examples/http/systemone.json
examples/http/client.py --route decisions --budget 120 examples/http/decisions.json
examples/http/openai_decisions.py
```

`curl.sh` also takes them as arguments: `curl.sh BASE_URL KEY_FILE`. It passes
the key to curl on standard input, so it does not appear in the process list.

Exit status: 0 answered; 1 refused, failed or out of time (`client.py`,
`openai_decisions.py`); curl's own status for `curl.sh` (22 for an HTTP
error); 2 usage.

## Retries

`client.py`'s `decide()` is the policy the
[operations guide](../../docs/serving-operations.md#overload-and-retries)
recommends:

- retry 529 (full queue, `Retry-After: 1`), 503 (draining or engine unavailable,
  `Retry-After: 2`) and connection failures before a response;
- wait `max(Retry-After, uniform(0, min(30, 0.5 × 2^(attempt-1))))` seconds;
- never start a wait that would overrun the total budget (default 300 s);
- return every other status at once, including 504 and the other 4xx.

The OpenAI SDK has its own policy: it retries 408, 409, 429 and every 5xx
(including 504 and 529) `max_retries` times (default 2), and honours
`Retry-After`. `openai_decisions.py --max-retries N` sets it.

## Checked

`make http-examples-check` (part of `make serving-check` and `make check`)
runs all three against the CPU fake host, `.build/serving/serving-http-host`.
It checks both routes, that `client.py` retries a 529 after at least the
`Retry-After` second and then succeeds, that it gives up on 503 within its
budget, and that it does not retry 401 or 422. Without curl that case is
skipped; without `openai` the check runs the skip path.
`JB_EXAMPLES_OPENAI_PYTHON=/path/to/python` names an interpreter with `openai`
to check the SDK path too. The fake answers fixed probabilities; it checks the
protocol, not the model.
