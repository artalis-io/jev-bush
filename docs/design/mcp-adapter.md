# `jb-mcp`: decisions for coding agents over MCP

Status: agreed design (13 December 2026), being implemented as milestone 23.

`jb-mcp` lets Claude Code, Codex and Pi ask a running `jb-serve` structured
questions about text, through MCP over stdio. The calling harness chooses the
text and the questions and decides what to do with the answers. `jb-mcp` is a
small C program in `apps/mcp/`, built beside `jb-serve` on the same pinned
Keel, with Jev Bush's own JSON tokenizer. It never loads a model: it forwards
each call to `jb-serve` over HTTP.

```text
Claude Code / Codex / Pi
          │ MCP: JSON-RPC 2.0 over stdio
          ▼
       jb-mcp                (C, apps/mcp/, one event loop)
          │ HTTP/1.1: POST /v1/decisions, POST /v1/systemone, GET /v1/models
          ▼
       jb-serve              (loopback)
```

The tool contract, configuration rules, bounds and error discipline follow
Inkleberry Finn's [Ask Inkleberry](https://github.com/artalis-io/inkleberry/blob/main/docs/design/ask-inkleberry.md)
(inkleberry#157). The implementation differs: Ask Inkleberry is Python on the
MCP SDK, `jb-mcp` implements the protocol subset it needs in C. Jev Bush also
differs from Inkleberry in what it serves: it reads decisions and does not
generate text.

## Why a coding agent would use it

A harness model can already judge text itself. Jev Bush adds calibrated,
reproducible answers: probabilities per answer, the same answer for the same
request (strict scalar, NEON, exact AVX-512 and strict CUDA are bit-identical),
and the cost of one forward pass rather than a generation. Typical uses: triage
or route tickets, log lines or review comments with a fixed rubric; score a
change against a checklist; get an independent second opinion with a
confidence the harness can threshold.

## Why C, and not an in-process model

- MCP over stdio is newline-delimited JSON-RPC 2.0. `jb-mcp` needs
  `initialize`, `notifications/initialized`, `ping`, `tools/list`,
  `tools/call` and `notifications/cancelled`; everything else is answered
  "method not found". That is a few hundred lines of C.
- Keel already provides an HTTP/1.1 client with an event-loop API, and
  `jb-serve` already pins it. JSON uses the library's tokenizer (below), not
  yyjson: Keel does not depend on yyjson, and `jb-mcp` should not either. No
  new dependency, no Python runtime on the client machine, and the code falls
  under the project rules (checked arithmetic, sanitizers, the C audit).
- The cost is that `jb-mcp` tracks MCP protocol revisions itself instead of
  through an SDK. Its tests use the official MCP Python client as an
  independent oracle for that.
- `jb-mcp` does not load a checkpoint itself. Every harness session would load
  its own copy of the weights and wait about 50 s to start. Several sessions
  share one `jb-serve` instead.

## Tool contract

Three tools, named for the service, with the model as an argument:

| Tool | Upstream | Input |
| --- | --- | --- |
| `decide_with_jev_bush` | `POST /v1/decisions` | `input` (string) and an ordered list of `predicate`, `choice` and `score` questions |
| `system_one_with_jev_bush` | `POST /v1/systemone` | `state` (string) and a `questions` object of `noul`, `choice` and `score` questions with `criteria` |
| `list_jev_bush_models` | none | none |

`decide_with_jev_bush` is the one an agent should reach for; its description
says so. `system_one_with_jev_bush` is for callers that already hold OpenJev
System One requests, such as the repository's examples and evaluation rows.

Example `decide_with_jev_bush` arguments:

```json
{
  "input": "I was charged twice this month and need the duplicate reversed before Friday.",
  "questions": [
    {"name": "is_billing", "type": "predicate", "instructions": "This is a billing issue."},
    {"name": "route", "type": "choice", "instructions": "Choose the owning team.",
     "choices": [{"value": "billing", "description": "Charges and refunds."},
                 {"value": "technical", "description": "Product failures."}]},
    {"name": "urgency", "type": "score", "instructions": "How urgent is it?",
     "levels": [{"label": "routine", "description": "No deadline."},
                {"label": "immediate", "description": "Harm without action."}]}
  ],
  "model": "local",
  "samples": 1,
  "timeout_ms": 30000
}
```

Both decision tools take optional `model` (a configured alias; default the
configured default), `samples` (1 up to the operator's `max_samples`) and
`timeout_ms` (up to `max_timeout_ms`). Each tool's `inputSchema` describes the
question shapes so the harness model can write them. `steps`, `think` and
`images` are not offered: the server refuses anything but their defaults.

Before dispatch `jb-mcp` checks only what it owns: unknown top-level fields,
the alias, `samples`, `timeout_ms`, the number of questions against
`max_questions` and the size of the body it would forward against
`max_request_bytes`. Question validation stays in `jb-serve`, which already
matches OpenJev; its 400 and 422 messages come back to the caller as
`rejected`. `jb-mcp` adds `model` (the
alias's `upstream_model`) and the remaining fields to the body it forwards.

The result is MCP text content (the JSON below, for clients that ignore
structured output) plus `structuredContent`:

```json
{"model": "local", "served_model": "diffusiongemma-26b",
 "answers": "<the route's answers, unchanged>",
 "usage": "<the route's usage block, unchanged>",
 "elapsed_ms": 1420, "attempts": 1, "request_id": "…"}
```

`answers` and `usage` are the server's, unchanged: a list in question order
for `/v1/decisions`, an object keyed by question for `/v1/systemone`.
`request_id` is the server's `X-Request-ID`, so an operator can find the
decision in the server's log.

Errors are tool results with `isError: true` and
`{"code", "message"}`:

| Code | When |
| --- | --- |
| `invalid_arguments` | Unknown field, wrong type, a bound exceeded |
| `unknown_model` | Alias not configured |
| `rejected` | The server's 400 or 422; its message, without the echoed input |
| `unauthorized` | 401 or 403 |
| `busy` | 529 after retries, or `jb-mcp`'s own in-flight limit |
| `unavailable` | Connection refused or reset, or 503 after retries |
| `timeout` | The call's `timeout_ms`, or a 504 |
| `protocol` | An unexpected status, a malformed body or an oversized response |

Malformed JSON-RPC (bad JSON, unknown method, a request without `id`) gets the
JSON-RPC error codes. Response bodies and headers other than the message and
request ID are never returned.

## Retries

The [operations guide](../serving-operations.md#overload-and-retries) tells
clients to retry, and `examples/http/client.py` does: a decision has no side
effects. `jb-mcp` follows the same policy, unlike Ask Inkleberry, which never
retries a generation:

- It retries 529, 503 and a connection failure before any response.
- It waits at least `Retry-After`, with full-jitter exponential backoff
  above it, capped at 30 s.
- All retries fit within the call's `timeout_ms`.
- It never retries a 4xx or a 504.
- It never switches to another alias or endpoint.

## Concurrency, cancellation and deadlines

One thread runs one Keel event loop. It watches stdin, the timers and up to
`max_inflight` asynchronous Keel HTTP clients. MCP allows several
`tools/call` requests in flight, so answers can come back out of order,
matched by JSON-RPC `id`. Calls beyond `max_inflight` or a route's
`concurrency` get `busy` at once; they are not queued.

`jb-serve` needs no streaming for cancellation: closing the connection
cancels the decision, queued or running, within one transformer layer. On
`notifications/cancelled`, the call's deadline or stdin EOF, `jb-mcp` cancels
the Keel client and closes the connection. It sends no result for a
cancelled request, as MCP recommends, and drops a late answer. On stdin EOF it
cancels everything and exits 0. The server's own `JB_SERVE_DEADLINE_MS` still
applies, and `max_timeout_ms` should be below it.

stdout carries only JSON-RPC messages. stderr gets one line per start, stop
and configuration error, never request text, answers or keys.

## Configuration and trust

```sh
jb-mcp --config /etc/jev-bush/mcp.json
jb-mcp --check-config --config /etc/jev-bush/mcp.json   # exit 0 or 2, as jb-serve
```

The configuration file is JSON, read with the same tokenizer; unknown keys
are refused (Ask Inkleberry uses TOML, which would need a parser):

```json
{
  "default_model": "local",
  "max_request_bytes": 65536,
  "max_questions": 32,
  "max_samples": 1,
  "max_timeout_ms": 60000,
  "max_inflight": 4,
  "models": {
    "local": {"endpoint": "core", "upstream_model": "jev-latest",
              "description": "Jev Bush on this machine."}
  },
  "endpoints": {
    "core": {"base_url": "http://127.0.0.1:8080", "api_key_env": "JB_API_KEY",
             "concurrency": 2}
  }
}
```

- The operator owns endpoints and credentials. Tool arguments cannot carry a
  URL, header, path or key, so a call cannot send text or a token elsewhere.
- **Loopback only in 0.1.** `base_url` must be `http://` to a
  literal loopback IP, which is where `jb-serve` listens. A remote server is
  reached through an SSH tunnel or a local proxy. Keel's TLS is a plug-in
  interface and the repository has no TLS backend; HTTPS would add OpenSSL as
  a dependency, which is a separate decision.
- No redirects and no proxy environment variables.
- The key is read from the named environment variable at start, kept in
  memory, sent only as `Authorization: Bearer` and never printed. Anonymous
  access needs `"allow_anonymous": true` and no `api_key_env`.
- `upstream_model` must be a name `jb-serve` accepts. `list_jev_bush_models`
  lists the configured aliases without contacting the server, so they stay
  listed during an outage.
- Defaults leave room under the server's limits: a 1 MiB body, 256
  questions, `samples` up to 32.

Data in a call goes to the configured server and also stays in the harness
transcript.

## JSON

`src/core/json.c` is the library's tokenizer: a flat token list with
positions, a depth limit and a duplicate-key check. Its errors go through
`die()` and the library's error frames, and it allocates through the
library's tracked allocator, so it cannot run inside a long-lived event loop
as it is. It is split in two:

- **`src/core/json_scan.c`** (new) holds the tokenizer, the duplicate-key check
  and string decoding. It returns an error code and a message instead of
  calling `die()`, allocates through a callback, and uses nothing but the C
  library. With an option set it also decodes every string while scanning, so
  invalid escapes, unpaired surrogates and invalid UTF-8 are refused up front.
- **`src/core/json.c`** keeps `json_tokens`, `jt_eq`, `jt_obj_get`,
  `jt_string_copy` and the rest with the same signatures. They call the
  scanner with the library allocator and pass its message to `die()`, so the
  library's messages, the order in which it finds errors and its answers do
  not change. The library does not use the up-front string option.

`jb-mcp` links the scanner object from the modular build. It does not link
`libjb`. The amalgamation still contains both files, so `dist/jb.c` changes
but stays one translation unit.

`jb-mcp` writes JSON with a small growable-buffer writer in `apps/mcp/`.
It escapes strings and emits numbers, and copies already-checked spans of
the server's response, such as `answers` and `usage`, byte for byte. It
never re-encodes them.

## Layout and build

```text
apps/mcp/
  README.md              setup for Claude Code, Codex and Pi; validation record
  mcp.h                  the server and call state shared by the files below
  mcp.c                  main, event loop, stdin framing, JSON-RPC, tools
  mcp_config.{c,h}       configuration loading and checks
  mcp_json.{c,h}         reading through the scanner; the writer
  mcp_upstream.c         HTTP calls, retries, cancellation
deploy/mcp.example.json
test/mcp.py              protocol, fake-host and failure tests
```

- `make jb-mcp` builds it like `jb-serve` (C11, POSIX), linking the
  `libkeel.a` that `mk/serving.mk` already builds and the JSON scanner object
  ([JSON](#json)). It does not link `libjb` or yyjson.
- `make install-serving` installs `jb-mcp` and the example configuration
  beside `jb-serve`. `make install` does not, and the binary packages stay as
  they are; the source package carries `apps/mcp/`.
- `make mcp-check` runs `test/mcp.py` and is part of `make check`. The
  sanitizer builds cover `jb-mcp` as they cover `jb-serve`.
- `jb-mcp --version` reports the Jev Bush version; it ships with the next
  Jev Bush release.
- MCP protocol revision `2025-11-25`; `initialize` also accepts `2025-06-18`
  and `2025-03-26` and answers with the client's revision when supported.

## Acceptance

1. **Protocol, in `make check`.** `test/mcp.py` runs `jb-mcp` over pipes and
   sends raw frames: initialize and version negotiation, unknown methods,
   malformed JSON, notifications, concurrent calls answered out of order,
   cancellation, stdin EOF. It repeats discovery and one call with the
   official MCP Python client when the `mcp` package is installed, and skips
   that part otherwise.
2. **Fake host, in `make check`.** Against `.build/serving/serving-http-host`,
   the CPU provider double that `make http-examples-check` uses, plus a small
   Python HTTP fake for responses the double cannot give:
   - discovery and default or explicit model;
   - both routes, and bounds;
   - 400 and 422 passed through, and 401 or 403;
   - 529 and 503 retried within the budget, and 504 not retried;
   - cancellation closing the connection (`jb_http_responses_aborted_total`
     +1);
   - redirect refusal, and two routes with no fallback between them;
   - nothing but frames on stdout, and no request text or key on stderr.
3. **Clients, by hand.** Register `jb-mcp` with temporary configuration in
   Claude Code, Codex and Pi against the fake host. Each discovers the tools
   and makes one call. The README records versions and pass, fail or skip.
4. **Real `jb-serve` on `core` (CPU).** One strict call per route equal to
   `jb decide` on the same request, a cancellation, the deadline, and the
   next call recovering. Passed 13 December 2026
   ([receipt](../validation/mcp-live-2026-12-13.json)).

## Not in 0.1

The following are out of scope for 0.1:
- HTTPS and remote endpoints without a tunnel;
- batching many inputs in one call;
- images;
- starting `jb-serve` automatically;
- MCP sampling, roots, elicitation, resources and prompts;
- the Streamable HTTP transport;
- limits shared across `jb-mcp` processes (the server's admission is the
  shared limit).

## Decisions

| # | Question | Decision |
| --- | --- | --- |
| 1 | Language | C in `apps/mcp/`, on the pinned Keel (agreed) |
| 2 | Input shapes | Both: `/v1/decisions` and `/v1/systemone`, as two tools (agreed) |
| 3 | Retries | Retry 529, 503 and connection failures within `timeout_ms`; never 4xx or 504 (agreed) |
| 4 | Live qualification | Fake host and client registration; real `jb-serve` on approval (agreed) |
| 5 | Shipping | `make install-serving`, with the next Jev Bush release; not in the binary packages (agreed) |
| 6 | Endpoints | Loopback HTTP only in 0.1; HTTPS needs a TLS backend decision (agreed) |
| 7 | JSON | The library's tokenizer, split into an error-returning scanner, plus a small writer in `apps/mcp/`; no yyjson (agreed) |
| 8 | Tool names | `decide_with_jev_bush`, `system_one_with_jev_bush`, `list_jev_bush_models` (agreed) |
