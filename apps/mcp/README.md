# jb-mcp

An MCP server over stdio that lets Claude Code, Codex and Pi ask a running
`jb-serve` structured questions about text. It forwards each tool call to
`jb-serve` over HTTP on loopback and returns the answers. It never loads a
model; several harness sessions share one `jb-serve`. See
[the design](../../docs/design/mcp-adapter.md).

`jb-mcp` is C on the pinned Keel and the library's JSON scanner
(`src/core/json_scan.c`). It does not link `libjb`, yyjson or an MCP SDK.

## Tools

| Tool | Sends | Use |
| --- | --- | --- |
| `decide_with_jev_bush` | `POST /v1/decisions` | `input` text and an ordered list of `predicate`, `choice` and `score` questions. The one to use |
| `system_one_with_jev_bush` | `POST /v1/systemone` | An OpenJev System One request: `state` and a `questions` object |
| `list_jev_bush_models` | nothing | The configured model aliases and the default |

Both decision tools also take `model` (an alias), `samples` and `timeout_ms`.
Results carry the server's `answers` and `usage` unchanged, the alias and
served model, `elapsed_ms`, `attempts` and the server's `request_id`. Errors
are tool results with `isError` and a `code`: `invalid_arguments`,
`unknown_model`, `rejected` (the server's 400 or 422 message), `unauthorized`,
`busy`, `unavailable`, `timeout` or `protocol`.

`jb-mcp` retries 529, 503 and connection failures within the call's
`timeout_ms`, waiting at least `Retry-After`. It never retries a 4xx or 504,
and never switches model or endpoint. A cancelled call, a passed deadline or
closing stdin closes the connection, which cancels the decision in `jb-serve`.

## Build and configure

```sh
make jb-mcp                        # or make install-serving, beside jb-serve
cp deploy/mcp.example.json ~/.config/jev-bush/mcp.json
jb-mcp --check-config --config ~/.config/jev-bush/mcp.json
```

The configuration is JSON; unknown settings are refused:

| Setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `default_model` | required | an alias | Used when a call names no model |
| `max_request_bytes` | 65536 | 1–1048576 | Largest body forwarded to `jb-serve` |
| `max_questions` | 32 | 1–256 | Questions per call |
| `max_samples` | 1 | 1–32 | Highest `samples` a call may ask for |
| `max_timeout_ms` | 60000 | 1–600000 | Longest `timeout_ms`, and the default; keep it below `JB_SERVE_DEADLINE_MS` |
| `max_inflight` | 4 | 1–64 | Calls in flight in this process; more get `busy` at once |
| `models.<alias>` | | 1–32 aliases | `endpoint`, `upstream_model` (a name `jb-serve` accepts, such as `jev-latest`) and an optional `description` |
| `endpoints.<name>` | | 1–32 endpoints | `base_url`, `api_key_env` or `allow_anonymous`, and `concurrency` (default 2) |

`base_url` must be `http://` to a literal loopback IP with a port, such as
`http://127.0.0.1:8080` or `http://[::1]:8080`: `jb-serve` listens only on
loopback. Reach a remote `jb-serve` through an SSH tunnel. `api_key_env` names
the environment variable that holds `jb-serve`'s key; `jb-mcp` reads it at
start, sends it only as `Authorization: Bearer` and never prints it. Use
`"allow_anonymous": true` instead only for a development `jb-serve` without
`JB_API_KEY`.

Tool arguments cannot name a URL, header or key, so a call cannot send text
or the key anywhere else. The text and questions in a call go to the
configured `jb-serve` and stay in the harness's own transcript.

## Register it

Use absolute paths, and start the harness from a shell where the key variable
is exported, so it stays out of client configuration:

```sh
MCP=/usr/local/bin/jb-mcp
CONFIG=$HOME/.config/jev-bush/mcp.json
claude mcp add --transport stdio jev-bush -- "$MCP" --config "$CONFIG"
codex mcp add jev-bush -- "$MCP" --config "$CONFIG"
pi mcp add jev-bush -- "$MCP" --config "$CONFIG"
```

- **Claude Code** starts the server with its own environment.
- **Codex** forwards only the variables listed in `env_vars` under
  `[mcp_servers.jev-bush]`, so add the key variable there.
- **Pi** needs a release with built-in MCP. Set the server's exposure to
  `direct` with `/mcp` if the model should see the tools on every request.

Set the client's tool timeout above `max_timeout_ms`, so `jb-mcp` can return
its own `timeout` error.

Then ask, for example: "Use decide_with_jev_bush to decide whether each of
these tickets is a billing issue and how urgent it is."

## Test

```sh
make mcp-check     # test/mcp.py: protocol, configuration, fake host, scripted HTTP fake
JB_MCP_SDK_PYTHON=/path/to/python-with-mcp make mcp-check   # also the official SDK client
```

No model is needed. `make check` and the sanitizer builds include it.

### Validation record

13 December 2026, macOS (Apple clang), `jb-mcp` 0.6.0 plus this change, no
model:

- **`make mcp-check`:** 26 tests passed, also under ASan/UBSan
  (`make serving-sanitize`) and TSan (`make serving-thread-sanitize`).
- **Official SDK:** the test client was the official MCP Python SDK 1.30.0.
  Initialization, discovery of the three tools and a decision call passed.
- **Claude Code 2.1.332**, with per-run configuration (`--mcp-config
  --strict-mcp-config`) and Sonnet 5.5 as coordinator. It discovered and
  called `decide_with_jev_bush` against the provider double. It returned
  the structured result unchanged.
- **Codex CLI 0.175.0**, with per-run `-c mcp_servers.jev-bush.*` overrides and
  `gpt-6.2-sol`. Its event stream records one `mcp_tool_call` of
  `decide_with_jev_bush` with the double's answer (probability 0.7), and the
  reply `0.7`.
- **Pi:** skipped. The installed Pi 0.73.1 predates built-in MCP.
- **Real `jb-serve` on `core`:** CPU, 32 threads, GCC 13, pinned NVFP4
  checkpoint
  ([receipt](../../docs/validation/mcp-live-2026-12-13.json)).
  - Both tools returned answers equal to `jb decide`.
  - A cancellation and a 1.5 s deadline each cancelled the running decision
    in `jb-serve`.
  - The next call gave the first answer again.
  - `make mcp-check` passed on that Linux host as well.
