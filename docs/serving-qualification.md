# Serving qualification

`make check` tests `jb-serve` against a CPU provider double (a fake): lifecycle,
protocol and OpenJev compatibility, but no model. This page covers the
qualification you run yourself on a real checkpoint, the tools that run it,
what each one proves and how its receipts are committed. It implements step 5
of the [verification design](design/verification.md). The
[release readiness matrix](release-readiness.md) records which claims have a
receipt.

None of these targets is in `make check` or CI, and none touches an existing
endpoint. Each tool starts its own servers in a process group it owns
(`tools/process_tree.py`), talks only to the ports those servers report, uses a
new random key for each run and stops everything it started when it finishes,
fails or is interrupted. Runs are seeded and can be replayed with the same
`--seed`.

| Target | Tool | Needs |
| --- | --- | --- |
| `make qualify-http MODEL=… THREADS=N` | `tools/qualify_http.py` | Checkpoint; `jb`, `jb-serve` |
| `make qualify-http-dry-run` | `tools/qualify_http.py --dry-run` | Nothing; uses `.build/serving/serving-http-host` |
| `make qualify-service MODEL=… THREADS=N QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host` | `tools/qualify_service.py` | Linux, a user systemd manager, checkpoint |
| `make benchmark-serving MODEL=… THREADS=N [PROCESSES=P] [CLIENTS=1,2,4]` | `tools/benchmark_serving.py` | Checkpoint; `jb-serve` |

`QUALIFY_ARGS='…'` passes further options to the tool, for example
`QUALIFY_ARGS='--seed 7 --clients 8'`. Run a tool with `--help` for every option.

## HTTP qualification

```sh
make qualify-http MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=32
```

The tool hashes `tokenizer.json` and every shard. It records whether they are
the checkpoint pinned in `benchmarks/golden-fixture.json`. Pass
`--tokenizer-sha256` and `--weights-sha256` to require specific digests.
It then:

1. Runs `jb MODEL decide FILE` on every request first, so the CLI and the
   server never hold the model at the same time. Both run with the same
   `OMP_NUM_THREADS`, `OMP_PLACES` and `OMP_PROC_BIND` (`--threads`,
   `--omp-places`, `--omp-proc-bind`).
2. Starts `jb-serve MODEL 0` in development mode. The kernel picks a free
   loopback port and the tool reads it from the `{"port":N}` line. The digests
   are passed as `JB_TOKENIZER_SHA256` and `JB_WEIGHTS_SHA256`, and the key as
   `JB_API_KEY`.
3. Runs the actions below and records each one as passed, failed or skipped.
   A failed action does not stop the later ones.

| Action | Checks |
| --- | --- |
| `cli_reference` | `jb decide` answers every request and refuses the over-context request |
| `health_and_metrics_before` | `/health`, `/health/live`, `/health/ready`, `/v1/models`; a fresh server is ready and has admitted nothing |
| `collected_systemone` | **Every answer equals `jb decide` on the same request bytes.** The CLI result is rendered in OpenJev's shape: `noul` keeps `noul`, `choice` keeps `choice`, `probabilities` and `confidence`, `score` also keeps `legend`, and usage is `input_tokens` with `output_tokens: 0`. Both sides are rendered as compact JSON with key order kept, and the strings must be equal. Probabilities are compared as exact JSON numbers. A repeated request must give the same answer |
| `collected_decisions` | `/v1/decisions` equals `/v1/systemone` on the System One request the route builds (`translate()` mirrors `openjev.c`), and equals `jb decide` on that request |
| `concurrent_clients` | N clients (`--clients`) send the whole set N times in a shuffled order; every answer equals the sequential one |
| `reject_library_400` | A prompt longer than the 4,096-token context gets 400 with the library's message. It is counted as `rejected` and the server stays ready |
| `unauthorized_403_401` | A missing key gets 403 and a wrong key gets 401, on a decision route and on `/metrics`. Both are counted and nothing is admitted |
| `disconnect_before_headers` | A client that resets while its decision runs cancels it (`cancelled` +1); the next request gets the same answer as before |
| `queued_disconnect` | A queued request whose client resets is cancelled once. The running decision ahead of it still answers 200 |
| `metrics_after` | Admitted equals retired, the outcome totals add up to retired, and nothing is left queued, active or retained. Deltas from the first snapshot are recorded |
| `sigterm_drain` | SIGTERM while a decision runs: the client gets a complete HTTP answer (200, or 503 if cancelled by the shutdown) and the server exits 0 |
| `deadline_504` | A second instance, in service mode (`--serve`, key from a 0600 file, `JB_SERVE_DEADLINE_MS=--deadline-ms`, default 50): a long decision gets 504 `api_error`, is counted as `deadline`, and the server stays healthy and exits 0 |

The request set is `examples/request.json` and `--generated` (default 12)
seeded requests: `noul`, `choice` and `score` questions, alone and mixed, with
`samples` 1, 2 and 4. Each body is written to a file and passed to `jb decide`
as exactly the bytes that are posted, so noise seeds, which hash the request
as sent, agree. The long request used for disconnects, drain and the deadline
is about 1,800 tokens with `samples: 8`.

At the end the tool checks that `jb`, `jb-serve` and the model files have not
changed during the run.

### Dry run

```sh
make qualify-http-dry-run
```

This runs every action except `cli_reference` against the fake
(`.build/serving/serving-http-host`, which `make` builds). The fake's
`__slow__`, `__reject__` states stand in for long and over-context requests.
It proves only that the tool and the lifecycle actions work. The fake is not
the model, so CLI equality is **not** checked, and the receipt lists
`cli_reference` as skipped with that reason. It takes about two seconds and
writes `.build/qualification/http-qualification-dry-run.{json,md}`.

### What HTTP qualification does not prove

- Model quality, or agreement with OpenJev's PyTorch reference. That is
  `eval/` and the golden fixture.
- Answers on other thread counts, kernels or hosts. Strict scalar results are
  canonical, but the receipt covers only the recorded build and placement.
- `/v1/decisions` with non-ASCII text or boolean choice values: the
  translation is mirrored for string values only.
- Throughput (see the benchmark), long-running stability, memory growth or the
  prefix cache (`JB_SERVE_PREFIX_CACHE`, which needs service mode).
- Anything about a network beyond loopback.

## Service qualification (manual)

Decision ([verification design §7](design/verification.md#7-decisions)): this
is a documented procedure that the maintainer runs on a Linux host with a user
systemd session. The receipt is committed afterwards.

Prerequisites: Linux, `systemctl --user` working in the session (log in
normally, or `loginctl enable-linger $USER`), `systemd-run`, `flock`,
`sha256sum`, `realpath` and `curl`, the checkpoint, and a built tree. Run as
the user that will own the service, never as root.

```sh
make qualify-service MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=32 \
     QUALIFY_SERVICE_CONFIRM=yes-i-own-this-host
```

The tool refuses to run without `--yes-i-own-this-host` (which the variable
passes), on anything but Linux, as root, without a user manager, or if any path
or unit of its new instance already exists. The steps:

1. Choose a new instance `qual-<10 hex digits>` and a free loopback port.
2. Build a staged install with
   `make install-serving DESTDIR=<scratch> PREFIX=/release`, or use `--stage DIR`
   for an extracted release that has `bin/jb-serve` and `share/jev-bush/`.
   Copy it twice, into
   `~/.local/share/jev-bush/<instance>/releases/{a,b}`. Each copy gets its own
   `RELEASE` marker and a `SHA256SUMS`, and the trusted digest of that file is
   kept.
3. Write `$XDG_CONFIG_HOME/jev-bush/<instance>.env` (`JB_SERVE_MODEL`, the
   digests, `JB_SERVE_PORT`, `OMP_*`) and the 0600 key file `<instance>.key`.
   Install the unit as the instance-specific file
   `$XDG_CONFIG_HOME/systemd/user/jev-bush@<instance>.service`, copied from the
   release, so the shared `jev-bush@.service` template is never touched.
   `daemon-reload`.
4. Start an independent `systemd-run --on-active=60min` timer that stops the
   instance if the controller dies.
5. Run `jb-serve --check-config` under `systemd-run`, with the environment file
   and the credential, and require `{"status":"valid"}` on the chosen port.
6. Activate release `a` with `share/jev-bush/activate.sh`, then check
   that the unit is active, its main PID runs `releases/a/bin/jb-serve`,
   `STATUS=Serving 127.0.0.1:<port>`, `/health/ready` and `/health` answer,
   and one System One decision (`examples/request.json`) answers 200.
7. SIGKILL the main PID. `Restart=on-failure` must start a new PID with
   `NRestarts >= 1`, it must be ready again, and the decision must be identical.
8. Activate release `b`, which must be ready with the identical decision. Then
   activate `a` again (rollback): `current` must point at `a` and the decision
   must still be identical.
9. Stop the unit and check that no worker remains.
10. Always, even after a failure: stop the unit and the timer, remove the unit
    file, environment, key and instance directory, `daemon-reload` and
    `reset-failed`. If the worker cannot be stopped, the files are left for
    inspection and the timer stays armed. The receipt says so.

Not exercised: host reboot and start at boot, the optional `hardening.conf`
drop-in, watchdog expiry, a release that fails to start, and a bad checksum.

## Benchmark

```sh
make benchmark-serving MODEL=/models/DiffusionGemma-26B-A4B-IT-NVFP4 THREADS=16 PROCESSES=2 CLIENTS=1,2,4
```

The tool starts one `jb-serve` and runs `--requests` decisions (default 32,
after `--warmup` 4) at each concurrency level in `CLIENTS`. With `PROCESSES` >
1 it then starts that many servers, each on its own kernel-assigned port with
`OMP_NUM_THREADS=THREADS` and `OMP_PLACES={first}:THREADS:1`. Process *i*
starts at CPU `--first-cpu + i × --cpu-stride` (the stride defaults to
`THREADS`), so the ranges do not overlap. It drives all the servers together.
The receipt records throughput and p50/p95/p99 latency (client wall clock), the
server's `Server-Timing` model time, and the placement of each process.

Every request must answer 200 and every repetition must give the same answer.
Otherwise the run fails, and the timings are kept but not claimed. There is no
`--port` option. A server runs one decision at a time, so more clients than
processes measure queueing. Each process loads the model, so check the memory
before raising `PROCESSES`. `--dry-run` measures the fake and only exercises
the tool. A benchmark receipt is optional for v0.4.0.

## Receipts

Every tool writes `NAME.json` (complete, machine-readable) and `NAME.md`
(summary) to `.build/qualification/` by default, or to `--report PATH.json`.
Nothing is written into `docs/` automatically, and an existing receipt is never
overwritten.

| Recorded | HTTP | Service | Benchmark |
| --- | --- | --- | --- |
| Checkpoint and tokenizer digests, golden-fixture match | Yes | Yes | Yes |
| Git revision and dirty state, `VERSION`, compiler, binary SHA-256 | Yes (`jb-serve --version`, `jb` usage and `--selftest`) | Yes | Yes |
| CPU model, logical CPUs, OS | Yes | Yes | Yes |
| Thread placement | Yes | Yes | Per process |
| Each check, its result, timings, executed versus skipped | Yes | Per step | Per level |
| Request digests and seed | Yes | Probe digest | Yes |

The JSON never contains the key. Request bodies are synthetic. Server stderr
logs, which never carry payloads, stay in a scratch directory that is removed
at the end.

### Committing a receipt

1. Run from a clean tree on the commit being qualified. The receipt records the
   revision and says when the tree was modified.
2. Copy both files to `docs/validation/`, named by what was run and the date:
   `http-qualification-YYYY-MM-DD.{json,md}`,
   `service-qualification-YYYY-MM-DD.{json,md}`,
   `serving-benchmark-YYYY-MM-DD.{json,md}`. Add a suffix such as `-epyc` when
   there are several on the same day.
3. Edit the Markdown only to add context: the host, why it was run, and a link
   to the JSON. Never edit results. A failed run is committed too, and a later
   fix gets a new receipt; earlier receipts are never rewritten.
4. Add the files to `config/package.json` (`source_files`), and update the
   matching row of [release readiness](release-readiness.md) with the link and
   status.
5. Do not commit raw logs, model files or anything with a credential.
