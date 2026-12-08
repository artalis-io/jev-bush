# HTTP serving protocol/coordinator

Copied from inkleberry 23eecb5 src/serving/http/AGENTS.md; shared-component candidate.

Consume the public lifecycle and generic transport interfaces only. No Keel
headers, symbols, async objects, sockets or loop types. The network table is
injected by the composition root. JSON belongs here, not in inference or the
lifecycle core. Use the independently pinned parser with bounded storage.

`server.c` is the generic skeleton shared with Inkleberry (auth, health,
metrics, observations, admission, pump, shutdown). `openjev.c` is Jev Bush's
protocol: OpenJev's `/v1/systemone` and `/v1/decisions` request validation and
response rendering. Keep product-specific shapes in `openjev.c`.

Copy all admitted input; response data and native ownership retire
independently. Do not commit success headers before the result is rendered.
Replaying a failed write is forbidden. Compatibility is defined by the recorded
OpenJev cases in `test/fixtures/openjev/`; `test/serving_http.py` replays them.
