# Serving lifecycle core

Copied from inkleberry 23eecb5 src/serving/AGENTS.md; shared-component candidate.

This component is separate from inference and evaluation. Consume the public
`jb_infer.h` provider table only; never include model, engine, decision or
private library headers, and never call `jb_session_*`/`jb_model_*` directly.
Keep HTTP, JSON, Keel and thread creation outside this core. The implementation
is POSIX C11 with a private pthread handle-lifetime mutex; do not advertise
Windows serving support.

Loop operations are serialized by the caller. One caller-owned worker drives
bind/step/unbind. Only cancellation enters the provider from the loop, guarded
against request close. Owned input envelopes transfer only after admission;
callbacks/spans never become borrowed output storage. All allocations use the
injected allocator and output storage is preallocated before dispatch.

A decision emits exactly one result event. A request error is the client's
only while the session stays ready; anything else is a provider fault that
disables the worker until the process is restarted.

Run `make serving-check`, then `make serving-sanitize` and
`make serving-thread-sanitize`. Barrier-controlled fake-provider tests are
lifecycle evidence, not model or numerical qualification. Never change
inference code, numerical defaults or goldens here. Record every divergence
from Inkleberry in `docs/design/shared-serving-components.md`.
