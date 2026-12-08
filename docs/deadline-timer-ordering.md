# Request deadline and transport safety-cutoff ordering

<!-- Adapted from inkleberry 23eecb5 docs/deadline-timer-ordering.md; shared-component candidate. -->

The serving core owns the request deadline and keeps the first stop cause. The
network timeout is a safety cutoff, not a second authority that may preempt the
serving budget. Nothing here changes inference, cancellation semantics or the
handling of a result sealed before a late stop.

**Timestamps.** The coordinator records a nanosecond request-head timestamp
`start_ns`. The Keel adapter records it before it samples its own clock
(`sample_ns`), including for requests without a body reader.

**Cutoff.** The adapter's integer-millisecond cutoff is
`floor(sample_ns / 1,000,000) + timeout_ms + 1`
(`src/serving/transports/keel/deadline.h`). Checked `uint64` addition refuses an
unrepresentable cutoff before suspension or admission; zero is invalid.

**Durations.** `jb-serve` gives the coordinator the serving deadline
`deadline_ms` and gives the transport `timeout_ms = deadline_ms + 2000`.

For monotonic, equally paced clocks and `start_ns <= sample_ns`:

```text
start_ns + deadline_ms * 1,000,000
  < (floor(sample_ns / 1,000,000) + deadline_ms + 1) * 1,000,000
  <= (floor(sample_ns / 1,000,000) + timeout_ms + 1) * 1,000,000 - 2,000 * 1,000,000
```

So the transport cutoff never expires before the serving deadline, and it
trails it by at least 2 s.

**Why 2 s.** Inkleberry gives both the same duration, which is enough for its
ordering argument. Jev Bush adds the margin because a decision is one long run
rather than a stream. When the deadline passes mid-run, the core cancels the
decision, and cancellation is checked before every transformer layer. The run
returns, and the coordinator answers 504 before the transport closes the
connection. With equal durations, the connection would close first and the
client would see a reset instead of a 504.

**What this does not guarantee.** The margin is a bound on one layer's
latency plus loop scheduling, not a measurement-backed promise. It is not hard
real-time preemption, and it does not protect against stopped clocks, OS
starvation or a layer that takes longer than 2 s. If the cutoff does fire first,
the outcome is a closed connection, never a fabricated result. The core still
records the deadline as the stop cause and keeps its cleanup obligations.

**Settlement.** Once closure is reported, the coordinator polls the lifecycle
before generic retirement, so an expired deadline still establishes the stop
cause. A genuine client disconnect before expiry remains a cancellation. A
result sealed before a late stop keeps its existing settlement, and delayed
callbacks do not rewrite an established cause.

**Verification.** The `deadlines` formal scope uses the C arithmetic exported
from `deadline.h`, overflow and missing-rounding mutations, the ordering
theorem in Lean, and the TLA+ first-cause and late-success models.
`test/serving_http.py` (`test_deadline`) checks the 504 for an expired running
decision over real sockets.
