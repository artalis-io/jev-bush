# Serving behaviour fixes (0.5.1)

Status: **adopted** 10 December 2026, with every proposal below accepted
(see [decisions](#decisions)).

0.5.0 documented three `jb-serve` behaviours as known rather than fixing them
([release notes](../release-notes/v0.5.0.md#known-behaviour)). 0.5.1 changes
all three. No inference code, numerics, request validation or OpenJev answer
shapes change.

| # | Behaviour in 0.5.0 | Proposed in 0.5.1 |
| --- | --- | --- |
| A | An unusable session leaves the process running and unready; the systemd watchdog stops it within 30 s | The process retires its responses and exits 1, so `Restart=on-failure` replaces it after 5 s |
| B | SIGTERM cancels queued and running decisions; their clients get 503 | SIGTERM closes admission; admitted decisions finish within `JB_SERVE_SHUTDOWN_MS`; anything left at the limit is cancelled |
| C | `/health` answers 503 `engine_dead` during a normal drain | 503 `{"status":"draining"}` during a drain; `engine_dead` only for an unusable session |

## A. Exit after an unusable session

**Today.** A provider fault clears the core's `healthy` flag. The next tick
cancels every job with reason `provider`; queued and new requests get 503. The
process stays up, unready, until something stops it. Under the unit, the
watchdog does: `jb-serve` pings only while ready, so systemd sends SIGTERM
within `WatchdogSec` (30 s). Outside systemd, nothing does.

**Proposed.** When the worker is bound and not healthy, the coordinator stops
the loop as it does for SIGTERM: no admission, every remaining response is
answered (503) and retired. `jb_http_run` then returns a provider failure and
`jb-serve` exits 1 with the existing message `Serving stopped with
incomplete/failed lifecycle; process restart required`. With the shipped unit
the restart happens 5 s later instead of up to 30 s later, and an unsupervised
process exits visibly instead of sitting unready. `StartLimitBurst` (three
starts in 600 s) still stops a crash loop. The watchdog stays as the backstop
for a hung worker.

**Not changed.** A request error that leaves the session ready (400) and a
clean cancellation still keep the process serving.

## B. Graceful drain on SIGTERM

**Today.** `jb_serving_shutdown` sets `draining`; `jb_serving_tick` then cancels
every queued and running job with reason `shutdown`. In the soak, SIGTERM with
four requests in flight gave four 503s and exit 0 in 1.4 s.

**Proposed.** Split the drain into two phases:

1. **Closed** (on SIGTERM). Admission stops: new decision requests get 503
   `server draining` with `Retry-After: 2`, and readiness turns 503. Queued
   decisions keep running in FIFO order and the running one finishes. Their
   clients get their 200s.
2. **Cancelling** (at `JB_SERVE_SHUTDOWN_MS` after SIGTERM, default 30 s).
   What is still queued or running is cancelled with reason `shutdown` (503),
   as today. The process exits 0 once every response is retired, or 1 if any
   remains at the limit, as today.

A second SIGTERM or SIGINT during phase 1 moves straight to phase 2, so an
operator can still force a fast stop. `TimeoutStopSec=75s` in the unit stays
above the 60 s maximum of `JB_SERVE_SHUTDOWN_MS`.

**Effect on sizing.** With `JB_SERVE_QUEUED=8` and a 5 s decision, a full queue
takes about 45 s to finish, which is more than the default 30 s limit; the
queued tail then gets 503 as it does today. The operations guide will say to
raise `JB_SERVE_SHUTDOWN_MS` (and `TimeoutStopSec`) for long queues, or to drain
at the proxy first, as it advises now.

## C. `/health` during a drain

**Today.** `/health` and `/health/ready` share one condition, so a normal drain
shows `engine_dead`, which reads as a fault.

**Proposed.** Status codes stay as they are (503 for both while draining). Only
the body distinguishes the cause:

| State | `/health` | `/health/ready` |
| --- | --- | --- |
| Serving | 200 `{"status":"ok"}` | 200 `{"status":"ready"}` |
| Draining after SIGTERM | 503 `{"status":"draining"}` | 503 `{"status":"draining"}` |
| Unusable session (until the exit in A) | 503 `{"status":"engine_dead"}` | 503 `{"status":"unready"}` |

OpenJev has no drain state (its server stops listening on shutdown), so
`draining` is a Jev Bush addition. Clients that check the status code, as
OpenJev's documentation recommends, see no change.

## Evidence

- **Formal.** `formal/shutdown` gains the closed phase: a witness in which a
  queued job admitted before SIGTERM completes with 200 after it; a liveness
  property that every admitted job is retired by the limit; and an executed C
  mutant that cancels on SIGTERM (the 0.5.0 rule), which the oracle must
  reject. `formal/admission` checks that nothing is admitted once closed.
  Source maps are re-pinned with a review note.
- **Tests.** The coordinator and supervisor tests cover A, B (including the
  second signal) and C against the CPU fake. `test/serving_http.py` checks the
  three health bodies.
- **Qualification.** `tools/qualify_http.py`'s `sigterm_drain` expects 200 for
  requests admitted before SIGTERM. The soak's shutdown gate keeps accepting 200
  or 503 and records which. The release gate on `core` runs both on the tag.

## Inkleberry Finn

The serving core and coordinator are shared components
([record](shared-serving-components.md)). As with the 0.5.0 readiness fix, B
and A are made in the core and coordinator here first, then proposed to
Inkleberry Finn in a matching pull request. C is in Jev Bush's OpenJev routes
only.

## Decisions

| Question | Decision |
| --- | --- |
| B: which admitted decisions finish after SIGTERM | Running and queued, in FIFO order, until `JB_SERVE_SHUTDOWN_MS`; a second signal cancels at once |
| A: unusable session | Retire the remaining responses with 503, then exit 1 |
| C: `/health` while draining | 503 `{"status":"draining"}` on `/health` and `/health/ready` |
| Inkleberry Finn | A matching pull request for A and B after Jev Bush |
