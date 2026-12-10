/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 19a84b5 include/serving/ifn_serving.h; shared-component candidate.
 * Adapted: typed against jb_infer_api_v1; one result event per decision; token
 * generation counters replaced by input/prefill counters. */
#ifndef JB_SERVING_H
#define JB_SERVING_H
#include <serving/jb_serving_common.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Experimental, separate static library. Not an extension of provider ABI 1.0.
 * POSIX implementation; no HTTP, event loop or worker threads are created.
 * Non-worker functions belong to one serialized caller loop. */
typedef struct jb_serving jb_serving;
typedef struct jb_serving_result jb_serving_result;
typedef uint32_t jb_serving_status;

enum {
    JB_SERVING_OK,
    JB_SERVING_INVALID,
    JB_SERVING_MEMORY,
    JB_SERVING_NOT_READY,
    JB_SERVING_GLOBAL_FULL,
    JB_SERVING_PRINCIPAL_FULL,
    JB_SERVING_STALE,
    JB_SERVING_BUSY,
    JB_SERVING_EMPTY,
    JB_SERVING_SMALL_BUFFER,
    JB_SERVING_PROVIDER_ERROR,
    JB_SERVING_TOO_LATE
};

enum {
    JB_SERVING_REASON_NONE,
    JB_SERVING_REASON_CANCEL,
    JB_SERVING_REASON_DEADLINE,
    JB_SERVING_REASON_BACKPRESSURE,
    JB_SERVING_REASON_SHUTDOWN,
    JB_SERVING_REASON_PROVIDER,
    JB_SERVING_REASON_NOTIFY,
    JB_SERVING_REASON_REJECTED
};

typedef struct {
    uint32_t slot;
    uint64_t generation;
} jb_serving_id;

typedef struct {
    size_t struct_size;
    uint32_t retained, queued, per_principal, ring_slots, event_bytes;
    size_t max_envelope_bytes;
    uint64_t queue_wait_ns;
    /* Allocator returns max_align_t-aligned storage; context outlives destruction. */
    jb_serving_allocator allocator;
    /* Thread-safe, nonblocking monotonic nanoseconds; shared origin on loop/worker. */
    uint64_t (*now_ns)(void *);
    /* Nonblocking hint only; 0 succeeds. May coalesce, must not reenter core.
     * Context survives worker join and notification retirement. */
    int (*notify)(void *);
    void *context;
    /* Optional loop-only retirement notification, after cleanup/accounting and
     * before owner release. Borrowed result; nonblocking, must not reenter core. */
    void (*retired)(void *, jb_serving_id, const jb_serving_result *);
    /* Opt-in: the worker keeps the session's schema-prefix entry only while
     * consecutive requests share one trusted principal, and clears it before
     * running another principal's request. The session must match. */
    uint32_t prefix_cache;
} jb_serving_config;

typedef struct {
    const jb_infer_input_v1 *input;
    const jb_infer_request_config_v1 *request;
    void *owner;
    jb_serving_release_fn release;
    size_t owned_bytes;
    jb_infer_bytes principal;
    uint64_t deadline_ns;
    /* Optional bounded input preparation on the worker, before native create.
     * May populate preallocated owned input storage, not network state. */
    jb_status (*prepare)(void *, jb_infer_error_v1 *);
} jb_serving_envelope;

/* Caller constructs a fully owned, immutable envelope, including the request
 * JSON span. It must not borrow HTTP/parser/stack storage.
 * submit copies this descriptor and principal, not its pointed-to graph.
 * On success owner/release transfer until retirement; on failure caller retains
 * them. release runs once on the loop; allocator/release/notify cannot reenter.
 * Complete OpenJev request JSON is admitted. A decision emits one result event
 * of at most event_bytes. */
struct jb_serving_result {
    uint32_t reason, native_called, native_state, cleanup_complete;
    jb_status native_status, close_status, cancel_status;
    uint64_t input_tokens, prefill_tokens, reused_tokens, result_bytes;
    /* Copied diagnostics, never native spans. Timings use the shared monotonic clock. */
    uint64_t queue_ns, first_output_ns, run_ns, prefill_ns;
    uint32_t first_output, prefill_valid, usage_valid;
    jb_infer_error_v1 error, cleanup_error, cancel_error; /* owned fixed-size copies */
};

/* Loop-owned, fixed-cardinality metrics. Counters/sums saturate instead of wrapping.
 * Outcomes/tokens/timings are accounted once, at final native/transport retirement.
 * First output is admission -> copied result event, not socket delivery.
 * Prefill time uses the provider's own valid timing. */
#define JB_SERVING_METRIC_BUCKETS 8
#define JB_SERVING_OUTCOMES (JB_SERVING_REASON_REJECTED + 1)

typedef struct {
    uint64_t count, sum_ns, buckets[JB_SERVING_METRIC_BUCKETS]; /* cumulative */
} jb_serving_histogram;

typedef struct {
    uint32_t ready, active, queued, retained, queue_capacity, retained_capacity;
    uint64_t admitted, retired, outcomes[JB_SERVING_OUTCOMES];
    uint64_t input_tokens, prefill_tokens, prefill_ns;
    jb_serving_histogram queue_wait, first_output, run;
    uint64_t prefix_reused_tokens, prefix_reuse_requests, prefix_clears;
    uint32_t prefix_cache_enabled;
} jb_serving_metrics;

/* Bucket upper bound; UINT64_MAX is +Inf. Invalid index also returns +Inf. */
uint64_t jb_serving_histogram_bound_ns(unsigned);
jb_serving_status jb_serving_metrics_get(const jb_serving *, jb_serving_metrics *);

jb_serving_status jb_serving_create(const jb_serving_config *, jb_serving **);
/* Loop only. Requires unbound/joined worker, no retained jobs or pending hints.
 * Failure keeps the object alive. Caller retires external watcher callbacks. */
jb_serving_status jb_serving_destroy(jb_serving **);
int jb_serving_ready(const jb_serving *);
/* Nonzero once a bound worker's session is unusable; there is no recovery. */
int jb_serving_failed(const jb_serving *);
jb_serving_status jb_serving_submit(jb_serving *, const jb_serving_envelope *, jb_serving_id *);
jb_serving_status jb_serving_dispatch(jb_serving *, jb_serving_id *);
/* Initialize an optional error output with JB_INFER_INIT before calling. */
jb_serving_status jb_serving_cancel(jb_serving *, jb_serving_id, uint32_t reason,
                                    uint32_t *native_disposition, jb_infer_error_v1 *);
void jb_serving_tick(jb_serving *);
void jb_serving_shutdown(jb_serving *);
/* Read copies one complete chunk; SMALL_BUFFER leaves it queued and reports
 * required bytes. Sequence is provider sequence, starting at zero. */
jb_serving_status jb_serving_read(jb_serving *, jb_serving_id, void *, size_t, size_t *,
                                  uint32_t *kind, uint64_t *sequence);
jb_serving_status jb_serving_result_get(jb_serving *, jb_serving_id, jb_serving_result *);
/* Detach transport, discard output. Reclaim only after native cleanup; poll
 * performs later reclamation. IDs, not job pointers, may survive slot reuse. */
jb_serving_status jb_serving_retire(jb_serving *, jb_serving_id);
void jb_serving_poll(jb_serving *);
/* Clear-and-recheck: nonzero means loop must continue pumping immediately. */
int jb_serving_ack(jb_serving *);

/* Worker only, serialized on one caller-owned thread. Model/session are borrowed
 * prepared handles, bootstrapped and ultimately closed by that same worker.
 * Session is exclusively loaned until unbind: no other request submitter.
 * Provider/table stay loaded through destruction. */
jb_serving_status jb_serving_worker_bind(jb_serving *, const jb_infer_api_v1 *, jb_infer_model *,
                                         jb_infer_session *);
/* OK reports completed lifecycle work; inspect the job result for native success. */
jb_serving_status jb_serving_worker_step(jb_serving *);
/* Failed close retains slot/handle; another step retries close only. Poisoned
 * workers never dispatch new jobs. Caller supplies bounded recovery/supervision. */
jb_serving_status jb_serving_worker_unbind(jb_serving *);
#ifdef __cplusplus
}
#endif
#endif
