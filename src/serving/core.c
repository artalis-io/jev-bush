/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 19a84b5 src/serving/core.c (the last revision before cohorts);
 * shared-component candidate. Adapted to jb_infer_api_v1: see the register. */
#include <serving/jb_serving.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

enum { JB_SERVING_QUEUED, JB_SERVING_DISPATCHED, JB_SERVING_TERMINAL };

typedef struct {
    uint64_t sequence;
    uint32_t kind, bytes;
} jb_serving_chunk;

typedef struct {
    jb_serving *server;
    bool used, detached, observed, observed_done;
    uint64_t generation, queue_deadline, admitted_at, first_output_at;
    unsigned phase; /* loop only; worker does not change queue membership */
    jb_serving_envelope envelope;
    unsigned char principal[64];
    unsigned char *ring;
    atomic_uint_fast64_t written, read;
    atomic_uint reason;
    atomic_bool terminal, done;
    pthread_mutex_t gate;
    unsigned late_reason; /* gate: provisional stop lost the native terminal race */
    jb_status cancel_status;
    jb_infer_error_v1 cancel_error;
    bool sealed; /* gate: native completion/abandonment cannot be cancelled */
    jb_infer_request *published, *closing; /* gate / worker-only respectively */
    uint64_t sequence;
    jb_serving_result result;
} jb_serving_job;

struct jb_serving {
    jb_serving_config config;
    jb_serving_job *jobs;
    size_t stride;
    uint32_t retained, queued;
    uint64_t generation;
    jb_serving_metrics metrics; /* serialized loop only */
    atomic_uint active;         /* slot + 1, zero means empty */
    atomic_bool bound, healthy, draining, pending, worker_busy;
    const jb_infer_api_v1 *api;
    jb_infer_session *session;
    /* Worker only: whose requests the session's prefix entry may hold. */
    unsigned char cache_principal[64];
    size_t cache_principal_bytes;
    atomic_uint_fast64_t prefix_clears;
};

static uint64_t jb_serving_sum(uint64_t a, uint64_t b) {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

uint64_t jb_serving_histogram_bound_ns(unsigned index) {
    static const uint64_t bounds[] = {
        UINT64_C(1000000),    UINT64_C(10000000),    UINT64_C(100000000),    UINT64_C(1000000000),
        UINT64_C(5000000000), UINT64_C(30000000000), UINT64_C(120000000000), UINT64_MAX};
    return index < JB_SERVING_METRIC_BUCKETS ? bounds[index] : UINT64_MAX;
}

static void jb_serving_observe(jb_serving_histogram *h, uint64_t ns) {
    h->count = jb_serving_sum(h->count, 1);
    h->sum_ns = jb_serving_sum(h->sum_ns, ns);
    for (unsigned i = 0; i < JB_SERVING_METRIC_BUCKETS; i++)
        if (ns <= jb_serving_histogram_bound_ns(i))
            h->buckets[i] = jb_serving_sum(h->buckets[i], 1);
}

static void jb_serving_account(jb_serving *s, const jb_serving_result *r) {
    jb_serving_metrics *m = &s->metrics;
    m->retired = jb_serving_sum(m->retired, 1);
    unsigned outcome = r->reason < JB_SERVING_OUTCOMES ? r->reason : JB_SERVING_REASON_PROVIDER;
    m->outcomes[outcome] = jb_serving_sum(m->outcomes[outcome], 1);
    jb_serving_observe(&m->queue_wait, r->queue_ns);
    if (r->first_output)
        jb_serving_observe(&m->first_output, r->first_output_ns);
    if (r->native_called)
        jb_serving_observe(&m->run, r->run_ns);
    if (r->usage_valid) {
        m->prefix_reused_tokens = jb_serving_sum(m->prefix_reused_tokens, r->reused_tokens);
        if (r->reused_tokens)
            m->prefix_reuse_requests = jb_serving_sum(m->prefix_reuse_requests, 1);
        m->input_tokens = jb_serving_sum(m->input_tokens, r->input_tokens);
        m->prefill_tokens = jb_serving_sum(m->prefill_tokens, r->prefill_tokens);
        if (r->prefill_valid)
            m->prefill_ns = jb_serving_sum(m->prefill_ns, r->prefill_ns);
    }
}

jb_serving_status jb_serving_metrics_get(const jb_serving *s, jb_serving_metrics *out) {
    if (!s || !out)
        return JB_SERVING_INVALID;
    *out = s->metrics;
    out->prefix_cache_enabled = s->config.prefix_cache;
    out->prefix_clears = atomic_load(&s->prefix_clears);
    out->ready = (uint32_t)jb_serving_ready(s);
    out->active = atomic_load(&s->active) ? 1 : 0;
    out->queued = s->queued;
    out->retained = s->retained;
    out->queue_capacity = s->config.queued;
    out->retained_capacity = s->config.retained;
    return JB_SERVING_OK;
}

static jb_serving_job *jb_serving_lookup(jb_serving *s, jb_serving_id id) {
    if (!s || id.slot >= s->config.retained)
        return NULL;
    jb_serving_job *j = &s->jobs[id.slot];
    return j->used && j->generation == id.generation ? j : NULL;
}

static void jb_serving_stop(jb_serving_job *j, unsigned reason) {
    unsigned expected = JB_SERVING_REASON_NONE;
    atomic_compare_exchange_strong(&j->reason, &expected, reason);
    if (reason == JB_SERVING_REASON_PROVIDER || reason == JB_SERVING_REASON_NOTIFY)
        atomic_store(&j->server->healthy, false);
}

static void jb_serving_wake(jb_serving *s) {
    if (!atomic_exchange_explicit(&s->pending, true, memory_order_acq_rel) &&
        s->config.notify(s->config.context))
        atomic_store(&s->healthy, false);
}

static void jb_serving_queued_end(jb_serving *s, jb_serving_job *j, unsigned reason) {
    jb_serving_stop(j, reason);
    s->queued--;
    j->phase = JB_SERVING_TERMINAL;
    j->result.reason = atomic_load(&j->reason);
    uint64_t now = s->config.now_ns(s->config.context);
    j->result.queue_ns = now >= j->admitted_at ? now - j->admitted_at : 0;
    atomic_store_explicit(&j->terminal, true, memory_order_release);
    atomic_store_explicit(&j->done, true, memory_order_release);
}

jb_serving_status jb_serving_create(const jb_serving_config *c, jb_serving **out) {
    if (out)
        *out = NULL;
    if (!out || !c || c->struct_size != sizeof *c || !c->allocator.allocate ||
        !c->allocator.release || !c->now_ns || !c->notify || !c->retained || c->retained > 1024 ||
        !c->queued || c->queued > c->retained || !c->per_principal ||
        c->per_principal > c->retained || c->ring_slots < 2 || c->ring_slots > 1024 ||
        (c->ring_slots & (c->ring_slots - 1)) || !c->event_bytes ||
        c->event_bytes > 16 * 1024 * 1024 || !c->max_envelope_bytes || !c->queue_wait_ns ||
        c->prefix_cache > 1)
        return JB_SERVING_INVALID;
    size_t stride = sizeof(jb_serving_chunk) + c->event_bytes;
    stride = (stride + alignof(max_align_t) - 1) & ~(alignof(max_align_t) - 1);
    if (stride > SIZE_MAX / c->ring_slots || sizeof(jb_serving_job) > SIZE_MAX / c->retained)
        return JB_SERVING_INVALID;
    jb_serving *s = c->allocator.allocate(c->allocator.context, sizeof *s);
    if (!s)
        return JB_SERVING_MEMORY;
    memset(s, 0, sizeof *s);
    s->config = *c;
    s->stride = stride;
    atomic_init(&s->active, 0);
    atomic_init(&s->bound, false);
    atomic_init(&s->healthy, false);
    atomic_init(&s->draining, false);
    atomic_init(&s->pending, false);
    atomic_init(&s->worker_busy, false);
    atomic_init(&s->prefix_clears, 0);
    s->jobs = c->allocator.allocate(c->allocator.context, sizeof *s->jobs * c->retained);
    if (!s->jobs) {
        c->allocator.release(c->allocator.context, s);
        return JB_SERVING_MEMORY;
    }
    memset(s->jobs, 0, sizeof *s->jobs * c->retained);
    for (unsigned i = 0; i < c->retained; i++) {
        if (pthread_mutex_init(&s->jobs[i].gate, NULL)) {
            while (i)
                pthread_mutex_destroy(&s->jobs[--i].gate);
            c->allocator.release(c->allocator.context, s->jobs);
            c->allocator.release(c->allocator.context, s);
            return JB_SERVING_MEMORY;
        }
    }
    *out = s;
    return JB_SERVING_OK;
}

jb_serving_status jb_serving_destroy(jb_serving **pointer) {
    if (!pointer)
        return JB_SERVING_INVALID;
    jb_serving *s = *pointer;
    if (!s)
        return JB_SERVING_OK;
    if (atomic_load(&s->bound) || atomic_load(&s->worker_busy) || s->retained ||
        atomic_load(&s->pending))
        return JB_SERVING_BUSY;
    for (unsigned i = 0; i < s->config.retained; i++)
        pthread_mutex_destroy(&s->jobs[i].gate);
    jb_serving_allocator a = s->config.allocator;
    a.release(a.context, s->jobs);
    a.release(a.context, s);
    *pointer = NULL;
    return JB_SERVING_OK;
}

/* A stopping active job does not make the server unready: new work queues
 * behind it, and dispatch waits for the slot. A cancellation that leaves the
 * session unusable clears healthy, which fails the queue at the next tick. */
int jb_serving_ready(const jb_serving *s) {
    return s && atomic_load(&s->bound) && atomic_load(&s->healthy) && !atomic_load(&s->draining);
}

/* A bound worker whose session or notification failed: it never dispatches
 * again, so the process should be replaced. Reads state; changes nothing. */
int jb_serving_failed(const jb_serving *s) {
    return s && atomic_load(&s->bound) && !atomic_load(&s->healthy);
}

jb_serving_status jb_serving_submit(jb_serving *s, const jb_serving_envelope *e,
                                    jb_serving_id *out) {
    if (out)
        *out = (jb_serving_id){0};
    if (!s || !e || !out || !e->owner || !e->release || !e->input || !e->request ||
        !e->owned_bytes || e->owned_bytes > s->config.max_envelope_bytes || !e->principal.data ||
        !e->principal.bytes || e->principal.bytes > 64 ||
        e->input->hdr.struct_size < sizeof *e->input || e->input->kind != JB_INFER_INPUT_JSON ||
        !e->input->json.data || !e->input->json.bytes ||
        e->request->hdr.struct_size < sizeof *e->request)
        return JB_SERVING_INVALID;
    if (!jb_serving_ready(s))
        return JB_SERVING_NOT_READY;
    uint64_t now = s->config.now_ns(s->config.context);
    if (!now || e->deadline_ns <= now || s->config.queue_wait_ns > UINT64_MAX - now ||
        s->generation == UINT64_MAX)
        return JB_SERVING_INVALID;
    unsigned principal = 0, slot = s->config.retained;
    for (unsigned i = 0; i < s->config.retained; i++) {
        jb_serving_job *j = &s->jobs[i];
        if (!j->used) {
            if (slot == s->config.retained)
                slot = i;
            continue;
        }
        principal += j->envelope.principal.bytes == e->principal.bytes &&
                     !memcmp(j->principal, e->principal.data, (size_t)e->principal.bytes);
    }
    if (principal >= s->config.per_principal)
        return JB_SERVING_PRINCIPAL_FULL;
    if (slot == s->config.retained || s->queued >= s->config.queued)
        return JB_SERVING_GLOBAL_FULL;
    unsigned char *ring =
        s->config.allocator.allocate(s->config.allocator.context, s->stride * s->config.ring_slots);
    if (!ring)
        return JB_SERVING_MEMORY;
    jb_serving_job *j = &s->jobs[slot];
    j->server = s;
    j->used = true;
    j->detached = j->observed = j->observed_done = false;
    j->sealed = false;
    j->late_reason = 0;
    j->cancel_status = JB_OK;
    JB_INFER_INIT(j->cancel_error);
    j->admitted_at = now;
    j->first_output_at = 0;
    j->generation = ++s->generation;
    j->phase = JB_SERVING_QUEUED;
    j->queue_deadline = now + s->config.queue_wait_ns;
    if (j->queue_deadline > e->deadline_ns)
        j->queue_deadline = e->deadline_ns;
    j->envelope = *e;
    memcpy(j->principal, e->principal.data, (size_t)e->principal.bytes);
    j->envelope.principal.data = j->principal;
    j->ring = ring;
    j->sequence = 0;
    j->published = j->closing = NULL;
    memset(&j->result, 0, sizeof j->result);
    atomic_init(&j->written, 0);
    atomic_init(&j->read, 0);
    atomic_init(&j->reason, JB_SERVING_REASON_NONE);
    atomic_init(&j->terminal, false);
    atomic_init(&j->done, false);
    s->retained++;
    s->queued++;
    s->metrics.admitted = jb_serving_sum(s->metrics.admitted, 1);
    *out = (jb_serving_id){slot, j->generation};
    return JB_SERVING_OK;
}

jb_serving_status jb_serving_cancel(jb_serving *s, jb_serving_id id, uint32_t reason,
                                    uint32_t *disposition, jb_infer_error_v1 *error) {
    if (disposition)
        *disposition = 0;
    if (error && error->hdr.struct_size < sizeof *error)
        return JB_SERVING_INVALID;
    if (reason == JB_SERVING_REASON_NONE || reason > JB_SERVING_REASON_NOTIFY)
        return JB_SERVING_INVALID;
    jb_serving_job *j = jb_serving_lookup(s, id);
    if (!j)
        return JB_SERVING_STALE;
    if (atomic_load_explicit(&j->terminal, memory_order_acquire))
        return JB_SERVING_TOO_LATE;
    if (j->phase == JB_SERVING_QUEUED) {
        jb_serving_queued_end(s, j, reason);
        return JB_SERVING_OK;
    }
    jb_status status = JB_OK;
    uint32_t native = 0;
    pthread_mutex_lock(&j->gate);
    if (j->sealed) {
        pthread_mutex_unlock(&j->gate);
        return JB_SERVING_TOO_LATE;
    }
    unsigned prior = atomic_load(&j->reason);
    jb_serving_stop(j, reason);
    if (j->published) {
        jb_infer_error_v1 local;
        JB_INFER_INIT(local);
        status = s->api->request_cancel(j->published, &native, &local);
        if (status == JB_OK && native != JB_CANCEL_ACCEPTED &&
            native != JB_CANCEL_ALREADY_REQUESTED && native != JB_CANCEL_TOO_LATE) {
            status = JB_ERROR_INVALID_ARGUMENT;
            local.status = status;
        }
        if (error)
            *error = local;
        if (status != JB_OK) {
            j->cancel_status = status;
            j->cancel_error = local;
        }
        /* A callback may have observed the stop flag before native cancellation
         * returns TOO_LATE. Keep that cause if the native run was cancelled;
         * only a successful native terminal discards the provisional reason. */
        if (status == JB_OK && native == JB_CANCEL_TOO_LATE && !prior)
            j->late_reason = reason;
    }
    pthread_mutex_unlock(&j->gate);
    if (disposition)
        *disposition = native;
    if (status != JB_OK) {
        atomic_store(&s->healthy, false);
        return JB_SERVING_PROVIDER_ERROR;
    }
    return native == JB_CANCEL_TOO_LATE ? JB_SERVING_TOO_LATE : JB_SERVING_OK;
}

void jb_serving_tick(jb_serving *s) {
    if (!s)
        return;
    uint64_t now = s->config.now_ns(s->config.context);
    for (unsigned i = 0; i < s->config.retained; i++) {
        jb_serving_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        unsigned reason =
            atomic_load(&s->draining)   ? JB_SERVING_REASON_SHUTDOWN
            : !atomic_load(&s->healthy) ? JB_SERVING_REASON_PROVIDER
            : now >= (j->phase == JB_SERVING_QUEUED ? j->queue_deadline : j->envelope.deadline_ns)
                ? JB_SERVING_REASON_DEADLINE
                : JB_SERVING_REASON_NONE;
        if (reason)
            (void)jb_serving_cancel(s, (jb_serving_id){i, j->generation}, reason, NULL, NULL);
    }
}

void jb_serving_shutdown(jb_serving *s) {
    if (!s)
        return;
    atomic_store(&s->draining, true);
    jb_serving_tick(s);
}

jb_serving_status jb_serving_dispatch(jb_serving *s, jb_serving_id *out) {
    if (!s || !out)
        return JB_SERVING_INVALID;
    *out = (jb_serving_id){0};
    jb_serving_tick(s);
    if (!jb_serving_ready(s))
        return JB_SERVING_NOT_READY;
    if (atomic_load(&s->active) || atomic_load(&s->worker_busy))
        return JB_SERVING_BUSY;
    jb_serving_job *next = NULL;
    unsigned slot = 0;
    for (unsigned i = 0; i < s->config.retained; i++) {
        jb_serving_job *j = &s->jobs[i];
        if (j->used && j->phase == JB_SERVING_QUEUED &&
            (!next || j->generation < next->generation)) {
            next = j;
            slot = i;
        }
    }
    if (!next)
        return JB_SERVING_EMPTY;
    next->phase = JB_SERVING_DISPATCHED;
    s->queued--;
    *out = (jb_serving_id){slot, next->generation};
    atomic_store_explicit(&s->active, slot + 1, memory_order_release);
    return JB_SERVING_OK;
}

/* The provider emits one result event after the decision completes. Its
 * return value cannot stop work that is already done. A result larger than the configured event
 * buffer is a per-request backpressure outcome, not a provider fault. */
static uint32_t jb_serving_emit(void *context, const jb_infer_event_v1 *e) {
    jb_serving_job *j = context;
    jb_serving *s = j->server;
    /* Every event counts, kept or not: the run result is checked against it. */
    if (!e || e->hdr.struct_size < sizeof *e || e->sequence != j->sequence++ ||
        e->kind != JB_INFER_EVENT_RESULT || !e->json.data || !e->json.bytes) {
        jb_serving_stop(j, JB_SERVING_REASON_PROVIDER);
        return JB_CALLBACK_CONTINUE;
    }
    /* A stop requested now may still lose the race to completion (see cancel),
     * so the complete result is kept either way; the final reason decides. */
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        jb_serving_stop(j, JB_SERVING_REASON_DEADLINE);
    if (e->json.bytes > s->config.event_bytes) {
        jb_serving_stop(j, JB_SERVING_REASON_BACKPRESSURE);
        return JB_CALLBACK_CONTINUE;
    }
    size_t bytes = (size_t)e->json.bytes;
    uint64_t written = atomic_load_explicit(&j->written, memory_order_relaxed);
    uint64_t read = atomic_load_explicit(&j->read, memory_order_acquire);
    if (written == UINT64_MAX || written - read >= s->config.ring_slots) {
        jb_serving_stop(j, JB_SERVING_REASON_BACKPRESSURE);
        return JB_CALLBACK_CONTINUE;
    }
    jb_serving_chunk *chunk =
        (void *)(j->ring + (written & (s->config.ring_slots - 1)) * s->stride);
    chunk->sequence = e->sequence;
    chunk->kind = e->kind;
    chunk->bytes = (uint32_t)bytes;
    memcpy(chunk + 1, e->json.data, bytes);
    if (!j->first_output_at)
        j->first_output_at = s->config.now_ns(s->config.context);
    atomic_store_explicit(&j->written, written + 1, memory_order_release);
    jb_serving_wake(s);
    if (!atomic_load(&s->healthy))
        jb_serving_stop(j, JB_SERVING_REASON_NOTIFY);
    return JB_CALLBACK_CONTINUE;
}

jb_serving_status jb_serving_worker_bind(jb_serving *s, const jb_infer_api_v1 *api,
                                         jb_infer_model *model, jb_infer_session *session) {
    if (!s || !api || !model || !session ||
        api->struct_size < offsetof(jb_infer_api_v1, request_close) + sizeof api->request_close ||
        api->abi_major != 1 || !api->backend_info || !api->model_info || !api->session_info ||
        !api->session_clear_cache || !api->request_create || !api->request_run ||
        !api->request_result || !api->request_cancel || !api->request_close)
        return JB_SERVING_INVALID;
    if (atomic_load(&s->bound) || atomic_load(&s->draining))
        return JB_SERVING_BUSY;
    jb_infer_backend_info_v1 b;
    jb_infer_model_info_v1 m;
    jb_infer_session_info_v1 v;
    JB_INFER_INIT(b);
    JB_INFER_INIT(m);
    JB_INFER_INIT(v);
    if (api->backend_info(&b, NULL) || api->model_info(model, &m, NULL) ||
        api->session_info(session, &v, NULL) || !b.max_active_runs || m.state != JB_HANDLE_READY ||
        !(m.enabled_features & JB_INFER_CAP_JSON_REQUEST) ||
        !(m.enabled_features & JB_INFER_CAP_CANCEL) || v.state != JB_HANDLE_READY ||
        !v.max_active_runs || v.prefix_cache != s->config.prefix_cache)
        return JB_SERVING_PROVIDER_ERROR;
    if (s->config.prefix_cache && (!(b.compiled_features & JB_INFER_CAP_PREFIX_CACHE) ||
                                   !(m.supported_features & JB_INFER_CAP_PREFIX_CACHE)))
        return JB_SERVING_PROVIDER_ERROR;
    /* Whatever the session holds was not produced for a known principal. */
    if (s->config.prefix_cache && api->session_clear_cache(session, NULL))
        return JB_SERVING_PROVIDER_ERROR;
    s->cache_principal_bytes = 0;
    s->api = api;
    s->session = session;
    atomic_store(&s->healthy, true);
    atomic_store_explicit(&s->bound, true, memory_order_release);
    return JB_SERVING_OK;
}

static void jb_serving_worker_finish(jb_serving *s, jb_serving_job *j) {
    atomic_store(&s->active, 0);
    atomic_store_explicit(&j->done, true, memory_order_release); /* last job access */
    atomic_store(&s->worker_busy, false);
    jb_serving_wake(s);
}

jb_serving_status jb_serving_worker_step(jb_serving *s) {
    if (!s || !atomic_load_explicit(&s->bound, memory_order_acquire))
        return JB_SERVING_NOT_READY;
    if (atomic_exchange(&s->worker_busy, true))
        return JB_SERVING_BUSY;
    unsigned active = atomic_load_explicit(&s->active, memory_order_acquire);
    if (!active) {
        atomic_store(&s->worker_busy, false);
        return JB_SERVING_EMPTY;
    }
    jb_serving_job *j = &s->jobs[active - 1];
    const jb_infer_api_v1 *api = s->api;
    if (atomic_load_explicit(&j->terminal, memory_order_acquire)) {
        if (!j->closing) {
            atomic_store(&s->worker_busy, false);
            return JB_SERVING_PROVIDER_ERROR;
        }
        jb_status close = api->request_close(&j->closing, NULL);
        if (close || j->closing) {
            atomic_store(&s->worker_busy, false);
            return JB_SERVING_PROVIDER_ERROR;
        }
        jb_serving_worker_finish(s, j);
        return JB_SERVING_OK;
    }
    jb_serving_result r = {0};
    uint64_t started = s->config.now_ns(s->config.context);
    r.queue_ns = started >= j->admitted_at ? started - j->admitted_at : 0;
    JB_INFER_INIT(r.error);
    JB_INFER_INIT(r.cleanup_error);
    jb_infer_request *request = NULL;
    bool invalid_success = false;
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        jb_serving_stop(j, JB_SERVING_REASON_DEADLINE);
    if (!atomic_load(&j->reason) && j->envelope.prepare)
        r.native_status = j->envelope.prepare(j->envelope.owner, &r.error);
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        jb_serving_stop(j, JB_SERVING_REASON_DEADLINE);
    /* The session holds one schema-prefix entry. Reuse it only for the principal
     * whose request produced it, so no principal can observe another's schema
     * through timing. A failed clear is a provider fault. */
    if (!atomic_load(&j->reason) && !r.native_status && s->config.prefix_cache &&
        (s->cache_principal_bytes != j->envelope.principal.bytes ||
         memcmp(s->cache_principal, j->principal, s->cache_principal_bytes))) {
        r.native_status = api->session_clear_cache(s->session, &r.error);
        s->cache_principal_bytes = 0;
        if (!r.native_status) {
            memcpy(s->cache_principal, j->principal, (size_t)j->envelope.principal.bytes);
            s->cache_principal_bytes = (size_t)j->envelope.principal.bytes;
            atomic_fetch_add(&s->prefix_clears, 1);
        } else
            invalid_success = true; /* never a request rejection */
    }
    if (!atomic_load(&j->reason) && !r.native_status) {
        r.native_status = api->request_create(s->session, j->envelope.input, j->envelope.request,
                                              &request, &r.error);
        if (r.native_status != JB_OK && request)
            invalid_success = true;
        if (r.native_status == JB_OK && !request) {
            invalid_success = true;
            r.native_status = JB_ERROR_INVALID_ARGUMENT;
        }
    }
    if (request && r.native_status == JB_OK) {
        pthread_mutex_lock(&j->gate);
        j->published = request;
        pthread_mutex_unlock(&j->gate);
        if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
            jb_serving_stop(j, JB_SERVING_REASON_DEADLINE);
        if (!atomic_load(&j->reason)) {
            r.native_called = 1;
            uint64_t run_at = s->config.now_ns(s->config.context);
            r.native_status = api->request_run(request, jb_serving_emit, j, &r.error);
            uint64_t ended = s->config.now_ns(s->config.context);
            r.run_ns = ended >= run_at ? ended - run_at : 0;
            if (j->first_output_at) {
                r.first_output = 1;
                r.first_output_ns =
                    j->first_output_at >= j->admitted_at ? j->first_output_at - j->admitted_at : 0;
            }
            jb_infer_result_v1 native;
            jb_infer_error_v1 fetch;
            JB_INFER_INIT(native);
            JB_INFER_INIT(fetch);
            jb_status got = api->request_result(request, &native, &fetch);
            if (got)
                jb_serving_stop(j, JB_SERVING_REASON_PROVIDER);
            if (got && r.native_status == JB_OK) {
                r.native_status = got;
                r.error = fetch;
            }
            if (!got) {
                /* A completed decision emitted exactly one result of the reported
                 * size; a cancelled one emitted nothing; prefill never exceeds
                 * input, and reuse needs the prefix cache. */
                bool done = r.native_status == JB_OK;
                if (native.status != r.native_status ||
                    native.state != (done                                    ? JB_REQUEST_COMPLETED
                                     : r.native_status == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED
                                                                             : JB_REQUEST_FAILED) ||
                    j->sequence != (done ? 1u : 0u) ||
                    (done && (native.prefill_tokens > native.input_tokens || !native.result_bytes)))
                    jb_serving_stop(j, JB_SERVING_REASON_PROVIDER);
                else
                    r.usage_valid = done;
                if (r.usage_valid && native.timing_valid && native.run_ns >= native.prefill_ns) {
                    r.prefill_ns = native.prefill_ns;
                    r.prefill_valid = 1;
                }
                if (r.native_status == JB_OK)
                    r.native_status = native.status;
                r.native_state = native.state;
                r.input_tokens = native.input_tokens;
                r.prefill_tokens = native.prefill_tokens;
                r.reused_tokens = r.usage_valid && s->config.prefix_cache
                                      ? native.input_tokens - native.prefill_tokens
                                      : 0;
                r.result_bytes = native.result_bytes;
            }
        }
        pthread_mutex_lock(&j->gate);
        j->published = NULL;
        j->sealed = true;
        if (j->late_reason && r.native_status == JB_OK && atomic_load(&s->healthy)) {
            unsigned expected = j->late_reason;
            atomic_compare_exchange_strong(&j->reason, &expected, JB_SERVING_REASON_NONE);
        }
        pthread_mutex_unlock(&j->gate);
    }
    pthread_mutex_lock(&j->gate);
    j->sealed = true;
    r.cancel_status = j->cancel_status;
    r.cancel_error = j->cancel_error;
    pthread_mutex_unlock(&j->gate);
    if (r.native_status == JB_ERROR_CANCELLED && !atomic_load(&j->reason))
        jb_serving_stop(j, JB_SERVING_REASON_PROVIDER);
    if (request)
        r.close_status = api->request_close(&request, &r.cleanup_error);
    /* The library validates a request while running it. A request error is the
     * client's only if the session is still ready afterwards: an error after
     * inference began leaves the session unusable, and that is a provider
     * fault however it started. */
    bool rejected =
        !r.native_called && !request && !invalid_success &&
        (r.native_status == JB_ERROR_INVALID_ARGUMENT ||
         r.native_status == JB_ERROR_OUT_OF_MEMORY || r.native_status == JB_INFER_UNSUPPORTED);
    if (!invalid_success && !r.close_status && !request && r.native_status == JB_ERROR_REQUEST) {
        jb_infer_session_info_v1 v;
        JB_INFER_INIT(v);
        rejected = !api->session_info(s->session, &v, NULL) && v.state == JB_HANDLE_READY;
    }
    if (rejected)
        jb_serving_stop(j, JB_SERVING_REASON_REJECTED);
    if (r.close_status || request ||
        (r.native_status != JB_OK && r.native_status != JB_ERROR_CANCELLED && !rejected))
        jb_serving_stop(j, JB_SERVING_REASON_PROVIDER);
    r.reason = atomic_load(&j->reason);
    j->result = r;
    j->closing = request;
    atomic_store_explicit(&j->terminal, true, memory_order_release);
    if (r.close_status || request) {
        atomic_store(&s->worker_busy, false);
        jb_serving_wake(s);
        return JB_SERVING_PROVIDER_ERROR;
    }
    jb_serving_worker_finish(s, j);
    return JB_SERVING_OK;
}

jb_serving_status jb_serving_worker_unbind(jb_serving *s) {
    if (!s)
        return JB_SERVING_INVALID;
    if (atomic_load(&s->active) || atomic_load(&s->worker_busy))
        return JB_SERVING_BUSY;
    s->session = NULL;
    s->api = NULL;
    atomic_store(&s->healthy, false);
    atomic_store_explicit(&s->bound, false, memory_order_release);
    return JB_SERVING_OK;
}

jb_serving_status jb_serving_read(jb_serving *s, jb_serving_id id, void *buffer, size_t capacity,
                                  size_t *bytes, uint32_t *kind, uint64_t *sequence) {
    if (bytes)
        *bytes = 0;
    jb_serving_job *j = jb_serving_lookup(s, id);
    if (!j)
        return JB_SERVING_STALE;
    if (!bytes || !kind || !sequence || (!buffer && capacity))
        return JB_SERVING_INVALID;
    uint64_t read = atomic_load_explicit(&j->read, memory_order_relaxed);
    if (read == atomic_load_explicit(&j->written, memory_order_acquire))
        return JB_SERVING_EMPTY;
    jb_serving_chunk *chunk = (void *)(j->ring + (read & (s->config.ring_slots - 1)) * s->stride);
    *bytes = chunk->bytes;
    if (capacity < chunk->bytes)
        return JB_SERVING_SMALL_BUFFER;
    memcpy(buffer, chunk + 1, chunk->bytes);
    *kind = chunk->kind;
    *sequence = chunk->sequence;
    atomic_store_explicit(&j->read, read + 1, memory_order_release);
    return JB_SERVING_OK;
}

jb_serving_status jb_serving_result_get(jb_serving *s, jb_serving_id id, jb_serving_result *out) {
    jb_serving_job *j = jb_serving_lookup(s, id);
    if (!j)
        return JB_SERVING_STALE;
    if (!out)
        return JB_SERVING_INVALID;
    if (!atomic_load_explicit(&j->terminal, memory_order_acquire))
        return JB_SERVING_NOT_READY;
    *out = j->result;
    out->cleanup_complete = atomic_load_explicit(&j->done, memory_order_acquire);
    j->observed = true;
    j->observed_done = out->cleanup_complete != 0;
    return JB_SERVING_OK;
}

void jb_serving_poll(jb_serving *s) {
    if (!s)
        return;
    jb_serving_tick(s);
    for (unsigned i = 0; i < s->config.retained; i++) {
        jb_serving_job *j = &s->jobs[i];
        if (!j->used || !j->detached)
            continue;
        j->observed = true;
        atomic_store(&j->read, atomic_load_explicit(&j->written, memory_order_acquire));
        if (!atomic_load_explicit(&j->done, memory_order_acquire))
            continue;
        jb_serving_account(s, &j->result);
        if (s->config.retired) {
            jb_serving_result result = j->result;
            result.cleanup_complete = 1;
            s->config.retired(s->config.context, (jb_serving_id){i, j->generation}, &result);
        }
        void *owner = j->envelope.owner;
        jb_serving_release_fn release = j->envelope.release;
        s->config.allocator.release(s->config.allocator.context, j->ring);
        j->ring = NULL;
        j->used = false;
        s->retained--;
        release(owner, owner);
    }
}

jb_serving_status jb_serving_retire(jb_serving *s, jb_serving_id id) {
    jb_serving_job *j = jb_serving_lookup(s, id);
    if (!j)
        return JB_SERVING_STALE;
    j->detached = true;
    if (!atomic_load_explicit(&j->terminal, memory_order_acquire))
        (void)jb_serving_cancel(s, id, JB_SERVING_REASON_CANCEL, NULL, NULL);
    jb_serving_poll(s);
    return JB_SERVING_OK;
}

int jb_serving_ack(jb_serving *s) {
    if (!s)
        return 0;
    /* Acquire a coalesced worker publication before rechecking durable work. */
    (void)atomic_exchange_explicit(&s->pending, false, memory_order_seq_cst);
    for (unsigned i = 0; i < s->config.retained; i++) {
        jb_serving_job *j = &s->jobs[i];
        if (j->used &&
            ((atomic_load_explicit(&j->terminal, memory_order_acquire) &&
              (!j->observed ||
               (!j->observed_done && atomic_load_explicit(&j->done, memory_order_acquire)))) ||
             atomic_load_explicit(&j->written, memory_order_acquire) != atomic_load(&j->read))) {
            atomic_store(&s->pending, true);
            return 1;
        }
    }
    return 0;
}
