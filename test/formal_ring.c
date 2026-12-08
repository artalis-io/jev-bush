/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_ring.c; shared-component candidate.
 * Adapted: result events carry JSON bytes; emit always continues, so acceptance
 * is observed on the published counter.
 * Observe canonical C atomic boundaries, never substitute a ring algorithm. */
#include "serving_provider.h"
static void jb_ring_before_store(volatile atomic_uint_fast64_t *, uint_fast64_t, memory_order);
static void jb_ring_after_load(const volatile atomic_uint_fast64_t *, memory_order);

static uint_fast64_t jb_ring_load64(const volatile atomic_uint_fast64_t *p, memory_order o) {
    uint_fast64_t v = atomic_load_explicit(p, o);
    jb_ring_after_load(p, o);
    return v;
}

static unsigned jb_ring_load32(const volatile atomic_uint *p, memory_order o) {
    return atomic_load_explicit(p, o);
}

static bool jb_ring_load_bool(const volatile atomic_bool *p, memory_order o) {
    return atomic_load_explicit(p, o);
}

static void jb_ring_store64(volatile atomic_uint_fast64_t *p, uint_fast64_t v, memory_order o) {
    jb_ring_before_store(p, v, o);
    atomic_store_explicit(p, v, o);
}

static void jb_ring_store32(volatile atomic_uint *p, unsigned v, memory_order o) {
    atomic_store_explicit(p, v, o);
}

static void jb_ring_store_bool(volatile atomic_bool *p, bool v, memory_order o) {
    atomic_store_explicit(p, v, o);
}

#define JB_RING_LOAD(p, o)                                                                         \
    _Generic((p),                                                                                  \
        atomic_uint_fast64_t *: jb_ring_load64,                                                    \
        const atomic_uint_fast64_t *: jb_ring_load64,                                              \
        atomic_uint *: jb_ring_load32,                                                             \
        const atomic_uint *: jb_ring_load32,                                                       \
        atomic_bool *: jb_ring_load_bool,                                                          \
        const atomic_bool *: jb_ring_load_bool)(p, o)
#define JB_RING_STORE(p, v, o)                                                                     \
    _Generic((p),                                                                                  \
        atomic_uint_fast64_t *: jb_ring_store64,                                                   \
        atomic_uint *: jb_ring_store32,                                                            \
        atomic_bool *: jb_ring_store_bool)(p, v, o)
#undef atomic_load_explicit
#undef atomic_store_explicit
#define atomic_load_explicit JB_RING_LOAD
#define atomic_store_explicit JB_RING_STORE
#include "../src/serving/core.c"
/* Keep typed aliases: GCC atomic_load/store expand through the explicit macros. */

static jb_serving_job *jb_ring_job;
static unsigned jb_ring_role, jb_ring_edges = 15, jb_ring_order = 3, jb_ring_seen;
static uint64_t jb_ring_write, jb_ring_read;
static char *jb_ring_buffer;
static uint64_t *jb_ring_sequence;
static uint32_t *jb_ring_kind;

static void jb_ring_after_load(const volatile atomic_uint_fast64_t *p, memory_order order) {
    if (!jb_ring_job)
        return;
    unsigned bit = jb_ring_role == 1 && p == &jb_ring_job->read      ? 1
                   : jb_ring_role == 2 && p == &jb_ring_job->written ? 4
                                                                     : 0;
    jb_ring_seen |= bit;
    if (order != memory_order_acquire)
        jb_ring_edges &= ~bit;
}

static void jb_ring_before_store(volatile atomic_uint_fast64_t *p, uint_fast64_t v,
                                 memory_order o) {
    (void)v;
    if (!jb_ring_job)
        return;
    jb_serving_job *j = jb_ring_job;
    jb_serving *s = j->server;
    if (jb_ring_role == 1 && p == &j->written) {
        jb_ring_seen |= 2;
        if (o != memory_order_release)
            jb_ring_edges &= ~2u;
        jb_serving_chunk *c =
            (void *)(j->ring + (jb_ring_write & (s->config.ring_slots - 1)) * s->stride);
        if (c->sequence != jb_ring_write || c->kind != JB_INFER_EVENT_RESULT || c->bytes != 2 ||
            memcmp(c + 1, "NW", 2))
            jb_ring_order &= ~1u;
    }
    if (jb_ring_role == 2 && p == &j->read) {
        jb_ring_seen |= 8;
        if (o != memory_order_release)
            jb_ring_edges &= ~8u;
        const char *want = jb_ring_read < jb_ring_write ? "OL" : "NW";
        uint32_t kind = JB_INFER_EVENT_RESULT;
        if (memcmp(jb_ring_buffer, want, 2) || *jb_ring_sequence != jb_ring_read ||
            *jb_ring_kind != kind)
            jb_ring_order &= ~2u;
    }
}

static void jb_ring_start(jb_serving_test *t, unsigned slots) {
    jb_serving_test_init(t);
    jb_serving_config c = jb_serving_test_config(t);
    c.ring_slots = slots;
    assert(jb_serving_create(&c, &t->server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t->server, &jb_serving_test_api, &t->model, &t->session) ==
           JB_SERVING_OK);
}

static int jb_ring_export(void) {
    unsigned row = 0;
    printf("{\"domain\":[");
    for (unsigned cap = 2; cap <= 8; cap *= 2)
        for (unsigned index = 0; index < cap + 2; index++)
            for (unsigned depth = 0; depth <= cap; depth++)
                for (unsigned small = 0; small < 2; small++)
                    printf("%s[%u,%u,%u,%u]", row++ ? "," : "", cap, index, depth, small);
    row = 0;
    printf("],\"rows\":[");
    for (unsigned cap = 2; cap <= 8; cap *= 2)
        for (unsigned index = 0; index < cap + 2; index++)
            for (unsigned depth = 0; depth <= cap; depth++)
                for (unsigned small = 0; small < 2; small++) {
                    jb_serving_test t;
                    jb_ring_start(&t, cap);
                    jb_serving_id id = jb_serving_test_submit(&t, "ring");
                    jb_serving_job *j = &t.server->jobs[id.slot];
                    uint64_t w = index < cap    ? 2 * cap + index
                                 : index == cap ? UINT64_MAX - 1
                                                : UINT64_MAX;
                    uint64_t r = w - depth;
                    memset(j->ring, 0, t.server->stride * cap);
                    for (unsigned k = 0; k < depth; k++) {
                        jb_serving_chunk *c =
                            (void *)(j->ring + ((r + k) & (cap - 1)) * t.server->stride);
                        *c = (jb_serving_chunk){r + k, JB_INFER_EVENT_RESULT, 2};
                        memcpy(c + 1, "OL", 2);
                    }
                    atomic_store(&j->written, w);
                    atomic_store(&j->read, r);
                    j->sequence = w;
                    jb_infer_event_v1 event;
                    JB_INFER_INIT(event);
                    char source[] = "NW";
                    event.kind = JB_INFER_EVENT_RESULT;
                    event.sequence = w;
                    event.json = (jb_infer_bytes){source, 2};
                    jb_ring_job = j;
                    jb_ring_write = w;
                    jb_ring_read = r;
                    jb_ring_role = 1;
                    (void)jb_serving_emit(j, &event);
                    unsigned accepted = atomic_load(&j->written) == w + 1;
                    memset(source, 'X', 2);
                    unsigned slot = cap;
                    if (accepted)
                        for (unsigned k = 0; k < cap; k++) {
                            jb_serving_chunk *c = (void *)(j->ring + k * t.server->stride);
                            if (c->sequence == w && c->bytes == 2 && !memcmp(c + 1, "NW", 2))
                                slot = k;
                        }
                    char buffer[8] = "??";
                    size_t bytes = 99;
                    uint32_t kind = 99;
                    uint64_t seq = 99;
                    jb_ring_buffer = buffer;
                    jb_ring_sequence = &seq;
                    jb_ring_kind = &kind;
                    jb_ring_role = 2;
                    jb_serving_status status = jb_serving_read(
                        t.server, id, buffer, small ? 1 : sizeof buffer, &bytes, &kind, &seq);
                    unsigned consumed = atomic_load(&j->read) - r;
                    unsigned intact =
                        status == JB_SERVING_OK
                            ? bytes == 2 && seq == r && kind == JB_INFER_EVENT_RESULT &&
                                  !memcmp(buffer, depth ? "OL" : "NW", 2)
                            : !memcmp(buffer, "??", 2) && seq == 99 && kind == 99 &&
                                  bytes == (status == JB_SERVING_SMALL_BUFFER ? 2 : 0);
                    printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u]", row++ ? "," : "", cap, index, depth,
                           small, accepted, (unsigned)status, consumed, intact, slot);
                    jb_ring_job = NULL;
                    jb_ring_role = 0;
                    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
                    jb_serving_poll(t.server);
                    jb_serving_test_end(&t);
                }
    printf("],\"edges\":%u,\"order\":%u,\"seen\":%u}\n", jb_ring_edges, jb_ring_order,
           jb_ring_seen);
    return 0;
}

/* A test-only blocking notifier supplies a deterministic worker/loop schedule. */
static unsigned jb_ring_notified, jb_ring_acknowledged;

static int jb_ring_notify(void *context) {
    jb_serving_test *t = context;
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    unsigned n = ++jb_ring_notified;
    assert(!pthread_cond_broadcast(&t->changed));
    while (jb_ring_acknowledged < n)
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &deadline));
    assert(!pthread_mutex_unlock(&t->gate));
    return 0;
}

static void jb_ring_wait(jb_serving_test *t, unsigned n) {
    struct timespec d;
    assert(!clock_gettime(CLOCK_REALTIME, &d));
    d.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    while (jb_ring_notified < n)
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &d));
    assert(!pthread_mutex_unlock(&t->gate));
}

static void jb_ring_ack(jb_serving_test *t, unsigned n) {
    assert(!pthread_mutex_lock(&t->gate));
    jb_ring_acknowledged = n;
    assert(!pthread_cond_broadcast(&t->changed));
    assert(!pthread_mutex_unlock(&t->gate));
}

static void jb_ring_concurrent(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.events = 32;
    t.payload = "\xc3\xa9"; /* fixed two-byte events, not decision answers */
    jb_serving_config c = jb_serving_test_config(&t);
    c.ring_slots = 2;
    c.notify = jb_ring_notify;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_OK);
    jb_serving_id id = jb_serving_test_submit(&t, "ring");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    for (unsigned i = 0; i < 32; i++) {
        jb_ring_wait(&t, i + 1);
        char buffer[8];
        size_t bytes;
        uint32_t kind;
        uint64_t seq;
        assert(jb_serving_read(t.server, id, buffer, 1, &bytes, &kind, &seq) ==
                   JB_SERVING_SMALL_BUFFER &&
               bytes == 2);
        assert(jb_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &seq) ==
               JB_SERVING_OK);
        assert(bytes == 2 && seq == i && kind == JB_INFER_EVENT_RESULT &&
               !memcmp(buffer, "\xc3\xa9", 2));
        assert(!jb_serving_ack(t.server));
        jb_ring_ack(&t, i + 1);
    }
    jb_ring_wait(&t, 33);
    assert(jb_serving_test_get(&t, id).cleanup_complete);
    assert(!jb_serving_ack(t.server));
    jb_ring_ack(&t, 33);
    assert(!pthread_join(worker, NULL));
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_ring_full(void) {
    jb_serving_test t;
    jb_ring_start(&t, 2);
    t.events = 3;
    t.payload = "\xc3\xa9";
    jb_serving_id id = jb_serving_test_submit(&t, "ring");
    jb_serving_test_dispatch(&t, id);
    assert(jb_serving_worker_step(t.server) == JB_SERVING_OK);
    jb_serving_result result = jb_serving_test_get(&t, id);
    assert(result.cleanup_complete && result.reason == JB_SERVING_REASON_BACKPRESSURE);
    for (unsigned i = 0; i < 2; i++) {
        char b[8];
        size_t n;
        uint32_t k;
        uint64_t q;
        assert(jb_serving_read(t.server, id, b, sizeof b, &n, &k, &q) == JB_SERVING_OK && q == i &&
               n == 2 && !memcmp(b, "\xc3\xa9", 2));
    }
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_poll(t.server);
    /* Three events from one decision are a provider fault, so the worker stopped
     * serving; rebinding is the documented recovery before slot reuse. */
    assert(!jb_serving_ready(t.server));
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_OK);
    jb_serving_id next = jb_serving_test_submit(&t, "ring");
    assert(next.slot == id.slot && next.generation != id.generation);
    char b[8];
    size_t n;
    uint32_t k;
    uint64_t q;
    assert(jb_serving_read(t.server, id, b, sizeof b, &n, &k, &q) == JB_SERVING_STALE);
    assert(jb_serving_read(t.server, next, b, sizeof b, &n, &k, &q) == JB_SERVING_EMPTY);
    assert(jb_serving_retire(t.server, next) == JB_SERVING_OK);
    jb_serving_poll(t.server);
    jb_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export"))
        return jb_ring_export();
    jb_ring_concurrent();
    jb_ring_full();
    puts("SPSC ring schedules passed");
    return 0;
}
