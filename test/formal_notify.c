/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_notify.c; shared-component candidate.
 * Adapted: a decision publishes exactly one result event, fixed two-byte
 * payload from the provider double; wakes from it and from completion coalesce.
 * Instrument only the pending exchange boundary; include the production core.
 * Export full acknowledgement guard inputs, then drive public-entry races. */
#include "serving_provider.h"
static atomic_bool *jb_notify_pending;
typedef void (*jb_notify_clear_fn)(void);
static jb_notify_clear_fn jb_notify_after_clear;
static unsigned jb_notify_clear_acquires;

static bool jb_notify_exchange(atomic_bool *object, bool value, memory_order order) {
    bool previous = atomic_exchange_explicit(object, value, order);
    if (object == jb_notify_pending && !value) {
        jb_notify_clear_acquires = order == memory_order_acquire || order == memory_order_acq_rel ||
                                   order == memory_order_seq_cst;
        if (jb_notify_after_clear)
            jb_notify_after_clear();
    }
    return previous;
}

#undef atomic_exchange_explicit
#define atomic_exchange_explicit(object, value, order) jb_notify_exchange(object, value, order)
#include "../src/serving/core.c"
#undef atomic_exchange_explicit
#define JB_NOTIFY_CHECK(x)                                                                         \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "formal-notify:%d: %s\n", __LINE__, #x);                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static jb_serving_test *jb_notify_test;
static pthread_t jb_notify_worker;

static void jb_notify_publish_output(void) {
    jb_serving_test_release(jb_notify_test, JB_TEST_RUN);
    jb_serving_test_wait(jb_notify_test, JB_TEST_NOTIFY);
}

static void jb_notify_finish_cleanup(void) {
    jb_serving_test_release(jb_notify_test, JB_TEST_CLOSE);
    assert(!pthread_join(jb_notify_worker, NULL));
}

static int jb_notify_export(void) {
    printf("{\"domain\":[");
    for (unsigned state = 0; state < 64; state++)
        printf("%s%u", state ? "," : "", state);
    printf("],\"rows\":[");
    unsigned all_acquire = 1;
    for (unsigned state = 0; state < 64; state++) {
        jb_serving s = {0};
        jb_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        atomic_init(&s.pending, true);
        j.used = (state & 1) != 0;
        j.observed = (state & 4) != 0;
        j.observed_done = (state & 16) != 0;
        atomic_init(&j.terminal, (state & 2) != 0);
        atomic_init(&j.done, (state & 8) != 0);
        atomic_init(&j.read, 0);
        atomic_init(&j.written, (state & 32) != 0);
        jb_notify_pending = &s.pending;
        jb_notify_clear_acquires = 0;
        unsigned decision = (unsigned)jb_serving_ack(&s);
        all_acquire &= jb_notify_clear_acquires;
        printf("%s[%u,%u]", state ? "," : "", state, decision);
    }
    printf("],\"clear_acquires\":%u}\n", all_acquire);
    jb_notify_pending = NULL;
    return 0;
}

static int jb_notify_output_race(unsigned schedule) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN | JB_TEST_NOTIFY;
    t.payload = "\xc3\xa9"; /* fixed two-byte result event, not decision answers */
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    jb_notify_test = &t;
    jb_notify_pending = &t.server->pending;
    if (schedule == 0)
        jb_notify_publish_output(); /* publish/exchange before clear */
    if (schedule == 1)
        jb_notify_after_clear = jb_notify_publish_output;
    int ready = jb_serving_ack(t.server);
    jb_notify_after_clear = NULL;
    jb_notify_pending = NULL;
    if (schedule < 2) {
        JB_NOTIFY_CHECK(ready); /* publication cannot be hidden by coalescing */
    } else {
        JB_NOTIFY_CHECK(!ready);
        jb_notify_publish_output(); /* publication after empty scan must notify */
        JB_NOTIFY_CHECK(atomic_load(&t.notices) == 1);
        JB_NOTIFY_CHECK(jb_serving_ack(t.server));
    }
    jb_serving_test_release(&t, JB_TEST_NOTIFY);
    JB_NOTIFY_CHECK(!pthread_join(worker, NULL));
    JB_NOTIFY_CHECK(jb_serving_ack(t.server));
    JB_NOTIFY_CHECK(atomic_load(&t.notices) == 1); /* wakes coalesce, data does not */
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    for (unsigned i = 0; i < t.events; i++) {
        JB_NOTIFY_CHECK(jb_serving_read(t.server, id, data, sizeof data, &bytes, &kind,
                                        &sequence) == JB_SERVING_OK);
        JB_NOTIFY_CHECK(sequence == i && bytes == 2 && !memcmp(data, "\xc3\xa9", 2));
        JB_NOTIFY_CHECK(kind == JB_INFER_EVENT_RESULT);
    }
    JB_NOTIFY_CHECK(jb_serving_ack(t.server)); /* terminal is still unobserved */
    JB_NOTIFY_CHECK(jb_serving_test_get(&t, id).cleanup_complete);
    JB_NOTIFY_CHECK(!jb_serving_ack(t.server) && !jb_serving_ack(t.server));
    JB_NOTIFY_CHECK(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
    return 0;
}

static int jb_notify_cleanup_race(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.close_fail = 1;
    t.payload = "\xc3\xa9"; /* fits the read buffer, so the drain below empties the ring */
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    JB_NOTIFY_CHECK(jb_serving_worker_step(t.server) == JB_SERVING_PROVIDER_ERROR);
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    while (jb_serving_read(t.server, id, data, sizeof data, &bytes, &kind, &sequence) ==
           JB_SERVING_OK) {
    }
    JB_NOTIFY_CHECK(atomic_load(&t.server->jobs[id.slot].read) == 1);
    JB_NOTIFY_CHECK(!jb_serving_test_get(&t, id).cleanup_complete);
    JB_NOTIFY_CHECK(!jb_serving_ack(t.server));
    t.pause = JB_TEST_CLOSE;
    jb_notify_worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_CLOSE);
    jb_notify_test = &t;
    jb_notify_pending = &t.server->pending;
    jb_notify_after_clear = jb_notify_finish_cleanup;
    JB_NOTIFY_CHECK(jb_serving_ack(t.server));
    jb_notify_after_clear = NULL;
    jb_notify_pending = NULL;
    JB_NOTIFY_CHECK(jb_serving_test_get(&t, id).cleanup_complete);
    JB_NOTIFY_CHECK(!jb_serving_ack(t.server));
    JB_NOTIFY_CHECK(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
    return 0;
}

static int jb_notify_failure(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    atomic_store(&t.notify_fail, true);
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    jb_serving_test_step(&t);
    JB_NOTIFY_CHECK(!jb_serving_ready(t.server));
    JB_NOTIFY_CHECK(t.owners == 1 && jb_serving_ack(t.server));
    JB_NOTIFY_CHECK(jb_serving_test_get(&t, id).cleanup_complete);
    JB_NOTIFY_CHECK(jb_serving_retire(t.server, id) == JB_SERVING_OK && !t.owners);
    jb_serving_test_end(&t);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export"))
        return jb_notify_export();
    JB_NOTIFY_CHECK(argc == 1);
    for (unsigned schedule = 0; schedule < 3; schedule++)
        JB_NOTIFY_CHECK(!jb_notify_output_race(schedule));
    JB_NOTIFY_CHECK(!jb_notify_cleanup_race());
    JB_NOTIFY_CHECK(!jb_notify_failure());
    puts("notification publication/clear/scan, cleanup and failure regressions passed");
    return 0;
}
