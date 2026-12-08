/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 23eecb5 test/formal_deadlines.c; shared-component candidate.
 * Adapted: Jev Bush's emit keeps the complete result when a stop is recorded
 * during the callback, so the race table replaces callback cancellation with
 * the late-success, accepted-after-completion, failed-late and emit-deadline
 * schedules; each row also reports whether the result is readable.
 * Real core/public provider, barrier-controlled loop/worker schedules.
 * No private mutation in schedules; private queue observation only in export. */
#include "serving_provider.h"
#include "../src/serving/transports/keel/deadline.h"
#include "../src/serving/core.c"

static unsigned jb_deadline_reason(unsigned reason) {
    return reason == JB_SERVING_REASON_NONE       ? 0
           : reason == JB_SERVING_REASON_CANCEL   ? 1
           : reason == JB_SERVING_REASON_DEADLINE ? 2
           : reason == JB_SERVING_REASON_PROVIDER ? 3
                                                  : 99;
}

static void jb_deadline_stop(jb_serving_test *t, jb_serving_id id, unsigned cause) {
    if (!cause) {
        atomic_store(&t->now, 10000);
        jb_serving_tick(t->server);
    } else
        (void)jb_serving_cancel(t->server, id, JB_SERVING_REASON_CANCEL, NULL, NULL);
}

static void jb_deadline_schedules(void) {
    const unsigned stages[] = {JB_TEST_CREATE, JB_TEST_RUN, JB_TEST_RESULT, JB_TEST_CLOSE};
    printf("\"schedules\":[");
    for (unsigned k = 0; k < 64; k++) {
        unsigned stage = k % 4, cause = k / 4 % 2, fail = k / 8 % 2, detached = k / 16 % 2,
                 twice = k / 32;
        jb_serving_test t;
        jb_serving_test_init(&t);
        t.pause = stages[stage];
        t.close_fail = fail;
        jb_serving_test_start(&t);
        jb_serving_id id = jb_serving_test_submit(&t, "deadline");
        jb_serving_test_dispatch(&t, id);
        pthread_t worker = jb_serving_test_thread(&t);
        jb_serving_test_wait(&t, stages[stage]);
        jb_deadline_stop(&t, id, cause);
        if (twice)
            jb_deadline_stop(&t, id, !cause);
        if (detached)
            assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        unsigned live = (unsigned)t.owners;
        jb_serving_test_release(&t, stages[stage]);
        assert(!pthread_join(worker, NULL));
        jb_serving_result r = jb_serving_test_get(&t, id);
        jb_serving_poll(t.server);
        unsigned retained = (unsigned)t.owners;
        if (fail)
            jb_serving_test_step(&t); /* retry close, never rerun native generation */
        if (detached)
            jb_serving_poll(t.server);
        else
            assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        unsigned released = t.owners == 0;
        assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
        assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
               JB_SERVING_OK);
        jb_serving_envelope e = jb_serving_test_envelope(&t, "replacement");
        e.deadline_ns = atomic_load(&t.now) + 9000;
        jb_serving_id next;
        assert(jb_serving_submit(t.server, &e, &next) == JB_SERVING_OK);
        unsigned stale = jb_serving_cancel(t.server, id, JB_SERVING_REASON_DEADLINE, NULL, NULL) ==
                         JB_SERVING_STALE;
        jb_serving_result fresh;
        unsigned untouched = jb_serving_result_get(t.server, next, &fresh) == JB_SERVING_NOT_READY;
        assert(jb_serving_retire(t.server, next) == JB_SERVING_OK);
        printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", k ? "," : "", k,
               jb_deadline_reason(r.reason), r.native_called, r.native_status == JB_ERROR_CANCELLED,
               r.cleanup_complete, live, retained, released, stale, untouched,
               atomic_load(&t.runs));
        jb_serving_test_end(&t);
    }
    printf("]");
}

typedef struct {
    jb_serving_test *test;
    jb_serving_id id;
    unsigned reason;
    jb_serving_status status;
} jb_deadline_task;

static void *jb_deadline_cancel_thread(void *context) {
    jb_deadline_task *task = context;
    task->status = jb_serving_cancel(task->test->server, task->id, task->reason, NULL, NULL);
    return NULL;
}

/* Rows 0-1: the loop records its stop and blocks in native cancel; the run
 * completes and emits; cancel then finds the run sealed (TOO_LATE), so the
 * provisional stop is discarded and the kept result is readable.
 * Rows 2-3: the stop lands after the result was kept but before the run is
 * sealed; native cancel accepts it, the run still returns success, and the
 * stop decides the terminal reason.
 * Rows 4-5: the run fails; a stop arriving after the seal keeps its cause.
 * Row 6: the deadline passes while the run emits; emit records it and keeps
 * the result, and the deadline decides. */
static void jb_deadline_races(void) {
    printf(",\"races\":[");
    for (unsigned k = 0; k < 7; k++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        unsigned reason = k & 1 ? JB_SERVING_REASON_CANCEL : JB_SERVING_REASON_DEADLINE;
        unsigned held = k < 2   ? JB_TEST_RUN | JB_TEST_CANCEL | JB_TEST_RESULT
                        : k < 4 ? JB_TEST_NOTIFY
                        : k < 6 ? JB_TEST_RESULT
                                : JB_TEST_RUN;
        t.pause = held;
        if (k == 4 || k == 5)
            t.run_fail = JB_ERROR_INTERNAL;
        jb_serving_test_start(&t);
        jb_serving_id id = jb_serving_test_submit(&t, "race");
        jb_serving_test_dispatch(&t, id);
        pthread_t worker = jb_serving_test_thread(&t);
        jb_deadline_task task = {&t, id, reason, JB_SERVING_INVALID};
        if (k < 2) {
            jb_serving_test_wait(&t, JB_TEST_RUN);
            if (!k)
                atomic_store(&t.now, 10000);
            pthread_t loop;
            assert(!pthread_create(&loop, NULL, jb_deadline_cancel_thread, &task));
            jb_serving_test_wait(&t, JB_TEST_CANCEL);
            jb_serving_test_release(&t, JB_TEST_RUN);
            jb_serving_test_wait(&t, JB_TEST_RESULT); /* result kept; provider sealed */
            jb_serving_test_release(&t, JB_TEST_RESULT);
            jb_serving_test_release(&t, JB_TEST_CANCEL);
            assert(!pthread_join(loop, NULL));
        } else if (k < 6) {
            jb_serving_test_wait(&t, held);
            (void)jb_deadline_cancel_thread(&task);
            jb_serving_test_release(&t, held);
        } else {
            jb_serving_test_wait(&t, JB_TEST_RUN);
            atomic_store(&t.now, 10000); /* no loop tick: only emit observes it */
            task.status = JB_SERVING_OK;
            jb_serving_test_release(&t, JB_TEST_RUN);
        }
        assert(!pthread_join(worker, NULL));
        jb_serving_result r = jb_serving_test_get(&t, id);
        char event[4096];
        size_t bytes = 0;
        uint32_t kind = 0;
        uint64_t sequence = 0;
        unsigned kept = jb_serving_read(t.server, id, event, sizeof event, &bytes, &kind,
                                        &sequence) == JB_SERVING_OK &&
                        kind == JB_INFER_EVENT_RESULT && bytes;
        printf("%s[%u,%u,%u,%u,%u,%u]", k ? "," : "", k, task.status == JB_SERVING_TOO_LATE,
               jb_deadline_reason(r.reason), r.native_status == JB_ERROR_CANCELLED,
               r.cleanup_complete, kept);
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
    printf("]");
}

static void jb_deadline_arithmetic(void) {
    const uint64_t times[] = {
        0, 1, 1000, UINT64_MAX - 101, UINT64_MAX - 100, UINT64_MAX - 1, UINT64_MAX};
    const uint64_t waits[] = {1, 100, UINT64_MAX};
    printf(",\"arithmetic\":[");
    for (unsigned k = 0; k < 147; k++) {
        uint64_t now = times[k / 21], wait = waits[k / 7 % 3];
        uint64_t deadlines[] = {
            0,         1, 1000, now, now ? now - 1 : 0, now < UINT64_MAX ? now + 1 : UINT64_MAX,
            UINT64_MAX};
        uint64_t deadline = deadlines[k % 7];
        jb_serving_test t;
        jb_serving_test_init(&t);
        atomic_store(&t.now, now);
        jb_serving_config config = jb_serving_test_config(&t);
        config.queue_wait_ns = wait;
        assert(jb_serving_create(&config, &t.server) == JB_SERVING_OK);
        assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
               JB_SERVING_OK);
        jb_serving_envelope e = jb_serving_test_envelope(&t, "clock");
        e.deadline_ns = deadline;
        jb_serving_id id;
        jb_serving_status status = jb_serving_submit(t.server, &e, &id);
        bool admitted = status == JB_SERVING_OK;
        uint64_t queue = admitted ? t.server->jobs[id.slot].queue_deadline : 0;
        printf("%s[%u,%u,%llu]", k ? "," : "", k, admitted, (unsigned long long)queue);
        if (admitted)
            assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        else
            e.release(e.owner, e.owner);
        jb_serving_test_end(&t);
    }
    printf("]");
}

static void jb_deadline_transport(void) {
    const uint64_t times[] = {0,         1, 1000, UINT64_MAX - 22, UINT64_MAX - 21, UINT64_MAX - 1,
                              UINT64_MAX};
    const uint32_t waits[] = {0, 1, 20, INT32_MAX, UINT32_MAX};
    printf(",\"transport\":[");
    for (unsigned k = 0; k < 35; k++) {
        uint64_t cutoff = 99;
        bool ok = jb_keel_deadline_after(times[k / 5], waits[k % 5], &cutoff);
        printf("%s[%u,%llu,%u,%u,%llu]", k ? "," : "", k, (unsigned long long)times[k / 5],
               waits[k % 5], ok, (unsigned long long)cutoff);
    }
    assert(!jb_keel_deadline_after(1, 1, NULL));
    printf("]");
}

int main(int argc, char **argv) {
    (void)argv;
    assert(argc == 1 || argc == 2);
    printf("{");
    jb_deadline_schedules();
    jb_deadline_races();
    jb_deadline_arithmetic();
    jb_deadline_transport();
    puts("}");
    return 0;
}
