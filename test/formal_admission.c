/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_admission.c; shared-component candidate.
 * Adapted: a stopping active job leaves the core ready (BUSY, not NOT_READY).
 * Actual core guard exports plus public-API scheduling regressions.
 * Private stack states are only guard inputs; they do not simulate native work. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static unsigned jb_admission_dispatch_code(jb_serving_status status) {
    return status == JB_SERVING_OK          ? 1
           : status == JB_SERVING_NOT_READY ? 2
           : status == JB_SERVING_BUSY      ? 3
           : status == JB_SERVING_EMPTY     ? 4
                                            : 9;
}

static void jb_admission_export(void) {
    printf("{\"dispatch_domain\":[");
    for (unsigned mask = 0; mask < 128; mask++)
        printf("%s%u", mask ? "," : "", mask);
    printf("],\"cancel_domain\":[0,1,2,3,4,5,6,7],\"dispatch\":[");
    for (unsigned mask = 0; mask < 128; mask++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving s = {0};
        jb_serving_job jobs[2] = {0};
        s.jobs = jobs;
        s.config = jb_serving_test_config(&t);
        s.config.retained = 2;
        s.queued = 1;
        atomic_init(&s.bound, !!(mask & 1));
        atomic_init(&s.healthy, !!(mask & 2));
        atomic_init(&s.draining, !!(mask & 4));
        atomic_init(&s.active, (mask & 8) ? 2 : 0);
        atomic_init(&s.worker_busy, !!(mask & 16));
        atomic_init(&jobs[1].reason,
                    mask & 64 ? JB_SERVING_REASON_CANCEL : 0); /* independent active-guard input */
        jb_serving_job *j = jobs;
        j->server = &s;
        j->used = true;
        j->generation = 1;
        j->phase = JB_SERVING_QUEUED;
        j->queue_deadline = 1100;
        j->envelope.deadline_ns = 10000;
        j->admitted_at = 1000;
        atomic_init(&j->terminal, false);
        atomic_init(&j->done, false);
        atomic_init(&j->reason, 0);
        atomic_store(&t.now, mask & 32 ? 1100 : 1099);
        jb_serving_id id;
        unsigned code = jb_admission_dispatch_code(jb_serving_dispatch(&s, &id));
        printf("%s[%u,%u,%u,%u]", mask ? "," : "", mask, code, s.queued,
               (unsigned)atomic_load(&j->terminal));
        jb_serving_test_end(&t);
    }
    printf("],\"cancel\":[");
    for (unsigned mask = 0; mask < 8; mask++) {
        jb_serving s = {0};
        jb_serving_job j = {0};
        jb_serving_test t;
        jb_serving_test_init(&t);
        s.jobs = &j;
        s.config = jb_serving_test_config(&t);
        s.config.retained = 1;
        j.used = !!(mask & 1);
        j.generation = 2;
        j.phase = mask & 4 ? JB_SERVING_TERMINAL : JB_SERVING_QUEUED;
        j.server = &s;
        j.admitted_at = 1000;
        atomic_init(&j.reason, 0);
        atomic_init(&j.terminal, !!(mask & 4));
        atomic_init(&j.done, !!(mask & 4));
        s.queued = j.used && !(mask & 4);
        jb_serving_status status = jb_serving_cancel(&s, (jb_serving_id){0, mask & 2 ? 2 : 1},
                                                     JB_SERVING_REASON_CANCEL, NULL, NULL);
        unsigned code = status == JB_SERVING_OK         ? 1
                        : status == JB_SERVING_STALE    ? 2
                        : status == JB_SERVING_TOO_LATE ? 3
                                                        : 9;
        printf("%s[%u,%u,%u]", mask ? "," : "", mask, code, s.queued);
        jb_serving_test_end(&t);
    }
    puts("]}");
}

static void jb_admission_metrics(jb_serving_test *t, unsigned queued, unsigned retained) {
    jb_serving_metrics m;
    assert(jb_serving_metrics_get(t->server, &m) == JB_SERVING_OK);
    assert(m.queued == queued && m.retained == retained);
}

static void jb_admission_fifo(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    jb_serving_id a = jb_serving_test_submit(&t, "alice");
    jb_serving_id b = jb_serving_test_submit(&t, "bob");
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
           JB_SERVING_TOO_LATE);
    jb_admission_metrics(&t, 1, 2);
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    jb_serving_id c = jb_serving_test_submit(&t, "alice");
    assert(c.slot == a.slot && c.generation > b.generation);
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
           JB_SERVING_STALE);
    jb_admission_metrics(&t, 2, 2);
    jb_serving_test_dispatch(&t, b); /* generation order, not physical slot order */
    jb_serving_test_step(&t);
    jb_serving_test_dispatch(&t, c);
    jb_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 2 && atomic_load(&t.creates) == 2);
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, c) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_admission_deadlines(void) {
    for (unsigned mode = 0; mode < 4; mode++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_test_start(&t);
        jb_serving_envelope e = jb_serving_test_envelope(&t, "alice");
        if (mode == 3)
            e.deadline_ns = 1005; /* total deadline wins over longer queue allowance */
        jb_serving_id id, dispatched;
        assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_OK);
        if (mode == 0 || mode == 3) {
            atomic_store(&t.now, mode ? 1005 : 1100);
            assert(jb_serving_dispatch(t.server, &dispatched) == JB_SERVING_EMPTY);
        } else {
            atomic_store(&t.now, 1099);
            jb_serving_test_dispatch(&t, id);
            atomic_store(&t.now, mode == 1 ? 1100 : 10000);
            jb_serving_test_step(&t);
        }
        jb_serving_result r = jb_serving_test_get(&t, id);
        assert(r.cleanup_complete);
        assert(r.reason == (mode == 1 ? JB_SERVING_REASON_NONE : JB_SERVING_REASON_DEADLINE));
        assert(atomic_load(&t.creates) == (mode == 1 ? 1u : 0u));
        assert(atomic_load(&t.runs) == (mode == 1 ? 1u : 0u));
        jb_serving_tick(t.server);
        jb_serving_tick(t.server);
        jb_admission_metrics(&t, 0, 1); /* repeated ticks cannot release queue twice */
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
}

static void jb_admission_cancel_handoff(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_CREATE;
    jb_serving_test_start(&t);
    jb_serving_id a = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, a);
    pthread_t thread = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_CREATE);
    jb_serving_id b = jb_serving_test_submit(&t, "bob"), next;
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    /* A stopping active job keeps the core ready; the slot is merely busy. */
    assert(jb_serving_ready(t.server));
    assert(jb_serving_dispatch(t.server, &next) == JB_SERVING_BUSY);
    assert(jb_serving_cancel(t.server, b, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    jb_admission_metrics(&t, 0, 2);
    jb_serving_id c = jb_serving_test_submit(&t, "carol"); /* admitted while a unwinds */
    jb_admission_metrics(&t, 1, 3);
    jb_serving_test_release(&t, JB_TEST_CREATE);
    assert(!pthread_join(thread, NULL));
    assert(atomic_load(&t.creates) == 1 && !atomic_load(&t.runs));
    assert(jb_serving_test_get(&t, a).cleanup_complete);
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    t.pause = 0;
    jb_serving_test_dispatch(&t, c);
    jb_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 1);
    assert(jb_serving_retire(t.server, c) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_admission_reject(jb_serving_test *t, const char *principal,
                                jb_serving_status wanted) {
    jb_serving_envelope e = jb_serving_test_envelope(t, principal);
    jb_serving_id id = {99, 99};
    size_t owners = t->owners;
    jb_serving_metrics before, after;
    assert(jb_serving_metrics_get(t->server, &before) == JB_SERVING_OK);
    assert(jb_serving_submit(t->server, &e, &id) == wanted);
    assert(!id.slot && !id.generation && t->owners == owners);
    assert(jb_serving_metrics_get(t->server, &after) == JB_SERVING_OK);
    assert(after.queued == before.queued && after.retained == before.retained &&
           after.admitted == before.admitted);
    e.release(e.owner, e.owner);
}

static void jb_admission_charges(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    t.fail_at = t.allocations + 1;
    jb_admission_reject(&t, "alice", JB_SERVING_MEMORY);
    t.fail_at = 0;
    jb_serving_id a = jb_serving_test_submit(&t, "alice");
    jb_serving_id b = jb_serving_test_submit(&t, "alice");
    jb_serving_id c = jb_serving_test_submit(&t, "bob");
    jb_admission_reject(&t, "carol", JB_SERVING_GLOBAL_FULL);
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    jb_admission_metrics(&t, 2, 3);
    jb_admission_reject(&t, "alice", JB_SERVING_PRINCIPAL_FULL);
    jb_serving_id d = jb_serving_test_submit(&t, "carol");
    assert(jb_serving_cancel(t.server, c, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    jb_admission_metrics(&t, 2, 4);
    jb_admission_reject(&t, "dave", JB_SERVING_GLOBAL_FULL); /* retained, not queue limit */
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    jb_serving_id e = jb_serving_test_submit(&t, "alice");
    jb_admission_metrics(&t, 3, 4);
    jb_serving_shutdown(t.server);
    jb_serving_id ids[] = {b, c, d, e};
    for (unsigned n = 0; n < 4; n++)
        assert(jb_serving_retire(t.server, ids[n]) == JB_SERVING_OK);
    assert(!atomic_load(&t.creates));
    jb_serving_test_end(&t);
}

static void jb_admission_shutdown(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    jb_serving_id ids[3];
    for (unsigned i = 0; i < 3; i++)
        ids[i] = jb_serving_test_submit(&t, i ? "bob" : "alice");
    jb_serving_shutdown(t.server);
    jb_serving_shutdown(t.server);
    jb_admission_metrics(&t, 0, 3);
    jb_serving_envelope e = jb_serving_test_envelope(&t, "carol");
    jb_serving_id out = {99, 99};
    assert(jb_serving_submit(t.server, &e, &out) == JB_SERVING_NOT_READY);
    assert(!out.slot && !out.generation && t.owners == 4);
    e.release(e.owner, e.owner); /* rejected input still belongs to caller */
    assert(jb_serving_dispatch(t.server, &out) == JB_SERVING_NOT_READY);
    for (unsigned i = 0; i < 3; i++) {
        assert(jb_serving_test_get(&t, ids[i]).reason == JB_SERVING_REASON_SHUTDOWN);
        assert(jb_serving_retire(t.server, ids[i]) == JB_SERVING_OK);
    }
    assert(!atomic_load(&t.creates));
    jb_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--export")) {
        jb_admission_export();
        return 0;
    }
    jb_admission_fifo();
    jb_admission_deadlines();
    jb_admission_cancel_handoff();
    jb_admission_charges();
    jb_admission_shutdown();
    puts("admission: FIFO reuse, stale cancellation, queue/total deadlines, creation handoff and "
         "shutdown passed");
    return 0;
}
