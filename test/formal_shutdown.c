/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_shutdown.c; shared-component candidate.
 * Adapted: the two-client transport comes from formal_http_fixture.h; a
 * response is one collected OpenJev result, so the drained client is checked
 * for that result instead of SSE frames, and a result whose close failed once
 * is answered 503 (nothing was streamed before cleanup); no module unload
 * follows HTTP destroy.
 * Reuse the registered two-client transport; no parallel coordinator copy.
 * Include canonical core only for exhaustive private guard-state export. */
#include "formal_http_fixture.h"
#include "../src/serving/core.c"

enum { JB_SH_STEP = 1, JB_SH_UNBIND, JB_SH_EXIT };

typedef struct {
    jb_serving_test test;
    pthread_mutex_t gate;
    pthread_cond_t changed;
    pthread_t thread;
    unsigned command, completed, pause, failures, destroys, late_closes;
    bool ready, joined, timeout, deferred, transport_dead, drain, drained;
    jb_serving_status status;
} jb_shutdown_test;

static jb_shutdown_test *jb_shutdown_current;

static void *jb_shutdown_worker(void *context) {
    jb_shutdown_test *x = context;
    jb_serving_test *t = &x->test;
    assert(jb_serving_worker_bind(t->server, &jb_serving_test_api, &t->model, &t->session) ==
           JB_SERVING_OK);
    assert(!pthread_mutex_lock(&x->gate));
    x->ready = true;
    assert(!pthread_cond_broadcast(&x->changed));
    for (;;) {
        while (!x->command)
            assert(!pthread_cond_wait(&x->changed, &x->gate));
        unsigned command = x->command;
        x->command = 0;
        assert(!pthread_mutex_unlock(&x->gate));
        if (command == JB_SH_EXIT)
            return NULL;
        jb_serving_status status = command == JB_SH_STEP ? jb_serving_worker_step(t->server)
                                                         : jb_serving_worker_unbind(t->server);
        assert(!pthread_mutex_lock(&x->gate));
        x->status = status;
        x->completed++;
        assert(!pthread_cond_broadcast(&x->changed));
    }
}

static void jb_shutdown_send(jb_shutdown_test *x, unsigned command) {
    assert(!pthread_mutex_lock(&x->gate));
    assert(!x->command);
    x->command = command;
    assert(!pthread_cond_broadcast(&x->changed));
    assert(!pthread_mutex_unlock(&x->gate));
}

static jb_serving_status jb_shutdown_wait(jb_shutdown_test *x, unsigned count) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&x->gate));
    while (x->completed < count)
        assert(!pthread_cond_timedwait(&x->changed, &x->gate, &deadline));
    jb_serving_status status = x->status;
    assert(!pthread_mutex_unlock(&x->gate));
    return status;
}

static int jb_shutdown_wake(jb_transport *n) {
    (void)n;
    assert(!jb_shutdown_current->transport_dead);
    /* Both loop and worker may wake: do not mutate non-atomic counters here. */
    return 0;
}

static uint64_t jb_shutdown_progress(jb_transport *n, jb_transport_id id) {
    if (jb_shutdown_current->drain && !jb_shutdown_current->drained)
        return 0;
    return jb_flow_progress(n, id);
}

static size_t jb_shutdown_pending(jb_transport *n, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(n, id);
    return jb_shutdown_current->drain && !jb_shutdown_current->drained ? c->bytes : 0;
}

static jb_transport_status jb_shutdown_abort(jb_transport *n, jb_transport_id id) {
    if (id.slot >= 2 || !n->clients[id.slot].live ||
        n->clients[id.slot].generation != id.generation)
        return JB_TRANSPORT_CLOSED;
    if (n->clients[id.slot].aborts)
        return JB_TRANSPORT_OK; /* repeated abort request while close callback is pending */
    return jb_flow_abort(n, id);
}

static void jb_shutdown_transport_destroy(jb_transport **p) {
    jb_shutdown_test *x = jb_shutdown_current;
    assert(x->joined && !x->transport_dead);
    jb_transport *n = *p;
    assert(n->server && !n->server->running && !n->server->core);
    for (unsigned i = 0; i < 2; i++)
        if (n->clients[i].live && n->clients[i].aborts) {
            jb_flow_close(i, 0); /* queued close, context still alive during destroy */
            x->late_closes++;
        }
    x->transport_dead = true;
    x->destroys++;
    jb_flow_destroy(p);
}

static void jb_shutdown_busy(jb_shutdown_test *x) {
    jb_http_server *s = jb_flow_network->server, *saved = s;
    size_t live = x->test.live, bytes = x->test.bytes;
    assert(jb_http_destroy(&s) == JB_SERVING_BUSY && s == saved);
    assert(x->test.live == live && x->test.bytes == bytes && !x->destroys);
}

static void jb_shutdown_finish_native(jb_shutdown_test *x) {
    jb_serving_test_release(&x->test, x->pause);
    assert(jb_shutdown_wait(x, 1) == (x->failures ? JB_SERVING_PROVIDER_ERROR : JB_SERVING_OK));
    if (x->failures) {
        jb_serving_result r;
        jb_http_job *j = jb_http_lookup(jb_flow_network->server, jb_flow_id(0));
        assert(j && jb_serving_result_get(x->test.server, j->job, &r) == JB_SERVING_OK &&
               !r.cleanup_complete);
        jb_shutdown_send(x, JB_SH_STEP);
        assert(jb_shutdown_wait(x, 2) == JB_SERVING_OK);
    }
}

static jb_transport_status jb_shutdown_drain_run(jb_transport *n) {
    jb_shutdown_test *x = jb_shutdown_current;
    jb_flow_request(0);
    jb_shutdown_send(x, JB_SH_STEP);
    assert(jb_shutdown_wait(x, 1) == JB_SERVING_OK);
    jb_flow_tick();
    jb_flow_response(&n->clients[0]);
    assert(jb_shutdown_pending(n, jb_flow_id(0)) > 0);
    jb_http_stop(n->server);
    jb_http_stop(n->server);
    size_t live = x->test.live;
    for (unsigned i = 0; i < 3; i++) {
        jb_flow_tick();
        assert(!n->stopped && n->server->closing && !n->finished);
        assert(x->test.live == live && !n->clients[0].aborts);
    }
    jb_shutdown_busy(x);
    x->drained = true;
    assert(!jb_shutdown_pending(n, jb_flow_id(0)));
    jb_flow_close(0, 1);
    jb_flow_tick();
    assert(n->stopped && !n->server->failed && n->finished == 1);
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_shutdown_run(jb_transport *n) {
    jb_shutdown_test *x = jb_shutdown_current;
    jb_serving_test *t = &x->test;
    if (x->drain)
        return jb_shutdown_drain_run(n);
    n->clients[0].blocked = true;
    n->clients[0].defer_abort = x->deferred;
    /* A result is answered only after cleanup: a failed close answers 503. */
    n->clients[0].expected_status = x->pause == JB_TEST_RUN || x->failures ? 503 : 200;
    n->clients[1].expected_status = 503;
    jb_flow_request(0);
    jb_flow_request(1);
    jb_shutdown_send(x, JB_SH_STEP);
    jb_serving_test_wait(t, x->pause);
    jb_shutdown_busy(x); /* actual run() is active: destroy has no effects */
    jb_http_stop(n->server);
    jb_http_stop(n->server);
    assert(!n->server->closing); /* request and loop application are distinct */
    jb_flow_tick();
    assert(n->server->closing && !jb_serving_ready(t->server));
    jb_http_job *queued = jb_http_lookup(n->server, jb_flow_id(1));
    jb_serving_result r;
    assert(queued && jb_serving_result_get(t->server, queued->job, &r) == JB_SERVING_OK);
    assert(r.reason == JB_SERVING_REASON_SHUTDOWN && !r.native_called);
    assert(n->dispatches == 1); /* queued job never enters provider */
    jb_flow_close(1, 1);
    jb_flow_tick();
    assert(n->finished == 1);
    /* Fresh HTTP request after drain must be rejected, with no core admission. */
    memset(&n->clients[1], 0, sizeof n->clients[1]);
    n->clients[1].generation = 9;
    n->clients[1].live = true;
    n->clients[1].expected_status = 503;
    jb_serving_metrics before, after;
    assert(jb_serving_metrics_get(t->server, &before) == JB_SERVING_OK);
    jb_flow_request(1);
    assert(jb_serving_metrics_get(t->server, &after) == JB_SERVING_OK);
    assert(before.admitted == after.admitted && n->clients[1].finishing);
    jb_flow_close(1, 1);
    jb_serving_envelope e = jb_serving_test_envelope(t, "late");
    jb_serving_id id;
    assert(jb_serving_submit(t->server, &e, &id) == JB_SERVING_NOT_READY);
    e.release(e.owner, e.owner); /* rejection did not take ownership */
    jb_shutdown_busy(x);
    if (x->timeout) {
        atomic_fetch_add(&t->now, n->server->config.shutdown_ns + 1);
        jb_flow_tick();
        assert(n->stopped && n->server->failed);
        return JB_TRANSPORT_OK; /* HTTP reports failure and retains live state */
    }
    jb_shutdown_finish_native(x);
    jb_flow_tick();
    if (x->deferred && n->clients[0].live)
        jb_flow_close(0, 0);
    for (unsigned i = 0; i < 4 && !n->stopped; i++)
        jb_flow_tick();
    /* A failed close leaves the core unhealthy for good: the loop reports
     * failure so the process is replaced (0.5.1), even after the retry. */
    assert(n->stopped && n->server->failed == (x->failures != 0) && n->finished == 2);
    assert(jb_http_unusable(n->server) == (x->failures != 0));
    return JB_TRANSPORT_OK;
}

static void jb_shutdown_scenario(unsigned pause, unsigned failures, bool timeout, bool deferred) {
    jb_shutdown_test x = {0};
    x.pause = pause;
    x.failures = failures;
    x.timeout = timeout;
    x.deferred = deferred;
    x.drain = pause == 0;
    jb_shutdown_current = &x;
    assert(!pthread_mutex_init(&x.gate, NULL));
    assert(!pthread_cond_init(&x.changed, NULL));
    jb_transport_api_v1 api = jb_flow_api;
    api.run = jb_shutdown_run;
    api.wake = jb_shutdown_wake;
    api.abort_response = jb_shutdown_abort;
    api.progress = jb_shutdown_progress;
    api.pending = jb_shutdown_pending;
    api.destroy = jb_shutdown_transport_destroy;
    jb_flow_start_with_api(&x.test, &api);
    assert(jb_serving_worker_unbind(x.test.server) == JB_SERVING_OK);
    x.test.pause = pause;
    x.test.close_fail = failures;
    assert(!pthread_create(&x.thread, NULL, jb_shutdown_worker, &x));
    assert(!pthread_mutex_lock(&x.gate));
    struct timespec boot_deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &boot_deadline));
    boot_deadline.tv_sec += 10;
    while (!x.ready)
        assert(!pthread_cond_timedwait(&x.changed, &x.gate, &boot_deadline));
    assert(!pthread_mutex_unlock(&x.gate));
    jb_transport *n = jb_flow_network;
    jb_http_server *s = n->server;
    jb_serving_status want = timeout || failures ? JB_SERVING_PROVIDER_ERROR : JB_SERVING_OK;
    assert(jb_http_run(s) == want);
    if (timeout) {
        jb_shutdown_busy(&x); /* loop exit is not worker cleanup */
        jb_shutdown_busy(&x);
        assert(jb_serving_worker_unbind(x.test.server) == JB_SERVING_BUSY);
        jb_shutdown_finish_native(&x);
        /* Leave deferred close queued until transport destruction. */
        /* Retry destroy can retire jobs, but bound worker still owns core lifetime. */
        assert(jb_http_destroy(&s) == JB_SERVING_BUSY && s);
    }
    assert(!x.destroys && n->finished == (x.drain ? 1u : 2u));
    assert(jb_http_destroy(&s) == JB_SERVING_BUSY && s); /* bound, idle worker */
    jb_shutdown_send(&x, JB_SH_UNBIND);
    assert(jb_shutdown_wait(&x, failures ? 3 : 2) == JB_SERVING_OK);
    jb_shutdown_send(&x, JB_SH_EXIT);
    assert(!pthread_join(x.thread, NULL));
    x.joined = true;
    assert(jb_http_destroy(&s) == JB_SERVING_OK && !s);
    assert(x.late_closes == (timeout && deferred ? 1u : 0u));
    assert(jb_http_destroy(&s) == JB_SERVING_OK && x.destroys == 1);
    jb_http_stop(NULL); /* a freed non-NULL pointer is not a valid handle */
    x.test.server = NULL;
    assert(atomic_load(&x.test.runs) == 1 && atomic_load(&x.test.closes) == 1 + failures);
    jb_serving_test_end(&x.test);
    assert(!pthread_cond_destroy(&x.changed));
    assert(!pthread_mutex_destroy(&x.gate));
    jb_shutdown_current = NULL;
}

static void jb_shutdown_export(void) {
    printf("{\"core_domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],\"core\":[");
    for (unsigned state = 0; state < 16; state++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_config c = jb_serving_test_config(&t);
        jb_serving *s = NULL;
        assert(jb_serving_create(&c, &s) == JB_SERVING_OK);
        atomic_store(&s->bound, (state & 1) != 0);
        atomic_store(&s->worker_busy, (state & 2) != 0);
        s->retained = (state & 4) != 0;
        atomic_store(&s->pending, (state & 8) != 0);
        size_t live = t.live;
        jb_serving_status status = jb_serving_destroy(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, status == JB_SERVING_OK, t.live < live);
        if (s) {
            atomic_store(&s->bound, false);
            atomic_store(&s->worker_busy, false);
            atomic_store(&s->pending, false);
            s->retained = 0;
            assert(jb_serving_destroy(&s) == JB_SERVING_OK);
        }
        jb_serving_test_end(&t);
    }
    printf("],\"http_domain\":[0,1,2,3],\"http\":[");
    for (unsigned state = 0; state < 4; state++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_http_server *s = jb_flow_network->server;
        s->running = (state & 1) != 0;
        if (!(state & 2))
            assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
        size_t live = t.live;
        jb_serving_status status = jb_http_destroy(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, status == JB_SERVING_OK, t.live < live);
        if (s) {
            s->running = false;
            assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
            assert(jb_http_destroy(&s) == JB_SERVING_OK);
        }
        t.server = NULL;
        jb_serving_test_end(&t);
    }
    printf("],\"unbind_domain\":[0,1,2,3],\"unbind\":[");
    for (unsigned state = 0; state < 4; state++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_test_start(&t);
        atomic_store(&t.server->active, (state & 1) != 0);
        atomic_store(&t.server->worker_busy, (state & 2) != 0);
        jb_serving_status status = jb_serving_worker_unbind(t.server);
        printf("%s[%u,%u]", state ? "," : "", state, status == JB_SERVING_OK);
        atomic_store(&t.server->active, 0);
        atomic_store(&t.server->worker_busy, false);
        assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
    /* The coordinator's drain, from one admitted, not yet dispatched job. Bits:
     * 1 first stop, 2 second stop, 4 drain limit reached, 8 unusable session.
     * Outputs: admission closed, the job dispatched, the job cancelled by the
     * drain (shutdown or provider reason; a deadline is not the drain's). */
    static const char *const drain_keys[] = {"drain_close", "drain_dispatch", "drain_cancel"};
    unsigned drain[16][3];
    for (unsigned state = 0; state < 16; state++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_transport *n = jb_flow_network;
        jb_http_server *s = n->server;
        n->export_mode = true;
        atomic_store(&t.server->worker_busy, true); /* admit without dispatching */
        jb_flow_request(0);
        atomic_store(&t.server->worker_busy, false);
        jb_http_job *job = jb_http_lookup(s, jb_flow_id(0));
        assert(job && n->dispatches == 0);
        if (state & 1)
            jb_http_stop(s);
        if (state & 2)
            jb_http_stop(s);
        if (state & 8)
            atomic_store(&t.server->healthy, false);
        jb_flow_tick();
        if (state & 4) {
            atomic_fetch_add(&t.now, s->config.shutdown_ns);
            jb_flow_tick();
        }
        unsigned reason = atomic_load(&t.server->jobs[job->job.slot].reason);
        drain[state][0] = s->closing;
        drain[state][1] = n->dispatches != 0;
        bool drained = reason == JB_SERVING_REASON_SHUTDOWN;
        drained |= reason == JB_SERVING_REASON_PROVIDER;
        drain[state][2] = drained;
        /* Finish the job on this thread, then retire and tear down. */
        if (atomic_load(&t.server->active))
            (void)jb_serving_worker_step(t.server);
        for (unsigned i = 0; i < 4; i++)
            jb_flow_tick();
        if (n->clients[0].live)
            jb_flow_close(0, 1);
        for (unsigned i = 0; i < 4 && job->used; i++)
            jb_flow_tick();
        assert(!job->used);
        jb_flow_end(&t);
    }
    for (unsigned k = 0; k < 3; k++) {
        printf("],\"%s_domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],\"%s\":[", drain_keys[k],
               drain_keys[k]);
        for (unsigned state = 0; state < 16; state++)
            printf("%s[%u,%u]", state ? "," : "", state, drain[state][k]);
    }
    printf("],\"admission_domain\":[0,1,2,3],\"admission\":[");
    for (unsigned state = 0; state < 4; state++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_test_start(&t);
        if (!(state & 1))
            assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
        if (state & 2)
            jb_serving_shutdown(t.server);
        jb_serving_envelope e = jb_serving_test_envelope(&t, "admission");
        jb_serving_id id;
        jb_serving_status status = jb_serving_submit(t.server, &e, &id);
        printf("%s[%u,%u]", state ? "," : "", state, status == JB_SERVING_OK);
        if (status == JB_SERVING_OK)
            assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        else
            e.release(e.owner, e.owner);
        assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
    puts("]}");
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        jb_shutdown_export();
        return 0;
    }
    assert(argc == 1);
    jb_shutdown_scenario(0, 0, false, false);
    jb_shutdown_scenario(JB_TEST_RUN, 0, false, false);
    jb_shutdown_scenario(JB_TEST_CLOSE, 1, false, true);
    jb_shutdown_scenario(JB_TEST_RUN, 0, true, true);
    puts("shutdown: admission freeze, queued cancellation, cleanup retry, deadline retention, "
         "worker join, BUSY/repeated destroy and callback ownership passed");
    return 0;
}
