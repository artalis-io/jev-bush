/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 19a84b5 test/serving.c; shared-component candidate.
 * Adapted: one result event per decision; request errors classified by the
 * session state; principal-scoped prefix clearing. */
#include "serving_provider.h"

static void jb_serving_test_basic(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    size_t allocations = t.allocations;
    jb_serving_test_step(&t);
    assert(t.allocations == allocations); /* dispatch/emission allocates no core storage */
    assert(atomic_load(&t.notices) == 1);
    assert(jb_serving_ack(t.server));
    char buffer[4096];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    assert(jb_serving_read(t.server, id, buffer, 1, &bytes, &kind, &sequence) ==
           JB_SERVING_SMALL_BUFFER);
    assert(bytes > 1);
    assert(jb_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           JB_SERVING_OK);
    assert(!sequence && kind == JB_INFER_EVENT_RESULT && buffer[0] == '{');
    size_t result_bytes = bytes;
    buffer[bytes < sizeof buffer ? bytes : sizeof buffer - 1] = 0;
    assert(strstr(buffer, "\"noul\":0.7")); /* copied before the provider scribbled */
    assert(jb_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           JB_SERVING_EMPTY);
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.native_called && r.native_status == JB_OK && !r.reason);
    assert(r.native_state == JB_REQUEST_COMPLETED && r.usage_valid && r.input_tokens == 42);
    assert(r.result_bytes == result_bytes && !r.reused_tokens);
    assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
           JB_SERVING_TOO_LATE);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_id replacement = jb_serving_test_submit(&t, "alice");
    assert(replacement.slot == id.slot && replacement.generation != id.generation);
    assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
           JB_SERVING_STALE);
    jb_serving_test_dispatch(&t, replacement);
    jb_serving_test_step(&t);
    assert(jb_serving_test_get(&t, replacement).native_status == JB_OK);
    assert(jb_serving_retire(t.server, replacement) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_limits(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    char principal[] = "alice";
    jb_serving_envelope initial = jb_serving_test_envelope(&t, principal);
    jb_serving_id a;
    assert(jb_serving_submit(t.server, &initial, &a) == JB_SERVING_OK);
    memset(principal, 'X', sizeof principal - 1); /* admission copied identity */
    jb_serving_id b = jb_serving_test_submit(&t, "alice");
    jb_serving_envelope e = jb_serving_test_envelope(&t, "alice");
    jb_serving_id rejected;
    assert(jb_serving_submit(t.server, &e, &rejected) == JB_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner);
    jb_serving_id c = jb_serving_test_submit(&t, "bob");
    e = jb_serving_test_envelope(&t, "carol");
    assert(jb_serving_submit(t.server, &e, &rejected) == JB_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    jb_serving_test_dispatch(&t, a);
    jb_serving_test_step(&t);
    e = jb_serving_test_envelope(&t, "alice");
    assert(jb_serving_submit(t.server, &e, &rejected) == JB_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner); /* completed but draining still charged */
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, c) == JB_SERVING_OK);
    assert(atomic_load(&t.creates) == 1);
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_queued_deadline(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    atomic_store(&t.now, 1100);
    jb_serving_tick(t.server);
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(r.reason == JB_SERVING_REASON_DEADLINE && r.cleanup_complete && !r.native_called);
    assert(!atomic_load(&t.creates));
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_cancel_at(unsigned stage, bool detached, bool expired) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = stage;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, stage);
    if (expired) {
        atomic_store(&t.now, 10000);
        jb_serving_tick(t.server);
    } else if (detached)
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    else
        assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
               JB_SERVING_OK);
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_BUSY);
    assert(jb_serving_destroy(&t.server) == JB_SERVING_BUSY);
    assert(t.owners == 1); /* detach cannot free a live worker envelope */
    jb_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    if (detached) {
        jb_serving_poll(t.server);
        assert(!t.owners);
    } else {
        jb_serving_result r = jb_serving_test_get(&t, id);
        assert(r.cleanup_complete &&
               r.reason == (expired ? JB_SERVING_REASON_DEADLINE : JB_SERVING_REASON_CANCEL));
        assert(stage != JB_TEST_CREATE || !r.native_called);
        assert(stage != JB_TEST_RUN || r.native_status == JB_ERROR_CANCELLED);
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    }
    assert(jb_serving_ready(t.server));
    jb_serving_test_end(&t);
}

static void jb_serving_test_late_cancel(unsigned stage) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = stage;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, stage);
    uint32_t disposition;
    assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, &disposition, NULL) ==
           JB_SERVING_TOO_LATE);
    jb_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(r.native_status == JB_OK && !r.reason && r.native_state == JB_REQUEST_COMPLETED);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

/* Faults the core cannot attribute to the request disable the worker. */
static void jb_serving_test_provider_failures(void) {
    for (unsigned mode = 0; mode < 9; mode++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        if (mode == 0)
            t.create_fail = JB_INFER_INVALID_STATE;
        if (mode == 1)
            t.run_fail = JB_ERROR_INTERNAL;
        if (mode == 2)
            t.result_fail = JB_ERROR_INTERNAL;
        if (mode == 3)
            t.bad_event = 1;
        if (mode == 4)
            atomic_store(&t.notify_fail, true);
        if (mode == 5)
            t.bad_result = 1;
        if (mode == 6)
            t.events = 0; /* success without its result */
        if (mode == 7)
            t.events = 2; /* a decision has exactly one result */
        if (mode == 8)
            t.poison = 1; /* a request error after inference began */
        jb_serving_test_start(&t);
        jb_serving_id id = jb_serving_test_submit(&t, "alice");
        jb_serving_test_dispatch(&t, id);
        jb_serving_test_step(&t);
        assert(!jb_serving_ready(t.server));
        jb_serving_result r = jb_serving_test_get(&t, id);
        assert(r.cleanup_complete);
        assert(r.reason == (mode == 4 ? JB_SERVING_REASON_NOTIFY : JB_SERVING_REASON_PROVIDER));
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
}

/* A result larger than the event buffer fails its own request only. */
static void jb_serving_test_backpressure(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pad_result = 5000;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    jb_serving_test_step(&t);
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.reason == JB_SERVING_REASON_BACKPRESSURE);
    assert(r.native_status == JB_OK);
    char buffer[16];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    assert(jb_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           JB_SERVING_EMPTY);
    assert(jb_serving_ready(t.server));
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

/* A worker paused in provider close still owns the job's borrowed inputs. */
static void jb_serving_test_retire_during_close(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_CLOSE;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_CLOSE);
    size_t live = t.live, bytes = t.bytes;
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_poll(t.server);
    assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    jb_serving_test_release(&t, JB_TEST_CLOSE);
    assert(!pthread_join(worker, NULL));
    jb_serving_poll(t.server);
    assert(!t.owners && t.live + 1 == live);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_STALE);
    jb_serving_id next = jb_serving_test_submit(&t, "alice");
    assert(next.slot == id.slot && next.generation != id.generation);
    jb_serving_result result;
    assert(jb_serving_result_get(t.server, id, &result) == JB_SERVING_STALE);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_STALE);
    assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
           JB_SERVING_STALE);
    assert(jb_serving_result_get(t.server, next, &result) == JB_SERVING_NOT_READY);
    assert(jb_serving_retire(t.server, next) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

/* Retirement must survive repeated cleanup failure without freeing live input. */
static void jb_serving_test_detached_cleanup(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.close_fail = 2;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    assert(jb_serving_worker_step(t.server) == JB_SERVING_PROVIDER_ERROR);
    assert(!jb_serving_test_get(&t, id).cleanup_complete);
    size_t live = t.live, bytes = t.bytes;
    for (unsigned i = 0; i < 3; i++) {
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_poll(t.server);
        assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    }
    assert(jb_serving_worker_step(t.server) == JB_SERVING_PROVIDER_ERROR);
    jb_serving_poll(t.server);
    assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    assert(jb_serving_worker_step(t.server) == JB_SERVING_OK);
    jb_serving_poll(t.server);
    assert(!t.owners && t.live + 1 == live);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_STALE);
    jb_serving_poll(t.server);
    assert(!t.owners && atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 3);
    jb_serving_test_end(&t);
}

static void jb_serving_test_cleanup_retry(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.close_fail = 1;
    t.run_fail = JB_ERROR_INTERNAL;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    assert(jb_serving_worker_step(t.server) == JB_SERVING_PROVIDER_ERROR);
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(!r.cleanup_complete && !strcmp(r.error.message, "primary failure") &&
           !strcmp(r.cleanup_error.message, "close failed"));
    assert(!jb_serving_ready(t.server));
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_BUSY);
    assert(!jb_serving_ack(t.server));
    assert(jb_serving_worker_step(t.server) == JB_SERVING_OK);
    assert(jb_serving_ack(t.server)); /* observed terminal, but cleanup publication is new */
    r = jb_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.close_status == JB_ERROR_INTERNAL);
    assert(atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 2);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_allocation_failures(void) {
    for (size_t fail = 1; fail <= 3; fail++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        t.fail_at = fail;
        jb_serving_config c = jb_serving_test_config(&t);
        jb_serving_status status = jb_serving_create(&c, &t.server);
        if (fail < 3)
            assert(status == JB_SERVING_MEMORY && !t.server);
        else {
            assert(status == JB_SERVING_OK);
            assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
                   JB_SERVING_OK);
            jb_serving_envelope e = jb_serving_test_envelope(&t, "alice");
            jb_serving_id id;
            assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_MEMORY);
            e.release(e.owner, e.owner);
            t.fail_at = 0;
            id = jb_serving_test_submit(&t, "alice");
            assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        }
        jb_serving_test_end(&t);
    }
}

static void jb_serving_test_shutdown(unsigned stage) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = stage;
    jb_serving_test_start(&t);
    jb_serving_id a = jb_serving_test_submit(&t, "alice");
    jb_serving_id b = jb_serving_test_submit(&t, "bob");
    jb_serving_test_dispatch(&t, a);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, stage);
    jb_serving_shutdown(t.server);
    assert(!jb_serving_ready(t.server));
    assert(jb_serving_test_get(&t, b).reason == JB_SERVING_REASON_SHUTDOWN);
    jb_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    assert(atomic_load(&t.creates) == 1);
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_wake_race(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_NOTIFY;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_NOTIFY);
    assert(jb_serving_ack(t.server)); /* publication preceded a delayed notification */
    char buffer[4096];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    assert(jb_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           JB_SERVING_OK);
    assert(!jb_serving_ack(t.server));
    jb_serving_test_release(&t, JB_TEST_NOTIFY);
    assert(!pthread_join(worker, NULL));
    assert(jb_serving_ack(t.server));
    assert(atomic_load(&t.notices) >= 2);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

/* Request errors keep the worker: before the run (create) and during it while
 * the session stays ready. */
static void jb_serving_test_rejected_requests(void) {
    const jb_status failures[] = {JB_ERROR_INVALID_ARGUMENT, JB_ERROR_OUT_OF_MEMORY,
                                  JB_INFER_UNSUPPORTED, JB_ERROR_REQUEST};
    for (size_t i = 0; i < sizeof failures / sizeof *failures; i++) {
        bool during = failures[i] == JB_ERROR_REQUEST;
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_test_start(&t);
        if (during)
            t.run_fail = failures[i];
        else
            t.create_fail = failures[i];
        jb_serving_id id = jb_serving_test_submit(&t, "alice");
        jb_serving_test_dispatch(&t, id);
        jb_serving_test_step(&t);
        jb_serving_result r = jb_serving_test_get(&t, id);
        assert(r.reason == JB_SERVING_REASON_REJECTED && r.native_status == failures[i]);
        assert(r.native_called == during && r.cleanup_complete && jb_serving_ready(t.server));
        assert(!during || !strcmp(r.error.message, "primary failure"));
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        t.create_fail = t.run_fail = JB_OK;
        id = jb_serving_test_submit(&t, "alice");
        jb_serving_test_dispatch(&t, id);
        jb_serving_test_step(&t);
        assert(jb_serving_test_get(&t, id).native_status == JB_OK);
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
}

static void jb_serving_test_before_native(void) {
    for (unsigned before_create = 0; before_create < 3; before_create++) {
        jb_serving_test t;
        jb_serving_test_init(&t);
        jb_serving_test_start(&t);
        jb_serving_id id = jb_serving_test_submit(&t, "alice");
        jb_serving_test_dispatch(&t, id);
        if (before_create == 2)
            assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
                   JB_SERVING_OK);
        else if (before_create)
            atomic_store(&t.now, 10000);
        else
            t.create_advance = 9000;
        jb_serving_test_step(&t);
        jb_serving_result r = jb_serving_test_get(&t, id);
        assert(r.reason ==
                   (before_create == 2 ? JB_SERVING_REASON_CANCEL : JB_SERVING_REASON_DEADLINE) &&
               !r.native_called && r.cleanup_complete);
        assert(atomic_load(&t.creates) == !before_create && !atomic_load(&t.runs));
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        jb_serving_test_end(&t);
    }
}

static void jb_serving_test_registry_full(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_test_start(&t);
    const char *principals[] = {"a", "b", "c", "d"};
    jb_serving_id ids[4];
    for (unsigned i = 0; i < 4; i++) {
        ids[i] = jb_serving_test_submit(&t, principals[i]);
        jb_serving_test_dispatch(&t, ids[i]);
        jb_serving_test_step(&t);
        assert(jb_serving_test_get(&t, ids[i]).cleanup_complete);
    }
    jb_serving_envelope e = jb_serving_test_envelope(&t, "e");
    jb_serving_id id;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    for (unsigned i = 0; i < 4; i++)
        assert(jb_serving_retire(t.server, ids[i]) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_invalid(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_config c = jb_serving_test_config(&t);
    c.ring_slots = 3;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_INVALID);
    c = jb_serving_test_config(&t);
    c.retained = 1025;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_INVALID);
    jb_serving_test_start(&t);
    jb_serving_envelope e = jb_serving_test_envelope(&t, "alice");
    jb_serving_id id;
    ((jb_infer_input_v1 *)e.input)->kind = 2;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_INVALID);
    ((jb_infer_input_v1 *)e.input)->kind = JB_INFER_INPUT_JSON;
    ((jb_infer_input_v1 *)e.input)->json.bytes = 0;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_INVALID);
    ((jb_infer_input_v1 *)e.input)->json.bytes = 4;
    e.owned_bytes = 5000;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_INVALID);
    e.release(e.owner, e.owner);
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
    t.features = JB_INFER_CAP_CANCEL;
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_PROVIDER_ERROR);
    t.features = JB_INFER_CAP_JSON_REQUEST; /* cancellation is required */
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_PROVIDER_ERROR);
    t.features = JB_INFER_CAP_JSON_REQUEST | JB_INFER_CAP_CANCEL;
    t.prefix_cache = 1; /* the session must match the core's prefix policy */
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_PROVIDER_ERROR);
    t.prefix_cache = 0;
    jb_infer_api_v1 invalid = jb_serving_test_api;
    invalid.request_cancel = NULL;
    assert(jb_serving_worker_bind(t.server, &invalid, &t.model, &t.session) == JB_SERVING_INVALID);
    invalid = jb_serving_test_api;
    invalid.abi_major = 2;
    assert(jb_serving_worker_bind(t.server, &invalid, &t.model, &t.session) == JB_SERVING_INVALID);
    jb_serving_test_end(&t);
}

static void jb_serving_test_one_slot(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN;
    jb_serving_test_start(&t);
    jb_serving_id a = jb_serving_test_submit(&t, "alice");
    jb_serving_id b = jb_serving_test_submit(&t, "bob");
    jb_serving_test_dispatch(&t, a);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    jb_serving_id unavailable;
    assert(jb_serving_dispatch(t.server, &unavailable) == JB_SERVING_BUSY);
    assert(jb_serving_worker_step(t.server) == JB_SERVING_BUSY);
    jb_serving_test_release(&t, JB_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    jb_serving_test_dispatch(&t, b);
    jb_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 2);
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

typedef struct {
    jb_serving_test *test;
    jb_serving_id id;
    jb_serving_status status;
} jb_serving_test_cancel_task;

static void *jb_serving_test_cancel_thread(void *context) {
    jb_serving_test_cancel_task *task = context;
    task->status =
        jb_serving_cancel(task->test->server, task->id, JB_SERVING_REASON_CANCEL, NULL, NULL);
    return NULL;
}

static void jb_serving_test_cancel_close_race(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN | JB_TEST_CANCEL | JB_TEST_RESULT;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    jb_serving_test_cancel_task task = {&t, id, JB_SERVING_INVALID};
    pthread_t loop;
    assert(!pthread_create(&loop, NULL, jb_serving_test_cancel_thread, &task));
    jb_serving_test_wait(&t, JB_TEST_CANCEL);
    jb_serving_test_release(&t, JB_TEST_RUN);
    jb_serving_test_wait(&t, JB_TEST_RESULT);
    assert(!atomic_load(&t.closes)); /* cancel owns the published pointer */
    jb_serving_test_release(&t, JB_TEST_RESULT);
    jb_serving_test_release(&t, JB_TEST_CANCEL);
    assert(!pthread_join(loop, NULL));
    assert(!pthread_join(worker, NULL));
    assert(task.status == JB_SERVING_TOO_LATE);
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(r.native_status == JB_OK && !r.reason && r.cleanup_complete);
    assert(jb_serving_ready(t.server));
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_control_failure(bool poisoned) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN;
    if (poisoned)
        t.poison = 1;
    else
        t.cancel_fail = JB_ERROR_INTERNAL;
    jb_serving_test_start(&t);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    if (!poisoned)
        assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) ==
               JB_SERVING_PROVIDER_ERROR);
    jb_serving_test_release(&t, JB_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    jb_serving_result result = jb_serving_test_get(&t, id);
    assert(!jb_serving_ready(t.server) && result.cleanup_complete);
    if (poisoned)
        assert(result.native_status == JB_ERROR_REQUEST &&
               result.reason == JB_SERVING_REASON_PROVIDER);
    else
        assert(result.cancel_status == JB_ERROR_INTERNAL &&
               result.cancel_error.status == JB_ERROR_INTERNAL);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

/* A stopping active job leaves the server ready: new work is admitted and
 * queues behind it. Mode 0: a clean cancellation, then the queued job runs.
 * Mode 1: the cancelled run fails while unwinding. Mode 2: a second native
 * cancel fails. Both leave the session unusable, and the queued job fails
 * as a provider fault without reaching the provider. */
static void jb_serving_test_admit_while_cancelling(unsigned mode) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN;
    if (mode == 1)
        t.unwind_fail = JB_ERROR_INTERNAL;
    jb_serving_test_start(&t);
    jb_serving_id a = jb_serving_test_submit(&t, "alice"), next;
    jb_serving_test_dispatch(&t, a);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    assert(jb_serving_ready(t.server));
    jb_serving_metrics m;
    assert(jb_serving_metrics_get(t.server, &m) == JB_SERVING_OK && m.ready && m.active);
    jb_serving_id b = jb_serving_test_submit(&t, "bob"); /* was NOT_READY */
    assert(jb_serving_dispatch(t.server, &next) == JB_SERVING_BUSY);
    if (mode == 2) {
        t.cancel_fail = JB_ERROR_INTERNAL;
        assert(jb_serving_cancel(t.server, a, JB_SERVING_REASON_DEADLINE, NULL, NULL) ==
               JB_SERVING_PROVIDER_ERROR);
        assert(!jb_serving_ready(t.server));
    }
    jb_serving_test_release(&t, JB_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    jb_serving_result r = jb_serving_test_get(&t, a);
    assert(r.cleanup_complete && r.native_called);
    if (!mode) {
        assert(r.reason == JB_SERVING_REASON_CANCEL && r.native_status == JB_ERROR_CANCELLED);
        assert(jb_serving_ready(t.server));
        jb_serving_test_dispatch(&t, b);
        jb_serving_test_step(&t);
        r = jb_serving_test_get(&t, b);
        assert(r.cleanup_complete && !r.reason && r.native_status == JB_OK);
        assert(atomic_load(&t.runs) == 2);
    } else {
        assert(r.reason == JB_SERVING_REASON_CANCEL);
        assert(mode != 1 || r.native_status == JB_ERROR_INTERNAL);
        assert(mode != 2 || r.cancel_status == JB_ERROR_INTERNAL);
        assert(!jb_serving_ready(t.server));
        assert(jb_serving_dispatch(t.server, &next) == JB_SERVING_NOT_READY);
        r = jb_serving_test_get(&t, b);
        assert(r.cleanup_complete && r.reason == JB_SERVING_REASON_PROVIDER && !r.native_called);
        assert(atomic_load(&t.runs) == 1 && atomic_load(&t.creates) == 1);
        jb_serving_envelope e = jb_serving_test_envelope(&t, "carol");
        assert(jb_serving_submit(t.server, &e, &next) == JB_SERVING_NOT_READY);
        e.release(e.owner, e.owner);
    }
    assert(jb_serving_retire(t.server, a) == JB_SERVING_OK);
    assert(jb_serving_retire(t.server, b) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_serving_test_unresponsive(const char *path) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_RUN;
    jb_serving_test_start(&t);
    pid_t child = fork();
    assert(child >= 0);
    if (!child)
        for (;;)
            pause();
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    jb_serving_test_dispatch(&t, id);
    (void)jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_RUN);
    jb_serving_shutdown(t.server);
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_BUSY);
    assert(jb_serving_destroy(&t.server) == JB_SERVING_BUSY);
    jb_serving_result result;
    assert(jb_serving_result_get(t.server, id, &result) == JB_SERVING_NOT_READY);
    FILE *f = fopen(path, "w");
    assert(f);
    fprintf(f, "[%ld,%ld]\n", (long)getpid(), (long)child);
    assert(!fclose(f));
    /* Intentionally unresponsive fake provider, only inside owned subprocess. */
    for (;;)
        pause();
}

typedef struct {
    jb_infer_emit_fn emit;
    void *context;
} jb_serving_test_timed;

static uint32_t jb_serving_test_timed_emit(void *context, const jb_infer_event_v1 *event) {
    jb_serving_test *t = jb_serving_test_current;
    atomic_fetch_add(&t->now, 100);
    jb_serving_test_timed *timed = context;
    return timed->emit(timed->context, event);
}

static jb_status jb_serving_test_timed_run(jb_infer_request *request, jb_infer_emit_fn emit,
                                           void *context, jb_infer_error_v1 *error) {
    jb_serving_test_timed timed = {emit, context};
    return jb_serving_test_run(request, jb_serving_test_timed_emit, &timed, error);
}

static jb_status jb_serving_test_timed_result(const jb_infer_request *request,
                                              jb_infer_result_v1 *out, jb_infer_error_v1 *error) {
    jb_status status = jb_serving_test_result(request, out, error);
    out->timing_valid = 1;
    out->run_ns = 200;
    out->prefill_ns = 100;
    return status;
}

static void jb_serving_test_metrics(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.create_advance = 200;
    jb_serving_config config = jb_serving_test_config(&t);
    assert(jb_serving_create(&config, &t.server) == JB_SERVING_OK);
    jb_infer_api_v1 api = jb_serving_test_api;
    api.request_run = jb_serving_test_timed_run;
    api.request_result = jb_serving_test_timed_result;
    assert(jb_serving_worker_bind(t.server, &api, &t.model, &t.session) == JB_SERVING_OK);
    jb_serving_id id = jb_serving_test_submit(&t, "alice");
    atomic_fetch_add(&t.now, 50);
    jb_serving_test_dispatch(&t, id);
    jb_serving_metrics metrics;
    assert(jb_serving_metrics_get(t.server, &metrics) == JB_SERVING_OK);
    assert(metrics.active == 1 && metrics.retained == 1 && metrics.admitted == 1);
    assert(!metrics.queued && !metrics.retired);
    jb_serving_test_step(&t);
    jb_serving_result result = jb_serving_test_get(&t, id);
    assert(result.queue_ns == 50 && result.first_output && result.first_output_ns == 350);
    assert(result.run_ns == 100 && result.prefill_valid && result.prefill_ns == 100);
    assert(jb_serving_metrics_get(t.server, &metrics) == JB_SERVING_OK && !metrics.retired);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    for (unsigned repeat = 0; repeat < 2; repeat++) {
        jb_serving_poll(t.server);
        assert(jb_serving_metrics_get(t.server, &metrics) == JB_SERVING_OK);
        assert(metrics.retired == 1 && metrics.outcomes[JB_SERVING_REASON_NONE] == 1);
        assert(metrics.input_tokens == 42 && metrics.prefill_tokens == 42);
        assert(metrics.prefill_ns == 100);
        assert(metrics.queue_wait.sum_ns == 50 && metrics.first_output.sum_ns == 350);
        assert(metrics.run.sum_ns == 100 && metrics.run.count == 1);
        for (unsigned i = 0; i < JB_SERVING_METRIC_BUCKETS; i++)
            assert(metrics.queue_wait.buckets[i] == 1);
    }
    assert(jb_serving_metrics_get(NULL, &metrics) == JB_SERVING_INVALID);
    assert(jb_serving_metrics_get(t.server, NULL) == JB_SERVING_INVALID);
    assert(jb_serving_histogram_bound_ns(JB_SERVING_METRIC_BUCKETS) == UINT64_MAX);
    jb_serving_test_end(&t);
}

static jb_status jb_serving_test_huge_result(const jb_infer_request *request,
                                             jb_infer_result_v1 *out, jb_infer_error_v1 *error) {
    jb_status status = jb_serving_test_result(request, out, error);
    out->input_tokens = out->prefill_tokens = UINT64_MAX;
    out->timing_valid = 1;
    out->run_ns = 1;
    out->prefill_ns = 2; /* inconsistent optional timing is not accounted */
    return status;
}

static void jb_serving_test_metrics_saturation(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_config config = jb_serving_test_config(&t);
    assert(jb_serving_create(&config, &t.server) == JB_SERVING_OK);
    jb_infer_api_v1 api = jb_serving_test_api;
    api.request_result = jb_serving_test_huge_result;
    assert(jb_serving_worker_bind(t.server, &api, &t.model, &t.session) == JB_SERVING_OK);
    for (unsigned i = 0; i < 2; i++) {
        jb_serving_id id = jb_serving_test_submit(&t, "alice");
        jb_serving_test_dispatch(&t, id);
        jb_serving_test_step(&t);
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    }
    jb_serving_metrics m;
    assert(jb_serving_metrics_get(t.server, &m) == JB_SERVING_OK);
    assert(m.input_tokens == UINT64_MAX && m.prefill_tokens == UINT64_MAX);
    assert(!m.prefill_ns && m.retired == 2);
    jb_serving_test_end(&t);
}

static jb_status jb_serving_test_prepare_input(void *owner, jb_infer_error_v1 *error) {
    (void)error;
    jb_serving_test_owner *o = owner;
    jb_serving_test_pause(o->test, JB_TEST_CREATE);
    return JB_OK;
}

static void jb_serving_test_cancel_prepare(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.pause = JB_TEST_CREATE;
    jb_serving_test_start(&t);
    jb_serving_envelope e = jb_serving_test_envelope(&t, "prepare");
    e.prepare = jb_serving_test_prepare_input;
    jb_serving_id id;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_OK);
    jb_serving_test_dispatch(&t, id);
    pthread_t worker = jb_serving_test_thread(&t);
    jb_serving_test_wait(&t, JB_TEST_CREATE);
    assert(jb_serving_cancel(t.server, id, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    jb_serving_test_release(&t, JB_TEST_CREATE);
    assert(!pthread_join(worker, NULL));
    jb_serving_result r = jb_serving_test_get(&t, id);
    assert(!r.native_called && !atomic_load(&t.creates) && r.reason == JB_SERVING_REASON_CANCEL);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static unsigned jb_serving_test_retirement_count;
static jb_serving_id jb_serving_test_retirement_id;
static jb_serving_result jb_serving_test_retirement_result;

static void jb_serving_test_retired(void *context, jb_serving_id id, const jb_serving_result *r) {
    jb_serving_test *t = context;
    assert(t->owners == 1 && r->cleanup_complete);
    jb_serving_test_retirement_count++;
    jb_serving_test_retirement_id = id;
    jb_serving_test_retirement_result = *r;
}

static void jb_serving_test_retirement(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_config c = jb_serving_test_config(&t);
    c.retired = jb_serving_test_retired;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_OK);
    jb_serving_id first = {0};
    for (unsigned i = 0; i < 2; i++) {
        jb_serving_envelope e = jb_serving_test_envelope(&t, "retirement");
        jb_serving_id id;
        assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_OK);
        if (!i)
            first = id;
        else
            assert(id.generation != first.generation);
        jb_serving_test_dispatch(&t, id);
        jb_serving_test_step(&t);
        assert(jb_serving_test_retirement_count == i);
        assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
        assert(jb_serving_test_retirement_count == i + 1);
        assert(jb_serving_test_retirement_id.generation == id.generation);
        assert(jb_serving_test_retirement_result.input_tokens == 42);
        assert(jb_serving_test_retirement_result.prefill_tokens == 42);
        jb_serving_poll(t.server);
        jb_serving_poll(t.server);
        assert(jb_serving_test_retirement_count == i + 1 && !t.owners);
    }
    jb_serving_test_end(&t);
}

static jb_serving_result jb_serving_test_one(jb_serving_test *t, const char *principal) {
    jb_serving_id id = jb_serving_test_submit(t, principal);
    jb_serving_test_dispatch(t, id);
    jb_serving_test_step(t);
    jb_serving_result r = jb_serving_test_get(t, id);
    assert(jb_serving_retire(t->server, id) == JB_SERVING_OK);
    return r;
}

/* The session's one prefix entry serves consecutive requests of one principal
 * and is cleared before another principal's request runs. */
static void jb_serving_test_prefix_policy(void) {
    jb_serving_test t;
    jb_serving_test_init(&t);
    t.prefix_cache = 1;
    jb_serving_config c = jb_serving_test_config(&t);
    c.prefix_cache = 2;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_INVALID);
    c.prefix_cache = 1;
    assert(jb_serving_create(&c, &t.server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_PROVIDER_ERROR);
    t.features |= JB_INFER_CAP_PREFIX_CACHE;
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_OK);
    assert(atomic_load(&t.clears) == 1); /* nothing unattributed survives binding */
    char principal[] = "alice";
    jb_serving_envelope e = jb_serving_test_envelope(&t, principal);
    jb_serving_id id;
    assert(jb_serving_submit(t.server, &e, &id) == JB_SERVING_OK);
    memset(principal, 'X', 5);
    t.reused_tokens = 4;
    jb_serving_test_dispatch(&t, id);
    jb_serving_test_step(&t);
    jb_serving_result result = jb_serving_test_get(&t, id);
    assert(result.usage_valid && result.reused_tokens == 4 && !result.reason);
    assert(atomic_load(&t.clears) == 2);
    assert(jb_serving_retire(t.server, id) == JB_SERVING_OK);
    assert(!jb_serving_test_one(&t, "alice").reason && atomic_load(&t.clears) == 2);
    assert(!jb_serving_test_one(&t, "bob").reason && atomic_load(&t.clears) == 3);
    assert(!jb_serving_test_one(&t, "alice").reason && atomic_load(&t.clears) == 4);
    jb_serving_metrics m;
    assert(jb_serving_metrics_get(t.server, &m) == JB_SERVING_OK);
    assert(m.prefix_cache_enabled && m.prefix_reuse_requests == 4 && m.prefix_reused_tokens == 16);
    assert(m.prefix_clears == 3);
    t.reused_tokens = 43; /* more reuse than input */
    result = jb_serving_test_one(&t, "alice");
    assert(!result.usage_valid && result.reason == JB_SERVING_REASON_PROVIDER);
    jb_serving_test_end(&t);

    /* A failed clear is the provider's fault, never the request's. */
    jb_serving_test_init(&t);
    t.prefix_cache = 1;
    t.features |= JB_INFER_CAP_PREFIX_CACHE;
    jb_serving_test_start(&t);
    t.clear_fail = 1;
    result = jb_serving_test_one(&t, "alice");
    assert(result.reason == JB_SERVING_REASON_PROVIDER && !result.native_called);
    assert(!jb_serving_ready(t.server) && !atomic_load(&t.creates));
    jb_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--unresponsive")) {
        jb_serving_test_unresponsive(argv[2]);
        return 1;
    }
    assert(argc == 1);
    jb_serving_test_retire_during_close();
    jb_serving_test_detached_cleanup();
    jb_serving_test_retirement();
    jb_serving_test_cancel_prepare();
    jb_serving_test_metrics();
    jb_serving_test_metrics_saturation();
    jb_serving_test_control_failure(false);
    jb_serving_test_control_failure(true);
    for (unsigned mode = 0; mode < 3; mode++)
        jb_serving_test_admit_while_cancelling(mode);
    jb_serving_test_rejected_requests();
    jb_serving_test_before_native();
    jb_serving_test_registry_full();
    jb_serving_test_invalid();
    jb_serving_test_one_slot();
    jb_serving_test_cancel_close_race();
    jb_serving_test_prefix_policy();
    jb_serving_test_basic();
    jb_serving_test_limits();
    jb_serving_test_queued_deadline();
    jb_serving_test_cancel_at(JB_TEST_CREATE, false, false);
    jb_serving_test_cancel_at(JB_TEST_RUN, false, false);
    jb_serving_test_cancel_at(JB_TEST_CREATE, true, false);
    jb_serving_test_cancel_at(JB_TEST_RUN, true, false);
    jb_serving_test_cancel_at(JB_TEST_CREATE, false, true);
    jb_serving_test_cancel_at(JB_TEST_RUN, false, true);
    jb_serving_test_late_cancel(JB_TEST_RESULT);
    jb_serving_test_late_cancel(JB_TEST_CLOSE);
    jb_serving_test_provider_failures();
    jb_serving_test_backpressure();
    jb_serving_test_cleanup_retry();
    jb_serving_test_allocation_failures();
    jb_serving_test_shutdown(JB_TEST_CREATE);
    jb_serving_test_shutdown(JB_TEST_RUN);
    jb_serving_test_shutdown(JB_TEST_CLOSE);
    jb_serving_test_wake_race();
    puts("serving: lifecycle, ownership, bounded admission/output, cancellation, deadlines, "
         "request classification, prefix scoping, cleanup and wake races passed");
    return 0;
}
