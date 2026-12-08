/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Worker-step outcome classification, exported from the real core.
 * Follows the conventions of the scopes ported from Inkleberry Finn
 * (formal/ring, formal/shutdown): the canonical core is included, the provider
 * is a public-ABI double, and every row is one real jb_serving_worker_step.
 *
 * Row inputs:
 *   f  failing call: 0 none, 1 prepare, 2 request_create, 3 request_run
 *   s  its status: 0 INVALID_ARGUMENT, 1 OUT_OF_MEMORY, 2 UNSUPPORTED,
 *      3 REQUEST, 4 CANCELLED, 5 INTERNAL (0 when f = 0)
 *   c  create contract break: a failed create returns a request, or a
 *      successful create returns none
 *   e  result events the run emits (0, 1, 2)
 *   v  result record: 0 consistent, 1 status differs, 2 state differs,
 *      3 prefill > input, 4 zero result bytes, 5 request_result fails
 *   k  request_close: 0 closes, 1 fails and keeps the handle, 2 succeeds but
 *      keeps the handle, 3 fails and clears the handle
 *   r  session state reported after the step: 0 FAILED, 1 READY
 * Row outputs: reason, healthy, step returned PROVIDER_ERROR, usage_valid,
 * and whether a following request is admitted and dispatched.
 * Cleanup after a wedged close is test-owned and is not recovery. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static const jb_status jb_cls_statuses[] = {JB_ERROR_INVALID_ARGUMENT, JB_ERROR_OUT_OF_MEMORY,
                                            JB_INFER_UNSUPPORTED,      JB_ERROR_REQUEST,
                                            JB_ERROR_CANCELLED,        JB_ERROR_INTERNAL};

static struct {
    unsigned f, s, c, e, v, k, r;
    bool stepped, retry;
} jb_cls;

static struct jb_infer_request jb_cls_request;

static jb_status jb_cls_fail(unsigned where) {
    return jb_cls.f == where ? jb_cls_statuses[jb_cls.s] : JB_OK;
}

static jb_status jb_cls_prepare(void *owner, jb_infer_error_v1 *e) {
    (void)owner;
    (void)e;
    return jb_cls_fail(1);
}

static jb_status jb_cls_session(jb_infer_session *s, jb_infer_session_info_v1 *out,
                                jb_infer_error_v1 *e) {
    (void)s;
    (void)e;
    out->state = jb_cls.stepped && !jb_cls.r ? JB_HANDLE_FAILED : JB_HANDLE_READY;
    out->max_active_runs = 1;
    out->prefix_cache = 0;
    return JB_OK;
}

static jb_status jb_cls_create(jb_infer_session *s, const jb_infer_input_v1 *i,
                               const jb_infer_request_config_v1 *c, jb_infer_request **r,
                               jb_infer_error_v1 *e) {
    (void)s;
    (void)i;
    (void)c;
    (void)e;
    jb_status status = jb_cls_fail(2);
    *r = (status != JB_OK) == (jb_cls.c != 0) ? &jb_cls_request : NULL;
    return status;
}

static jb_status jb_cls_run(jb_infer_request *r, jb_infer_emit_fn emit, void *context,
                            jb_infer_error_v1 *error) {
    (void)r;
    (void)error;
    for (unsigned i = 0; i < jb_cls.e; i++) {
        jb_infer_event_v1 event;
        JB_INFER_INIT(event);
        event.kind = JB_INFER_EVENT_RESULT;
        event.sequence = i;
        event.json = (jb_infer_bytes){"{}", 2};
        (void)emit(context, &event);
    }
    return jb_cls_fail(3);
}

static jb_status jb_cls_result(const jb_infer_request *r, jb_infer_result_v1 *out,
                               jb_infer_error_v1 *e) {
    (void)r;
    (void)e;
    if (jb_cls.v == 5)
        return JB_ERROR_INTERNAL;
    jb_status run = jb_cls_fail(3);
    out->status = jb_cls.v == 1 ? (run ? JB_OK : JB_ERROR_INTERNAL) : run;
    out->state = !run                        ? JB_REQUEST_COMPLETED
                 : run == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED
                                             : JB_REQUEST_FAILED;
    if (jb_cls.v == 2)
        out->state = out->state == JB_REQUEST_COMPLETED ? JB_REQUEST_FAILED : JB_REQUEST_COMPLETED;
    out->input_tokens = 42;
    out->prefill_tokens = jb_cls.v == 3 ? 43 : 40;
    out->result_bytes = jb_cls.v == 4 ? 0 : 2;
    return JB_OK;
}

static jb_status jb_cls_close(jb_infer_request **r, jb_infer_error_v1 *e) {
    (void)e;
    unsigned k = jb_cls.retry ? 0 : jb_cls.k;
    if (k == 0 || k == 3)
        *r = NULL;
    return k == 1 || k == 3 ? JB_ERROR_INTERNAL : JB_OK;
}

static jb_infer_api_v1 jb_cls_api(void) {
    jb_infer_api_v1 api = jb_serving_test_api;
    api.session_info = jb_cls_session;
    api.request_create = jb_cls_create;
    api.request_run = jb_cls_run;
    api.request_result = jb_cls_result;
    api.request_close = jb_cls_close;
    return api;
}

static void jb_cls_row(unsigned f, unsigned s, unsigned c, unsigned e, unsigned v, unsigned k,
                       unsigned r, bool first) {
    jb_cls.f = f;
    jb_cls.s = s;
    jb_cls.c = c;
    jb_cls.e = e;
    jb_cls.v = v;
    jb_cls.k = k;
    jb_cls.r = r;
    jb_cls.stepped = jb_cls.retry = false;
    jb_serving_test t;
    jb_serving_test_init(&t);
    jb_serving_config config = jb_serving_test_config(&t);
    jb_infer_api_v1 api = jb_cls_api();
    assert(jb_serving_create(&config, &t.server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t.server, &api, &t.model, &t.session) == JB_SERVING_OK);
    jb_serving *server = t.server;
    jb_serving_envelope envelope = jb_serving_test_envelope(&t, "alice");
    envelope.prepare = jb_cls_prepare;
    jb_serving_id id, next;
    assert(jb_serving_submit(server, &envelope, &id) == JB_SERVING_OK);
    assert(jb_serving_dispatch(server, &next) == JB_SERVING_OK && next.slot == id.slot);
    jb_cls.stepped = true;
    jb_serving_status step = jb_serving_worker_step(server);
    jb_serving_job *j = &server->jobs[id.slot];
    unsigned reason = atomic_load(&j->reason), healthy = atomic_load(&server->healthy);
    unsigned usage = j->result.usage_valid;
    /* Test-owned cleanup: retry a retained handle; fence a cleared one. */
    if (j->closing) {
        jb_cls.retry = true;
        assert(jb_serving_worker_step(server) == JB_SERVING_OK);
    } else if (step == JB_SERVING_PROVIDER_ERROR) {
        atomic_store(&server->active, 0);
        atomic_store(&j->done, true);
    }
    assert(atomic_load(&j->terminal) && !atomic_load(&server->active));
    assert(jb_serving_retire(server, id) == JB_SERVING_OK);
    /* Does the worker keep serving? A second request from the loop's view. */
    jb_cls.f = 0;
    jb_cls.c = jb_cls.v = jb_cls.k = 0;
    jb_cls.e = 1;
    jb_cls.r = 1;
    jb_serving_envelope again = jb_serving_test_envelope(&t, "bob");
    unsigned serving = 0;
    if (jb_serving_submit(server, &again, &next) == JB_SERVING_OK) {
        jb_serving_id dispatched;
        serving = jb_serving_dispatch(server, &dispatched) == JB_SERVING_OK;
        if (serving)
            assert(jb_serving_worker_step(server) == JB_SERVING_OK);
        assert(jb_serving_retire(server, next) == JB_SERVING_OK);
    } else
        again.release(again.owner, again.owner);
    printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", first ? "" : ",", f, s, c, e, v, k, r, reason,
           healthy, step == JB_SERVING_PROVIDER_ERROR, usage, serving);
    jb_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--export")) {
        fprintf(stderr, "usage: %s --export\n", argv[0]);
        return 2;
    }
    printf("{\"statuses\":[%u,%u,%u,%u,%u,%u],\"rows\":[", jb_cls_statuses[0], jb_cls_statuses[1],
           jb_cls_statuses[2], jb_cls_statuses[3], jb_cls_statuses[4], jb_cls_statuses[5]);
    bool first = true;
    for (unsigned f = 0; f < 4; f++)
        for (unsigned s = 0; s < (f ? 6u : 1u); s++)
            for (unsigned c = 0; c < 2; c++)
                for (unsigned e = 0; e < 3; e++)
                    for (unsigned v = 0; v < 6; v++)
                        for (unsigned k = 0; k < 4; k++)
                            for (unsigned r = 0; r < 2; r++) {
                                jb_cls_row(f, s, c, e, v, k, r, first);
                                first = false;
                            }
    puts("]}");
    return 0;
}
