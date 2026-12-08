/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 19a84b5 test/serving_provider.h; shared-component candidate.
 * Adapted: a barrier-controlled jb_infer_api_v1 double. A completed run emits
 * one result event whose answers follow the stub rule the OpenJev fixtures
 * were recorded with (test/fixtures/openjev/fixtures.json). No model, HTTP or
 * numerical qualification. */
#ifndef JB_TEST_SERVING_PROVIDER_H
#define JB_TEST_SERVING_PROVIDER_H
#define _POSIX_C_SOURCE 200809L
#include <serving/jb_serving.h>
#include <yyjson.h>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
    JB_TEST_CREATE = 1,
    JB_TEST_RUN = 2,
    JB_TEST_RESULT = 4,
    JB_TEST_CLOSE = 8,
    JB_TEST_CANCEL = 16,
    JB_TEST_NOTIFY = 32,
    JB_TEST_CLEAR = 64
};

struct jb_infer_model {
    unsigned unused;
};

struct jb_infer_session {
    unsigned unused;
};

struct jb_infer_request {
    atomic_bool cancelled, sealed;
    jb_infer_result_v1 result;
    char *json;
    size_t json_bytes;
};

typedef struct {
    pthread_mutex_t gate;
    pthread_cond_t changed;
    unsigned pause, arrived, released;
    atomic_uint_fast64_t now;
    atomic_uint notices, creates, runs, closes, cancels, active, cancelling, clears;
    atomic_bool notify_fail, poisoned;
    unsigned events, close_fail, bad_event, bad_result, poison, clear_fail;
    jb_status create_fail, run_fail, result_fail, cancel_fail;
    jb_status unwind_fail; /* a cancelled run fails instead, poisoning the session */
    uint64_t features, create_advance, reused_tokens;
    uint32_t prefix_cache;
    size_t pad_result;   /* extra result bytes, to exceed event buffers */
    const char *payload; /* fixed event bytes instead of answers (ring tests) */
    size_t allocations, fail_at, live, bytes, owners;
    jb_serving *server;
    struct jb_infer_model model;
    struct jb_infer_session session;
} jb_serving_test;

static jb_serving_test *jb_serving_test_current;

typedef struct {
    max_align_t alignment;
    size_t bytes;
} jb_serving_test_allocation;

static inline void *jb_serving_test_alloc(void *context, size_t bytes) {
    jb_serving_test *t = context;
    if (++t->allocations == t->fail_at)
        return NULL;
    jb_serving_test_allocation *p = malloc(sizeof *p + bytes);
    assert(p);
    p->bytes = bytes;
    t->live++;
    t->bytes += bytes;
    return p + 1;
}

static inline void jb_serving_test_free(void *context, void *pointer) {
    jb_serving_test *t = context;
    if (!pointer)
        return;
    jb_serving_test_allocation *p = (jb_serving_test_allocation *)pointer - 1;
    assert(t->live && t->bytes >= p->bytes);
    t->live--;
    t->bytes -= p->bytes;
    free(p);
}

static inline void jb_serving_test_pause(jb_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    if (t->pause & stage) {
        t->arrived |= stage;
        assert(!pthread_cond_broadcast(&t->changed));
        while (!(t->released & stage))
            assert(!pthread_cond_wait(&t->changed, &t->gate));
    }
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline void jb_serving_test_wait(jb_serving_test *t, unsigned stage) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    while (!(t->arrived & stage))
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &deadline));
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline void jb_serving_test_release(jb_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    t->released |= stage;
    assert(!pthread_cond_broadcast(&t->changed));
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline uint64_t jb_serving_test_now(void *context) {
    return atomic_load(&((jb_serving_test *)context)->now);
}

static inline int jb_serving_test_notify(void *context) {
    jb_serving_test *t = context;
    atomic_fetch_add(&t->notices, 1);
    jb_serving_test_pause(t, JB_TEST_NOTIFY);
    return atomic_load(&t->notify_fail);
}

static inline jb_status jb_serving_test_fail(jb_infer_error_v1 *e, jb_status status,
                                             const char *message) {
    if (e) {
        e->status = status;
        e->stage = JB_STAGE_RUN;
        snprintf(e->message, sizeof e->message, "%s", message);
        e->message_bytes = (uint32_t)strlen(e->message);
    }
    return status;
}

static inline jb_status jb_serving_test_backend(jb_infer_backend_info_v1 *b, jb_infer_error_v1 *e) {
    (void)e;
    b->max_active_runs = 1;
    b->compiled_features = jb_serving_test_current->features;
    return JB_OK;
}

static inline jb_status jb_serving_test_model(jb_infer_model *m, jb_infer_model_info_v1 *out,
                                              jb_infer_error_v1 *e) {
    (void)m;
    (void)e;
    out->state = JB_HANDLE_READY;
    out->enabled_features = jb_serving_test_current->features;
    out->supported_features = jb_serving_test_current->features;
    return JB_OK;
}

static inline jb_status jb_serving_test_session(jb_infer_session *s, jb_infer_session_info_v1 *out,
                                                jb_infer_error_v1 *e) {
    (void)s;
    (void)e;
    jb_serving_test *t = jb_serving_test_current;
    out->state = atomic_load(&t->poisoned) ? JB_HANDLE_FAILED : JB_HANDLE_READY;
    out->max_active_runs = 1;
    out->prefix_cache = t->prefix_cache;
    return JB_OK;
}

static inline jb_status jb_serving_test_clear(jb_infer_session *s, jb_infer_error_v1 *e) {
    (void)s;
    jb_serving_test *t = jb_serving_test_current;
    atomic_fetch_add(&t->clears, 1);
    jb_serving_test_pause(t, JB_TEST_CLEAR);
    if (t->clear_fail)
        return jb_serving_test_fail(e, JB_ERROR_INTERNAL, "clear failed");
    return JB_OK;
}

static inline jb_status jb_serving_test_create(jb_infer_session *s, const jb_infer_input_v1 *i,
                                               const jb_infer_request_config_v1 *c,
                                               jb_infer_request **r, jb_infer_error_v1 *e) {
    (void)s;
    (void)c;
    jb_serving_test *t = jb_serving_test_current;
    atomic_fetch_add(&t->creates, 1);
    jb_serving_test_pause(t, JB_TEST_CREATE);
    atomic_fetch_add(&t->now, t->create_advance);
    *r = NULL;
    if (t->create_fail)
        return jb_serving_test_fail(e, t->create_fail, "create failed");
    assert(i->kind == JB_INFER_INPUT_JSON && i->json.bytes);
    *r = calloc(1, sizeof **r);
    assert(*r);
    (*r)->json = malloc((size_t)i->json.bytes);
    assert((*r)->json);
    memcpy((*r)->json, i->json.data, (size_t)i->json.bytes);
    (*r)->json_bytes = (size_t)i->json.bytes;
    atomic_init(&(*r)->cancelled, false);
    atomic_init(&(*r)->sealed, false);
    return JB_OK;
}

/* The fixture stub rule: noul 0.7; choice and score put 0.7 on the first
 * option and share 0.3 among the rest, confidence 0.5; one option is certain. */
static inline char *jb_serving_test_answers(const char *json, size_t bytes, size_t pad,
                                            const char **error) {
    yyjson_doc *doc = yyjson_read(json, bytes, 0);
    yyjson_val *root = doc ? yyjson_doc_get_root(doc) : NULL;
    yyjson_val *questions = yyjson_obj_get(root, "questions");
    *error = NULL;
    if (!yyjson_is_obj(questions) || !yyjson_obj_size(questions)) {
        *error = "request needs state and questions object";
        yyjson_doc_free(doc);
        return NULL;
    }
    yyjson_mut_doc *out = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *top = yyjson_mut_obj(out), *answers = yyjson_mut_obj(out);
    yyjson_mut_doc_set_root(out, top);
    yyjson_mut_obj_add_str(out, top, "model", "jev-bush-diffusion-test");
    yyjson_mut_obj_add_val(out, top, "answers", answers);
    size_t i, count;
    yyjson_val *key, *q;
    yyjson_obj_foreach(questions, i, count, key, q) {
        yyjson_val *type = yyjson_obj_get(q, "type"), *criteria = yyjson_obj_get(q, "criteria");
        yyjson_mut_val *a = yyjson_mut_obj(out);
        yyjson_mut_obj_add(answers, yyjson_val_mut_copy(out, key), a);
        yyjson_mut_obj_add_val(out, a, "type", yyjson_val_mut_copy(out, type));
        if (yyjson_equals_str(type, "noul")) {
            yyjson_mut_obj_add_real(out, a, "noul", 0.7);
            yyjson_mut_val *p = yyjson_mut_obj(out);
            yyjson_mut_obj_add_real(out, p, "true", 0.7);
            yyjson_mut_obj_add_real(out, p, "false", 0.3);
            yyjson_mut_obj_add_val(out, a, "probabilities", p);
            yyjson_mut_obj_add_real(out, a, "confidence", 0.5);
            continue;
        }
        size_t n = yyjson_is_obj(criteria)   ? yyjson_obj_size(criteria)
                   : yyjson_is_arr(criteria) ? yyjson_arr_size(criteria)
                                             : 0;
        if (!n) {
            *error = "unknown question type";
            yyjson_mut_doc_free(out);
            yyjson_doc_free(doc);
            return NULL;
        }
        yyjson_mut_val *p = yyjson_mut_obj(out);
        if (yyjson_is_obj(criteria)) {
            size_t j, m;
            yyjson_val *k, *v;
            yyjson_obj_foreach(criteria, j, m, k, v) {
                (void)v;
                if (!j)
                    yyjson_mut_obj_add_val(out, a, "choice", yyjson_val_mut_copy(out, k));
                yyjson_mut_obj_add(p, yyjson_val_mut_copy(out, k),
                                   yyjson_mut_real(out, n == 1 ? 1.0
                                                        : j    ? 0.3 / (double)(n - 1)
                                                               : 0.7));
            }
            yyjson_mut_obj_add_val(out, a, "probabilities", p);
        } else {
            double score = 0;
            yyjson_mut_val *legend = yyjson_mut_obj(out);
            for (size_t j = 0; j < n; j++) {
                char index[24];
                snprintf(index, sizeof index, "%zu", j);
                double v = n == 1 ? 1.0 : j ? 0.3 / (double)(n - 1) : 0.7;
                score += (double)j * v;
                yyjson_mut_obj_add(legend, yyjson_mut_strcpy(out, index),
                                   yyjson_val_mut_copy(out, yyjson_arr_get(criteria, j)));
                yyjson_mut_obj_add(p, yyjson_mut_strcpy(out, index), yyjson_mut_real(out, v));
            }
            yyjson_mut_obj_add_real(out, a, "score", n == 1 ? 0.0 : score);
            yyjson_mut_obj_add_val(out, a, "legend", legend);
            yyjson_mut_obj_add_val(out, a, "probabilities", p);
        }
        yyjson_mut_obj_add_real(out, a, "confidence", n == 1 ? 1.0 : 0.5);
    }
    yyjson_mut_val *usage = yyjson_mut_obj(out);
    yyjson_mut_obj_add_uint(out, usage, "input_tokens", 42);
    yyjson_mut_obj_add_uint(out, usage, "output_tokens", 0);
    yyjson_mut_obj_add_val(out, top, "usage", usage);
    if (pad) {
        char *padding = malloc(pad + 1);
        assert(padding);
        memset(padding, 'x', pad);
        padding[pad] = 0;
        yyjson_mut_obj_add_strcpy(out, top, "padding", padding);
        free(padding);
    }
    char *text = yyjson_mut_write(out, 0, NULL);
    yyjson_mut_doc_free(out);
    yyjson_doc_free(doc);
    return text;
}

static inline bool jb_serving_test_state(const jb_infer_request *r, const char *state) {
    yyjson_doc *doc = yyjson_read(r->json, r->json_bytes, 0);
    bool match = doc && yyjson_equals_str(yyjson_obj_get(yyjson_doc_get_root(doc), "state"), state);
    yyjson_doc_free(doc);
    return match;
}

static inline jb_status jb_serving_test_run(jb_infer_request *r, jb_infer_emit_fn emit,
                                            void *context, jb_infer_error_v1 *error) {
    jb_serving_test *t = jb_serving_test_current;
    assert(atomic_fetch_add(&t->active, 1) == 0);
    atomic_fetch_add(&t->runs, 1);
    jb_serving_test_pause(t, JB_TEST_RUN);
    /* A slow decision honours cancellation as the library does, between layers.
     * The unwinding states wait for a cancellation, then take 300 ms to return
     * (the rest of a layer); __unwind_fail__ then fails, leaving the session
     * unusable. */
    bool unwind = jb_serving_test_state(r, "__slow_unwind__"),
         unwind_fail = jb_serving_test_state(r, "__unwind_fail__");
    if (unwind || unwind_fail || jb_serving_test_state(r, "__slow__"))
        for (unsigned i = 0;
             i < (unwind || unwind_fail ? 500u : 40u) && !atomic_load(&r->cancelled); i++) {
            struct timespec pause = {0, 10000000};
            nanosleep(&pause, NULL);
        }
    if ((unwind || unwind_fail) && atomic_load(&r->cancelled)) {
        struct timespec pause = {0, 300000000};
        nanosleep(&pause, NULL);
    }
    jb_status status = t->run_fail ? t->run_fail : JB_OK;
    const char *message = "primary failure";
    char *json = NULL;
    if (atomic_load(&r->cancelled) && (t->unwind_fail || unwind_fail)) {
        atomic_store(&t->poisoned, true);
        status = t->unwind_fail ? t->unwind_fail : JB_ERROR_INTERNAL;
        message = "cancelled decision failed while unwinding";
    } else if (atomic_load(&r->cancelled))
        status = JB_ERROR_CANCELLED;
    else if (!status && jb_serving_test_state(r, "__reject__")) {
        status = JB_ERROR_REQUEST;
        message = "prompt exceeds DiffusionGemma context";
    } else if (!status && (t->poison || jb_serving_test_state(r, "__poison__"))) {
        atomic_store(&t->poisoned, true);
        status = JB_ERROR_REQUEST; /* a request error raised after inference began */
        message = "schema prefix consumes complete prompt";
    } else if (!status && t->payload) {
        json = strdup(t->payload);
        assert(json);
    } else if (!status) {
        json = jb_serving_test_answers(r->json, r->json_bytes,
                                       jb_serving_test_state(r, "__huge__") ? 4096 : t->pad_result,
                                       &message);
        if (!json)
            status = JB_ERROR_REQUEST;
    }
    size_t bytes = json ? strlen(json) : 0;
    unsigned events = status ? 0 : t->events;
    for (unsigned i = 0; i < events; i++) {
        jb_infer_event_v1 event;
        JB_INFER_INIT(event);
        event.kind = JB_INFER_EVENT_RESULT;
        event.sequence = t->bad_event ? i + 1 : i;
        event.json = (jb_infer_bytes){json, bytes};
        (void)emit(context, &event);
    }
    if (json)
        memset(json, 'X', bytes); /* the consumer must own copied bytes */
    free(json);
    JB_INFER_INIT(r->result);
    r->result.status = status;
    r->result.state = status == JB_OK                ? JB_REQUEST_COMPLETED
                      : status == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED
                                                     : JB_REQUEST_FAILED;
    r->result.cancel_requested = atomic_load(&r->cancelled);
    r->result.input_tokens = status == JB_OK ? 42 : 0;
    r->result.prefill_tokens = status == JB_OK ? 42 - t->reused_tokens : 0;
    r->result.result_bytes = bytes;
    if (status && status != JB_ERROR_CANCELLED)
        (void)jb_serving_test_fail(error, status, message);
    atomic_store(&r->sealed, true);
    assert(atomic_fetch_sub(&t->active, 1) == 1);
    return status;
}

static inline jb_status jb_serving_test_result(const jb_infer_request *r, jb_infer_result_v1 *out,
                                               jb_infer_error_v1 *e) {
    jb_serving_test *t = jb_serving_test_current;
    jb_serving_test_pause(t, JB_TEST_RESULT);
    if (t->result_fail)
        return jb_serving_test_fail(e, t->result_fail, "result failed");
    *out = r->result;
    if (t->bad_result)
        out->prefill_tokens = out->input_tokens + 1;
    return JB_OK;
}

static inline jb_status jb_serving_test_cancel(jb_infer_request *r, uint32_t *d,
                                               jb_infer_error_v1 *e) {
    jb_serving_test *t = jb_serving_test_current;
    atomic_fetch_add(&t->cancels, 1);
    atomic_fetch_add(&t->cancelling, 1);
    jb_serving_test_pause(t, JB_TEST_CANCEL);
    *d = atomic_load(&r->sealed) ? JB_CANCEL_TOO_LATE : JB_CANCEL_ACCEPTED;
    if (*d == JB_CANCEL_ACCEPTED)
        atomic_store(&r->cancelled, true);
    atomic_fetch_sub(&t->cancelling, 1);
    if (t->cancel_fail)
        return jb_serving_test_fail(e, t->cancel_fail, "cancel failed");
    return JB_OK;
}

static inline jb_status jb_serving_test_close(jb_infer_request **r, jb_infer_error_v1 *e) {
    jb_serving_test *t = jb_serving_test_current;
    assert(!atomic_load(&t->cancelling));
    atomic_fetch_add(&t->closes, 1);
    jb_serving_test_pause(t, JB_TEST_CLOSE);
    if (t->close_fail) {
        t->close_fail--;
        return jb_serving_test_fail(e, JB_ERROR_INTERNAL, "close failed");
    }
    free((*r)->json);
    free(*r);
    *r = NULL;
    return JB_OK;
}

static const jb_infer_api_v1 jb_serving_test_api = {.struct_size = sizeof(jb_infer_api_v1),
                                                    .abi_major = 1,
                                                    .abi_minor = 0,
                                                    .backend_info = jb_serving_test_backend,
                                                    .model_info = jb_serving_test_model,
                                                    .session_info = jb_serving_test_session,
                                                    .session_clear_cache = jb_serving_test_clear,
                                                    .request_create = jb_serving_test_create,
                                                    .request_run = jb_serving_test_run,
                                                    .request_cancel = jb_serving_test_cancel,
                                                    .request_result = jb_serving_test_result,
                                                    .request_close = jb_serving_test_close};

static inline jb_serving_config jb_serving_test_config(jb_serving_test *t) {
    jb_serving_config c = {0};
    c.struct_size = sizeof c;
    c.retained = 4;
    c.queued = 3;
    c.per_principal = 2;
    c.ring_slots = 2;
    c.event_bytes = 4096;
    c.max_envelope_bytes = 4096;
    c.queue_wait_ns = 100;
    c.allocator = (jb_serving_allocator){t, jb_serving_test_alloc, jb_serving_test_free};
    c.now_ns = jb_serving_test_now;
    c.notify = jb_serving_test_notify;
    c.context = t;
    c.prefix_cache = t->prefix_cache;
    return c;
}

static inline void jb_serving_test_init(jb_serving_test *t) {
    memset(t, 0, sizeof *t);
    assert(!pthread_mutex_init(&t->gate, NULL));
    assert(!pthread_cond_init(&t->changed, NULL));
    atomic_init(&t->now, 1000);
    atomic_init(&t->notify_fail, false);
    atomic_init(&t->poisoned, false);
    atomic_init(&t->notices, 0);
    atomic_init(&t->creates, 0);
    atomic_init(&t->runs, 0);
    atomic_init(&t->closes, 0);
    atomic_init(&t->cancels, 0);
    atomic_init(&t->active, 0);
    atomic_init(&t->cancelling, 0);
    atomic_init(&t->clears, 0);
    t->events = 1;
    t->features = JB_INFER_CAP_JSON_REQUEST | JB_INFER_CAP_CANCEL;
    jb_serving_test_current = t;
}

static inline void jb_serving_test_start(jb_serving_test *t) {
    jb_serving_config c = jb_serving_test_config(t);
    assert(jb_serving_create(&c, &t->server) == JB_SERVING_OK);
    assert(jb_serving_worker_bind(t->server, &jb_serving_test_api, &t->model, &t->session) ==
           JB_SERVING_OK);
}

typedef struct {
    jb_serving_test *test;
    jb_infer_input_v1 input;
    jb_infer_request_config_v1 request;
} jb_serving_test_owner;

static inline void jb_serving_test_owner_free(void *context, void *pointer) {
    assert(context == pointer);
    jb_serving_test_owner *owner = pointer;
    assert(owner->test->owners);
    owner->test->owners--;
    free(owner);
}

static const char jb_serving_test_request[] =
    "{\"model\":\"jev-latest\",\"state\":\"hello\",\"questions\":{\"urgent\":{\"type\":\"noul\"}}}";

static inline jb_serving_envelope jb_serving_test_envelope(jb_serving_test *t,
                                                           const char *principal) {
    jb_serving_test_owner *owner = calloc(1, sizeof *owner);
    assert(owner);
    owner->test = t;
    t->owners++;
    JB_INFER_INIT(owner->input);
    owner->input.kind = JB_INFER_INPUT_JSON;
    owner->input.json =
        (jb_infer_bytes){jb_serving_test_request, sizeof jb_serving_test_request - 1};
    JB_INFER_INIT(owner->request);
    return (jb_serving_envelope){&owner->input, &owner->request,
                                 owner,         jb_serving_test_owner_free,
                                 sizeof *owner, {principal, strlen(principal)},
                                 10000,         NULL};
}

static inline jb_serving_id jb_serving_test_submit(jb_serving_test *t, const char *principal) {
    jb_serving_envelope e = jb_serving_test_envelope(t, principal);
    jb_serving_id id;
    assert(jb_serving_submit(t->server, &e, &id) == JB_SERVING_OK);
    return id;
}

static inline void jb_serving_test_dispatch(jb_serving_test *t, jb_serving_id expected) {
    jb_serving_id id;
    assert(jb_serving_dispatch(t->server, &id) == JB_SERVING_OK);
    assert(id.slot == expected.slot && id.generation == expected.generation);
}

static inline void *jb_serving_test_step(void *context) {
    jb_serving_test *t = context;
    jb_serving_status status = jb_serving_worker_step(t->server);
    assert(status == JB_SERVING_OK || status == JB_SERVING_PROVIDER_ERROR);
    return NULL;
}

static inline pthread_t jb_serving_test_thread(jb_serving_test *t) {
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, jb_serving_test_step, t));
    return thread;
}

static inline jb_serving_result jb_serving_test_get(jb_serving_test *t, jb_serving_id id) {
    jb_serving_result r;
    assert(jb_serving_result_get(t->server, id, &r) == JB_SERVING_OK);
    return r;
}

static inline void jb_serving_test_end(jb_serving_test *t) {
    if (t->server) {
        jb_serving_shutdown(t->server);
        assert(jb_serving_worker_unbind(t->server) == JB_SERVING_OK);
        assert(!jb_serving_ack(t->server));
        jb_serving_metrics metrics;
        assert(jb_serving_metrics_get(t->server, &metrics) == JB_SERVING_OK);
        assert(!metrics.retained && !metrics.active && !metrics.queued);
        assert(metrics.admitted == metrics.retired);
        uint64_t outcomes = 0;
        for (unsigned i = 0; i < JB_SERVING_OUTCOMES; i++)
            outcomes += metrics.outcomes[i];
        assert(outcomes == metrics.retired && metrics.queue_wait.count == metrics.retired);
        assert(jb_serving_destroy(&t->server) == JB_SERVING_OK);
    }
    assert(!t->live && !t->bytes && !t->owners);
    assert(!pthread_cond_destroy(&t->changed));
    assert(!pthread_mutex_destroy(&t->gate));
}

#endif
