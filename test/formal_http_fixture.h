/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_http_flow.c; shared-component candidate.
 * Adapted: only the deterministic two-client transport and its helpers, shared
 * by the startup and shutdown scopes; requests are OpenJev System One JSON and
 * a response is one collected result (no SSE frames, tools or tokens).
 * Real HTTP coordinator and public provider double. No Keel, sockets or
 * native engine. */
#ifndef JB_TEST_FORMAL_HTTP_FIXTURE_H
#define JB_TEST_FORMAL_HTTP_FIXTURE_H
#include "serving_provider.h"
#include "../src/serving/http/server.c"

typedef struct {
    uint64_t generation, progress;
    bool live, begun, finishing, blocked, partial, defer_abort;
    unsigned writes, aborts, finishes, expected_status;
    char output[16384], refused[16384];
    size_t bytes, refused_bytes;
} jb_flow_client;

struct jb_transport {
    jb_transport_config config;
    jb_flow_client clients[2];
    jb_http_server *server;
    unsigned dispatches, finished;
    bool stopped;
};

static jb_transport *jb_flow_network;

static jb_transport_id jb_flow_id(unsigned slot) {
    return (jb_transport_id){slot, jb_flow_network->clients[slot].generation};
}

static jb_flow_client *jb_flow_lookup(jb_transport *t, jb_transport_id id) {
    assert(id.slot < 2 && t->clients[id.slot].live &&
           id.generation == t->clients[id.slot].generation);
    return &t->clients[id.slot];
}

static jb_transport_status jb_flow_create(const jb_transport_config *c, jb_transport **out) {
    *out = c->allocator.allocate(c->allocator.context, sizeof **out);
    assert(*out);
    memset(*out, 0, sizeof **out);
    (*out)->config = *c;
    for (unsigned i = 0; i < 2; i++) {
        (*out)->clients[i].live = true;
        (*out)->clients[i].generation = 7 + i;
    }
    jb_flow_network = *out;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_flow_run(jb_transport *t) {
    (void)t;
    return JB_TRANSPORT_OK;
}

static uint16_t jb_flow_port(const jb_transport *t) {
    (void)t;
    return 12345;
}

static int jb_flow_wake(jb_transport *t) {
    (void)t; /* schedules are advanced explicitly, never reenter synchronously */
    return 0;
}

static void jb_flow_close(unsigned slot, int completed) {
    jb_transport *t = jb_flow_network;
    jb_transport_id id = jb_flow_id(slot);
    jb_flow_lookup(t, id)->live = false; /* invalidate before the callback */
    t->config.callbacks.closed(t->config.callbacks.context, id, completed);
}

static jb_transport_status jb_flow_begin(jb_transport *t, jb_transport_id id, unsigned status,
                                         const char *type, const jb_transport_header *headers,
                                         size_t count) {
    (void)type;
    (void)headers;
    (void)count;
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(status == (c->expected_status ? c->expected_status : 200) && !c->begun);
    c->begun = true;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_flow_write(jb_transport *t, jb_transport_id id, const void *data,
                                         size_t bytes) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(c->begun);
    c->writes++;
    if (c->partial) {
        assert(c->writes == 1 && bytes >= 3);
        memcpy(c->output, data, 3);
        c->bytes = 3;
        return JB_TRANSPORT_ERROR;
    }
    if (c->refused_bytes)
        assert(c->refused_bytes == bytes && !memcmp(c->refused, data, bytes));
    if (c->blocked) {
        assert(bytes <= sizeof c->refused);
        memcpy(c->refused, data, bytes);
        c->refused_bytes = bytes;
        return JB_TRANSPORT_BLOCKED;
    }
    c->refused_bytes = 0;
    assert(bytes < sizeof c->output - c->bytes);
    memcpy(c->output + c->bytes, data, bytes);
    c->bytes += bytes;
    c->progress += bytes;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_flow_finish(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(!c->finishing);
    c->finishes++;
    c->finishing = true;
    return JB_TRANSPORT_OK;
}

static uint64_t jb_flow_progress(jb_transport *t, jb_transport_id id) {
    return jb_flow_lookup(t, id)->progress;
}

static size_t jb_flow_pending(jb_transport *t, jb_transport_id id) {
    (void)jb_flow_lookup(t, id);
    return 0;
}

static jb_transport_status jb_flow_abort(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    c->aborts++;
    assert(c->aborts == 1);
    if (!c->defer_abort)
        jb_flow_close(id.slot, 0); /* allowed synchronous closed reentry */
    return JB_TRANSPORT_OK;
}

static void jb_flow_stop(jb_transport *t) {
    t->stopped = true;
}

static void jb_flow_destroy(jb_transport **p) {
    jb_transport *t = *p;
    t->config.allocator.release(t->config.allocator.context, t);
    *p = NULL;
    jb_flow_network = NULL;
}

static const jb_transport_api_v1 jb_flow_api = {.struct_size = sizeof(jb_transport_api_v1),
                                                .major = 1,
                                                .backend = "lifecycle.test",
                                                .version = "1",
                                                .create = jb_flow_create,
                                                .run = jb_flow_run,
                                                .port = jb_flow_port,
                                                .wake = jb_flow_wake,
                                                .begin = jb_flow_begin,
                                                .write = jb_flow_write,
                                                .finish = jb_flow_finish,
                                                .progress = jb_flow_progress,
                                                .pending = jb_flow_pending,
                                                .abort_response = jb_flow_abort,
                                                .stop = jb_flow_stop,
                                                .destroy = jb_flow_destroy};

static void jb_flow_dispatch(void *context) {
    (void)context;
    jb_flow_network->dispatches++;
}

static int jb_flow_observe(void *context, const jb_http_observation *o) {
    (void)context;
    if (o->event == JB_HTTP_FINISHED) {
        assert(o->cleanup_complete);
        assert(o->response_complete || o->outcome != JB_HTTP_COMPLETED);
        jb_flow_network->finished++;
    }
    return 0;
}

static void jb_flow_start_with_api(jb_serving_test *t, const jb_transport_api_v1 *api) {
    jb_serving_test_init(t);
    jb_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = jb_serving_test_config(t);
    c.serving.queue_wait_ns = UINT64_C(1000000000);
    c.serving.max_envelope_bytes = 65536;
    c.transport.struct_size = sizeof c.transport;
    c.transport.output_bytes = 131072;
    c.transport.body_bytes = 65536;
    c.network = api;
    c.model_alias = "mini";
    c.max_questions = 16;
    c.answer_bytes = 4096;
    c.deadline_ns = c.shutdown_ns = UINT64_C(2000000000);
    c.stall_ns = UINT64_C(200000000);
    c.dispatch = jb_flow_dispatch;
    c.worker_context = t;
    c.observe = jb_flow_observe;
    jb_http_server *server = NULL;
    assert(jb_http_create(&c, &server) == JB_SERVING_OK);
    jb_flow_network->server = server;
    t->server = jb_http_core(server);
    assert(jb_serving_worker_bind(t->server, &jb_serving_test_api, &t->model, &t->session) ==
           JB_SERVING_OK);
}

static void jb_flow_start(jb_serving_test *t) {
    jb_flow_start_with_api(t, &jb_flow_api);
}

static inline void jb_flow_tick(void) {
    jb_transport *t = jb_flow_network;
    t->config.callbacks.tick(t->config.callbacks.context);
}

static inline void jb_flow_request(unsigned slot) {
    jb_transport_request q = {0};
    q.method = (jb_infer_bytes){"POST", 4};
    q.path = (jb_infer_bytes){"/v1/systemone", 13};
    q.content_type = (jb_infer_bytes){"application/json", 16};
    q.body = (jb_infer_bytes){jb_serving_test_request, sizeof jb_serving_test_request - 1};
    q.started_ns = atomic_load(&jb_serving_test_current->now);
    jb_flow_network->config.callbacks.request(jb_flow_network->config.callbacks.context,
                                              jb_flow_id(slot), &q);
}

/* One collected OpenJev result: begun, written, finished once, never aborted. */
static inline void jb_flow_response(const jb_flow_client *c) {
    assert(c->finishes == 1 && !c->aborts && c->bytes < sizeof c->output);
    assert(strstr(c->output, "\"answers\"") && strstr(c->output, "\"urgent\""));
}
#endif
