/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_http_flow.c; shared-component candidate.
 * Adapted: the deterministic two-client transport and its helpers, shared by
 * the http-flow, startup and shutdown scopes (Inkleberry embedded the flow
 * driver instead). Requests are OpenJev JSON: the double's System One request,
 * or a decisions request whose long question name sizes the one collected
 * answer in 64 KiB slices. Export knobs (first-write status, pending bytes,
 * progress) are inert unless a driver sets them.
 * Real HTTP coordinator and public provider double. No Keel, sockets or
 * native engine. Include the real core after this header when private core
 * state is needed. */
#ifndef JB_TEST_FORMAL_HTTP_FIXTURE_H
#define JB_TEST_FORMAL_HTTP_FIXTURE_H
#include "serving_provider.h"
#include "../src/serving/http/server.c"

#define JB_FLOW_OUTPUT (2u << 20)

typedef struct {
    uint64_t generation, progress;
    bool live, begun, finishing, blocked, partial, defer_abort, pending, advance;
    unsigned writes, aborts, finishes, expected_status, status, attempts;
    const void *first;
    size_t first_bytes;
    char output[JB_FLOW_OUTPUT], refused[JB_HTTP_WRITE];
    size_t bytes, refused_bytes;
} jb_flow_client;

struct jb_transport {
    jb_transport_config config;
    jb_flow_client clients[2];
    jb_http_server *server;
    unsigned dispatches, finished;
    bool stopped, export_mode;
    jb_transport_status export_status;
};

static jb_transport *jb_flow_network;

static inline jb_transport_id jb_flow_id(unsigned slot) {
    return (jb_transport_id){slot, jb_flow_network->clients[slot].generation};
}

static inline jb_flow_client *jb_flow_lookup(jb_transport *t, jb_transport_id id) {
    assert(id.slot < 2 && t->clients[id.slot].live &&
           id.generation == t->clients[id.slot].generation);
    return &t->clients[id.slot];
}

static inline void jb_flow_reset(jb_flow_client *c, uint64_t generation) {
    memset(c, 0, sizeof *c);
    c->generation = generation;
    c->live = true;
}

static inline jb_transport_status jb_flow_create(const jb_transport_config *c, jb_transport **out) {
    *out = c->allocator.allocate(c->allocator.context, sizeof **out);
    assert(*out);
    memset(*out, 0, sizeof **out);
    (*out)->config = *c;
    for (unsigned i = 0; i < 2; i++)
        jb_flow_reset(&(*out)->clients[i], 7 + i);
    jb_flow_network = *out;
    return JB_TRANSPORT_OK;
}

static inline jb_transport_status jb_flow_run(jb_transport *t) {
    (void)t;
    return JB_TRANSPORT_OK;
}

static inline uint16_t jb_flow_port(const jb_transport *t) {
    (void)t;
    return 12345;
}

static inline int jb_flow_wake(jb_transport *t) {
    (void)t; /* schedules are advanced explicitly, never reenter synchronously */
    return 0;
}

static inline void jb_flow_close(unsigned slot, int completed) {
    jb_transport *t = jb_flow_network;
    jb_transport_id id = jb_flow_id(slot);
    jb_flow_lookup(t, id)->live = false; /* invalidate before the callback */
    t->config.callbacks.closed(t->config.callbacks.context, id, completed);
}

static inline jb_transport_status jb_flow_begin(jb_transport *t, jb_transport_id id,
                                                unsigned status, const char *type,
                                                const jb_transport_header *headers, size_t count) {
    (void)type;
    (void)headers;
    (void)count;
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(!c->begun);
    if (!t->export_mode)
        assert(status == (c->expected_status ? c->expected_status : 200));
    c->begun = true;
    c->status = status;
    return JB_TRANSPORT_OK;
}

static inline jb_transport_status jb_flow_write(jb_transport *t, jb_transport_id id,
                                                const void *data, size_t bytes) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(c->begun && bytes && bytes <= JB_HTTP_WRITE);
    c->writes++;
    if (c->writes == 1) {
        c->first = data;
        c->first_bytes = bytes;
    }
    c->attempts += data == c->first && bytes == c->first_bytes;
    if (t->export_mode && c->writes == 1 && t->export_status != JB_TRANSPORT_OK)
        return t->export_status;
    if (t->export_mode && c->writes > 1)
        return JB_TRANSPORT_BLOCKED; /* isolate the first slice's disposition */
    if (c->partial) {
        assert(c->writes == 1 && bytes >= 3);
        memcpy(c->output, data, 3);
        c->output[3] = 0;
        c->bytes = 3;
        return JB_TRANSPORT_ERROR;
    }
    if (c->refused_bytes)
        assert(c->refused_bytes == bytes && !memcmp(c->refused, data, bytes));
    if (c->blocked) {
        memcpy(c->refused, data, bytes);
        c->refused_bytes = bytes;
        return JB_TRANSPORT_BLOCKED;
    }
    c->refused_bytes = 0;
    assert(bytes < JB_FLOW_OUTPUT - c->bytes);
    memcpy(c->output + c->bytes, data, bytes);
    c->bytes += bytes;
    c->output[c->bytes] = 0;
    c->progress += bytes;
    return JB_TRANSPORT_OK;
}

static inline jb_transport_status jb_flow_finish(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(!c->finishing);
    c->finishes++;
    c->finishing = true;
    return JB_TRANSPORT_OK;
}

static inline uint64_t jb_flow_progress(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    if (c->advance)
        c->progress++;
    return c->progress;
}

static inline size_t jb_flow_pending(jb_transport *t, jb_transport_id id) {
    return jb_flow_lookup(t, id)->pending;
}

static inline jb_transport_status jb_flow_abort(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    c->aborts++;
    assert(c->aborts == 1 || t->export_mode); /* export counts repeats for its oracle */
    if (!c->defer_abort)
        jb_flow_close(id.slot, 0); /* allowed synchronous closed reentry */
    return JB_TRANSPORT_OK;
}

static inline void jb_flow_stop(jb_transport *t) {
    t->stopped = true;
}

static inline void jb_flow_destroy(jb_transport **p) {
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

static inline void jb_flow_dispatch(void *context) {
    (void)context;
    jb_flow_network->dispatches++;
}

static inline int jb_flow_observe(void *context, const jb_http_observation *o) {
    (void)context;
    if (o->event == JB_HTTP_FINISHED) {
        assert(o->cleanup_complete);
        assert(o->response_complete || o->outcome != JB_HTTP_COMPLETED);
        jb_flow_network->finished++;
    }
    return 0;
}

static inline void jb_flow_start_with_api(jb_serving_test *t, const jb_transport_api_v1 *api) {
    jb_serving_test_init(t);
    jb_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = jb_serving_test_config(t);
    c.serving.queue_wait_ns = UINT64_C(1000000000);
    c.serving.max_envelope_bytes = JB_FLOW_OUTPUT;
    c.serving.event_bytes = JB_FLOW_OUTPUT; /* a multi-slice System One result fits */
    c.transport.struct_size = sizeof c.transport;
    c.transport.output_bytes = 131072;
    c.transport.body_bytes = JB_FLOW_OUTPUT;
    c.network = api;
    c.model_alias = "mini";
    c.max_questions = 16;
    c.answer_bytes = JB_FLOW_OUTPUT;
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

static inline void jb_flow_start(jb_serving_test *t) {
    jb_flow_start_with_api(t, &jb_flow_api);
}

static inline void jb_flow_tick(void) {
    jb_transport *t = jb_flow_network;
    t->config.callbacks.tick(t->config.callbacks.context);
}

/* A request whose one question label is key_bytes long; the answer echoes it,
 * so its length chooses the number of 64 KiB slices. On /v1/decisions the
 * label is the question name (the library sees an indexed System One body);
 * on /v1/systemone it is the question key, carried by the result event too. */
static inline void jb_flow_request_sized(unsigned slot, size_t key_bytes, bool decisions) {
    static const char decide[] = "{\"model\":\"jev-latest\",\"input\":\"hello\",\"questions\":[{"
                                 "\"type\":\"predicate\",\"instructions\":\"urgent?\",\"name\":\"";
    static const char decide_tail[] = "\"}]}";
    static const char system[] = "{\"model\":\"jev-latest\",\"state\":\"hello\",\"questions\":{\"";
    static const char system_tail[] = "\":{\"type\":\"noul\"}}}";
    const char *head = decisions ? decide : system, *tail = decisions ? decide_tail : system_tail;
    size_t h = strlen(head), e = strlen(tail), bytes = h + key_bytes + e;
    char *body = malloc(bytes);
    assert(body && key_bytes);
    memcpy(body, head, h);
    memset(body + h, 'q', key_bytes);
    memcpy(body + h + key_bytes, tail, e);
    jb_transport_request q = {0};
    q.method = (jb_infer_bytes){"POST", 4};
    q.path =
        decisions ? (jb_infer_bytes){"/v1/decisions", 13} : (jb_infer_bytes){"/v1/systemone", 13};
    q.content_type = (jb_infer_bytes){"application/json", 16};
    q.body = (jb_infer_bytes){body, bytes};
    q.started_ns = atomic_load(&jb_serving_test_current->now);
    jb_flow_network->config.callbacks.request(jb_flow_network->config.callbacks.context,
                                              jb_flow_id(slot), &q);
    free(body);
}

static inline void jb_flow_request_named(unsigned slot, size_t key_bytes) {
    jb_flow_request_sized(slot, key_bytes, true);
}

/* The provider double's System One request (one noul question "urgent"). */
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

/* One collected System One result: finished once, never aborted. */
static inline void jb_flow_response(const jb_flow_client *c) {
    assert(c->finishes == 1 && !c->aborts && c->bytes < sizeof c->output);
    assert(strstr(c->output, "\"answers\"") && strstr(c->output, "\"urgent\""));
}

static inline void jb_flow_end(jb_serving_test *t) {
    jb_http_server *s = jb_flow_network->server;
    assert(jb_serving_worker_unbind(t->server) == JB_SERVING_OK);
    assert(jb_http_destroy(&s) == JB_SERVING_OK);
    t->server = NULL;
    jb_serving_test_end(t);
}

/* One complete 200 answer: one head, no abort, one finish, the rendered JSON
 * (the provider double's stub answer for the one predicate). */
/* One complete 200 answer: one head, no abort, one finish, the rendered JSON
 * (the provider double's stub answer for the one question). */
static inline void jb_flow_answer_route(const jb_flow_client *c, size_t key_bytes, bool decisions) {
    assert(c->begun && c->status == 200 && c->finishes == 1 && !c->aborts);
    assert(c->writes >= (c->bytes + JB_HTTP_WRITE - 1) / JB_HTTP_WRITE);
    yyjson_doc *doc = yyjson_read(c->output, c->bytes, 0);
    assert(doc);
    yyjson_val *answers = yyjson_obj_get(yyjson_doc_get_root(doc), "answers");
    if (decisions) {
        yyjson_val *answer = yyjson_arr_get_first(answers);
        assert(yyjson_arr_size(answers) == 1);
        assert(yyjson_get_len(yyjson_obj_get(answer, "name")) == key_bytes);
        assert(yyjson_equals_str(yyjson_obj_get(answer, "type"), "predicate"));
        assert(yyjson_is_real(yyjson_obj_get(answer, "probability")));
    } else {
        size_t i, count;
        yyjson_val *key, *answer;
        assert(yyjson_obj_size(answers) == 1);
        yyjson_obj_foreach(answers, i, count, key, answer) {
            assert(yyjson_get_len(key) == key_bytes);
            assert(yyjson_equals_str(yyjson_obj_get(answer, "type"), "noul"));
        }
    }
    yyjson_doc_free(doc);
}

static inline void jb_flow_answer(const jb_flow_client *c, size_t key_bytes) {
    jb_flow_answer_route(c, key_bytes, true);
}
#endif
