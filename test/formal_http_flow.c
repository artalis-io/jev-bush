/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_http_flow.c; shared-component candidate.
 * Adapted: one collected OpenJev answer per request instead of SSE frames, so
 * the stream/reasoning checks are gone; large answers come from long question
 * keys and are written in 64 KiB slices; the export adds the stall table
 * (pending answer or transport bytes) and the collection table (headers only
 * after result and cleanup; failed results answered with their status). The
 * real core is included too, so collection can observe a terminal job whose
 * cleanup is incomplete.
 * Real HTTP coordinator and public provider with a deterministic two-client
 * transport. No Keel, sockets or native engine. Private setup is confined to
 * --export; ordinary scenarios admit real JSON through transport callbacks. */
#include "serving_provider.h"
#include "../src/serving/core.c"
#include "../src/serving/http/server.c"

#define JB_FLOW_OUTPUT (4u << 20)

typedef struct {
    uint64_t generation, progress;
    bool live, begun, finishing, blocked, partial, defer_abort, pending, advance;
    unsigned writes, aborts, finishes, expected_status, status, attempts;
    const void *first;
    size_t first_bytes;
    char *output, *refused;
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
static jb_serving_status jb_flow_worker_status;

static jb_transport_id jb_flow_id(unsigned slot) {
    return (jb_transport_id){slot, jb_flow_network->clients[slot].generation};
}

static jb_flow_client *jb_flow_lookup(jb_transport *t, jb_transport_id id) {
    assert(id.slot < 2 && t->clients[id.slot].live &&
           id.generation == t->clients[id.slot].generation);
    return &t->clients[id.slot];
}

static void jb_flow_reset(jb_flow_client *c, uint64_t generation) {
    char *output = c->output, *refused = c->refused;
    memset(c, 0, sizeof *c);
    c->output = output;
    c->refused = refused;
    c->generation = generation;
    c->live = true;
}

static jb_transport_status jb_flow_create(const jb_transport_config *c, jb_transport **out) {
    *out = c->allocator.allocate(c->allocator.context, sizeof **out);
    assert(*out);
    memset(*out, 0, sizeof **out);
    (*out)->config = *c;
    for (unsigned i = 0; i < 2; i++) {
        jb_flow_client *client = &(*out)->clients[i];
        client->output = malloc(JB_FLOW_OUTPUT);
        client->refused = malloc(JB_FLOW_OUTPUT);
        assert(client->output && client->refused);
        jb_flow_reset(client, 7 + i);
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
    assert(!c->begun);
    if (!t->export_mode)
        assert(status == (c->expected_status ? c->expected_status : 200));
    c->begun = true;
    c->status = status;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_flow_write(jb_transport *t, jb_transport_id id, const void *data,
                                         size_t bytes) {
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

static jb_transport_status jb_flow_finish(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    assert(!c->finishing);
    c->finishes++;
    c->finishing = true;
    return JB_TRANSPORT_OK;
}

static uint64_t jb_flow_progress(jb_transport *t, jb_transport_id id) {
    jb_flow_client *c = jb_flow_lookup(t, id);
    if (c->advance)
        c->progress++;
    return c->progress;
}

static size_t jb_flow_pending(jb_transport *t, jb_transport_id id) {
    return jb_flow_lookup(t, id)->pending;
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
    for (unsigned i = 0; i < 2; i++) {
        free(t->clients[i].output);
        free(t->clients[i].refused);
    }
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

static void jb_flow_start(jb_serving_test *t) {
    jb_serving_test_init(t);
    jb_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = jb_serving_test_config(t);
    c.serving.queue_wait_ns = UINT64_C(1000000000);
    c.serving.max_envelope_bytes = 65536;
    c.serving.event_bytes = 65536;
    c.transport.struct_size = sizeof c.transport;
    c.transport.output_bytes = 131072;
    c.transport.body_bytes = JB_FLOW_OUTPUT;
    c.network = &jb_flow_api;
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

static void jb_flow_tick(void) {
    jb_transport *t = jb_flow_network;
    t->config.callbacks.tick(t->config.callbacks.context);
}

/* A decisions request whose one question name is key_bytes long. The library
 * sees an indexed System One body; the answer echoes the name, so its length
 * chooses the number of 64 KiB slices. */
static void jb_flow_request(unsigned slot, size_t key_bytes) {
    static const char head[] = "{\"model\":\"jev-latest\",\"input\":\"hello\",\"questions\":[{"
                               "\"type\":\"predicate\",\"instructions\":\"urgent?\",\"name\":\"";
    static const char tail[] = "\"}]}";
    size_t bytes = sizeof head - 1 + key_bytes + sizeof tail - 1;
    char *body = malloc(bytes);
    assert(body && key_bytes);
    memcpy(body, head, sizeof head - 1);
    memset(body + sizeof head - 1, 'q', key_bytes);
    memcpy(body + sizeof head - 1 + key_bytes, tail, sizeof tail - 1);
    jb_transport_request q = {0};
    q.method = (jb_infer_bytes){"POST", 4};
    q.path = (jb_infer_bytes){"/v1/decisions", 13};
    q.content_type = (jb_infer_bytes){"application/json", 16};
    q.body = (jb_infer_bytes){body, bytes};
    q.started_ns = atomic_load(&jb_serving_test_current->now);
    jb_flow_network->config.callbacks.request(jb_flow_network->config.callbacks.context,
                                              jb_flow_id(slot), &q);
    free(body);
}

static void jb_flow_end(jb_serving_test *t) {
    jb_http_server *s = jb_flow_network->server;
    assert(jb_serving_worker_unbind(t->server) == JB_SERVING_OK);
    assert(jb_http_destroy(&s) == JB_SERVING_OK);
    t->server = NULL;
    jb_serving_test_end(t);
}

/* One complete 200 answer: one head, no abort, one finish, the rendered JSON
 * (the provider double's stub answer for the one predicate). */
static void jb_flow_answer(const jb_flow_client *c, size_t key_bytes) {
    assert(c->begun && c->status == 200 && c->finishes == 1 && !c->aborts);
    assert(c->writes >= (c->bytes + JB_HTTP_WRITE - 1) / JB_HTTP_WRITE);
    yyjson_doc *doc = yyjson_read(c->output, c->bytes, 0);
    assert(doc);
    yyjson_val *answers = yyjson_obj_get(yyjson_doc_get_root(doc), "answers");
    yyjson_val *answer = yyjson_arr_get_first(answers);
    assert(yyjson_arr_size(answers) == 1);
    assert(yyjson_get_len(yyjson_obj_get(answer, "name")) == key_bytes);
    assert(yyjson_equals_str(yyjson_obj_get(answer, "type"), "predicate"));
    assert(yyjson_is_real(yyjson_obj_get(answer, "probability")));
    yyjson_doc_free(doc);
}

static void jb_flow_two_clients(unsigned failure) {
    bool partial = failure != 0;
    jb_serving_test t;
    jb_flow_start(&t);
    jb_transport *n = jb_flow_network;
    n->clients[0].blocked = !partial;
    n->clients[0].partial = partial;
    n->clients[0].defer_abort = failure == 2;
    jb_flow_request(0, 6);
    jb_flow_request(1, 6);
    assert(n->dispatches == 1);
    jb_serving_test_step(&t);
    jb_flow_tick();
    assert(n->dispatches == 2);
    jb_serving_test_step(&t);
    for (unsigned i = 0; i < 4; i++) {
        unsigned before = n->clients[0].writes;
        jb_flow_tick();
        assert(n->clients[0].writes <= before + 1); /* blocked client yields */
    }
    jb_flow_answer(&n->clients[1], 6);
    jb_flow_close(1, 1);
    jb_flow_tick();
    assert(n->finished >= 1 && n->clients[0].finishes == 0);
    if (partial) {
        assert(n->clients[0].writes == 1 && n->clients[0].bytes == 3 && n->clients[0].aborts == 1);
        if (failure == 2) {
            assert(n->clients[0].live && n->finished == 1);
            jb_http_job *j = jb_http_lookup(n->server, jb_flow_id(0));
            assert(j && j->finishing && !j->closed);
            n->config.callbacks.writable(n->config.callbacks.context, jb_flow_id(0));
            assert(n->clients[0].writes == 1 && n->clients[0].aborts == 1);
            jb_flow_close(0, 0);
        }
    } else {
        assert(n->clients[0].bytes == 0 && n->clients[0].refused_bytes);
        n->clients[0].blocked = false;
        n->config.callbacks.writable(n->config.callbacks.context, jb_flow_id(0));
        jb_flow_answer(&n->clients[0], 6);
        jb_flow_close(0, 1);
    }
    jb_flow_tick();
    assert(n->finished == 2);
    jb_flow_end(&t);
}

/* More answer than a single 16-slice visit can write: yield, then resume. */
static void jb_flow_budget(void) {
    const size_t key = 17 * JB_HTTP_WRITE;
    jb_serving_test t;
    jb_flow_start(&t);
    jb_transport *n = jb_flow_network;
    jb_flow_request(0, key);
    jb_serving_test_step(&t);
    jb_flow_tick();
    assert(n->clients[0].writes == 16 && !n->clients[0].finishing);
    for (unsigned turns = 0; !n->clients[0].finishing; turns++) {
        assert(turns < 4);
        unsigned before = n->clients[0].writes;
        jb_flow_tick();
        assert(n->clients[0].writes <= before + 16);
    }
    jb_flow_answer(&n->clients[0], key);
    assert(n->clients[0].writes == (n->clients[0].bytes + JB_HTTP_WRITE - 1) / JB_HTTP_WRITE);
    jb_flow_close(0, 1);
    jb_flow_tick();
    assert(n->finished == 1);
    jb_flow_end(&t);
}

static void *jb_flow_worker(void *context) {
    jb_serving_test *t = context;
    jb_flow_worker_status = jb_serving_worker_step(t->server);
    return NULL;
}

static void jb_flow_disconnect(unsigned pause, unsigned failures) {
    jb_serving_test t;
    jb_flow_start(&t);
    t.pause = pause;
    t.close_fail = failures;
    jb_transport *n = jb_flow_network;
    jb_flow_request(0, 6);
    pthread_t worker;
    assert(!pthread_create(&worker, NULL, jb_flow_worker, &t));
    jb_serving_test_wait(&t, pause);
    size_t live = t.live, bytes = t.bytes;
    jb_transport_id old = jb_flow_id(0);
    jb_flow_close(0, 0);
    jb_flow_tick();
    n->config.callbacks.closed(n->config.callbacks.context, old, 0); /* duplicate */
    n->config.callbacks.writable(n->config.callbacks.context, old);
    assert(t.live == live && t.bytes == bytes && n->finished == 0);
    assert(!n->clients[0].writes); /* no write to a disconnected ID */
    jb_serving_test_release(&t, pause);
    assert(!pthread_join(worker, NULL));
    assert(jb_flow_worker_status == (failures ? JB_SERVING_PROVIDER_ERROR : JB_SERVING_OK));
    jb_flow_tick();
    if (failures) {
        assert(t.live == live && t.bytes == bytes && !n->finished);
        assert(jb_serving_worker_step(t.server) == JB_SERVING_OK);
        jb_flow_tick();
    }
    assert(n->finished == 1 && t.live < live && !n->clients[0].writes);
    assert(atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 1 + failures);
    if (pause == JB_TEST_RUN)
        assert(atomic_load(&t.cancels) >= 1);
    jb_flow_end(&t);
}

static void jb_flow_reuse(void) {
    jb_serving_test t;
    jb_flow_start(&t);
    jb_transport *n = jb_flow_network;
    jb_transport_id old = jb_flow_id(0);
    jb_flow_request(0, 6);
    jb_serving_test_step(&t);
    jb_flow_tick();
    jb_flow_close(0, 1);
    jb_flow_tick();
    assert(n->finished == 1);
    jb_flow_reset(&n->clients[0], old.generation + 1);
    jb_flow_request(0, 6);
    n->config.callbacks.closed(n->config.callbacks.context, old, 0);
    n->config.callbacks.writable(n->config.callbacks.context, old);
    assert(!jb_http_lookup(n->server, jb_flow_id(0))->closed);
    jb_serving_test_step(&t);
    jb_flow_tick();
    jb_flow_answer(&n->clients[0], 6);
    jb_flow_close(0, 1);
    jb_flow_tick();
    assert(n->finished == 2);
    jb_flow_end(&t);
}

/* Settle an export case: close what is still open and retire everything. */
static void jb_flow_settle(jb_serving_test *t) {
    jb_transport *n = jb_flow_network;
    if (n->clients[0].live)
        jb_flow_close(0, 0);
    jb_flow_tick();
    jb_serving_status step = jb_serving_worker_step(t->server);
    assert(step == JB_SERVING_OK || step == JB_SERVING_EMPTY);
    jb_flow_tick();
    jb_flow_end(t);
}

/* rows: the first slice's write disposition. Index status*2 + last slice; a
 * non-last slice is the first of a two-slice answer. Later writes block. */
static void jb_flow_export_writes(void) {
    static const unsigned statuses[] = {0, 1, 2, 3, 4, 5, 99};
    printf("\"statuses\":[0,1,2,3,4,5,99],\"domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13],"
           "\"rows\":[");
    for (unsigned index = 0; index < 14; index++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_transport *n = jb_flow_network;
        jb_flow_request(0, index & 1 ? 6 : JB_HTTP_WRITE);
        jb_serving_test_step(&t);
        n->export_mode = true;
        n->export_status = statuses[index / 2];
        jb_flow_tick();
        jb_http_job *j = jb_http_lookup(n->server, jb_flow_id(0));
        assert(j && j->collected && (j->answer.bytes <= JB_HTTP_WRITE) == (index & 1));
        printf("%s[%u,%u,%u,%u,%u]", index ? "," : "", index, j->offset == 0,
               n->clients[0].finishes, n->clients[0].aborts, n->clients[0].attempts);
        jb_flow_settle(&t);
    }
    printf("]");
}

/* stall: index answer-bytes-pending + 2*transport-pending + 4*progress; one
 * visit, then the stall limit elapses before the next. */
static void jb_flow_export_stall(void) {
    printf(",\"stall\":[");
    for (unsigned index = 0; index < 8; index++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_transport *n = jb_flow_network;
        jb_flow_request(0, 6);
        jb_serving_test_step(&t);
        n->clients[0].blocked = index & 1;
        n->clients[0].pending = index & 2;
        n->clients[0].advance = index & 4;
        jb_flow_tick();
        atomic_fetch_add(&t.now, UINT64_C(200000000));
        jb_flow_tick();
        printf("%s[%u,%u,%u]", index ? "," : "", index, n->clients[0].aborts,
               n->clients[0].finishes);
        jb_flow_settle(&t);
    }
    printf("]");
}

/* collect: 0 event read, run not terminal; 1 terminal, cleanup incomplete;
 * 2 complete; 3 close failed; 4 deadline seen by emit with the result kept.
 * Each row is the client's state after the visit that decides it. */
static void jb_flow_collect_row(unsigned index) {
    const jb_flow_client *c = &jb_flow_network->clients[0];
    printf("%s[%u,%u,%u,%u,%u,%u]", index ? "," : "", index, c->begun, c->status,
           c->begun && c->bytes && strstr(c->output, "\"answers\"") != NULL, c->finishes,
           c->aborts);
}

static void jb_flow_export_collect(void) {
    printf(",\"collect\":[");
    for (unsigned index = 0; index < 5; index++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_transport *n = jb_flow_network;
        n->export_mode = true;
        n->export_status = JB_TRANSPORT_OK;
        t.close_fail = index == 3;
        t.pause = index == 0 ? JB_TEST_CLOSE : index == 4 ? JB_TEST_RUN : 0;
        jb_flow_request(0, 6);
        pthread_t worker;
        assert(!pthread_create(&worker, NULL, jb_flow_worker, &t));
        if (t.pause) {
            jb_serving_test_wait(&t, t.pause);
            if (index == 4)
                atomic_fetch_add(&t.now, UINT64_C(2000000000));
            else {
                jb_flow_tick(); /* the result event is read; nothing begins */
                assert(jb_http_lookup(n->server, jb_flow_id(0))->received);
                jb_flow_collect_row(index);
            }
            jb_serving_test_release(&t, t.pause);
        }
        assert(!pthread_join(worker, NULL));
        jb_http_job *j = jb_http_lookup(n->server, jb_flow_id(0));
        assert(j);
        jb_serving_job *job = &t.server->jobs[j->job.slot];
        if (index == 1)
            atomic_store_explicit(&job->done, false, memory_order_release);
        jb_flow_tick();
        if (index == 1)
            atomic_store_explicit(&job->done, true, memory_order_release);
        if (index)
            jb_flow_collect_row(index);
        if (index == 3)
            assert(jb_serving_worker_step(t.server) == JB_SERVING_OK); /* close retry */
        jb_flow_settle(&t);
    }
    printf("]");
}

static int jb_flow_suite(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        printf("{");
        jb_flow_export_writes();
        jb_flow_export_stall();
        jb_flow_export_collect();
        puts("}");
        return 0;
    }
    assert(argc == 1);
    jb_flow_budget();
    jb_flow_two_clients(0);
    jb_flow_two_clients(1);
    jb_flow_two_clients(2);
    jb_flow_disconnect(JB_TEST_RUN, 0);
    jb_flow_disconnect(JB_TEST_CLOSE, 1);
    jb_flow_reuse();
    puts("HTTP flow: two-client bounded progress, lossless retry, no partial-error replay, "
         "disconnect/cleanup and stale-generation schedules passed");
    return 0;
}

#ifndef JB_TEST_FLOW_EMBED
int main(int argc, char **argv) {
    return jb_flow_suite(argc, argv);
}
#endif
