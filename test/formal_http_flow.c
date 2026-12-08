/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_http_flow.c; shared-component candidate.
 * Adapted: the two-client transport is test/formal_http_fixture.h, shared with
 * the startup and shutdown scopes. One collected OpenJev answer per request instead of SSE frames,
 * so the stream/reasoning checks are gone; large answers come from long question keys and are
 * written in 64 KiB slices; the export adds the stall table (pending answer or transport bytes) and
 * the collection table (headers only after result and cleanup; failed results answered with their
 * status). The real core is included too, so collection can observe a terminal job whose cleanup is
 * incomplete. Real HTTP coordinator and public provider with a deterministic two-client transport.
 * No Keel, sockets or native engine. Private setup is confined to
 * --export; ordinary scenarios admit real JSON through transport callbacks. */
#include "formal_http_fixture.h"
#include "../src/serving/core.c"

static jb_serving_status jb_flow_worker_status;

static void jb_flow_two_clients(unsigned failure) {
    bool partial = failure != 0;
    jb_serving_test t;
    jb_flow_start(&t);
    jb_transport *n = jb_flow_network;
    n->clients[0].blocked = !partial;
    n->clients[0].partial = partial;
    n->clients[0].defer_abort = failure == 2;
    jb_flow_request_named(0, 6);
    jb_flow_request_named(1, 6);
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

/* More answer than a single 16-slice visit can write: yield, then resume.
 * Both routes: the decisions answer echoes the request's names; the System
 * One answer echoes a result event larger than one slice. */
static void jb_flow_budget(bool decisions) {
    const size_t key = 17 * JB_HTTP_WRITE;
    jb_serving_test t;
    jb_flow_start(&t);
    jb_transport *n = jb_flow_network;
    jb_flow_request_sized(0, key, decisions);
    jb_serving_test_step(&t);
    jb_flow_tick();
    assert(n->clients[0].writes == 16 && !n->clients[0].finishing);
    for (unsigned turns = 0; !n->clients[0].finishing; turns++) {
        assert(turns < 4);
        unsigned before = n->clients[0].writes;
        jb_flow_tick();
        assert(n->clients[0].writes <= before + 16);
    }
    jb_flow_answer_route(&n->clients[0], key, decisions);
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
    jb_flow_request_named(0, 6);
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
    jb_flow_request_named(0, 6);
    jb_serving_test_step(&t);
    jb_flow_tick();
    jb_flow_close(0, 1);
    jb_flow_tick();
    assert(n->finished == 1);
    jb_flow_reset(&n->clients[0], old.generation + 1);
    jb_flow_request_named(0, 6);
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
        jb_flow_request_named(0, index & 1 ? 6 : JB_HTTP_WRITE);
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
        jb_flow_request_named(0, 6);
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
        jb_flow_request_named(0, 6);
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

/* fail: a response fails once. 0 write error, abort deferred; 1 answer
 * finished but the transport bytes stall, abort deferred. Then two more stall
 * periods pass before the close: columns aborts, first cause kept. */
static void jb_flow_export_fail(void) {
    printf(",\"fail\":[");
    for (unsigned index = 0; index < 2; index++) {
        jb_serving_test t;
        jb_flow_start(&t);
        jb_transport *n = jb_flow_network;
        n->export_mode = true;
        n->export_status = index ? JB_TRANSPORT_OK : JB_TRANSPORT_ERROR;
        n->clients[0].defer_abort = true;
        n->clients[0].pending = index == 1;
        jb_flow_request_named(0, 6);
        jb_serving_test_step(&t);
        jb_flow_tick();
        jb_http_job *j = jb_http_lookup(n->server, jb_flow_id(0));
        assert(j);
        for (unsigned period = 0; period < 3; period++) {
            atomic_fetch_add(&t.now, UINT64_C(200000000));
            jb_flow_tick();
        }
        uint32_t first = index ? JB_HTTP_ERROR_DEADLINE : JB_HTTP_ERROR_TRANSPORT;
        printf("%s[%u,%u,%u]", index ? "," : "", index, n->clients[0].aborts,
               j->observation.error_code == first);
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
        jb_flow_export_fail();
        puts("}");
        return 0;
    }
    assert(argc == 1);
    jb_flow_budget(true);
    jb_flow_budget(false);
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
