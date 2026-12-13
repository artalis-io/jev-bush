/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 23eecb5 test/serving_http_host.c; shared-component candidate.
 * Adapted: the decision-route server over the real Keel adapter and the CPU
 * provider double. Configured by JB_HTTP_TEST_* variables; prints the port,
 * then a JSON summary of the observations at exit. No model qualification. */
#include "serving_provider.h"
#include "../apps/serve/serve_log.h"
#include <serving/jb_http.h>
#include <serving/jb_transport_keel.h>
#include <signal.h>

/* The Keel event backend linked, from the Makefile. */
#ifndef JB_KEEL_BACKEND
#define JB_KEEL_BACKEND "unknown"
#endif

static jb_http_observation jb_http_test_observations[512];
static size_t jb_http_test_observation_count;

static int jb_http_test_observe(void *context, const jb_http_observation *o) {
    (void)context;
    char line[2048];
    assert(jb_serve_log_format(o, line, sizeof line)); /* every record is loggable */
    if (getenv("JB_HTTP_TEST_DROP_OBSERVATIONS") || jb_http_test_observation_count == 512)
        return 1;
    jb_http_test_observations[jb_http_test_observation_count++] = *o;
    return 0;
}

static pthread_mutex_t jb_http_test_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t jb_http_test_changed = PTHREAD_COND_INITIALIZER;
static bool jb_http_test_work, jb_http_test_exit;
static jb_http_server *jb_http_test_server;

static void jb_http_test_dispatch(void *context) {
    (void)context;
    pthread_mutex_lock(&jb_http_test_gate);
    jb_http_test_work = true;
    pthread_cond_signal(&jb_http_test_changed);
    pthread_mutex_unlock(&jb_http_test_gate);
}

static void *jb_http_test_worker(void *context) {
    jb_serving_test *t = context;
    for (;;) {
        pthread_mutex_lock(&jb_http_test_gate);
        while (!jb_http_test_work && !jb_http_test_exit)
            pthread_cond_wait(&jb_http_test_changed, &jb_http_test_gate);
        bool exit = jb_http_test_exit;
        jb_http_test_work = false;
        pthread_mutex_unlock(&jb_http_test_gate);
        if (exit)
            break;
        if (jb_serving_worker_step(t->server) == JB_SERVING_PROVIDER_ERROR)
            jb_http_stop(jb_http_test_server);
    }
    return NULL;
}

/* As jb-serve: the first signal lets admitted decisions finish, a second
 * cancels them; main wakes this thread after the loop. */
static void *jb_http_test_signal(void *context) {
    sigset_t *signals = context;
    int signal_number;
    for (unsigned received = 0; received < 2 && !sigwait(signals, &signal_number); received++) {
        pthread_mutex_lock(&jb_http_test_gate);
        bool exit = jb_http_test_exit;
        pthread_mutex_unlock(&jb_http_test_gate);
        if (exit)
            break;
        jb_http_stop(jb_http_test_server);
    }
    return NULL;
}

static void jb_http_test_listening(void *context, uint16_t port) {
    (void)context;
    printf("%u\n", port);
    fflush(stdout);
}

/* Constant-time bearer comparison with OpenJev's prefix and space handling. */
static int jb_http_test_authorize(void *context, jb_infer_bytes header, char *principal,
                                  size_t capacity, size_t *bytes) {
    const char *key = context;
    const char *token = header.data;
    size_t n = (size_t)header.bytes;
    if (n >= 7 && !memcmp(token, "Bearer ", 7))
        token += 7, n -= 7;
    while (n && *token == ' ')
        token++, n--;
    while (n && token[n - 1] == ' ')
        n--;
    size_t k = strlen(key);
    unsigned difference = n != k;
    for (size_t i = 0; i < k; i++)
        difference |= (unsigned char)(i < n ? token[i] : 0) ^ (unsigned char)key[i];
    if (difference || capacity < 4)
        return 0;
    memcpy(principal, "user", 4);
    *bytes = 4;
    return 1;
}

static uint32_t jb_http_test_number(const char *name, uint32_t fallback) {
    const char *value = getenv(name);
    return value ? (uint32_t)strtoul(value, NULL, 10) : fallback;
}

static uint64_t jb_http_test_clock(void *context) {
    (void)context;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    assert(!pthread_sigmask(SIG_BLOCK, &signals, NULL));
    jb_serving_test t;
    jb_serving_test_init(&t);
    const char *key = getenv("JB_HTTP_TEST_KEY");
    t.prefix_cache = getenv("JB_HTTP_TEST_PREFIX_CACHE") != NULL;
    if (t.prefix_cache)
        t.features |= JB_INFER_CAP_PREFIX_CACHE;
    jb_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = jb_serving_test_config(&t);
    c.serving.now_ns = jb_http_test_clock;
    c.serving.retained = jb_http_test_number("JB_HTTP_TEST_RETAINED", 8);
    c.serving.queued = jb_http_test_number("JB_HTTP_TEST_QUEUED", 4);
    c.serving.per_principal = c.serving.retained;
    c.serving.queue_wait_ns =
        (uint64_t)jb_http_test_number("JB_HTTP_TEST_QUEUE_MS", 5000) * UINT64_C(1000000);
    c.serving.event_bytes = jb_http_test_number("JB_HTTP_TEST_EVENT_BYTES", 65536);
    c.serving.max_envelope_bytes = 2 * 1024 * 1024;
    c.transport.struct_size = sizeof c.transport;
    c.transport.bind_address = "127.0.0.1";
    c.transport.connections = 32;
    c.transport.body_bytes = 256 * 1024;
    c.transport.output_bytes = 256 * 1024;
    c.transport.read_timeout_ms = 5000;
    uint32_t deadline_ms = jb_http_test_number("JB_HTTP_TEST_DEADLINE_MS", 5000);
    /* The transport cutoff is a safety net behind the serving deadline, so an
     * expired decision is cancelled and answered with a 504. */
    c.transport.request_timeout_ms = deadline_ms + 2000;
    c.transport.tick_ms = 5;
    c.network = jb_transport_keel_api();
    c.model_alias = "diffusiongemma-26b";
    c.max_questions = jb_http_test_number("JB_HTTP_TEST_MAX_QUESTIONS", 256);
    c.answer_bytes = jb_http_test_number("JB_HTTP_TEST_ANSWER_BYTES", 1024 * 1024);
    c.deadline_ns = (uint64_t)deadline_ms * 1000000;
    c.stall_ns = UINT64_C(2000000000);
    c.shutdown_ns =
        (uint64_t)jb_http_test_number("JB_HTTP_TEST_SHUTDOWN_MS", 3000) * UINT64_C(1000000);
    c.dispatch = jb_http_test_dispatch;
    c.listening = jb_http_test_listening;
    c.request_namespace = "test";
    c.build_id = "test-build";
    c.model_id = "test-model";
    c.device = getenv("JB_HTTP_TEST_DEVICE");
    c.device_uuid = getenv("JB_HTTP_TEST_DEVICE_UUID");
    c.math = getenv("JB_HTTP_TEST_MATH");
    c.kernels = "provider-double";
    c.event_backend = JB_KEEL_BACKEND;
    c.observe = jb_http_test_observe;
    if (key) {
        c.authorize = jb_http_test_authorize;
        c.authorization_context = (void *)key;
    }
    assert(jb_http_create(&c, &jb_http_test_server) == JB_SERVING_OK);
    t.server = jb_http_core(jb_http_test_server);
    assert(jb_serving_worker_bind(t.server, &jb_serving_test_api, &t.model, &t.session) ==
           JB_SERVING_OK);
    pthread_t worker, signal_thread;
    assert(!pthread_create(&worker, NULL, jb_http_test_worker, &t));
    assert(!pthread_create(&signal_thread, NULL, jb_http_test_signal, &signals));
    jb_serving_status run = jb_http_run(jb_http_test_server);
    bool unusable = jb_http_unusable(jb_http_test_server);
    pthread_mutex_lock(&jb_http_test_gate);
    jb_http_test_exit = true;
    pthread_cond_signal(&jb_http_test_changed);
    pthread_mutex_unlock(&jb_http_test_gate);
    assert(!pthread_join(worker, NULL));
    pthread_kill(signal_thread, SIGTERM);
    assert(!pthread_join(signal_thread, NULL));
    assert(jb_serving_worker_unbind(t.server) == JB_SERVING_OK);
    assert(jb_http_destroy(&jb_http_test_server) == JB_SERVING_OK);
    t.server = NULL;
    size_t admitted = 0, rejected = 0, finished = 0, completed = 0, outcomes[16] = {0};
    for (size_t i = 0; i < jb_http_test_observation_count; i++) {
        const jb_http_observation *o = &jb_http_test_observations[i];
        admitted += o->event == JB_HTTP_ADMITTED;
        rejected += o->event == JB_HTTP_REJECTED;
        finished += o->event == JB_HTTP_FINISHED;
        completed += o->event == JB_HTTP_FINISHED && o->outcome == JB_HTTP_COMPLETED;
        if (o->event == JB_HTTP_FINISHED && o->outcome < 16)
            outcomes[o->outcome]++;
    }
    printf("{\"run\":%u,\"admitted\":%zu,\"rejected\":%zu,\"finished\":%zu,\"completed\":%zu,"
           "\"runs\":%u,\"poisoned\":%s,\"unusable\":%s,\"outcomes\":{",
           run, admitted, rejected, finished, completed, atomic_load(&t.runs),
           atomic_load(&t.poisoned) ? "true" : "false", unusable ? "true" : "false");
    for (unsigned i = 0, first = 1; i < 16; i++)
        if (outcomes[i]) {
            printf("%s\"%s\":%zu", first ? "" : ",", jb_http_outcome_name(i), outcomes[i]);
            first = 0;
        }
    puts("}}");
    fflush(stdout);
    jb_serving_test_end(&t);
    return 0;
}
