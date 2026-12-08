/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_startup.c; shared-component candidate.
 * Adapted: jb-serve links its provider, so a test jb_infer_get_api returns the
 * double instead of dlopen/dlclose; five startup stages (model and session
 * defaults, model_create, model_load, session_create; no request defaults or
 * session_prepare); --cli runs the real main over Keel for exit dispositions,
 * with an opt-in event-budget seam (below).
 * Execute the composition root's actual worker with a public-ABI double.
 * No model-quality claims. Failure dispositions are exported, not asserted
 * here, so compiled mutants must execute before the independent oracle rejects. */
#define main jb_startup_cli_main
#define jb_http_create jb_startup_http_create
#include "../apps/serve/serve.c"
#undef jb_http_create
#undef main

#include "formal_http_fixture.h"
#include "../src/serving/core.c"

/* Stages 1-5 are the provider startup calls, 6 is binding, 7 session close
 * and 8 model close. Stops 1-5 arrive inside a stage, 6 after boot before
 * publication; 7 (--late-stop) arrives inside binding. */
enum { JB_STARTUP_STAGES = 5, JB_STARTUP_BIND = 6, JB_STARTUP_FAILURES = 9, JB_STARTUP_STOPS = 7 };

typedef struct {
    jb_serve_host host;
    jb_serve_options options;
    jb_serving_test provider;
    unsigned failure, pause, arrived, calls, closes;
    bool released;
} jb_startup_test;

static jb_startup_test *jb_startup_current;

/* --cli seam, off unless JB_FORMAL_STARTUP_EVENT_BYTES is set: main's
 * serving.event_bytes exceeds the core's 65536-byte limit, so jb_http_create
 * refuses main's configuration. Overriding only that field lets the shutdown
 * and teardown branches of main run; the unmodified run records the defect. */
jb_serving_status jb_startup_http_create(const jb_http_config *c, jb_http_server **out) {
    const char *bytes = getenv("JB_FORMAL_STARTUP_EVENT_BYTES");
    if (!bytes)
        return jb_http_create(c, out);
    jb_http_config copy = *c;
    copy.serving.event_bytes = (size_t)strtoul(bytes, NULL, 10);
    return jb_http_create(&copy, out);
}

const char *jb_version(void) {
    return "formal-startup";
}

static jb_status jb_startup_stage(unsigned stage) {
    jb_startup_test *x = jb_startup_current;
    x->calls |= 1u << (stage - 1);
    if (x->pause == stage) { /* --cli never pauses: main owns that host */
        assert(!pthread_mutex_lock(&x->host.gate));
        x->arrived = stage;
        assert(!pthread_cond_broadcast(&x->host.changed));
        while (!x->released)
            assert(!pthread_cond_wait(&x->host.changed, &x->host.gate));
        assert(!pthread_mutex_unlock(&x->host.gate));
    }
    return x->failure == stage ? JB_ERROR_INTERNAL : JB_OK;
}

static jb_status jb_startup_backend(jb_infer_backend_info_v1 *b, jb_infer_error_v1 *e) {
    if (jb_startup_current->pause == JB_STARTUP_BIND)
        (void)jb_startup_stage(JB_STARTUP_BIND); /* stop after handoff snapshot, inside binding */
    return jb_serving_test_backend(b, e);
}

static jb_status jb_startup_defaults(uint32_t kind, void *record, jb_infer_error_v1 *e) {
    (void)e;
    (void)record; /* caller initializes every struct before asking for defaults */
    return jb_startup_stage(kind == JB_DEFAULT_MODEL ? 1 : 2);
}

static jb_status jb_startup_model_create(const jb_infer_model_config_v1 *c, jb_infer_model **out,
                                         jb_infer_error_v1 *e) {
    (void)c;
    (void)e;
    jb_status status = jb_startup_stage(3);
    if (!status)
        *out = &jb_startup_current->provider.model;
    return status;
}

static jb_status jb_startup_load(jb_infer_model *m, const jb_infer_source_v1 *s,
                                 jb_infer_error_v1 *e) {
    (void)m;
    (void)s;
    (void)e;
    return jb_startup_stage(4);
}

static jb_status jb_startup_session_create(jb_infer_model *m, const jb_infer_session_config_v1 *c,
                                           jb_infer_session **out, jb_infer_error_v1 *e) {
    (void)m;
    (void)c;
    (void)e;
    jb_status status = jb_startup_stage(5);
    if (!status)
        *out = &jb_startup_current->provider.session;
    return status;
}

static jb_status jb_startup_session_close(jb_infer_session **s, jb_infer_error_v1 *e) {
    (void)e;
    jb_startup_test *x = jb_startup_current;
    x->closes = x->closes * 10 + 1;
    if (x->failure == 7)
        return JB_ERROR_INTERNAL;
    *s = NULL;
    return JB_OK;
}

static jb_status jb_startup_model_close(jb_infer_model **m, jb_infer_error_v1 *e) {
    (void)e;
    jb_startup_test *x = jb_startup_current;
    x->closes = x->closes * 10 + 2;
    if (x->failure == 8)
        return JB_ERROR_INTERNAL;
    *m = NULL;
    return JB_OK;
}

static jb_infer_api_v1 jb_startup_api;

static void jb_startup_table(void) {
    jb_startup_api = jb_serving_test_api;
    jb_startup_api.backend_info = jb_startup_backend;
    jb_startup_api.defaults = jb_startup_defaults;
    jb_startup_api.model_create = jb_startup_model_create;
    jb_startup_api.model_load = jb_startup_load;
    jb_startup_api.session_create = jb_startup_session_create;
    jb_startup_api.session_close = jb_startup_session_close;
    jb_startup_api.model_close = jb_startup_model_close;
}

/* The composition root's only provider entry, linked directly in jb-serve. */
jb_status jb_infer_get_api(uint32_t major, uint32_t min_minor, const void **out) {
    const char *mode = getenv("JB_FORMAL_STARTUP_PROVIDER");
    *out = NULL;
    if (major != JB_INFER_ABI_MAJOR || min_minor || (mode && !strcmp(mode, "rejected")))
        return JB_INFER_ABI_MISMATCH;
    *out = &jb_startup_api;
    return JB_OK;
}

static void jb_startup_wait(jb_startup_test *x, unsigned stage) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    while (stage ? x->arrived != stage : !x->host.booted)
        assert(!pthread_cond_timedwait(&x->host.changed, &x->host.gate, &deadline));
}

static void jb_startup_case(unsigned failure, unsigned stop) {
    jb_startup_test x = {0};
    jb_startup_current = &x;
    x.failure = failure;
    /* Stops after an earlier failure cannot reach that callback: observe boot instead. */
    x.pause =
        stop == 7 ? JB_STARTUP_BIND
        : stop <= JB_STARTUP_STAGES && (!failure || failure >= stop || failure > JB_STARTUP_STAGES)
            ? stop
            : 0;
    jb_flow_start(&x.provider);
    assert(jb_serving_worker_unbind(x.provider.server) == JB_SERVING_OK);
    if (failure == JB_STARTUP_BIND)
        x.provider.features = 0;
    jb_serve_options_defaults(&x.options);
    x.options.model = "fixture";
    x.host.api = &jb_startup_api;
    x.host.options = &x.options;
    x.host.http = jb_flow_network->server;
    assert(!pthread_mutex_init(&x.host.gate, NULL));
    assert(!pthread_cond_init(&x.host.changed, NULL));
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, jb_serve_worker, &x.host));
    assert(!pthread_mutex_lock(&x.host.gate));
    if (stop == 7) {
        jb_startup_wait(&x, 0);
        x.host.published = true;
        assert(!pthread_cond_broadcast(&x.host.changed));
    }
    jb_startup_wait(&x, x.pause);
    if (stop) {
        x.host.stop = true;
        x.released = true;
        assert(!pthread_cond_broadcast(&x.host.changed));
    }
    jb_startup_wait(&x, 0);
    /* stop=6 is the exact unpublished/booted boundary; stop=0 publishes HTTP. */
    x.host.published = !stop || stop == 7;
    assert(!pthread_cond_broadcast(&x.host.changed));
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    while (!x.host.bound)
        assert(!pthread_cond_timedwait(&x.host.changed, &x.host.gate, &deadline));
    unsigned ready = (unsigned)jb_serving_ready(x.provider.server);
    x.host.stop = true;
    assert(!pthread_cond_broadcast(&x.host.changed));
    assert(!pthread_mutex_unlock(&x.host.gate));
    assert(!pthread_join(thread, NULL));
    printf("[%u,%u,%u,%u,%u,%u]", failure, stop, x.calls, ready, x.closes, x.host.status != JB_OK);
    /* Test-owned fixture destruction is not recovery of failed native resources. */
    assert(jb_http_destroy(&x.host.http) == JB_SERVING_OK);
    x.provider.server = NULL;
    jb_serving_test_end(&x.provider);
    assert(!pthread_cond_destroy(&x.host.changed));
    assert(!pthread_mutex_destroy(&x.host.gate));
}

int main(int argc, char **argv) {
    jb_startup_table();
    if (argc > 1 && !strcmp(argv[1], "--cli")) {
        static jb_startup_test x;
        const char *failure = getenv("JB_FORMAL_STARTUP_FAILURE");
        jb_serving_test_init(&x.provider);
        x.failure = failure ? (unsigned)atoi(failure) : 0;
        jb_startup_current = &x;
        return jb_startup_cli_main(argc - 1, argv + 1);
    }
    if (argc > 1 && !strcmp(argv[1], "--late-stop")) {
        jb_startup_case(0, 7);
        putchar('\n');
        return 0;
    }
    printf("{\"failure_domain\":[0,1,2,3,4,5,6,7,8],"
           "\"stop_domain\":[0,1,2,3,4,5,6],\"rows\":[");
    for (unsigned failure = 0; failure < JB_STARTUP_FAILURES; failure++)
        for (unsigned stop = 0; stop < JB_STARTUP_STOPS; stop++) {
            if (failure || stop)
                putchar(',');
            jb_startup_case(failure, stop);
        }
    puts("]}");
    return 0;
}
