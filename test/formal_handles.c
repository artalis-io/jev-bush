/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_handles.c; shared-component candidate.
 * Adapted: drives Jev Bush's real src/infer/provider.c over the library double
 * in formal_provider.h. Jev Bush has no handle busy flags, preparation step or
 * failing native close: its guards are the model's session count, the
 * session's request count and running flag, and the request's state. --export
 * prints every guard over its input domain and the interleavings the model
 * relies on, including the run's epilogue order and clear_cache's claim. */
#include "formal_provider.h"
#include "../src/infer/provider.c"

static const jb_infer_api_v1 *jb_fh_api;

static uint32_t jb_fh_emit(void *context, const jb_infer_event_v1 *event) {
    (void)context, (void)event;
    return JB_CALLBACK_CONTINUE;
}

static jb_infer_model *jb_fh_model(int load) {
    jb_infer_model *m = NULL;
    jb_infer_model_config_v1 c;
    JB_INFER_INIT(c);
    JB_FX_CHECK(!jb_fh_api->defaults(JB_DEFAULT_MODEL, &c, NULL));
    JB_FX_CHECK(!jb_fh_api->model_create(&c, &m, NULL));
    if (load) {
        jb_infer_source_v1 source;
        JB_INFER_INIT(source);
        source.directory = (jb_infer_bytes){"formal", 6};
        JB_FX_CHECK(!jb_fh_api->model_load(m, &source, NULL));
    }
    return m;
}

static jb_status jb_fh_session_status(jb_infer_model *m, jb_infer_session **s) {
    return jb_fh_api->session_create(m, NULL, s, NULL);
}

static jb_infer_session *jb_fh_session(jb_infer_model *m) {
    jb_infer_session *s = NULL;
    JB_FX_CHECK(!jb_fh_session_status(m, &s));
    return s;
}

static jb_status jb_fh_request_status(jb_infer_session *s, jb_infer_request **r) {
    jb_infer_input_v1 input;
    JB_INFER_INIT(input);
    input.kind = JB_INFER_INPUT_JSON;
    input.json = (jb_infer_bytes){"{}", 2};
    return jb_fh_api->request_create(s, &input, NULL, r, NULL);
}

static jb_infer_request *jb_fh_request(jb_infer_session *s) {
    jb_infer_request *r = NULL;
    JB_FX_CHECK(!jb_fh_request_status(s, &r));
    return r;
}

/* Disposes of a decision's handles after it is exported; a mutant may have
 * left the counts wrong, which the export has already recorded. */
static void jb_fh_dispose(jb_infer_session **s, jb_infer_model **m) {
    if (*s)
        atomic_store(&(*s)->requests, 0);
    JB_FX_CHECK(!jb_fh_api->session_close(s, NULL));
    if (*m)
        atomic_store(&(*m)->sessions, 0);
    JB_FX_CHECK(!jb_fh_api->model_close(m, NULL));
}

static jb_status jb_fh_run(jb_infer_request *r) {
    return jb_fh_api->request_run(r, jb_fh_emit, NULL, NULL);
}

static jb_status jb_fh_load(jb_infer_model *m) {
    jb_infer_source_v1 source;
    JB_INFER_INIT(source);
    source.directory = (jb_infer_bytes){"formal", 6};
    return jb_fh_api->model_load(m, &source, NULL);
}

/* model_close over the session count: [sessions, status, handle kept]. */
static void jb_fh_export_model(void) {
    printf("\"model_close\":[");
    for (unsigned n = 0; n < 3; n++) {
        jb_infer_model *m = jb_fh_model(1);
        atomic_store(&m->sessions, n);
        jb_status status = jb_fh_api->model_close(&m, NULL);
        printf("%s[%u,%d,%u]", n ? "," : "", n, (int)status, m != NULL);
        if (m) {
            atomic_store(&m->sessions, 0);
            JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL));
        }
    }
    /* model_load over [state, library failure]: [.., status, state after]. */
    printf("],\"model_load\":[");
    for (unsigned state = 0; state < 3; state++)
        for (unsigned fail = 0; fail < 2; fail++) {
            jb_fx_reset();
            jb_infer_model *m = jb_fh_model(0);
            m->state = state;
            jb_fx.load_fail = (int)fail;
            jb_status status = jb_fh_load(m);
            printf("%s[%u,%u,%d,%u]", state || fail ? "," : "", state, fail, (int)status, m->state);
            JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL));
        }
    printf("]");
}

/* session_create over [model state, fault (0 none, 1 handle allocation,
 * 2 library session)]: [.., status, created, sessions after, objects
 * allocated]. */
static void jb_fh_export_session(void) {
    printf(",\"session_create\":[");
    for (unsigned state = 0; state < 3; state++)
        for (unsigned fault = 0; fault < 3; fault++) {
            jb_fx_reset();
            jb_infer_model *m = jb_fh_model(1);
            m->state = state;
            long live = jb_fx_live;
            unsigned natives = jb_fx.sessions;
            jb_fx_fail_countdown = fault == 1;
            jb_fx.native_fail = fault == 2;
            jb_infer_session *s = NULL;
            jb_status status = jb_fh_session_status(m, &s);
            jb_fx_fail_countdown = 0;
            jb_fx.native_fail = 0;
            printf("%s[%u,%u,%d,%u,%u,%ld]", state || fault ? "," : "", state, fault, (int)status,
                   s != NULL, atomic_load(&m->sessions),
                   jb_fx_live - live + (long)jb_fx.sessions - (long)natives);
            if (s)
                JB_FX_CHECK(!jb_fh_api->session_close(&s, NULL));
            m->state = JB_HANDLE_READY;
            JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL));
        }
    /* session_close over [requests, running]: [.., status, kept, model
     * sessions after, objects released]. */
    printf("],\"session_close\":[");
    for (unsigned n = 0; n < 3; n++)
        for (unsigned running = 0; running < 2; running++) {
            jb_infer_model *m = jb_fh_model(1);
            jb_infer_session *s = jb_fh_session(m);
            atomic_store(&s->requests, n);
            atomic_store(&s->running, running);
            long live = jb_fx_live;
            unsigned natives = jb_fx.sessions;
            jb_status status = jb_fh_api->session_close(&s, NULL);
            printf("%s[%u,%u,%d,%u,%u,%ld]", n || running ? "," : "", n, running, (int)status,
                   s != NULL, atomic_load(&m->sessions),
                   live - jb_fx_live + (long)natives - (long)jb_fx.sessions);
            if (s) {
                atomic_store(&s->requests, 0);
                atomic_store(&s->running, 0);
                JB_FX_CHECK(!jb_fh_api->session_close(&s, NULL));
            }
            JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL));
        }
    /* session_clear_cache over running: [running, status, dropped, running after]. */
    printf("],\"clear_cache\":[");
    for (unsigned running = 0; running < 2; running++) {
        jb_fx_reset();
        jb_infer_model *m = jb_fh_model(1);
        jb_infer_session *s = jb_fh_session(m);
        atomic_store(&s->running, running);
        jb_status status = jb_fh_api->session_clear_cache(s, NULL);
        printf("%s[%u,%d,%u,%u]", running ? "," : "", running, (int)status, jb_fx.prefix_drops,
               atomic_load(&s->running));
        atomic_store(&s->running, 0);
        jb_fh_dispose(&s, &m);
    }
    /* session_info over the library's poison flag: [poisoned, state]. */
    printf("],\"session_info\":[");
    for (unsigned poisoned = 0; poisoned < 2; poisoned++) {
        jb_infer_model *m = jb_fh_model(1);
        jb_infer_session *s = jb_fh_session(m);
        s->session->poisoned = (int)poisoned;
        jb_infer_session_info_v1 info;
        JB_INFER_INIT(info);
        JB_FX_CHECK(!jb_fh_api->session_info(s, &info, NULL));
        printf("%s[%u,%u]", poisoned ? "," : "", poisoned, info.state);
        jb_fh_dispose(&s, &m);
    }
    printf("]");
}

/* request_create over [fault (0 none, 1 handle, 2 JSON copy)]: [.., status,
 * created, requests after, objects allocated]; request_close over the request
 * state: [state, status, kept, requests after, objects released]. */
static void jb_fh_export_request(void) {
    printf(",\"request_create\":[");
    for (unsigned fault = 0; fault < 3; fault++) {
        jb_fx_reset();
        jb_infer_model *m = jb_fh_model(1);
        jb_infer_session *s = jb_fh_session(m);
        long live = jb_fx_live;
        jb_fx_fail_countdown = fault;
        jb_infer_request *r = NULL;
        jb_status status = jb_fh_request_status(s, &r);
        jb_fx_fail_countdown = 0;
        printf("%s[%u,%d,%u,%u,%ld]", fault ? "," : "", fault, (int)status, r != NULL,
               atomic_load(&s->requests), jb_fx_live - live);
        if (r)
            JB_FX_CHECK(!jb_fh_api->request_close(&r, NULL));
        jb_fh_dispose(&s, &m);
    }
    printf("],\"request_close\":[");
    for (unsigned state = 0; state < 5; state++) {
        jb_infer_model *m = jb_fh_model(1);
        jb_infer_session *s = jb_fh_session(m);
        jb_infer_request *r = jb_fh_request(s);
        atomic_store(&r->state, state);
        long live = jb_fx_live;
        jb_status status = jb_fh_api->request_close(&r, NULL);
        printf("%s[%u,%d,%u,%u,%ld]", state ? "," : "", state, (int)status, r != NULL,
               atomic_load(&s->requests), live - jb_fx_live);
        if (r) {
            atomic_store(&r->state, JB_REQUEST_COMPLETED);
            JB_FX_CHECK(!jb_fh_api->request_close(&r, NULL));
        }
        jb_fh_dispose(&s, &m);
    }
    printf("]");
}

/* While a request decides: close its model, its session and itself, run and
 * close a second request of the session. [model close, session close, second
 * run, second close, close of the running request, run status, close after
 * the run, both parents alive, requests counted after the run, after all]. */
typedef struct {
    jb_infer_model *model;
    jb_infer_session *session;
    jb_infer_request *running, *other;
    jb_status status[7];
} jb_fh_world;

static void jb_fh_during_run(void *p) {
    jb_fh_world *w = p;
    w->status[0] = jb_fh_api->model_close(&w->model, NULL);
    w->status[1] = jb_fh_api->session_close(&w->session, NULL);
    w->status[2] = jb_fh_run(w->other);
    w->status[3] = jb_fh_api->request_close(&w->other, NULL);
    w->status[4] = jb_fh_api->request_close(&w->running, NULL);
}

static void jb_fh_composition(void) {
    jb_fx_reset();
    jb_fh_world w = {0};
    w.model = jb_fh_model(1);
    w.session = jb_fh_session(w.model);
    w.running = jb_fh_request(w.session);
    w.other = jb_fh_request(w.session);
    jb_fx.at_layer = jb_fh_during_run;
    jb_fx.context = &w;
    jb_fx_quarantine = 1;
    w.status[5] = jb_fh_run(w.running);
    /* A mutant may have closed a parent: never read through a closed handle. */
    unsigned requests = w.session ? atomic_load(&w.session->requests) : 99;
    w.status[6] = jb_fh_api->request_close(&w.running, NULL);
    jb_fx_quarantine = 0;
    printf(",\"composition\":[%d,%d,%d,%d,%d,%d,%d,%u,%u,%u]", (int)w.status[0], (int)w.status[1],
           (int)w.status[2], (int)w.status[3], (int)w.status[4], (int)w.status[5], (int)w.status[6],
           w.model != NULL && w.session != NULL, requests,
           w.session ? atomic_load(&w.session->requests) : 99);
    jb_fh_dispose(&w.session, &w.model);
}

/* model_close runs while session_close releases the library session. */
static void jb_fh_close_model(void *p) {
    jb_fh_world *w = p;
    w->status[0] = jb_fh_api->model_close(&w->model, NULL);
}

static void jb_fh_uncharge_race(void) {
    jb_fx_reset();
    jb_fh_world w = {0};
    w.model = jb_fh_model(1);
    w.session = jb_fh_session(w.model);
    jb_fx_quarantine = 1;
    jb_fx.at_session_free = jb_fh_close_model;
    jb_fx.free_context = &w;
    w.status[1] = jb_fh_api->session_close(&w.session, NULL);
    jb_fx_quarantine = 0;
    printf(",\"uncharge_race\":[%d,%d,%u]", (int)w.status[0], (int)w.status[1], w.model != NULL);
    if (w.model)
        JB_FX_CHECK(!jb_fh_api->model_close(&w.model, NULL));
}

/* The terminal state is published last: at the run's release of the
 * session's running flag the request is still RUNNING, so a close from a
 * caller that polls request_progress is refused; once the terminal state is
 * visible the run touches neither handle. [close status, run status, kept]. */
static void jb_fh_close_request(void *p) {
    jb_fh_world *w = p;
    w->status[0] = jb_fh_api->request_close(&w->running, NULL);
}

static void jb_fh_epilogue(void) {
    jb_fx_reset();
    jb_fh_world w = {0};
    w.model = jb_fh_model(1);
    w.session = jb_fh_session(w.model);
    w.running = jb_fh_request(w.session);
    jb_fx_quarantine = 1;
    jb_fx_arm(&w.session->running, JB_FX_STORE, 0, 0, jb_fh_close_request, &w);
    w.status[1] = jb_fh_run(w.running);
    jb_fx_quarantine = 0;
    printf(",\"epilogue_close\":[%d,%d,%u]", (int)w.status[0], (int)w.status[1], w.running != NULL);
    if (w.running)
        JB_FX_CHECK(!jb_fh_api->request_close(&w.running, NULL));
    jb_fh_dispose(&w.session, &w.model);
}

/* session_clear_cache claims the session like a run: a run that starts while
 * the prefix entry is being dropped is refused. [clear status, run status,
 * decided during the drop, running after]. */
static void jb_fh_run_running(void *p) {
    jb_fh_world *w = p;
    w->status[0] = jb_fh_run(w->running);
}

static void jb_fh_clear_race(void) {
    jb_fx_reset();
    jb_fh_world w = {0};
    w.model = jb_fh_model(1);
    w.session = jb_fh_session(w.model);
    w.running = jb_fh_request(w.session);
    jb_fx.at_drop = jb_fh_run_running;
    jb_fx.drop_context = &w;
    w.status[1] = jb_fh_api->session_clear_cache(w.session, NULL);
    printf(",\"clear_race\":[%d,%d,%u,%u]", (int)w.status[1], (int)w.status[0], jb_fx.overlapped,
           atomic_load(&w.session->running));
    atomic_store(&w.running->state, JB_REQUEST_COMPLETED);
    JB_FX_CHECK(!jb_fh_api->request_close(&w.running, NULL));
    jb_fh_dispose(&w.session, &w.model);
}

static void jb_fh_export(void) {
    jb_fx_reset();
    printf("{");
    jb_fh_export_model();
    jb_fh_export_session();
    jb_fh_export_request();
    jb_fh_composition();
    jb_fh_uncharge_race();
    jb_fh_epilogue();
    jb_fh_clear_race();
    printf("}\n");
}

/* Children first, refused closes keep their handle, balance at the end. */
static int jb_fh_regressions(void) {
    jb_fx_reset();
    long live = jb_fx_live;
    jb_infer_model *m = jb_fh_model(0);
    jb_infer_session *s = NULL;
    JB_FX_CHECK(jb_fh_session_status(m, &s) == JB_INFER_NOT_READY && !s);
    jb_fx.load_fail = 1;
    JB_FX_CHECK(jb_fh_load(m) == JB_ERROR_MODEL && m->state == JB_HANDLE_FAILED);
    JB_FX_CHECK(jb_fh_load(m) == JB_INFER_INVALID_STATE);
    JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL) && !m);
    jb_fx.load_fail = 0;
    m = jb_fh_model(1);
    s = jb_fh_session(m);
    jb_infer_request *r = jb_fh_request(s);
    JB_FX_CHECK(jb_fh_api->model_close(&m, NULL) == JB_INFER_INVALID_STATE && m);
    JB_FX_CHECK(jb_fh_api->session_close(&s, NULL) == JB_INFER_INVALID_STATE && s);
    JB_FX_CHECK(!jb_fh_run(r));
    JB_FX_CHECK(!jb_fh_api->session_clear_cache(s, NULL) && jb_fx.prefix_drops == 1);
    JB_FX_CHECK(!jb_fh_api->request_close(&r, NULL) && !r && !atomic_load(&s->requests));
    JB_FX_CHECK(!jb_fh_api->session_close(&s, NULL) && !s && !atomic_load(&m->sessions));
    JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL) && !m);
    JB_FX_CHECK(!jb_fh_api->model_close(&m, NULL) && !jb_fh_api->session_close(&s, NULL) &&
                !jb_fh_api->request_close(&r, NULL));
    JB_FX_CHECK(jb_fx_live == live && !jb_fx.models && !jb_fx.sessions);
    puts("handles: close guards, counts, load failure and allocation balance passed");
    return 0;
}

int main(int argc, char **argv) {
    const void *table = NULL;
    JB_FX_CHECK(jb_infer_get_api(JB_INFER_ABI_MAJOR, 0, &table) == JB_OK);
    jb_fh_api = table;
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        jb_fh_export();
        return 0;
    }
    return jb_fh_regressions();
}
