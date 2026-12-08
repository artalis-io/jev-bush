/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_cancel.c; shared-component candidate.
 * Adapted: drives Jev Bush's real src/infer/provider.c (state CAS, session
 * claim, cancel-flag exchange, no seal) over the library double in
 * formal_provider.h. --export prints request_cancel over every (state, flag)
 * and request_run over every (state, flag, session busy, library outcome),
 * plus the forced interleavings the model relies on, including the order of
 * the session release and the terminal store. */
#include "formal_provider.h"
#include "../src/infer/provider.c"

static const jb_infer_api_v1 *jb_fc_api;

static uint32_t jb_fc_emit_count;

static uint32_t jb_fc_emit(void *context, const jb_infer_event_v1 *event) {
    (void)context;
    if (event->kind == JB_INFER_EVENT_RESULT)
        jb_fc_emit_count++;
    return JB_CALLBACK_CONTINUE;
}

static jb_infer_model *jb_fc_model(void) {
    jb_infer_model_config_v1 c;
    JB_INFER_INIT(c);
    JB_FX_CHECK(!jb_fc_api->defaults(JB_DEFAULT_MODEL, &c, NULL));
    jb_infer_model *m = NULL;
    JB_FX_CHECK(!jb_fc_api->model_create(&c, &m, NULL));
    jb_infer_source_v1 source;
    JB_INFER_INIT(source);
    source.directory = (jb_infer_bytes){"formal", 6};
    JB_FX_CHECK(!jb_fc_api->model_load(m, &source, NULL));
    return m;
}

static jb_infer_session *jb_fc_session(jb_infer_model *m) {
    jb_infer_session *s = NULL;
    JB_FX_CHECK(!jb_fc_api->session_create(m, NULL, &s, NULL));
    return s;
}

static jb_infer_request *jb_fc_request(jb_infer_session *s) {
    jb_infer_input_v1 input;
    JB_INFER_INIT(input);
    input.kind = JB_INFER_INPUT_JSON;
    input.json = (jb_infer_bytes){"{}", 2};
    jb_infer_request *r = NULL;
    JB_FX_CHECK(!jb_fc_api->request_create(s, &input, NULL, &r, NULL));
    return r;
}

static void jb_fc_close(jb_infer_request **r, jb_infer_session **s, jb_infer_model **m) {
    if (r && *r) {
        atomic_store(&(*r)->state, JB_REQUEST_COMPLETED);
        JB_FX_CHECK(!jb_fc_api->request_close(r, NULL));
    }
    JB_FX_CHECK(!jb_fc_api->session_close(s, NULL));
    JB_FX_CHECK(!jb_fc_api->model_close(m, NULL));
}

static uint32_t jb_fc_cancel(jb_infer_request *r) {
    uint32_t disposition = 0;
    JB_FX_CHECK(!jb_fc_api->request_cancel(r, &disposition, NULL));
    return disposition;
}

static jb_status jb_fc_run(jb_infer_request *r) {
    return jb_fc_api->request_run(r, jb_fc_emit, NULL, NULL);
}

static jb_infer_result_v1 jb_fc_result(jb_infer_request *r) {
    jb_infer_result_v1 result;
    JB_INFER_INIT(result);
    JB_FX_CHECK(!jb_fc_api->request_result(r, &result, NULL));
    return result;
}

static uint32_t jb_fc_session_state(jb_infer_session *s) {
    jb_infer_session_info_v1 info;
    JB_INFER_INIT(info);
    JB_FX_CHECK(!jb_fc_api->session_info(s, &info, NULL));
    return info.state;
}

/* Another thread's complete call, run at an injection point. */
typedef struct {
    jb_infer_request *request;
    uint32_t disposition;
    jb_status status;
} jb_fc_other;

static void jb_fc_other_cancel(void *p) {
    jb_fc_other *o = p;
    o->disposition = jb_fc_cancel(o->request);
}

static void jb_fc_other_run(void *p) {
    jb_fc_other *o = p;
    o->status = jb_fc_run(o->request);
}

/* request_cancel over every request state and flag value. */
static void jb_fc_export_cancel(void) {
    printf("\"cancel\":[");
    for (unsigned state = 0; state < 5; state++)
        for (unsigned flag = 0; flag < 2; flag++) {
            jb_infer_model *m = jb_fc_model();
            jb_infer_session *s = jb_fc_session(m);
            jb_infer_request *r = jb_fc_request(s);
            atomic_store(&r->state, state);
            atomic_store(&r->cancel, flag);
            uint32_t disposition = jb_fc_cancel(r);
            printf("%s[%u,%u,%u,%u,%u]", state || flag ? "," : "", state, flag, disposition,
                   atomic_load(&r->cancel), atomic_load(&r->state));
            jb_fc_close(&r, &s, &m);
        }
    printf("]");
}

/* request_run over every request state, flag, session claim and library
 * outcome: [state, flag, busy, outcome, status, state after, library called,
 * session running after, session failed, events emitted, flag after]. */
static void jb_fc_export_run(void) {
    printf(",\"run\":[");
    int first = 1;
    for (unsigned state = 0; state < 5; state++)
        for (unsigned flag = 0; flag < 2; flag++)
            for (unsigned busy = 0; busy < 2; busy++)
                for (unsigned outcome = 0; outcome < 4; outcome++) {
                    jb_fx_reset();
                    jb_infer_model *m = jb_fc_model();
                    jb_infer_session *s = jb_fc_session(m);
                    jb_infer_request *r = jb_fc_request(s);
                    atomic_store(&r->state, state);
                    atomic_store(&r->cancel, flag);
                    atomic_store(&s->running, busy);
                    jb_fc_other other = {r, 0, 0};
                    jb_fx.outcome = outcome;
                    if (outcome == JB_FX_CANCEL_DURING) {
                        jb_fx.at_layer = jb_fc_other_cancel;
                        jb_fx.context = &other;
                    }
                    jb_fc_emit_count = 0;
                    jb_status status = jb_fc_run(r);
                    unsigned after = atomic_load(&r->state);
                    printf("%s[%u,%u,%u,%u,%d,%u,%u,%u,%u,%u,%u]", first ? "" : ",", state, flag,
                           busy, outcome, (int)status, after, jb_fx.calls != 0,
                           atomic_load(&s->running), jb_fc_session_state(s) == JB_HANDLE_FAILED,
                           jb_fc_emit_count, atomic_load(&r->cancel));
                    first = 0;
                    atomic_store(&s->running, 0);
                    jb_fc_close(&r, &s, &m);
                }
    printf("]");
}

/* A cancel loads a non-terminal state, then the whole run completes before
 * its flag exchange: accepted, yet the request completed normally. */
static void jb_fc_late_accept(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_fc_other run = {r, 0, 0};
    jb_fx_arm(&r->cancel, JB_FX_WRITE, 1, 0, jb_fc_other_run, &run);
    uint32_t disposition = jb_fc_cancel(r);
    jb_infer_result_v1 result = jb_fc_result(r);
    printf(",\"late_accept\":[%u,%u,%d,%u,%u]", disposition, atomic_load(&r->state),
           (int)run.status, result.cancel_requested, jb_fx.calls);
    jb_fc_close(&r, &s, &m);
}

/* Two cancels race: the second runs completely inside the first's write. */
static void jb_fc_double_cancel(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_fc_other inner = {r, 0, 0};
    jb_fx_arm(&r->cancel, JB_FX_WRITE, 1, 0, jb_fc_other_cancel, &inner);
    uint32_t outer = jb_fc_cancel(r);
    printf(",\"double_cancel\":[%u,%u,%u]", outer, inner.disposition, atomic_load(&r->cancel));
    jb_fx_rule.armed = 0;
    jb_fc_close(&r, &s, &m);
}

/* Accepted before the run starts: no decision runs. */
static void jb_fc_early_cancel(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    uint32_t disposition = jb_fc_cancel(r);
    jb_status status = jb_fc_run(r);
    printf(",\"early_cancel\":[%u,%d,%u,%u,%u]", disposition, (int)status, jb_fx.calls,
           atomic_load(&r->state), atomic_load(&s->running));
    jb_fc_close(&r, &s, &m);
}

/* A request runs once. */
static void jb_fc_rerun(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_status first = jb_fc_run(r);
    jb_status second = jb_fc_run(r);
    printf(",\"rerun\":[%d,%d,%u,%u]", (int)first, (int)second, jb_fx.calls,
           atomic_load(&r->state));
    jb_fc_close(&r, &s, &m);
}

/* A second request's run while the first decides on the same session. */
static void jb_fc_busy(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_infer_request *other_request = jb_fc_request(s);
    jb_fc_other other = {other_request, 0, 0};
    jb_fx.at_layer = jb_fc_other_run;
    jb_fx.context = &other;
    jb_status status = jb_fc_run(r);
    unsigned other_state = atomic_load(&other_request->state);
    unsigned depth = jb_fx.max_depth;
    jb_status later = jb_fc_run(other_request);
    printf(",\"busy\":[%d,%u,%d,%u,%d]", (int)other.status, other_state, (int)status, depth,
           (int)later);
    JB_FX_CHECK(!jb_fc_api->request_close(&other_request, NULL));
    jb_fc_close(&r, &s, &m);
}

/* Cancelled mid-decision, then the session serves the next request. */
static void jb_fc_reuse(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_fc_other other = {r, 0, 0};
    jb_fx.at_layer = jb_fc_other_cancel;
    jb_fx.context = &other;
    jb_status status = jb_fc_run(r);
    unsigned info = jb_fc_session_state(s);
    JB_FX_CHECK(!jb_fc_api->request_close(&r, NULL));
    r = jb_fc_request(s);
    jb_status next = jb_fc_run(r);
    printf(",\"reuse\":[%u,%d,%u,%d,%u]", other.disposition, (int)status, info, (int)next,
           atomic_load(&s->running));
    jb_fc_close(&r, &s, &m);
}

/* An inference failure poisons the session; the next request fails. */
static void jb_fc_poison(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    jb_fx.outcome = JB_FX_INTERNAL;
    jb_status status = jb_fc_run(r);
    unsigned info = jb_fc_session_state(s);
    JB_FX_CHECK(!jb_fc_api->request_close(&r, NULL));
    r = jb_fc_request(s);
    jb_fx.outcome = JB_FX_OK;
    jb_status next = jb_fc_run(r);
    printf(",\"poison\":[%d,%u,%d,%u,%u]", (int)status, info, (int)next, atomic_load(&r->state),
           atomic_load(&s->running));
    jb_fc_close(&r, &s, &m);
}

/* The terminal state is published last: record the session's running flag
 * at the terminal store of a completed and of a cancelled run. */
typedef struct {
    jb_infer_session *session;
    unsigned running;
} jb_fc_seen;

static void jb_fc_see_running(void *p) {
    jb_fc_seen *seen = p;
    seen->running = atomic_load(&seen->session->running);
}

static void jb_fc_terminal_last(void) {
    unsigned running[2];
    for (unsigned cancelled = 0; cancelled < 2; cancelled++) {
        jb_fx_reset();
        jb_infer_model *m = jb_fc_model();
        jb_infer_session *s = jb_fc_session(m);
        jb_infer_request *r = jb_fc_request(s);
        jb_fc_other other = {r, 0, 0};
        jb_fc_seen seen = {s, 2};
        if (cancelled) {
            jb_fx.at_layer = jb_fc_other_cancel;
            jb_fx.context = &other;
        }
        jb_fx_arm(&r->state, JB_FX_STORE, 0,
                  cancelled ? JB_REQUEST_CANCELLED : JB_REQUEST_COMPLETED, jb_fc_see_running,
                  &seen);
        (void)jb_fc_run(r);
        running[cancelled] = seen.running;
        jb_fx_rule.armed = 0;
        jb_fc_close(&r, &s, &m);
    }
    printf(",\"terminal_last\":[%u,%u]", running[0], running[1]);
}

static void jb_fc_export(void) {
    jb_fx_reset();
    printf("{");
    jb_fc_export_cancel();
    jb_fc_export_run();
    jb_fc_late_accept();
    jb_fc_double_cancel();
    jb_fc_early_cancel();
    jb_fc_rerun();
    jb_fc_busy();
    jb_fc_reuse();
    jb_fc_poison();
    jb_fc_terminal_last();
    printf(",\"live\":%ld,\"models\":%u,\"sessions\":%u}\n", jb_fx_live, jb_fx.models,
           jb_fx.sessions);
}

/* Regressions without the export: the documented outcomes, directly. */
static int jb_fc_regressions(void) {
    jb_fx_reset();
    jb_infer_model *m = jb_fc_model();
    jb_infer_session *s = jb_fc_session(m);
    jb_infer_request *r = jb_fc_request(s);
    JB_FX_CHECK(jb_fc_cancel(r) == JB_CANCEL_ACCEPTED);
    JB_FX_CHECK(jb_fc_cancel(r) == JB_CANCEL_ALREADY_REQUESTED);
    JB_FX_CHECK(jb_fc_run(r) == JB_ERROR_CANCELLED && !jb_fx.calls);
    JB_FX_CHECK(jb_fc_cancel(r) == JB_CANCEL_TOO_LATE);
    jb_infer_result_v1 result = jb_fc_result(r);
    JB_FX_CHECK(result.state == JB_REQUEST_CANCELLED && result.cancel_requested);
    JB_FX_CHECK(!jb_fc_api->request_close(&r, NULL));
    r = jb_fc_request(s);
    jb_fc_emit_count = 0;
    JB_FX_CHECK(jb_fc_run(r) == JB_OK && jb_fc_emit_count == 1);
    JB_FX_CHECK(jb_fc_run(r) == JB_INFER_INVALID_STATE);
    JB_FX_CHECK(jb_fc_cancel(r) == JB_CANCEL_TOO_LATE);
    JB_FX_CHECK(!jb_fc_api->request_close(&r, NULL));
    JB_FX_CHECK(!jb_fc_api->session_close(&s, NULL));
    JB_FX_CHECK(!jb_fc_api->model_close(&m, NULL));
    JB_FX_CHECK(!jb_fx_live && !jb_fx.models && !jb_fx.sessions);
    puts("Provider cancellation: pre-run, mid-run and late cancels, run-once and session reuse "
         "passed");
    return 0;
}

int main(int argc, char **argv) {
    const void *table = NULL;
    JB_FX_CHECK(jb_infer_get_api(JB_INFER_ABI_MAJOR, 0, &table) == JB_OK);
    jb_fc_api = table;
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        jb_fc_export();
        return 0;
    }
    return jb_fc_regressions();
}
