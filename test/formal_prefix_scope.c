/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Principal-scoped prefix clearing, exported from the real core.
 * Follows the conventions of the scopes ported from Inkleberry Finn
 * (formal/ring, formal/shutdown): the canonical core is included, the provider
 * is a public-ABI double, and every row is one real bind or worker step.
 *
 * The double tracks whose run produced the session's prefix entry: "" after a
 * clear, "?" for contents of unknown provenance. A run against an entry
 * produced for another principal is recorded, not prevented.
 *
 * Step rows: pc prefix_cache; own the recorded entry owner (0 none, 1 the
 * requesting principal "ab", 2 another "cd", 3 a prefix of it, "a"); cf the
 * clear status (0 OK, 1 INTERNAL, 2 INVALID_ARGUMENT, 3 REQUEST); st 0 none,
 * 1 cancelled before the step, 2 the deadline passes during the clear, 3 it
 * passes during create; cr create fails with REQUEST. Outputs: clears,
 * creates, runs, owner after (0 none, 1 "ab", 2 another), reason, healthy,
 * foreign entry at run.
 * Bind rows: pc, the bind clear fails, a stale owner from an earlier binding.
 * Outputs: bind succeeded, clears, owner reset, entry cleared. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static const jb_status jb_ps_clear_status[] = {JB_OK, JB_ERROR_INTERNAL, JB_ERROR_INVALID_ARGUMENT,
                                               JB_ERROR_REQUEST};

static struct {
    unsigned pc, cf, st, cr, clears, creates, runs, foreign;
    char entry[8];
    jb_serving_test *t;
} jb_ps;

static struct jb_infer_request jb_ps_request;

static jb_status jb_ps_session(jb_infer_session *s, jb_infer_session_info_v1 *out,
                               jb_infer_error_v1 *e) {
    (void)s;
    (void)e;
    out->state = JB_HANDLE_READY;
    out->max_active_runs = 1;
    out->prefix_cache = jb_ps.pc;
    return JB_OK;
}

static jb_status jb_ps_clear(jb_infer_session *s, jb_infer_error_v1 *e) {
    (void)s;
    (void)e;
    jb_ps.clears++;
    if (jb_ps.st == 2)
        atomic_store(&jb_ps.t->now, 20000); /* past the envelope deadline */
    jb_status status = jb_ps_clear_status[jb_ps.cf];
    strcpy(jb_ps.entry, status ? "?" : "");
    return status;
}

static jb_status jb_ps_create(jb_infer_session *s, const jb_infer_input_v1 *i,
                              const jb_infer_request_config_v1 *c, jb_infer_request **r,
                              jb_infer_error_v1 *e) {
    (void)s;
    (void)i;
    (void)c;
    (void)e;
    jb_ps.creates++;
    if (jb_ps.st == 3)
        atomic_store(&jb_ps.t->now, 20000);
    *r = jb_ps.cr ? NULL : &jb_ps_request;
    return jb_ps.cr ? JB_ERROR_REQUEST : JB_OK;
}

static jb_status jb_ps_run(jb_infer_request *r, jb_infer_emit_fn emit, void *context,
                           jb_infer_error_v1 *error) {
    (void)r;
    (void)error;
    jb_ps.runs++;
    /* Only a retained entry can leak: without prefix_cache nothing is kept. */
    if (jb_ps.pc && strcmp(jb_ps.entry, "") && strcmp(jb_ps.entry, "ab"))
        jb_ps.foreign = 1;
    strcpy(jb_ps.entry, jb_ps.pc ? "ab" : "");
    jb_infer_event_v1 event;
    JB_INFER_INIT(event);
    event.kind = JB_INFER_EVENT_RESULT;
    event.json = (jb_infer_bytes){"{}", 2};
    (void)emit(context, &event);
    return JB_OK;
}

static jb_status jb_ps_result(const jb_infer_request *r, jb_infer_result_v1 *out,
                              jb_infer_error_v1 *e) {
    (void)r;
    (void)e;
    out->status = JB_OK;
    out->state = JB_REQUEST_COMPLETED;
    out->input_tokens = 42;
    out->prefill_tokens = 40;
    out->result_bytes = 2;
    return JB_OK;
}

static jb_status jb_ps_close(jb_infer_request **r, jb_infer_error_v1 *e) {
    (void)e;
    *r = NULL;
    return JB_OK;
}

static jb_infer_api_v1 jb_ps_api(void) {
    jb_infer_api_v1 api = jb_serving_test_api;
    api.session_info = jb_ps_session;
    api.session_clear_cache = jb_ps_clear;
    api.request_create = jb_ps_create;
    api.request_run = jb_ps_run;
    api.request_result = jb_ps_result;
    api.request_close = jb_ps_close;
    return api;
}

static jb_serving *jb_ps_server(jb_serving_test *t, unsigned pc) {
    jb_serving_test_init(t);
    t->prefix_cache = pc;
    t->features |= JB_INFER_CAP_PREFIX_CACHE;
    jb_ps.t = t;
    jb_serving_config c = jb_serving_test_config(t);
    assert(jb_serving_create(&c, &t->server) == JB_SERVING_OK);
    return t->server;
}

static unsigned jb_ps_owner(const jb_serving *s) {
    return !s->cache_principal_bytes                                               ? 0
           : s->cache_principal_bytes == 2 && !memcmp(s->cache_principal, "ab", 2) ? 1
                                                                                   : 2;
}

static void jb_ps_step(unsigned pc, unsigned own, unsigned cf, unsigned st, unsigned cr,
                       bool first) {
    static const char *const owners[] = {"", "ab", "cd", "a"};
    static const char *const entries[] = {"?", "ab", "cd", "a"};
    memset(&jb_ps, 0, sizeof jb_ps);
    jb_serving_test t;
    jb_ps.pc = pc;
    jb_serving *s = jb_ps_server(&t, pc);
    jb_infer_api_v1 api = jb_ps_api();
    assert(jb_serving_worker_bind(s, &api, &t.model, &t.session) == JB_SERVING_OK);
    /* Private state stands for earlier steps: the recorded owner and the entry. */
    memcpy(s->cache_principal, owners[own], strlen(owners[own]));
    s->cache_principal_bytes = strlen(owners[own]);
    strcpy(jb_ps.entry, pc ? entries[own] : "");
    jb_ps.clears = 0;
    jb_ps.cf = cf;
    jb_ps.st = st;
    jb_ps.cr = cr;
    jb_serving_envelope e = jb_serving_test_envelope(&t, "ab");
    jb_serving_id id, active;
    assert(jb_serving_submit(s, &e, &id) == JB_SERVING_OK);
    assert(jb_serving_dispatch(s, &active) == JB_SERVING_OK);
    if (st == 1)
        assert(jb_serving_cancel(s, id, JB_SERVING_REASON_CANCEL, NULL, NULL) == JB_SERVING_OK);
    assert(jb_serving_worker_step(s) == JB_SERVING_OK);
    jb_serving_job *j = &s->jobs[id.slot];
    printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", first ? "" : ",", pc, own, cf, st, cr,
           jb_ps.clears, jb_ps.creates, jb_ps.runs, jb_ps_owner(s),
           (unsigned)atomic_load(&j->reason), (unsigned)atomic_load(&s->healthy), jb_ps.foreign);
    assert(jb_serving_retire(s, id) == JB_SERVING_OK);
    jb_serving_test_end(&t);
}

static void jb_ps_bind(unsigned pc, unsigned fail, unsigned prior, bool first) {
    memset(&jb_ps, 0, sizeof jb_ps);
    jb_serving_test t;
    jb_ps.pc = pc;
    jb_ps.cf = fail;
    jb_serving *s = jb_ps_server(&t, pc);
    if (prior) { /* left by an earlier binding of this core */
        memcpy(s->cache_principal, "cd", 2);
        s->cache_principal_bytes = 2;
    }
    strcpy(jb_ps.entry, "?");
    jb_infer_api_v1 api = jb_ps_api();
    jb_serving_status status = jb_serving_worker_bind(s, &api, &t.model, &t.session);
    printf("%s[%u,%u,%u,%u,%u,%u,%u]", first ? "" : ",", pc, fail, prior, status == JB_SERVING_OK,
           jb_ps.clears, !s->cache_principal_bytes, !jb_ps.entry[0]);
    assert(status == JB_SERVING_OK || status == JB_SERVING_PROVIDER_ERROR);
    jb_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--export")) {
        fprintf(stderr, "usage: %s --export\n", argv[0]);
        return 2;
    }
    printf("{\"step\":[");
    bool first = true;
    for (unsigned pc = 0; pc < 2; pc++)
        for (unsigned own = 0; own < 4; own++)
            for (unsigned cf = 0; cf < 4; cf++)
                for (unsigned st = 0; st < 4; st++)
                    for (unsigned cr = 0; cr < 2; cr++) {
                        jb_ps_step(pc, own, cf, st, cr, first);
                        first = false;
                    }
    printf("],\"bind\":[");
    first = true;
    for (unsigned pc = 0; pc < 2; pc++)
        for (unsigned fail = 0; fail < 2; fail++)
            for (unsigned prior = 0; prior < 2; prior++) {
                jb_ps_bind(pc, fail, prior, first);
                first = false;
            }
    puts("]}");
    return 0;
}
