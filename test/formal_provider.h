/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_infer_fixture.h and test/infer_mock.c;
 * shared-component candidate.
 * Adapted: Jev Bush's provider is one file over the library, so a driver
 * includes this header and then the real src/infer/provider.c. The library
 * seam the provider calls (load, session, decision, prefix drop) is a
 * scripted double here, and every atomic the provider uses passes through an
 * injection point: a driver can run another thread's complete call at an
 * exact atomic boundary, a legal interleaving under sequential consistency,
 * with no scheduler and no timing. Never loads a model. */
#ifndef JB_TEST_FORMAL_PROVIDER_H
#define JB_TEST_FORMAL_PROVIDER_H
#include "core/internal.h"
#include <stdio.h>
#include <stdlib.h>

#define JB_FX_CHECK(x)                                                                             \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

/* One armed rule: before a matching atomic operation (a mask of these), run
 * the action once. */
enum {
    JB_FX_LOAD = 1,
    JB_FX_STORE = 2,
    JB_FX_EXCHANGE = 4,
    JB_FX_CAS = 8,
    JB_FX_ADD = 16,
    JB_FX_SUB = 32,
    JB_FX_WRITE = JB_FX_STORE | JB_FX_EXCHANGE | JB_FX_CAS
};

typedef void (*jb_fx_action)(void *context);

static struct {
    const volatile void *address;
    int op, any_value;
    unsigned value;
    jb_fx_action action;
    void *context;
    int armed;
} jb_fx_rule;

static void jb_fx_arm(const volatile void *address, int op, int any_value, unsigned value,
                      jb_fx_action action, void *context) {
    jb_fx_rule.address = address;
    jb_fx_rule.op = op;
    jb_fx_rule.any_value = any_value;
    jb_fx_rule.value = value;
    jb_fx_rule.action = action;
    jb_fx_rule.context = context;
    jb_fx_rule.armed = 1;
}

static void jb_fx_point(const volatile atomic_uint *p, int op, unsigned value) {
    if (jb_fx_rule.armed && jb_fx_rule.address == (const volatile void *)p &&
        (jb_fx_rule.op & op) && (jb_fx_rule.any_value || jb_fx_rule.value == value)) {
        jb_fx_rule.armed = 0;
        jb_fx_rule.action(jb_fx_rule.context);
    }
}

/* A mutant may stop using one of these. */
#define JB_FX_HOOK static __attribute__((unused))

JB_FX_HOOK unsigned jb_fx_load(const volatile atomic_uint *p) {
    jb_fx_point(p, JB_FX_LOAD, 0);
    return atomic_load(p);
}

JB_FX_HOOK void jb_fx_store(volatile atomic_uint *p, unsigned v) {
    jb_fx_point(p, JB_FX_STORE, v);
    atomic_store(p, v);
}

JB_FX_HOOK unsigned jb_fx_exchange(volatile atomic_uint *p, unsigned v) {
    jb_fx_point(p, JB_FX_EXCHANGE, v);
    return atomic_exchange(p, v);
}

JB_FX_HOOK int jb_fx_cas(volatile atomic_uint *p, unsigned *expected, unsigned v) {
    jb_fx_point(p, JB_FX_CAS, v);
    return atomic_compare_exchange_strong(p, expected, v);
}

JB_FX_HOOK unsigned jb_fx_add(volatile atomic_uint *p, unsigned v) {
    jb_fx_point(p, JB_FX_ADD, v);
    return atomic_fetch_add(p, v);
}

JB_FX_HOOK unsigned jb_fx_sub(volatile atomic_uint *p, unsigned v) {
    jb_fx_point(p, JB_FX_SUB, v);
    return atomic_fetch_sub(p, v);
}

/* Every atomic in provider.c is an atomic_uint. */
#undef atomic_load
#undef atomic_store
#undef atomic_exchange
#undef atomic_compare_exchange_strong
#undef atomic_fetch_add
#undef atomic_fetch_sub
#define atomic_load(p) jb_fx_load(p)
#define atomic_store(p, v) jb_fx_store(p, v)
#define atomic_exchange(p, v) jb_fx_exchange(p, v)
#define atomic_compare_exchange_strong(p, e, v) jb_fx_cas(p, e, v)
#define atomic_fetch_add(p, v) jb_fx_add(p, v)
#define atomic_fetch_sub(p, v) jb_fx_sub(p, v)

/* Allocation accounting. A countdown fails the Nth allocation from now;
 * quarantine keeps freed blocks mapped so a mutant's late access is counted,
 * not a crash. */
static long jb_fx_live;
static unsigned jb_fx_fail_countdown;
static int jb_fx_quarantine;

static void *jb_fx_allocate(void *context, size_t n) {
    (void)context;
    if (jb_fx_fail_countdown && !--jb_fx_fail_countdown)
        return NULL;
    jb_fx_live++;
    return malloc(n ? n : 1);
}

static void *jb_fx_reallocate(void *context, void *p, size_t n) {
    (void)context;
    return realloc(p, n ? n : 1);
}

static void jb_fx_release(void *context, void *p) {
    (void)context;
    if (!p)
        return;
    jb_fx_live--;
    if (!jb_fx_quarantine)
        free(p);
}

const jb_allocator jb_system_allocator = {sizeof(jb_allocator), NULL, jb_fx_allocate,
                                          jb_fx_reallocate, jb_fx_release};

/* The library double. Status and poisoning follow src/infer/api.c: a
 * cancellation or a request error before inference leaves the session usable;
 * an inference failure poisons it, and a poisoned session fails every later
 * call with JB_ERROR_INTERNAL before any work. */
enum { JB_FX_OK = 0, JB_FX_CANCEL_DURING = 1, JB_FX_REQUEST_ERROR = 2, JB_FX_INTERNAL = 3 };

enum { JB_FX_LAYERS = 3 };

static struct {
    unsigned outcome;      /* one of JB_FX_* above */
    jb_fx_action at_layer; /* runs before the flag check of layer 1 */
    void *context;
    int load_fail, native_fail;
    unsigned calls, depth, max_depth, layers;
    unsigned prefix_drops, dropping, overlapped;
    jb_fx_action at_drop, at_session_free;
    void *drop_context, *free_context;
    unsigned models, sessions;
} jb_fx;

const char *jb_version(void) {
    return "formal";
}

const char *jb_last_error(void) {
    return "formal library double";
}

uint64_t now_ns(void) {
    static uint64_t clock;
    return clock += 1000;
}

/* The provider times runs with the non-failing clock. */
int jb_clock_ns(uint64_t *out) {
    *out = now_ns();
    return 1;
}

void jb_free(void *p) {
    free(p);
}

jb_status jb_model_load_manifest(const char *directory, jb_allocator allocator, void *log_context,
                                 jb_log_fn log, const DGArtifactManifest *manifest,
                                 jb_model **out) {
    (void)directory, (void)allocator, (void)log_context, (void)log, (void)manifest;
    *out = NULL;
    if (jb_fx.load_fail)
        return JB_ERROR_MODEL;
    *out = calloc(1, sizeof **out);
    JB_FX_CHECK(*out);
    jb_fx.models++;
    return JB_OK;
}

void jb_model_free(jb_model *model) {
    if (model) {
        jb_fx.models--;
        if (!jb_fx_quarantine)
            free(model);
    }
}

jb_status jb_model_get_info(const jb_model *model, jb_model_info *info) {
    (void)model;
    info->model_family = "formal";
    info->cpu_backend = "formal";
    info->accelerator = "none";
    return JB_OK;
}

void jb_model_memory(const jb_model *model, uint64_t *mapped, uint64_t *owned) {
    (void)model;
    *mapped = *owned = 0;
}

jb_status jb_session_create_json(jb_model *model, const char *questions, size_t length,
                                 jb_session **out) {
    (void)questions, (void)length;
    *out = NULL;
    if (jb_fx.native_fail)
        return JB_ERROR_OUT_OF_MEMORY;
    *out = calloc(1, sizeof **out);
    JB_FX_CHECK(*out);
    (*out)->model = model;
    jb_fx.sessions++;
    return JB_OK;
}

void jb_session_free(jb_session *session) {
    if (jb_fx.at_session_free) {
        jb_fx_action action = jb_fx.at_session_free;
        jb_fx.at_session_free = NULL;
        action(jb_fx.free_context);
    }
    if (session) {
        jb_fx.sessions--;
        if (!jb_fx_quarantine)
            free(session);
    }
}

const char *jb_session_last_error(const jb_session *session) {
    return session ? session->error : "";
}

void dg_prefix_free(DGPrefixCache *cache) {
    (void)cache;
    jb_fx.prefix_drops++;
    jb_fx.dropping = 1;
    if (jb_fx.at_drop) {
        jb_fx_action action = jb_fx.at_drop;
        jb_fx.at_drop = NULL;
        action(jb_fx.drop_context);
    }
    jb_fx.dropping = 0;
}

jb_status jb_session_run_json(jb_session *session, const char *json, size_t length,
                              const atomic_uint *cancel, char **out_json, size_t *out_length,
                              DGCallStats *stats) {
    (void)json, (void)length;
    *out_json = NULL;
    *out_length = 0;
    jb_fx.calls++;
    if (jb_fx.dropping)
        jb_fx.overlapped = 1;
    if (jb_fx.depth) {
        /* The library's own busy flag: a nested call on one session. */
        jb_fx.max_depth = jb_fx.depth + 1;
        snprintf(session->error, sizeof session->error, "session is already in use");
        return JB_ERROR_INVALID_ARGUMENT;
    }
    if (session->poisoned) {
        snprintf(session->error, sizeof session->error, "session is unusable");
        return JB_ERROR_INTERNAL;
    }
    jb_fx.depth = 1;
    if (jb_fx.max_depth < 1)
        jb_fx.max_depth = 1;
    jb_status status = JB_OK;
    if (jb_fx.outcome == JB_FX_REQUEST_ERROR)
        status = JB_ERROR_REQUEST; /* validation, before inference */
    for (unsigned layer = 0; status == JB_OK && layer < JB_FX_LAYERS; layer++) {
        if (layer == 1 && jb_fx.at_layer) {
            jb_fx_action action = jb_fx.at_layer;
            jb_fx.at_layer = NULL;
            action(jb_fx.context);
        }
        if (atomic_load(cancel)) {
            status = JB_ERROR_CANCELLED;
            break;
        }
        jb_fx.layers++;
        if (layer == 1 && jb_fx.outcome == JB_FX_INTERNAL) {
            session->poisoned = 1;
            status = JB_ERROR_INTERNAL;
        }
    }
    jb_fx.depth = 0;
    if (status != JB_OK) {
        snprintf(session->error, sizeof session->error, "formal status %d", (int)status);
        return status;
    }
    *out_json = malloc(3);
    JB_FX_CHECK(*out_json);
    memcpy(*out_json, "{}", 3);
    *out_length = 2;
    if (stats)
        memset(stats, 0, sizeof *stats);
    return JB_OK;
}

static void jb_fx_reset(void) {
    unsigned models = jb_fx.models, sessions = jb_fx.sessions;
    memset(&jb_fx, 0, sizeof jb_fx);
    jb_fx.models = models;
    jb_fx.sessions = sessions;
    jb_fx_rule.armed = 0;
    jb_fx_fail_countdown = 0;
}

#endif
