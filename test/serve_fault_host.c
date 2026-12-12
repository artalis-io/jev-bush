/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* jb-serve's real main and service lifecycle (apps/serve/serve.c) over the
 * provider double (test/serving_provider.h), for the live service checks
 * (tools/qualify_service_live.py). Installed as a throwaway release's
 * bin/jb-serve under the jev-bush@ unit, it validates its configuration,
 * notifies READY and STATUS, pings the watchdog and drains exactly as jb-serve
 * does, because it is jb-serve's code. A request whose state is "__poison__"
 * leaves the session unusable, so the process exits 1 and the unit restarts it.
 * No model is loaded: the model directory only has to pass jb-serve's own
 * checks. Never part of a release package; nothing in jb-serve itself is built
 * for fault injection. */
#include "../apps/serve/serve.c"
#include "serving_provider.h"

static jb_serving_test jb_fault_provider;
static jb_infer_api_v1 jb_fault_api;

const char *jb_version(void) {
    return "fault-host";
}

static jb_status jb_fault_defaults(uint32_t kind, void *record, jb_infer_error_v1 *e) {
    (void)kind;
    (void)record; /* the caller initializes every record before asking */
    (void)e;
    return JB_OK;
}

static jb_status jb_fault_model_create(const jb_infer_model_config_v1 *c, jb_infer_model **out,
                                       jb_infer_error_v1 *e) {
    (void)c;
    (void)e;
    *out = &jb_fault_provider.model;
    return JB_OK;
}

static jb_status jb_fault_model_load(jb_infer_model *m, const jb_infer_source_v1 *s,
                                     jb_infer_error_v1 *e) {
    (void)m;
    (void)s;
    (void)e;
    return JB_OK;
}

/* JB_FAULT_HOST_CUDA=1: a CUDA build and a model on the device, so
 * JB_SERVE_DEVICE=cuda runs the device check against the fake driver
 * (test/fake_cuda.c). Otherwise a CPU model. Either way in the build's math
 * mode, so jb-serve's placement check passes. */
static jb_status jb_fault_model_info(jb_infer_model *m, jb_infer_model_info_v1 *out,
                                     jb_infer_error_v1 *e) {
    jb_status status = jb_serving_test_model(m, out, e);
#if defined(__FAST_MATH__)
    out->strict_math = 0;
#else
    out->strict_math = 1;
#endif
    out->accelerator = jb_serve_bytes(getenv("JB_FAULT_HOST_CUDA") ? "cuda" : "none");
    out->cpu_backend = jb_serve_bytes("fault-host");
    return status;
}

static jb_status jb_fault_session_create(jb_infer_model *m, const jb_infer_session_config_v1 *c,
                                         jb_infer_session **out, jb_infer_error_v1 *e) {
    (void)m;
    (void)c;
    (void)e;
    *out = &jb_fault_provider.session;
    return JB_OK;
}

static jb_status jb_fault_session_close(jb_infer_session **s, jb_infer_error_v1 *e) {
    (void)e;
    *s = NULL;
    return JB_OK;
}

static jb_status jb_fault_model_close(jb_infer_model **m, jb_infer_error_v1 *e) {
    (void)e;
    *m = NULL;
    return JB_OK;
}

/* jb-serve links its provider; here the only provider is the double. */
jb_status jb_infer_get_api(uint32_t major, uint32_t min_minor, const void **out) {
    *out = NULL;
    if (major != JB_INFER_ABI_MAJOR || min_minor)
        return JB_INFER_ABI_MISMATCH;
    if (!jb_fault_api.struct_size) {
        jb_serving_test_init(&jb_fault_provider);
        if (getenv("JB_FAULT_HOST_CUDA"))
            jb_fault_provider.features |= JB_INFER_CAP_ACCELERATOR;
        jb_fault_api = jb_serving_test_api;
        jb_fault_api.defaults = jb_fault_defaults;
        jb_fault_api.model_create = jb_fault_model_create;
        jb_fault_api.model_load = jb_fault_model_load;
        jb_fault_api.model_info = jb_fault_model_info;
        jb_fault_api.session_create = jb_fault_session_create;
        jb_fault_api.session_close = jb_fault_session_close;
        jb_fault_api.model_close = jb_fault_model_close;
    }
    *out = &jb_fault_api;
    return JB_OK;
}
