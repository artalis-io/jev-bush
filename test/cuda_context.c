/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* On a CUDA host: Jev Bush leaves the caller's own CUDA context current
 * (audit 2026-12-13 L1) and publishes the accelerator only once it is ready
 * (L2). No model: a session with device and pinned buffers is built directly.
 * Needs the driver and NVRTC (LD_LIBRARY_PATH); about a megabyte of device
 * memory and one context.
 *
 *     cc -O1 -std=c11 -DJB_CUDA test/cuda_context.c -ldl -lpthread -lm -o cuda-context
 *     LD_LIBRARY_PATH=/usr/local/cuda/lib64 ./cuda-context
 */
#define _POSIX_C_SOURCE 200809L
#define main jb_main
#include "../dist/jb.c"
#undef main

#include <dlfcn.h>

typedef int (*CtxCreate)(CUcontext *, unsigned, int);
typedef int (*CtxDestroy)(CUcontext);
typedef int (*CtxGet)(CUcontext *);
typedef int (*CtxSet)(CUcontext);
typedef int (*Init)(unsigned);

static int failures;

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL: ");                                                             \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fputc('\n', stderr);                                                                   \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

int main(void) {
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!cuda) {
        puts("{\"cuda_context\":\"skipped\",\"reason\":\"no CUDA driver\"}");
        return 0;
    }
    Init init = (Init)dlsym(cuda, "cuInit");
    CtxCreate create = (CtxCreate)dlsym(cuda, "cuCtxCreate_v2");
    CtxDestroy destroy = (CtxDestroy)dlsym(cuda, "cuCtxDestroy_v2");
    CtxGet get = (CtxGet)dlsym(cuda, "cuCtxGetCurrent");
    CtxSet set = (CtxSet)dlsym(cuda, "cuCtxSetCurrent");
    if (!init || !create || !destroy || !get || !set || init(0)) {
        puts("{\"cuda_context\":\"skipped\",\"reason\":\"driver unusable\"}");
        return 0;
    }

    /* L2: nothing is published before the accelerator is initialized. */
    JBAccelContext previous = 0;
    CHECK(!jb_accel_context_enter_quiet(&previous), "accelerator published before it was ready");

    /* The host's own context, current on this thread. */
    CUcontext host = NULL, now = NULL;
    CHECK(!create(&host, 0, 0) && host, "cuCtxCreate");
    CHECK(!set(host), "cuCtxSetCurrent(host)");

    const DGAccelOps *accel = dg_accel();
    if (!accel) {
        const char *log;
        const char *why = dg_accel_failure(&log);
        printf("{\"cuda_context\":\"skipped\",\"reason\":\"%s\"}\n", why ? why : "no accelerator");
        destroy(host);
        return 0;
    }
    CHECK(!get(&now) && now == host, "initializing the accelerator changed the current context");

    /* L2: published once ready; entering and leaving restores the host's. */
    int entered = jb_accel_context_enter_quiet(&previous);
    CHECK(entered, "the ready accelerator was not published");
    jb_accel_context_leave(entered, previous);
    CHECK(!get(&now) && now == host, "enter/leave did not restore the host context");

    /* L1: a session holding device and pinned buffers, freed while the host's
     * context is current, leaves it current. */
    jb_model *model = calloc(1, sizeof *model);
    model->allocator = jb_system_allocator;
    atomic_init(&model->references, 100);
    JBErrorFrame frame;
    jb_frame_enter(&frame, JB_ERROR_INTERNAL);
    if (setjmp(frame.jump)) {
        jb_frame_fail(&frame);
        fprintf(stderr, "FAIL: building the session: %s\n", jb_error_message);
        return 1;
    }
    jb_session *session = xcalloc(1, sizeof *session);
    jb_frame_leave(&frame);
    session->model = model;
    session->workspace.accel = accel;
    session->workspace.device = accel->alloc((size_t)1 << 20);
    session->workspace.scratch = accel->alloc((size_t)1 << 16);
    session->workspace.pinned = accel->host_alloc(4096);
    CHECK(session->workspace.device && session->workspace.pinned, "device or pinned allocation");
    CHECK(!set(host), "cuCtxSetCurrent(host) before free");
    jb_session_free(session);
    CHECK(!get(&now) && now == host, "jb_session_free left Jev Bush's context current");

    CHECK(!destroy(host), "cuCtxDestroy");
    free(model);
    if (failures) {
        fprintf(stderr, "%d CUDA context check(s) failed\n", failures);
        return 1;
    }
    puts("{\"cuda_context\":\"ok\"}");
    return 0;
}
