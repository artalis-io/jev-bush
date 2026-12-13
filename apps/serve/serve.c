/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 23eecb5 apps/serve/serve.c; shared-component candidate.
 * Adapted: links libjb's provider table directly (no provider dlopen, no
 * profiles or tools); verifies tokenizer.json and every shard by SHA-256;
 * JB_SERVE_DEVICE=cuda fails closed: a device check before the model loads
 * (serve_device.c) and an accelerator check after it.
 *
 * Composition root: one caller-owned provider worker, replaceable network table.
 * Model assets and expected hashes are supplied externally. POSIX only. */
#define _POSIX_C_SOURCE 200809L
#include <serving/jb_http.h>
#include <serving/jb_transport_keel.h>
#include "serve_device.h"
#include "serve_log.h"
#include "serve_options.h"
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    pthread_mutex_t gate;
    pthread_cond_t changed;
    bool booted, published, bound, work, stop, finished;
    jb_status status;
    const jb_infer_api_v1 *api;
    jb_serve_options *options;
    bool service, fast_math;
    char kernels[25]; /* the library's CPU kernel tier, from the model info */
    jb_http_server *http;
} jb_serve_host;

/* The Keel event backend this build links, from the Makefile (BACKEND, or the
 * platform's default readiness backend). */
#ifndef JB_KEEL_BACKEND
#define JB_KEEL_BACKEND "unknown"
#endif

static void *jb_serve_allocate(void *context, size_t bytes) {
    (void)context;
    return malloc(bytes);
}

static void jb_serve_release(void *context, void *pointer) {
    (void)context;
    free(pointer);
}

static uint64_t jb_serve_now(void *context) {
    (void)context;
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 0;
    return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
}

static jb_infer_bytes jb_serve_bytes(const char *text) {
    return (jb_infer_bytes){text, text ? strlen(text) : 0};
}

static void jb_serve_signal_work(void *context) {
    jb_serve_host *h = context;
    pthread_mutex_lock(&h->gate);
    h->work = true;
    pthread_cond_signal(&h->changed);
    pthread_mutex_unlock(&h->gate);
}

static void jb_serve_listening(void *context, uint16_t port) {
    jb_serve_host *h = context;
    char status[128];
    snprintf(status, sizeof status, "READY=1\nSTATUS=Serving 127.0.0.1:%u", port);
    if (h->service && jb_serve_notify(status)) {
        fputs("Cannot notify supervisor of readiness\n", stderr);
        jb_http_stop(h->http);
    }
    printf("{\"port\":%u}\n", port);
    fflush(stdout);
}

static void jb_serve_pulse(void *context, int ready) {
    jb_serve_host *h = context;
    jb_serve_options *o = h->options;
    if (!h->service || !ready || !o->watchdog_ns)
        return;
    uint64_t now = jb_serve_now(NULL);
    if (now - o->notified_at >= o->watchdog_ns) {
        if (!jb_serve_notify("WATCHDOG=1"))
            o->notified_at = now;
    }
}

/* OpenJev compares the key after removing "Bearer " and surrounding spaces.
 * Constant time in the key length. */
static int jb_serve_authorize(void *context, jb_infer_bytes authorization, char *principal,
                              size_t capacity, size_t *bytes) {
    jb_serve_host *h = context;
    const char *key = h->options->key;
    if (!key)
        return 0;
    const char *token = authorization.data;
    size_t n = (size_t)authorization.bytes;
    if (n >= 7 && !memcmp(token, "Bearer ", 7)) {
        token += 7;
        n -= 7;
    }
    while (n && (*token == ' ' || *token == '\t')) {
        token++;
        n--;
    }
    while (n && (token[n - 1] == ' ' || token[n - 1] == '\t'))
        n--;
    size_t k = strlen(key);
    unsigned difference = n != k;
    for (size_t i = 0; i < k; i++)
        difference |= (unsigned char)(i < n ? token[i] : 0) ^ (unsigned char)key[i];
    if (difference)
        return 0;
    static const char name[] = "configured-key";
    if (sizeof name - 1 > capacity)
        return 0;
    memcpy(principal, name, sizeof name - 1);
    *bytes = sizeof name - 1;
    return 1;
}

static void jb_serve_library_log(void *context, jb_log_level level, const char *message) {
    (void)context;
    /* Library diagnostics never carry request payloads. */
    fprintf(stderr, "{\"type\":\"library\",\"level\":%u,\"message_bytes\":%zu}\n", level,
            strlen(message));
}

static bool jb_serve_text(jb_infer_bytes bytes, const char *text) {
    return bytes.data && bytes.bytes == strlen(text) && !memcmp(bytes.data, text, bytes.bytes);
}

/* Service mode: the loaded model runs where it was asked to, in the build's
 * math mode. A CUDA build whose device or kernels failed runs on the CPU;
 * the library does not say why, so the log points at jb --selftest. */
static jb_status jb_serve_placement(jb_serve_host *h, const jb_infer_model_info_v1 *info) {
    jb_serve_options *o = h->options;
    bool on_cpu = jb_serve_text(info->accelerator, "none");
    if (o->cuda && on_cpu) {
        fputs("JB_SERVE_DEVICE=cuda, but the model loaded on the CPU: the CUDA kernels did not "
              "compile or load on this device (run `jb --selftest` here for the reason)\n",
              stderr);
        return JB_ERROR_INTERNAL;
    }
    if (!o->cuda && !on_cpu) {
        fputs("JB_SERVE_DEVICE=cpu, but the model loaded on an accelerator\n", stderr);
        return JB_ERROR_INTERNAL;
    }
    if (o->cuda && (bool)o->fast_math != h->fast_math) {
        fputs("JB_SERVE_CUDA_MATH does not match the loaded model's math mode\n", stderr);
        return JB_ERROR_INTERNAL;
    }
    return JB_OK;
}

static void *jb_serve_worker(void *context) {
    jb_serve_host *h = context;
    const jb_infer_api_v1 *a = h->api;
    jb_serve_options *o = h->options;
    jb_infer_model *model = NULL;
    jb_infer_session *session = NULL;
    jb_infer_model_config_v1 mc;
    jb_infer_session_config_v1 sc;
    jb_infer_source_v1 source;
    jb_infer_artifact_manifest_v1 manifest;
    jb_infer_logger_v1 logger;
    jb_infer_extension_v1 extensions[2];
    jb_infer_bytes shards[JB_SERVE_MAX_SHARDS];
    jb_infer_error_v1 error;
    JB_INFER_INIT(error);
    JB_INFER_INIT(mc);
    JB_INFER_INIT(sc);
    JB_INFER_INIT(source);
    JB_INFER_INIT(manifest);
    JB_INFER_INIT(logger);
    memset(extensions, 0, sizeof extensions);
    jb_status status = a->defaults(JB_DEFAULT_MODEL, &mc, &error);
    if (!status)
        status = a->defaults(JB_DEFAULT_SESSION, &sc, &error);
    size_t count = 0;
    logger.callback = jb_serve_library_log;
    extensions[count].hdr.struct_size = sizeof extensions[count];
    extensions[count].id = JB_INFER_EXT_LOGGER;
    extensions[count].version = 1;
    extensions[count].payload = &logger;
    extensions[count++].payload_bytes = sizeof logger;
    if (o->tokenizer_sha256) {
        for (uint32_t i = 0; i < o->shards; i++)
            shards[i] = jb_serve_bytes(o->shard_sha256[i]);
        manifest.tokenizer_sha256 = jb_serve_bytes(o->tokenizer_sha256);
        manifest.shard_sha256 = (jb_infer_array){shards, o->shards, sizeof *shards, 0};
        extensions[count].hdr.struct_size = sizeof extensions[count];
        extensions[count].id = JB_INFER_EXT_ARTIFACT_MANIFEST;
        extensions[count].version = 1;
        extensions[count].payload = &manifest;
        extensions[count++].payload_bytes = sizeof manifest;
    }
    mc.extensions = (jb_infer_array){extensions, count, sizeof *extensions, 0};
    sc.prefix_cache = o->prefix_cache;
    source.directory = jb_serve_bytes(o->model);
    if (!status)
        status = a->model_create(&mc, &model, &error);
    if (!status)
        status = a->model_load(model, &source, &error);
    if (!status) {
        jb_infer_model_info_v1 info;
        JB_INFER_INIT(info);
        status = a->model_info(model, &info, &error);
        h->fast_math = !status && !info.strict_math;
        if (!status && info.cpu_backend.data && info.cpu_backend.bytes &&
            info.cpu_backend.bytes < sizeof h->kernels) {
            memcpy(h->kernels, info.cpu_backend.data, (size_t)info.cpu_backend.bytes);
            h->kernels[info.cpu_backend.bytes] = 0;
        }
        if (!status && (h->service || h->options->device_set))
            status = jb_serve_placement(h, &info);
    }
    if (!status)
        status = a->session_create(model, &sc, &session, &error);
    if (status)
        fprintf(stderr, "Provider startup failed: status=%u stage=%u\n", status, error.stage);
    pthread_mutex_lock(&h->gate);
    h->status = status;
    h->booted = true;
    pthread_cond_broadcast(&h->changed);
    while (!status && !h->published && !h->stop)
        pthread_cond_wait(&h->changed, &h->gate);
    bool stop = h->stop;
    pthread_mutex_unlock(&h->gate);
    if (!status && !stop)
        status = jb_serving_worker_bind(jb_http_core(h->http), a, model, session) == JB_SERVING_OK
                     ? JB_OK
                     : JB_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&h->gate);
    h->status = status;
    h->bound = true;
    pthread_cond_broadcast(&h->changed);
    pthread_mutex_unlock(&h->gate);
    if (!status && !stop) {
        for (;;) {
            pthread_mutex_lock(&h->gate);
            while (!h->work && !h->stop)
                pthread_cond_wait(&h->changed, &h->gate);
            stop = h->stop;
            h->work = false;
            pthread_mutex_unlock(&h->gate);
            if (stop)
                break;
            if (jb_serving_worker_step(jb_http_core(h->http)) == JB_SERVING_PROVIDER_ERROR)
                jb_http_stop(h->http);
        }
        if (jb_serving_worker_unbind(jb_http_core(h->http)) != JB_SERVING_OK)
            status = JB_INFER_INVALID_STATE;
    }
    if (!status && session && a->session_close(&session, &error))
        status = JB_ERROR_INTERNAL;
    if (!status && model && a->model_close(&model, &error))
        status = JB_ERROR_INTERNAL;
    pthread_mutex_lock(&h->gate);
    h->status = status;
    pthread_mutex_unlock(&h->gate);
    return NULL;
}

static void *jb_serve_signals(void *context) {
    jb_serve_host *h = context;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    int signal_number;
    /* The first signal closes admission and lets admitted decisions finish;
     * a second cancels them. main wakes this thread once the loop has ended. */
    for (unsigned received = 0; received < 2 && !sigwait(&set, &signal_number); received++) {
        pthread_mutex_lock(&h->gate);
        bool finished = h->finished;
        pthread_mutex_unlock(&h->gate);
        if (finished)
            break;
        if (h->service)
            (void)jb_serve_notify(received ? "STATUS=Cancelling active requests"
                                           : "STOPPING=1\nSTATUS=Finishing admitted requests");
        jb_http_stop(h->http);
    }
    return NULL;
}

/* JB_SERVE_DEVICE applies: a CPU server must not pick up a GPU from a CUDA
 * build, and a CUDA server checks its device before the model loads. */
static int jb_serve_device_start(jb_serve_options *o) {
    if (!o->cuda)
        return setenv("JB_CUDA", "0", 1) ? 1 : 0;
    jb_serve_device device;
    char why[160];
    uint64_t margin = (uint64_t)o->gpu_margin_mib << 20;
    int failed = jb_serve_device_check(o->gpu_uuid, jb_serve_checkpoint_bytes(o->model), margin,
                                       &device, why, sizeof why);
    fprintf(stderr,
            "{\"type\":\"device\",\"kind\":\"cuda\",\"uuid\":\"%s\",\"driver\":%d,"
            "\"nvrtc\":%d,\"compute\":\"%d.%d\",\"free_mib\":%llu,\"total_mib\":%llu,"
            "\"checkpoint_mib\":%llu,\"margin_mib\":%llu,\"passed\":%s}\n",
            o->gpu_uuid, device.driver_version, device.nvrtc_version, device.compute_major,
            device.compute_minor, (unsigned long long)(device.free_bytes >> 20),
            (unsigned long long)(device.total_bytes >> 20),
            (unsigned long long)(device.checkpoint_bytes >> 20),
            (unsigned long long)(device.margin_bytes >> 20), failed ? "false" : "true");
    if (failed)
        fprintf(stderr, "JB_SERVE_DEVICE=cuda refused: %s\n", why);
    return failed ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("Jev Bush serving %s\n", jb_version());
        return 0;
    }
    jb_serve_options options;
    jb_serve_options_defaults(&options);
    bool service = argc == 2 && (!strcmp(argv[1], "--serve") || !strcmp(argv[1], "--check-config"));
    const void *table = NULL;
    if (jb_infer_get_api(JB_INFER_ABI_MAJOR, 0, &table) != JB_OK)
        return 1;
    const jb_infer_api_v1 *api = table;
    jb_infer_backend_info_v1 backend;
    jb_infer_error_v1 error;
    JB_INFER_INIT(backend);
    JB_INFER_INIT(error);
    if (api->backend_info(&backend, &error))
        return 1;
    int accelerator = (backend.compiled_features & JB_INFER_CAP_ACCELERATOR) != 0;
    if (service) {
        if (jb_serve_options_environment(&options, accelerator))
            return 2;
        if (!strcmp(argv[1], "--check-config")) {
            printf("{\"status\":\"valid\",\"port\":%u,\"model\":\"%s\",\"shards\":%u,"
                   "\"prefix_cache\":%u,\"device\":\"%s\",\"gpu\":\"%s\"}\n",
                   options.port, options.model_name, options.shards, options.prefix_cache,
                   options.cuda ? "cuda" : "cpu", options.gpu_uuid);
            return 0;
        }
    } else {
        if (argc < 2 || argc > 3) {
            fprintf(stderr,
                    "usage: %s MODEL_DIRECTORY [PORT]\n"
                    "       %s --serve | --check-config | --version\n",
                    argv[0], argv[0]);
            return 2;
        }
        char *end = NULL;
        unsigned long port = argc > 2 ? strtoul(argv[2], &end, 10) : 8080;
        if (port > 65535 || (argc > 2 && (!*argv[2] || *end)))
            return 2;
        options.port = (uint32_t)port;
        options.model = argv[1];
        if (jb_serve_options_hashes(&options, 0))
            return 2;
        options.key = getenv("JB_API_KEY");
        if (options.key && (!*options.key || strlen(options.key) > 256))
            return 2;
        /* Development mode keeps the library's own device choice unless
         * JB_SERVE_DEVICE asks for one, which then applies as in service mode. */
        if (getenv("JB_SERVE_DEVICE") && jb_serve_options_device(&options, accelerator))
            return 2;
    }
    /* Blocked before anything starts a thread: the CUDA driver starts its own
     * in cuInit (the device check), and a thread that left SIGTERM unblocked
     * would take it with the default action, killing the process instead of
     * draining it. Every thread inherits this mask; only jb_serve_signals
     * waits for the two signals. */
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    if (pthread_sigmask(SIG_BLOCK, &signals, NULL))
        return 1;
    if (service || options.device_set) {
        int refused = jb_serve_device_start(&options);
        if (refused)
            return refused;
    }
    jb_serve_host host = {0};
    host.api = table;
    host.options = &options;
    host.service = service;
    if (!options.tokenizer_sha256)
        fputs("Artifacts are not verified: set JB_TOKENIZER_SHA256 and JB_WEIGHTS_SHA256\n",
              stderr);
    if (pthread_mutex_init(&host.gate, NULL) || pthread_cond_init(&host.changed, NULL))
        return 1;
    pthread_t worker;
    if (pthread_create(&worker, NULL, jb_serve_worker, &host))
        return 1;
    pthread_mutex_lock(&host.gate);
    while (!host.booted)
        pthread_cond_wait(&host.changed, &host.gate);
    jb_status boot = host.status;
    pthread_mutex_unlock(&host.gate);
    if (boot) {
        pthread_join(worker, NULL);
        return 1;
    }
    char request_namespace[33];
    if (jb_serve_log_namespace(request_namespace)) {
        fputs("Cannot establish request identity namespace\n", stderr);
        return 1;
    }
    jb_serve_log *log = jb_serve_log_start(STDERR_FILENO);
    jb_http_config config = {0};
    config.struct_size = sizeof config;
    config.serving.struct_size = sizeof config.serving;
    config.serving.retained = options.retained;
    config.serving.queued = options.queued;
    config.serving.per_principal = options.per_principal;
    config.serving.prefix_cache = options.prefix_cache;
    config.serving.ring_slots = 2;
    config.serving.event_bytes = 1024 * 1024;
    config.serving.max_envelope_bytes = 2 * 1024 * 1024;
    config.serving.queue_wait_ns = (uint64_t)options.queue_ms * 1000000;
    config.serving.allocator = (jb_serving_allocator){NULL, jb_serve_allocate, jb_serve_release};
    config.serving.now_ns = jb_serve_now;
    config.answer_bytes = 2 * 1024 * 1024;
    config.max_questions = options.max_questions;
    config.transport.struct_size = sizeof config.transport;
    config.transport.bind_address = "127.0.0.1";
    config.transport.port = (uint16_t)options.port;
    config.transport.connections = options.connections;
    config.transport.body_bytes = 1024 * 1024;
    config.transport.output_bytes = 256 * 1024;
    config.transport.read_timeout_ms = 10000;
    /* A safety cutoff behind the serving deadline: an expiring decision is
     * cancelled within one transformer layer and still answered with a 504. */
    config.transport.request_timeout_ms = options.deadline_ms + 2000;
    config.transport.tick_ms = 5;
    config.network = jb_transport_keel_api(); /* The only concrete-backend selection. */
    config.model_alias = options.model_name;
    config.request_namespace = request_namespace;
    config.build_id = options.build_id ? options.build_id : jb_version();
    config.model_id = options.tokenizer_sha256 ? options.shard_sha256[0] : "unverified";
    config.device = options.cuda ? "cuda" : "cpu";
    config.device_uuid = options.cuda ? options.gpu_uuid : NULL;
    config.math = host.fast_math ? "fast" : "strict";
    config.kernels = host.kernels[0] ? host.kernels : NULL;
    config.event_backend = JB_KEEL_BACKEND;
    /* What answers, before the first request: tier, device, math and event model. */
    fprintf(stderr,
            "{\"type\":\"build\",\"kernels\":\"%s\",\"device\":\"%s\",\"math\":\"%s\","
            "\"event_backend\":\"%s\"}\n",
            host.kernels[0] ? host.kernels : "unknown", config.device, config.math,
            JB_KEEL_BACKEND);
    config.observe = jb_serve_log_observe;
    config.observation_context = log;
    config.deadline_ns = (uint64_t)options.deadline_ms * 1000000;
    config.stall_ns = (uint64_t)options.stall_ms * 1000000;
    config.shutdown_ns = (uint64_t)options.shutdown_ms * 1000000;
    config.dispatch = jb_serve_signal_work;
    config.worker_context = &host;
    config.listening = jb_serve_listening;
    config.pulse = jb_serve_pulse;
    if (options.key) {
        config.authorize = jb_serve_authorize;
        config.authorization_context = &host;
    }
    jb_serving_status status = jb_http_create(&config, &host.http);
    pthread_mutex_lock(&host.gate);
    host.published = status == JB_SERVING_OK;
    host.stop = status != JB_SERVING_OK;
    pthread_cond_broadcast(&host.changed);
    while (status == JB_SERVING_OK && !host.bound)
        pthread_cond_wait(&host.changed, &host.gate);
    boot = host.status;
    pthread_mutex_unlock(&host.gate);
    if (status != JB_SERVING_OK || boot) {
        pthread_join(worker, NULL);
        (void)jb_serve_log_stop(&log);
        return 1;
    }
    pthread_t signal_thread;
    /* The loop is not running on these exits, so the log producer is quiescent:
     * flush what it recorded, including the failure, before exiting
     * (found by formal/logger). */
    if (pthread_create(&signal_thread, NULL, jb_serve_signals, &host)) {
        (void)jb_serve_log_stop(&log);
        return 1;
    }
    status = jb_http_run(host.http);
    if (status != JB_SERVING_OK) {
        fputs(jb_http_unusable(host.http)
                  ? "Provider session unusable; exiting so the process is restarted\n"
                  : "Serving stopped with incomplete/failed lifecycle; process restart required\n",
              stderr);
        (void)jb_serve_log_stop(&log);
        return 1;
    }
    pthread_mutex_lock(&host.gate);
    host.finished = true;
    pthread_mutex_unlock(&host.gate);
    pthread_kill(signal_thread, SIGTERM);
    pthread_join(signal_thread, NULL);
    pthread_mutex_lock(&host.gate);
    host.stop = true;
    pthread_cond_signal(&host.changed);
    pthread_mutex_unlock(&host.gate);
    pthread_join(worker, NULL);
    if (host.status || jb_http_destroy(&host.http) != JB_SERVING_OK) {
        (void)jb_serve_log_stop(&log);
        return 1;
    }
    (void)jb_serve_log_stop(&log);
    pthread_cond_destroy(&host.changed);
    pthread_mutex_destroy(&host.gate);
    return 0;
}
