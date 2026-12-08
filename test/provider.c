/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Provider ABI contract.
 *
 *   provider                                  CPU-only contract checks
 *   provider MODEL_DIR REQUEST TOK_SHA SHARD_SHA...
 *                                             plus model-backed checks
 *
 * The model-backed checks verify artifacts, run a decision, cancel before and
 * during a run, and require the session to give byte-identical answers after
 * a cancellation and after clearing its prefix cache. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L /* nanosleep, pthreads under -std=c11 */
#endif
#include "jb_infer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <pthread.h>
#include <time.h>
#endif

static int failures;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition);          \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static const jb_infer_api_v1 *api;
static size_t live_allocations;

static void *count_allocate(void *context, size_t size) {
    (void)context;
    void *p = malloc(size);
    if (p)
        live_allocations++;
    return p;
}

static void *count_reallocate(void *context, void *p, size_t size) {
    (void)context;
    if (!p)
        return count_allocate(context, size);
    return realloc(p, size);
}

static void count_release(void *context, void *p) {
    (void)context;
    if (p)
        live_allocations--;
    free(p);
}

static jb_infer_bytes text(const char *s) {
    jb_infer_bytes b = {s, strlen(s)};
    return b;
}

static jb_infer_extension_v1 extension(uint64_t id, const void *payload, uint32_t bytes) {
    jb_infer_extension_v1 e;
    memset(&e, 0, sizeof e);
    e.hdr.struct_size = sizeof e;
    e.id = id;
    e.version = 1;
    e.payload = payload;
    e.payload_bytes = bytes;
    return e;
}

static jb_status create_model(const jb_infer_extension_v1 *extensions, uint64_t count,
                              jb_infer_model **model, jb_infer_error_v1 *error) {
    jb_infer_model_config_v1 config;
    JB_INFER_INIT(config);
    jb_allocator allocator = {sizeof allocator, NULL, count_allocate, count_reallocate,
                              count_release};
    config.allocator = allocator;
    config.extensions.data = extensions;
    config.extensions.count = count;
    config.extensions.stride = sizeof *extensions;
    return api->model_create(&config, model, error);
}

static void contract(void) {
    const void *table = (const void *)&table;
    CHECK(jb_infer_get_api(2, 0, &table) == JB_INFER_ABI_MISMATCH && !table);
    CHECK(jb_infer_get_api(1, JB_INFER_ABI_MINOR + 1, &table) == JB_INFER_ABI_MISMATCH);
    CHECK(jb_infer_get_api(1, 0, NULL) == JB_ERROR_INVALID_ARGUMENT);
    CHECK(jb_infer_get_api(1, 0, &table) == JB_OK && table);
    api = table;
    CHECK(api->struct_size == sizeof *api && api->abi_major == 1);

    jb_infer_error_v1 error;
    JB_INFER_INIT(error);
    jb_infer_backend_info_v1 backend;
    JB_INFER_INIT(backend);
    backend.hdr.struct_size = 8;
    CHECK(api->backend_info(&backend, &error) == JB_ERROR_INVALID_ARGUMENT);
    CHECK(error.status == JB_ERROR_INVALID_ARGUMENT && error.message_bytes > 0);
    JB_INFER_INIT(backend);
    CHECK(api->backend_info(&backend, &error) == JB_OK && error.status == JB_OK);
    CHECK(backend.backend_id.bytes == 16 &&
          !memcmp(backend.backend_id.data, "artalis.jev-bush", 16));
    CHECK(backend.max_active_runs == 1 && backend.library_api_version == JB_API_VERSION);
    CHECK(backend.compiled_features & JB_INFER_CAP_CANCEL);

    jb_infer_session_config_v1 session_defaults;
    JB_INFER_INIT(session_defaults);
    CHECK(api->defaults(JB_DEFAULT_SESSION, &session_defaults, &error) == JB_OK);
    CHECK(session_defaults.prefix_cache == 1);
    CHECK(api->defaults(99, &session_defaults, &error) == JB_INFER_UNSUPPORTED);

    jb_infer_model *model = NULL;
    CHECK(api->model_create(NULL, &model, &error) == JB_ERROR_INVALID_ARGUMENT && !model);

    /* Extension validation, with every allocation returned. */
    const char *good = "0000000000000000000000000000000000000000000000000000000000000000";
    jb_infer_bytes shards[2] = {text(good), {NULL, 0}};
    jb_infer_artifact_manifest_v1 manifest;
    JB_INFER_INIT(manifest);
    manifest.tokenizer_sha256 = text("ABC");
    jb_infer_extension_v1 ext =
        extension(JB_INFER_EXT_ARTIFACT_MANIFEST, &manifest, sizeof manifest);
    CHECK(create_model(&ext, 1, &model, &error) == JB_ERROR_INVALID_ARGUMENT && !model);
    CHECK(live_allocations == 0);
    manifest.tokenizer_sha256 = text(good);
    manifest.shard_sha256.data = shards;
    manifest.shard_sha256.count = 2;
    manifest.shard_sha256.stride = sizeof *shards;
    jb_infer_extension_v1 twice[2] = {ext, ext};
    CHECK(create_model(twice, 2, &model, &error) == JB_INFER_UNSUPPORTED && !model);
    jb_infer_extension_v1 unknown = extension(77, &manifest, sizeof manifest);
    CHECK(create_model(&unknown, 1, &model, &error) == JB_INFER_UNSUPPORTED && !model);
    CHECK(live_allocations == 0);
    CHECK(create_model(&ext, 1, &model, &error) == JB_OK && model);

    jb_infer_memory_plan_v1 plan;
    JB_INFER_INIT(plan);
    CHECK(api->model_plan(model, NULL, &plan, &error) == JB_OK);
    CHECK(plan.unknown_fields == (JB_INFER_MEMORY_UNKNOWN_HOST | JB_INFER_MEMORY_UNKNOWN_MAPPED));

    jb_infer_session *session = NULL;
    CHECK(api->session_create(model, NULL, &session, &error) == JB_INFER_NOT_READY && !session);

    jb_infer_source_v1 source;
    JB_INFER_INIT(source);
    source.directory = text("/nonexistent/jev-bush-model");
    CHECK(api->model_load(model, &source, &error) != JB_OK && error.stage == JB_STAGE_LOAD);
    jb_infer_model_info_v1 info;
    JB_INFER_INIT(info);
    CHECK(api->model_info(model, &info, &error) == JB_OK && info.state == JB_HANDLE_FAILED);
    CHECK(api->model_load(model, &source, &error) == JB_INFER_INVALID_STATE);
    CHECK(api->model_close(&model, &error) == JB_OK && !model);
    CHECK(api->model_close(&model, &error) == JB_OK);
    CHECK(live_allocations == 0);

    uint32_t disposition = 1;
    CHECK(api->request_cancel(NULL, &disposition, &error) == JB_ERROR_INVALID_ARGUMENT &&
          !disposition);
    CHECK(api->request_run(NULL, NULL, NULL, &error) == JB_ERROR_INVALID_ARGUMENT);
    const void *optional = (const void *)&optional;
    CHECK(api->query_extension(1, 1, &optional, &error) == JB_INFER_UNSUPPORTED && !optional);
}

/* ---------------------------------------------------------- model-backed -- */

typedef struct {
    char *json;
    size_t bytes;
    int events;
} Captured;

static uint32_t capture(void *context, const jb_infer_event_v1 *event) {
    Captured *c = context;
    c->events++;
    free(c->json);
    c->json = malloc((size_t)event->json.bytes + 1);
    if (c->json) {
        memcpy(c->json, event->json.data, (size_t)event->json.bytes);
        c->json[event->json.bytes] = 0;
        c->bytes = (size_t)event->json.bytes;
    }
    return JB_CALLBACK_CONTINUE;
}

/* The answers object: everything between "answers" and "usage". */
static char *answers(const char *json) {
    const char *a = json ? strstr(json, "\"answers\"") : NULL;
    const char *u = a ? strstr(a, "\"usage\"") : NULL;
    if (!a || !u)
        return NULL;
    char *copy = malloc((size_t)(u - a) + 1);
    if (copy) {
        memcpy(copy, a, (size_t)(u - a));
        copy[u - a] = 0;
    }
    return copy;
}

static char *read_file(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    char *data = NULL;
    long n;
    if (!fseek(f, 0, SEEK_END) && (n = ftell(f)) > 0 && !fseek(f, 0, SEEK_SET) &&
        (data = malloc((size_t)n + 1)) && fread(data, 1, (size_t)n, f) == (size_t)n) {
        data[n] = 0;
        *bytes = (size_t)n;
    } else {
        free(data);
        data = NULL;
    }
    fclose(f);
    return data;
}

static jb_status run(jb_infer_session *session, const char *json, size_t bytes, Captured *out,
                     jb_infer_result_v1 *result, int cancel_first) {
    jb_infer_error_v1 error;
    JB_INFER_INIT(error);
    jb_infer_input_v1 input;
    JB_INFER_INIT(input);
    input.kind = JB_INFER_INPUT_JSON;
    input.json.data = json;
    input.json.bytes = bytes;
    jb_infer_request *request = NULL;
    jb_status status = api->request_create(session, &input, NULL, &request, &error);
    if (status != JB_OK)
        return status;
    uint32_t disposition = 0;
    if (cancel_first)
        CHECK(api->request_cancel(request, &disposition, &error) == JB_OK &&
              disposition == JB_CANCEL_ACCEPTED);
    status = api->request_run(request, capture, out, &error);
    JB_INFER_INIT(*result);
    CHECK(api->request_result(request, result, &error) == JB_OK);
    CHECK(api->request_cancel(request, &disposition, &error) == JB_OK &&
          disposition == JB_CANCEL_TOO_LATE);
    CHECK(api->request_close(&request, &error) == JB_OK && !request);
    return status;
}

#if !defined(_WIN32)
typedef struct {
    jb_infer_request *request;
    Captured captured;
    jb_status status;
} Background;

static void *background_run(void *context) {
    Background *b = context;
    jb_infer_error_v1 error;
    JB_INFER_INIT(error);
    b->status = api->request_run(b->request, capture, &b->captured, &error);
    return NULL;
}
#endif

static void model_backed(int argc, char **argv) {
    const char *dir = argv[1];
    size_t bytes = 0;
    char *json = read_file(argv[2], &bytes);
    CHECK(json != NULL);
    if (!json)
        return;
    jb_infer_error_v1 error;
    JB_INFER_INIT(error);
    jb_infer_source_v1 source;
    JB_INFER_INIT(source);
    source.directory = text(dir);

    /* A wrong digest fails the load. */
    int shard_count = argc - 4;
    jb_infer_bytes shards[16];
    if (shard_count < 1 || shard_count > 16) {
        CHECK(!"expected 1..16 shard digests");
        free(json);
        return;
    }
    char wrong[65];
    memcpy(wrong, argv[4], 64);
    wrong[64] = 0;
    wrong[0] = wrong[0] == '0' ? '1' : '0';
    for (int i = 0; i < shard_count; i++)
        shards[i] = text(i ? argv[4 + i] : wrong);
    jb_infer_artifact_manifest_v1 manifest;
    JB_INFER_INIT(manifest);
    manifest.tokenizer_sha256 = text(argv[3]);
    manifest.shard_sha256.data = shards;
    manifest.shard_sha256.count = (uint64_t)shard_count;
    manifest.shard_sha256.stride = sizeof *shards;
    jb_infer_extension_v1 ext =
        extension(JB_INFER_EXT_ARTIFACT_MANIFEST, &manifest, sizeof manifest);
    jb_infer_model *model = NULL;
    CHECK(create_model(&ext, 1, &model, &error) == JB_OK);
    CHECK(api->model_load(model, &source, &error) == JB_ERROR_MODEL);
    CHECK(api->model_close(&model, &error) == JB_OK);

    /* The right digests load and are reported. */
    shards[0] = text(argv[4]);
    CHECK(create_model(&ext, 1, &model, &error) == JB_OK);
    CHECK(api->model_load(model, &source, &error) == JB_OK);
    jb_infer_model_info_v1 info;
    JB_INFER_INIT(info);
    CHECK(api->model_info(model, &info, &error) == JB_OK && info.state == JB_HANDLE_READY);
    CHECK(info.artifacts_verified == 1 && info.mapped_bytes > 0);
    jb_infer_memory_plan_v1 plan;
    JB_INFER_INIT(plan);
    CHECK(api->model_plan(model, NULL, &plan, &error) == JB_OK && !plan.unknown_fields);
    CHECK(plan.mapped_file_bytes == info.mapped_bytes);

    jb_infer_session *session = NULL;
    CHECK(api->session_create(model, NULL, &session, &error) == JB_OK && session);
    CHECK(api->model_close(&model, &error) == JB_INFER_INVALID_STATE && model);

    Captured first = {0}, again = {0}, cleared = {0}, none = {0};
    jb_infer_result_v1 result;
    CHECK(run(session, json, bytes, &first, &result, 0) == JB_OK);
    CHECK(first.events == 1 && result.state == JB_REQUEST_COMPLETED);
    CHECK(result.input_tokens > 0 && result.timing_valid && result.result_bytes == first.bytes);
    char *reference = answers(first.json);
    CHECK(reference != NULL);

    /* Cancelled before it starts: no decision, no event. */
    CHECK(run(session, json, bytes, &none, &result, 1) == JB_ERROR_CANCELLED);
    CHECK(none.events == 0 && result.state == JB_REQUEST_CANCELLED && !result.timing_valid);

#if !defined(_WIN32)
    /* Cancelled while running, then the same session still answers exactly. */
    Background b;
    memset(&b, 0, sizeof b);
    jb_infer_input_v1 input;
    JB_INFER_INIT(input);
    input.kind = JB_INFER_INPUT_JSON;
    input.json.data = json;
    input.json.bytes = bytes;
    CHECK(api->request_create(session, &input, NULL, &b.request, &error) == JB_OK);
    pthread_t thread;
    CHECK(!pthread_create(&thread, NULL, background_run, &b));
    jb_infer_progress_v1 progress;
    for (int i = 0; i < 10000; i++) {
        JB_INFER_INIT(progress);
        if (api->request_progress(b.request, &progress, &error) == JB_OK &&
            progress.state == JB_REQUEST_RUNNING)
            break;
        nanosleep(&(struct timespec){0, 100000}, NULL);
    }
    nanosleep(&(struct timespec){0, 50000000}, NULL);
    uint32_t disposition = 0;
    CHECK(api->request_cancel(b.request, &disposition, &error) == JB_OK &&
          disposition == JB_CANCEL_ACCEPTED);
    pthread_join(thread, NULL);
    CHECK(b.status == JB_ERROR_CANCELLED && b.captured.events == 0);
    CHECK(api->request_close(&b.request, &error) == JB_OK);
    free(b.captured.json);
#endif

    CHECK(run(session, json, bytes, &again, &result, 0) == JB_OK);
    char *after = answers(again.json);
    CHECK(after && reference && !strcmp(after, reference));
    CHECK(api->session_clear_cache(session, &error) == JB_OK);
    CHECK(run(session, json, bytes, &cleared, &result, 0) == JB_OK);
    char *fresh = answers(cleared.json);
    CHECK(fresh && reference && !strcmp(fresh, reference));

    CHECK(api->session_close(&session, &error) == JB_OK && !session);
    CHECK(api->model_close(&model, &error) == JB_OK && !model);
    CHECK(live_allocations == 0);
    free(reference);
    free(after);
    free(fresh);
    free(first.json);
    free(again.json);
    free(cleared.json);
    free(json);
}

int main(int argc, char **argv) {
    contract();
    if (argc >= 5 && !failures)
        model_backed(argc, argv);
    else if (argc != 1)
        fprintf(stderr, "usage: %s [MODEL_DIR REQUEST TOKENIZER_SHA SHARD_SHA...]\n", argv[0]);
    if (failures) {
        fprintf(stderr, "%d provider checks failed\n", failures);
        return 1;
    }
    printf("provider contract passed%s\n", argc >= 5 ? " with model-backed checks" : "");
    return 0;
}
