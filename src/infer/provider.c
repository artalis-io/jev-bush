/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

#include "jb_infer.h"

/* The jb_infer_api_v1 provider: a thin facade over the public library plus
 * three internal hooks (manifest-verified load, memory report, cancellable
 * JSON decision). Provider objects use the model configuration's allocator
 * directly; they are not error-frame allocations. Nothing here calls die():
 * tools/check_error_boundaries.py treats the table's functions as roots. */

struct jb_infer_model {
    jb_allocator allocator;
    void *log_context;
    jb_log_fn log;
    char *tokenizer_sha256;
    char **shard_sha256;
    size_t shard_count;
    int verify;
    uint32_t state;
    jb_model *model;
    atomic_uint sessions;
};

struct jb_infer_session {
    jb_infer_model *model;
    jb_session *session;
    uint32_t prefix_cache;
    atomic_uint requests;
    atomic_uint running;
};

struct jb_infer_request {
    jb_infer_session *session;
    char *json;
    size_t json_bytes;
    atomic_uint cancel;
    atomic_uint state;
    jb_status status;
    DGCallStats stats;
    uint64_t run_ns, result_bytes;
    int timing_valid;
};

static jb_status jb_infer_fail(jb_infer_error_v1 *error, jb_status status, uint32_t stage,
                               const char *message) {
    if (error && error->hdr.struct_size >= sizeof *error) {
        uint32_t size = error->hdr.struct_size;
        memset(error, 0, sizeof *error);
        error->hdr.struct_size = size;
        error->hdr.written_size = (uint32_t)sizeof *error;
        error->status = status;
        error->stage = stage;
        size_t n = strlen(message);
        if (n >= sizeof error->message)
            n = sizeof error->message - 1;
        memcpy(error->message, message, n);
        error->message_bytes = (uint32_t)n;
    }
    return status;
}

static jb_status jb_infer_ok(jb_infer_error_v1 *error) {
    if (error && error->hdr.struct_size >= sizeof *error) {
        uint32_t size = error->hdr.struct_size;
        memset(error, 0, sizeof *error);
        error->hdr.struct_size = size;
        error->hdr.written_size = (uint32_t)sizeof *error;
    }
    return JB_OK;
}

/* An output record must be at least the size this provider writes. */
static int jb_infer_out_ok(const void *record, size_t size) {
    return record && ((const jb_infer_out *)record)->struct_size >= size;
}

static void jb_infer_out_init(void *record, size_t size) {
    uint32_t struct_size = ((jb_infer_out *)record)->struct_size;
    memset(record, 0, size);
    ((jb_infer_out *)record)->struct_size = struct_size;
    ((jb_infer_out *)record)->written_size = (uint32_t)size;
}

static jb_infer_bytes jb_infer_text(const char *text) {
    return (jb_infer_bytes){text, text ? strlen(text) : 0};
}

static void *jb_infer_alloc(const jb_allocator *a, size_t n) {
    return a->allocate(a->context, n ? n : 1);
}

static void jb_infer_free(const jb_allocator *a, void *p) {
    if (p)
        a->release(a->context, p);
}

static char *jb_infer_copy(const jb_allocator *a, const void *data, uint64_t bytes) {
    if (bytes > SIZE_MAX - 1)
        return NULL;
    char *copy = jb_infer_alloc(a, (size_t)bytes + 1);
    if (copy) {
        if (bytes)
            memcpy(copy, data, (size_t)bytes);
        copy[bytes] = 0;
    }
    return copy;
}

static int jb_infer_hex(jb_infer_bytes digest) {
    if (digest.bytes != 64 || !digest.data)
        return 0;
    for (int i = 0; i < 64; i++) {
        char c = ((const char *)digest.data)[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return 0;
    }
    return 1;
}

static uint64_t jb_infer_features(const jb_infer_model *model) {
    uint64_t features = JB_INFER_CAP_JSON_REQUEST | JB_INFER_CAP_PREFIX_CACHE |
                        JB_INFER_CAP_CANCEL | JB_INFER_CAP_ARTIFACT_VERIFY |
                        JB_INFER_CAP_MEMORY_INFO;
    if (model && model->model) {
        jb_model_info info = {.struct_size = sizeof info};
        if (jb_model_get_info(model->model, &info) == JB_OK && strcmp(info.accelerator, "none"))
            features |= JB_INFER_CAP_ACCELERATOR;
    }
    return features;
}

static jb_status jb_infer_backend_info(jb_infer_backend_info_v1 *info, jb_infer_error_v1 *error) {
    if (!jb_infer_out_ok(info, sizeof *info))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "backend info record is missing or too small");
    jb_infer_out_init(info, sizeof *info);
    info->backend_id = jb_infer_text("artalis.jev-bush");
    info->engine_revision = jb_infer_text(jb_version());
    info->compiled_features = jb_infer_features(NULL);
#if defined(JB_CUDA)
    /* Compiled in; a loaded model reports whether a device is in use. */
    info->compiled_features |= JB_INFER_CAP_ACCELERATOR;
#endif
    info->pointer_bits = (uint32_t)(sizeof(void *) * CHAR_BIT);
    info->library_api_version = JB_API_VERSION;
    info->max_active_runs = 1;
    return jb_infer_ok(error);
}

static jb_status jb_infer_defaults(uint32_t kind, void *record, jb_infer_error_v1 *error) {
    size_t size = kind == JB_DEFAULT_MODEL     ? sizeof(jb_infer_model_config_v1)
                  : kind == JB_DEFAULT_SESSION ? sizeof(jb_infer_session_config_v1)
                  : kind == JB_DEFAULT_REQUEST ? sizeof(jb_infer_request_config_v1)
                                               : 0;
    if (!size)
        return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                             "unknown defaults kind");
    if (!record || ((jb_infer_in *)record)->struct_size < size)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "defaults record is missing or too small");
    uint32_t struct_size = ((jb_infer_in *)record)->struct_size;
    memset(record, 0, size);
    ((jb_infer_in *)record)->struct_size = struct_size;
    if (kind == JB_DEFAULT_SESSION)
        ((jb_infer_session_config_v1 *)record)->prefix_cache = 1;
    return jb_infer_ok(error);
}

static void jb_infer_model_destroy(jb_infer_model *model) {
    jb_allocator a = model->allocator;
    if (model->model)
        jb_model_free(model->model);
    jb_infer_free(&a, model->tokenizer_sha256);
    if (model->shard_sha256)
        for (size_t i = 0; i < model->shard_count; i++)
            jb_infer_free(&a, model->shard_sha256[i]);
    jb_infer_free(&a, model->shard_sha256);
    jb_infer_free(&a, model);
}

/* Copies the configuration's extensions into the model. */
static jb_status jb_infer_extensions(jb_infer_model *model, jb_infer_array list,
                                     jb_infer_error_v1 *error) {
    if (!list.count)
        return JB_OK;
    if (!list.data || list.stride < sizeof(jb_infer_extension_v1))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "extension array is malformed");
    int seen_logger = 0, seen_manifest = 0;
    for (uint64_t i = 0; i < list.count; i++) {
        const jb_infer_extension_v1 *ext =
            (const void *)((const char *)list.data + (size_t)i * list.stride);
        if (ext->hdr.struct_size < sizeof *ext || ext->version != 1 || !ext->payload)
            return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                                 "extension record or version is unsupported");
        if (ext->id == JB_INFER_EXT_LOGGER && !seen_logger++) {
            const jb_infer_logger_v1 *logger = ext->payload;
            if (ext->payload_bytes < sizeof *logger || logger->hdr.struct_size < sizeof *logger)
                return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                                     "logger extension is too small");
            model->log = logger->callback;
            model->log_context = logger->context;
        } else if (ext->id == JB_INFER_EXT_ARTIFACT_MANIFEST && !seen_manifest++) {
            const jb_infer_artifact_manifest_v1 *m = ext->payload;
            if (ext->payload_bytes < sizeof *m || m->hdr.struct_size < sizeof *m)
                return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                                     "artifact manifest extension is too small");
            if (m->shard_sha256.count > 64 ||
                (m->shard_sha256.count &&
                 (!m->shard_sha256.data || m->shard_sha256.stride < sizeof(jb_infer_bytes))))
                return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                                     "artifact manifest shard list is malformed");
            if (m->tokenizer_sha256.bytes) {
                if (!jb_infer_hex(m->tokenizer_sha256))
                    return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                                         "tokenizer digest is not 64 lowercase hex digits");
                model->tokenizer_sha256 =
                    jb_infer_copy(&model->allocator, m->tokenizer_sha256.data, 64);
                if (!model->tokenizer_sha256)
                    return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                                         "cannot copy the artifact manifest");
            }
            size_t count = (size_t)m->shard_sha256.count;
            model->shard_sha256 = jb_infer_alloc(&model->allocator, count * sizeof(char *));
            if (!model->shard_sha256)
                return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                                     "cannot copy the artifact manifest");
            memset(model->shard_sha256, 0, count * sizeof(char *));
            model->shard_count = count;
            for (size_t s = 0; s < count; s++) {
                jb_infer_bytes digest =
                    *(const jb_infer_bytes *)(const void *)((const char *)m->shard_sha256.data +
                                                            s * m->shard_sha256.stride);
                if (!digest.bytes)
                    continue;
                if (!jb_infer_hex(digest))
                    return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                                         "shard digest is not 64 lowercase hex digits");
                model->shard_sha256[s] = jb_infer_copy(&model->allocator, digest.data, 64);
                if (!model->shard_sha256[s])
                    return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                                         "cannot copy the artifact manifest");
            }
            model->verify = 1;
        } else
            return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                                 "unknown or duplicate extension");
    }
    return JB_OK;
}

static jb_status jb_infer_model_create(const jb_infer_model_config_v1 *config, jb_infer_model **out,
                                       jb_infer_error_v1 *error) {
    if (out)
        *out = NULL;
    if (!out || !config || config->hdr.struct_size < sizeof *config)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model configuration is missing or too small");
    jb_allocator a = config->allocator;
    if (!a.allocate && !a.reallocate && !a.release)
        a = jb_system_allocator;
    else if (a.struct_size < sizeof a || !a.allocate || !a.reallocate || !a.release)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "custom allocator is incomplete");
    jb_infer_model *model = jb_infer_alloc(&a, sizeof *model);
    if (!model)
        return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                             "cannot allocate the model handle");
    memset(model, 0, sizeof *model);
    model->allocator = a;
    model->state = JB_HANDLE_CREATED;
    atomic_init(&model->sessions, 0);
    jb_status status = jb_infer_extensions(model, config->extensions, error);
    if (status != JB_OK) {
        jb_infer_model_destroy(model);
        return status;
    }
    *out = model;
    return jb_infer_ok(error);
}

static jb_status jb_infer_source(const jb_infer_source_v1 *source, char *path, size_t capacity,
                                 jb_infer_error_v1 *error) {
    if (!source || source->hdr.struct_size < sizeof *source || !source->directory.data ||
        !source->directory.bytes || source->directory.bytes >= capacity ||
        memchr(source->directory.data, 0, (size_t)source->directory.bytes))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model source directory is missing or invalid");
    memcpy(path, source->directory.data, (size_t)source->directory.bytes);
    path[source->directory.bytes] = 0;
    return JB_OK;
}

static jb_status jb_infer_model_load(jb_infer_model *model, const jb_infer_source_v1 *source,
                                     jb_infer_error_v1 *error) {
    if (!model)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model handle is required");
    if (model->state != JB_HANDLE_CREATED)
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_VALIDATE,
                             "model is already loaded or failed");
    char path[4096];
    jb_status status = jb_infer_source(source, path, sizeof path, error);
    if (status != JB_OK)
        return status;
    DGArtifactManifest manifest = {model->tokenizer_sha256,
                                   (const char *const *)model->shard_sha256, model->shard_count};
    status = jb_model_load_manifest(path, model->allocator, model->log_context, model->log,
                                    model->verify ? &manifest : NULL, &model->model);
    if (status != JB_OK) {
        model->state = JB_HANDLE_FAILED;
        return jb_infer_fail(error, status, JB_STAGE_LOAD, jb_last_error());
    }
    model->state = JB_HANDLE_READY;
    return jb_infer_ok(error);
}

static jb_status jb_infer_model_plan(jb_infer_model *model, const jb_infer_source_v1 *source,
                                     jb_infer_memory_plan_v1 *plan, jb_infer_error_v1 *error) {
    (void)source;
    if (!model || !jb_infer_out_ok(plan, sizeof *plan))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model handle and a complete plan record are required");
    jb_infer_out_init(plan, sizeof *plan);
    if (model->state != JB_HANDLE_READY) {
        plan->unknown_fields = JB_INFER_MEMORY_UNKNOWN_HOST | JB_INFER_MEMORY_UNKNOWN_MAPPED;
        return jb_infer_ok(error);
    }
    jb_model_memory(model->model, &plan->mapped_file_bytes, &plan->owned_host_bytes);
    return jb_infer_ok(error);
}

static jb_status jb_infer_model_info(jb_infer_model *model, jb_infer_model_info_v1 *info,
                                     jb_infer_error_v1 *error) {
    if (!model || !jb_infer_out_ok(info, sizeof *info))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model handle and a complete info record are required");
    jb_infer_out_init(info, sizeof *info);
    info->state = model->state;
    info->supported_features = jb_infer_features(NULL);
#if defined(JB_CUDA)
    info->supported_features |= JB_INFER_CAP_ACCELERATOR; /* when a device is usable */
#endif
    if (model->state != JB_HANDLE_READY)
        return jb_infer_ok(error);
    jb_model_info library = {.struct_size = sizeof library};
    if (jb_model_get_info(model->model, &library) != JB_OK)
        return jb_infer_fail(error, JB_ERROR_INTERNAL, JB_STAGE_VALIDATE, jb_last_error());
    info->strict_math = library.strict_math;
    info->enabled_features = jb_infer_features(model);
    jb_model_memory(model->model, &info->mapped_bytes, &info->weight_image_bytes);
    info->max_prompt_tokens = library.max_prompt_tokens;
    info->max_canvas_tokens = library.max_canvas_tokens;
    info->artifacts_verified = (uint32_t)model->verify;
    info->model_family = jb_infer_text(library.model_family);
    info->cpu_backend = jb_infer_text(library.cpu_backend);
    info->accelerator = jb_infer_text(library.accelerator);
    return jb_infer_ok(error);
}

static jb_status jb_infer_model_close(jb_infer_model **handle, jb_infer_error_v1 *error) {
    if (!handle || !*handle)
        return jb_infer_ok(error);
    if (atomic_load(&(*handle)->sessions))
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_CLOSE,
                             "close the model's sessions first");
    jb_infer_model_destroy(*handle);
    *handle = NULL;
    return jb_infer_ok(error);
}

static jb_status jb_infer_session_create(jb_infer_model *model,
                                         const jb_infer_session_config_v1 *config,
                                         jb_infer_session **out, jb_infer_error_v1 *error) {
    if (out)
        *out = NULL;
    if (!model || !out || (config && config->hdr.struct_size < sizeof *config))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "model, output and a complete configuration are required");
    if (config && config->extensions.count)
        return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                             "sessions take no extensions");
    if (model->state != JB_HANDLE_READY)
        return jb_infer_fail(error, JB_INFER_NOT_READY, JB_STAGE_VALIDATE, "model is not loaded");
    jb_infer_session *session = jb_infer_alloc(&model->allocator, sizeof *session);
    if (!session)
        return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                             "cannot allocate the session handle");
    memset(session, 0, sizeof *session);
    jb_status status = jb_session_create_json(model->model, NULL, 0, &session->session);
    if (status != JB_OK) {
        jb_infer_free(&model->allocator, session);
        return jb_infer_fail(error, status, JB_STAGE_VALIDATE, jb_last_error());
    }
    session->model = model;
    session->prefix_cache = config ? config->prefix_cache != 0 : 1;
    atomic_init(&session->requests, 0);
    atomic_init(&session->running, 0);
    atomic_fetch_add(&model->sessions, 1);
    *out = session;
    return jb_infer_ok(error);
}

static jb_status jb_infer_session_info(jb_infer_session *session, jb_infer_session_info_v1 *info,
                                       jb_infer_error_v1 *error) {
    if (!session || !jb_infer_out_ok(info, sizeof *info))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "session handle and a complete info record are required");
    jb_infer_out_init(info, sizeof *info);
    /* An inference failure other than a cancellation leaves the session
     * unusable; report it so a caller can tell a rejected request from a
     * broken session. Not read while a request runs on another thread. */
    info->state = session->session->poisoned ? JB_HANDLE_FAILED : JB_HANDLE_READY;
    info->max_active_runs = 1;
    info->prefix_cache = session->prefix_cache;
    return jb_infer_ok(error);
}

/* Drops the session's schema-prefix entry. Not while a request runs. */
static void jb_infer_drop_prefix(jb_infer_session *session) {
    dg_prefix_free(&session->session->prefix);
}

static jb_status jb_infer_session_clear_cache(jb_infer_session *session, jb_infer_error_v1 *error) {
    if (!session)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "session handle is required");
    /* Claim the session as a run does, so no run can start while the entry is
     * being freed (found by formal/handles). */
    unsigned idle = 0;
    if (!atomic_compare_exchange_strong(&session->running, &idle, 1))
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_VALIDATE,
                             "a request is running on this session");
    jb_infer_drop_prefix(session);
    atomic_store(&session->running, 0);
    return jb_infer_ok(error);
}

static jb_status jb_infer_session_close(jb_infer_session **handle, jb_infer_error_v1 *error) {
    if (!handle || !*handle)
        return jb_infer_ok(error);
    jb_infer_session *session = *handle;
    if (atomic_load(&session->requests))
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_CLOSE,
                             "close the session's requests first");
    jb_infer_model *model = session->model;
    jb_session_free(session->session);
    jb_infer_free(&model->allocator, session);
    atomic_fetch_sub(&model->sessions, 1);
    *handle = NULL;
    return jb_infer_ok(error);
}

static jb_status jb_infer_request_create(jb_infer_session *session, const jb_infer_input_v1 *input,
                                         const jb_infer_request_config_v1 *config,
                                         jb_infer_request **out, jb_infer_error_v1 *error) {
    if (out)
        *out = NULL;
    if (!session || !out || !input || input->hdr.struct_size < sizeof *input ||
        (config && config->hdr.struct_size < sizeof *config))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "session, input, output and complete records are required");
    if (input->kind != JB_INFER_INPUT_JSON)
        return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                             "unsupported input kind");
    if (!input->json.data || !input->json.bytes || input->json.bytes > JB_MAX_JSON)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "request JSON is empty or too large");
    if (config && (config->extensions.count ||
                   (config->required_features & ~jb_infer_features(session->model))))
        return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                             "required features or extensions are unsupported");
    const jb_allocator *a = &session->model->allocator;
    jb_infer_request *request = jb_infer_alloc(a, sizeof *request);
    char *json = request ? jb_infer_copy(a, input->json.data, input->json.bytes) : NULL;
    if (!json) {
        jb_infer_free(a, request);
        return jb_infer_fail(error, JB_ERROR_OUT_OF_MEMORY, JB_STAGE_VALIDATE,
                             "cannot copy the request");
    }
    memset(request, 0, sizeof *request);
    request->session = session;
    request->json = json;
    request->json_bytes = (size_t)input->json.bytes;
    atomic_init(&request->cancel, 0);
    atomic_init(&request->state, JB_REQUEST_PREPARED);
    atomic_fetch_add(&session->requests, 1);
    *out = request;
    return jb_infer_ok(error);
}

static jb_status jb_infer_request_run(jb_infer_request *request, jb_infer_emit_fn emit,
                                      void *context, jb_infer_error_v1 *error) {
    if (!request || !emit)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "request and emit callback are required");
    unsigned expected = JB_REQUEST_PREPARED;
    if (!atomic_compare_exchange_strong(&request->state, &expected, JB_REQUEST_RUNNING))
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_VALIDATE,
                             "a request runs once");
    jb_infer_session *session = request->session;
    unsigned idle = 0;
    if (!atomic_compare_exchange_strong(&session->running, &idle, 1)) {
        atomic_store(&request->state, JB_REQUEST_PREPARED);
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_VALIDATE,
                             "another request is running on this session");
    }
    char *json = NULL;
    size_t bytes = 0;
    /* No error frame here: a clock failure leaves the timing invalid instead
     * of ending the process through die(). */
    uint64_t start = 0, end = 0;
    int timed = jb_clock_ns(&start);
    jb_status status = JB_ERROR_CANCELLED;
    if (!atomic_load(&request->cancel))
        status = jb_session_run_json(session->session, request->json, request->json_bytes,
                                     &request->cancel, &json, &bytes, &request->stats);
    timed = timed && jb_clock_ns(&end) && end >= start;
    request->run_ns = timed ? end - start : 0;
    if (!session->prefix_cache)
        jb_infer_drop_prefix(session);
    request->status = status;
    jb_status result = status;
    if (status == JB_OK) {
        request->timing_valid = timed;
        request->result_bytes = bytes;
        jb_infer_event_v1 event;
        memset(&event, 0, sizeof event);
        event.hdr.struct_size = event.hdr.written_size = (uint32_t)sizeof event;
        event.kind = JB_INFER_EVENT_RESULT;
        event.json = (jb_infer_bytes){json, bytes};
        (void)emit(context, &event);
        jb_free(json);
        result = jb_infer_ok(error);
    } else {
        const char *message = status == JB_ERROR_CANCELLED
                                  ? "decision cancelled"
                                  : jb_session_last_error(session->session);
        result = jb_infer_fail(error, status, JB_STAGE_RUN, message);
    }
    /* The terminal state is published last: once a caller observes it, the run
     * touches neither the request nor the session again (formal/handles). */
    atomic_store(&session->running, 0);
    atomic_store(&request->state, status == JB_OK                ? JB_REQUEST_COMPLETED
                                  : status == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED
                                                                 : JB_REQUEST_FAILED);
    return result;
}

static jb_status jb_infer_request_cancel(jb_infer_request *request, uint32_t *disposition,
                                         jb_infer_error_v1 *error) {
    if (disposition)
        *disposition = 0;
    if (!request || !disposition)
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "request and disposition are required");
    unsigned state = atomic_load(&request->state);
    if (state != JB_REQUEST_PREPARED && state != JB_REQUEST_RUNNING) {
        *disposition = JB_CANCEL_TOO_LATE;
        return jb_infer_ok(error);
    }
    *disposition =
        atomic_exchange(&request->cancel, 1) ? JB_CANCEL_ALREADY_REQUESTED : JB_CANCEL_ACCEPTED;
    return jb_infer_ok(error);
}

static jb_status jb_infer_request_progress(const jb_infer_request *request,
                                           jb_infer_progress_v1 *progress,
                                           jb_infer_error_v1 *error) {
    if (!request || !jb_infer_out_ok(progress, sizeof *progress))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "request and a complete progress record are required");
    jb_infer_out_init(progress, sizeof *progress);
    progress->state = atomic_load(&((jb_infer_request *)request)->state);
    progress->cancel_requested = atomic_load(&((jb_infer_request *)request)->cancel) != 0;
    return jb_infer_ok(error);
}

static jb_status jb_infer_request_result(const jb_infer_request *request,
                                         jb_infer_result_v1 *result, jb_infer_error_v1 *error) {
    if (!request || !jb_infer_out_ok(result, sizeof *result))
        return jb_infer_fail(error, JB_ERROR_INVALID_ARGUMENT, JB_STAGE_VALIDATE,
                             "request and a complete result record are required");
    unsigned state = atomic_load(&((jb_infer_request *)request)->state);
    if (state == JB_REQUEST_PREPARED || state == JB_REQUEST_RUNNING)
        return jb_infer_fail(error, JB_INFER_NOT_READY, JB_STAGE_VALIDATE,
                             "the request has not finished");
    jb_infer_out_init(result, sizeof *result);
    result->status = request->status;
    result->state = state;
    result->cancel_requested = atomic_load(&((jb_infer_request *)request)->cancel) != 0;
    result->timing_valid = (uint32_t)request->timing_valid;
    result->run_ns = request->run_ns;
    result->result_bytes = request->result_bytes;
    if (request->timing_valid) {
        result->input_tokens = request->stats.input_tokens;
        result->prefill_tokens = request->stats.prefill_tokens;
        result->prefill_ns = request->stats.prefill_ns;
        result->candidate_ns = request->stats.candidate_ns;
    }
    return jb_infer_ok(error);
}

static jb_status jb_infer_request_close(jb_infer_request **handle, jb_infer_error_v1 *error) {
    if (!handle || !*handle)
        return jb_infer_ok(error);
    jb_infer_request *request = *handle;
    if (atomic_load(&request->state) == JB_REQUEST_RUNNING)
        return jb_infer_fail(error, JB_INFER_INVALID_STATE, JB_STAGE_CLOSE,
                             "the request is running");
    jb_infer_session *session = request->session;
    const jb_allocator *a = &session->model->allocator;
    jb_infer_free(a, request->json);
    jb_infer_free(a, request);
    atomic_fetch_sub(&session->requests, 1);
    *handle = NULL;
    return jb_infer_ok(error);
}

static jb_status jb_infer_query_extension(uint64_t id, uint32_t min_version, const void **table,
                                          jb_infer_error_v1 *error) {
    (void)id;
    (void)min_version;
    if (table)
        *table = NULL;
    return jb_infer_fail(error, JB_INFER_UNSUPPORTED, JB_STAGE_VALIDATE,
                         "no optional extension tables");
}

static const jb_infer_api_v1 jb_infer_api = {
    sizeof(jb_infer_api_v1),   JB_INFER_ABI_MAJOR,
    JB_INFER_ABI_MINOR,        0,
    jb_infer_backend_info,     jb_infer_defaults,
    jb_infer_model_create,     jb_infer_model_plan,
    jb_infer_model_load,       jb_infer_model_info,
    jb_infer_model_close,      jb_infer_session_create,
    jb_infer_session_info,     jb_infer_session_clear_cache,
    jb_infer_session_close,    jb_infer_request_create,
    jb_infer_request_run,      jb_infer_request_cancel,
    jb_infer_request_progress, jb_infer_request_result,
    jb_infer_request_close,    jb_infer_query_extension};

jb_status jb_infer_get_api(uint32_t major, uint32_t min_minor, const void **out_table) {
    if (!out_table)
        return JB_ERROR_INVALID_ARGUMENT;
    *out_table = NULL;
    if (major != JB_INFER_ABI_MAJOR || min_minor > JB_INFER_ABI_MINOR)
        return JB_INFER_ABI_MISMATCH;
    *out_table = &jb_infer_api;
    return JB_OK;
}
