/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Versioned provider facade over the Jev Bush library, for serving layers.
 * Shaped like Inkleberry Finn's ifn_infer_api_v1: a static read-only table of
 * entry points over opaque model, session and request handles, with
 * size-headed records and caller-owned error records. See
 * docs/inference-abi.md for the full contract. */
#ifndef JEV_BUSH_INFER_H
#define JEV_BUSH_INFER_H

#include "jb.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JB_INFER_ABI_MAJOR 1u
#define JB_INFER_ABI_MINOR 0u

/* Facade statuses follow the library's jb_status values. */
enum {
    JB_INFER_ABI_MISMATCH = 32,
    JB_INFER_INVALID_STATE = 33,
    JB_INFER_NOT_READY = 34,
    JB_INFER_UNSUPPORTED = 35
};

typedef struct jb_infer_model jb_infer_model;
typedef struct jb_infer_session jb_infer_session;
typedef struct jb_infer_request jb_infer_request;

/* Fixed-layout primitives: never extended. */
typedef struct {
    const void *data;
    uint64_t bytes;
} jb_infer_bytes;

typedef struct {
    const void *data;
    uint64_t count;
    uint32_t stride;
    uint32_t reserved;
} jb_infer_array;

/* Input records start with jb_infer_in and output records with jb_infer_out;
 * struct_size is the caller's sizeof the record. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags;
} jb_infer_in;

typedef struct {
    uint32_t struct_size;
    uint32_t written_size;
} jb_infer_out;

/* Zero a record and set its size. Not an exported function. */
#define JB_INFER_INIT(record)                                                                      \
    do {                                                                                           \
        memset(&(record), 0, sizeof(record));                                                      \
        (record).hdr.struct_size = (uint32_t)sizeof(record);                                       \
    } while (0)

enum {
    JB_STAGE_NONE = 0,
    JB_STAGE_VALIDATE = 1,
    JB_STAGE_LOAD = 2,
    JB_STAGE_RUN = 3,
    JB_STAGE_CLOSE = 4
};

/* Every entry point takes an optional error record, which it fills on
 * failure. Error storage is caller-owned. */
typedef struct {
    jb_infer_out hdr;
    jb_status status;
    uint32_t stage;
    uint32_t message_bytes;
    uint32_t reserved;
    char message[256];
} jb_infer_error_v1;

/* Capabilities describe supported contracts. */
#define JB_INFER_CAP_JSON_REQUEST (UINT64_C(1) << 0)
#define JB_INFER_CAP_PREFIX_CACHE (UINT64_C(1) << 1)
#define JB_INFER_CAP_CANCEL (UINT64_C(1) << 2)
#define JB_INFER_CAP_ARTIFACT_VERIFY (UINT64_C(1) << 3)
#define JB_INFER_CAP_MEMORY_INFO (UINT64_C(1) << 4)
#define JB_INFER_CAP_ACCELERATOR (UINT64_C(1) << 5)

typedef struct {
    jb_infer_out hdr;
    jb_infer_bytes backend_id;      /* "artalis.jev-bush" */
    jb_infer_bytes engine_revision; /* library version */
    uint64_t compiled_features;
    uint32_t pointer_bits;
    uint32_t library_api_version; /* JB_API_VERSION of the library */
    uint32_t max_active_runs;     /* per session */
    uint32_t reserved;
} jb_infer_backend_info_v1;

/* Extensions are typed records selected by id; unknown, duplicate or
 * version-mismatched extensions fail. */
typedef struct {
    jb_infer_in hdr;
    uint64_t id;
    uint32_t version;
    uint32_t payload_bytes;
    const void *payload;
} jb_infer_extension_v1;

/* Model-level diagnostics through the library's log callback. */
#define JB_INFER_EXT_LOGGER UINT64_C(1)
typedef struct {
    jb_infer_in hdr;
    jb_log_fn callback;
    void *context;
} jb_infer_logger_v1;

/* Opt-in verification of the exact bytes loaded against a trusted manifest:
 * 64 lowercase hex digits each; shard_sha256 holds jb_infer_bytes elements in
 * shard order. An empty entry is not checked. Load fails with JB_ERROR_MODEL
 * on any mismatch. */
#define JB_INFER_EXT_ARTIFACT_MANIFEST UINT64_C(2)
typedef struct {
    jb_infer_in hdr;
    jb_infer_bytes tokenizer_sha256;
    jb_infer_array shard_sha256;
} jb_infer_artifact_manifest_v1;

typedef struct {
    jb_infer_in hdr;
    jb_allocator allocator; /* all NULL: the system allocator */
    jb_infer_array extensions;
} jb_infer_model_config_v1;

typedef struct {
    jb_infer_in hdr;
    jb_infer_bytes directory;
} jb_infer_source_v1;

enum {
    JB_HANDLE_CREATED = 0,
    JB_HANDLE_READY = 1,
    JB_HANDLE_FAILED = 2,
    JB_HANDLE_CLOSING = 3
};

typedef struct {
    jb_infer_out hdr;
    uint32_t state;
    uint32_t strict_math;
    uint64_t supported_features;
    uint64_t enabled_features;
    uint64_t mapped_bytes;
    uint64_t weight_image_bytes;
    uint32_t max_prompt_tokens;
    uint32_t max_canvas_tokens;
    uint32_t artifacts_verified;
    uint32_t reserved;
    jb_infer_bytes model_family, cpu_backend, accelerator;
} jb_infer_model_info_v1;

/* Sizes a model would use. Before load every size is unknown. */
#define JB_INFER_MEMORY_UNKNOWN_HOST UINT64_C(1)
#define JB_INFER_MEMORY_UNKNOWN_MAPPED UINT64_C(2)
typedef struct {
    jb_infer_out hdr;
    uint64_t owned_host_bytes; /* large owned allocations: strict weight images */
    uint64_t mapped_file_bytes;
    uint64_t unknown_fields;
} jb_infer_memory_plan_v1;

typedef struct {
    jb_infer_in hdr;
    uint32_t prefix_cache; /* 1: reuse exact schema prefixes (default) */
    uint32_t reserved;
    jb_infer_array extensions;
} jb_infer_session_config_v1;

typedef struct {
    jb_infer_out hdr;
    uint32_t state;
    uint32_t max_active_runs;
    uint32_t prefix_cache;
    uint32_t reserved;
} jb_infer_session_info_v1;

enum { JB_INFER_INPUT_JSON = 1 };

/* A complete OpenJev request, as jb_session_decide_json accepts it. */
typedef struct {
    jb_infer_in hdr;
    uint32_t kind;
    uint32_t reserved;
    jb_infer_bytes json;
} jb_infer_input_v1;

typedef struct {
    jb_infer_in hdr;
    uint64_t required_features;
    jb_infer_array extensions;
} jb_infer_request_config_v1;

enum { JB_DEFAULT_MODEL = 1, JB_DEFAULT_SESSION = 2, JB_DEFAULT_REQUEST = 3 };

enum {
    JB_REQUEST_PREPARED = 0,
    JB_REQUEST_RUNNING = 1,
    JB_REQUEST_COMPLETED = 2,
    JB_REQUEST_CANCELLED = 3,
    JB_REQUEST_FAILED = 4
};

enum { JB_CANCEL_ACCEPTED = 1, JB_CANCEL_ALREADY_REQUESTED = 2, JB_CANCEL_TOO_LATE = 3 };

enum { JB_INFER_EVENT_RESULT = 1 };

/* The result JSON, borrowed for the callback only. A decision emits exactly
 * one event, after the decision completes and before request_run returns. */
typedef struct {
    jb_infer_out hdr;
    uint32_t kind;
    uint32_t reserved;
    uint64_t sequence;
    jb_infer_bytes json;
} jb_infer_event_v1;

enum { JB_CALLBACK_CONTINUE = 0 };
typedef uint32_t (*jb_infer_emit_fn)(void *context, const jb_infer_event_v1 *event);

typedef struct {
    jb_infer_out hdr;
    uint32_t state;
    uint32_t cancel_requested;
} jb_infer_progress_v1;

typedef struct {
    jb_infer_out hdr;
    jb_status status;
    uint32_t state;
    uint32_t cancel_requested;
    uint32_t timing_valid;
    uint64_t input_tokens, prefill_tokens, result_bytes;
    uint64_t run_ns, prefill_ns, candidate_ns;
} jb_infer_result_v1;

/* Static read-only table; minor versions only append entries. Every entry is
 * non-NULL. Handles are closed children first. A model may serve sessions on
 * several threads; a session runs one request at a time. request_cancel and
 * request_progress may be called from any thread while request_run runs;
 * every other request call must not overlap request_run. */
typedef struct {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t reserved;
    jb_status (*backend_info)(jb_infer_backend_info_v1 *, jb_infer_error_v1 *);
    jb_status (*defaults)(uint32_t kind, void *record, jb_infer_error_v1 *);
    jb_status (*model_create)(const jb_infer_model_config_v1 *, jb_infer_model **,
                              jb_infer_error_v1 *);
    jb_status (*model_plan)(jb_infer_model *, const jb_infer_source_v1 *,
                            jb_infer_memory_plan_v1 *, jb_infer_error_v1 *);
    jb_status (*model_load)(jb_infer_model *, const jb_infer_source_v1 *, jb_infer_error_v1 *);
    jb_status (*model_info)(jb_infer_model *, jb_infer_model_info_v1 *, jb_infer_error_v1 *);
    jb_status (*model_close)(jb_infer_model **, jb_infer_error_v1 *);
    jb_status (*session_create)(jb_infer_model *, const jb_infer_session_config_v1 *,
                                jb_infer_session **, jb_infer_error_v1 *);
    jb_status (*session_info)(jb_infer_session *, jb_infer_session_info_v1 *,
                              jb_infer_error_v1 *);
    jb_status (*session_clear_cache)(jb_infer_session *, jb_infer_error_v1 *);
    jb_status (*session_close)(jb_infer_session **, jb_infer_error_v1 *);
    jb_status (*request_create)(jb_infer_session *, const jb_infer_input_v1 *,
                                const jb_infer_request_config_v1 *, jb_infer_request **,
                                jb_infer_error_v1 *);
    jb_status (*request_run)(jb_infer_request *, jb_infer_emit_fn, void *, jb_infer_error_v1 *);
    jb_status (*request_cancel)(jb_infer_request *, uint32_t *disposition, jb_infer_error_v1 *);
    jb_status (*request_progress)(const jb_infer_request *, jb_infer_progress_v1 *,
                                  jb_infer_error_v1 *);
    jb_status (*request_result)(const jb_infer_request *, jb_infer_result_v1 *,
                                jb_infer_error_v1 *);
    jb_status (*request_close)(jb_infer_request **, jb_infer_error_v1 *);
    jb_status (*query_extension)(uint64_t id, uint32_t min_version, const void **table,
                                 jb_infer_error_v1 *);
} jb_infer_api_v1;

/* The provider's only exported symbol. Pass a real const void * variable for
 * out_table. On a version mismatch it is cleared and JB_INFER_ABI_MISMATCH
 * returned. */
JB_API jb_status jb_infer_get_api(uint32_t major, uint32_t min_minor, const void **out_table);

#ifdef __cplusplus
}
#endif
#endif
