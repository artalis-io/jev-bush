/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 include/serving/ifn_http.h; shared-component candidate.
 * Adapted: OpenJev decision routes instead of chat completions; no tools, SSE
 * or token counting; observation counters name inputs, prefill and results. */
#ifndef JB_HTTP_H
#define JB_HTTP_H
#include <serving/jb_serving.h>
#include <serving/jb_transport.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct jb_http_server jb_http_server;

/* Payload-free records. No principal, request header/body, state, questions,
 * answers or provider diagnostic strings are exposed to this sink. */
enum { JB_HTTP_ADMITTED, JB_HTTP_REJECTED, JB_HTTP_FINISHED };

enum { JB_HTTP_ROUTE_NONE, JB_HTTP_ROUTE_SYSTEMONE, JB_HTTP_ROUTE_DECISIONS };

enum {
    JB_HTTP_ERROR_NONE,
    JB_HTTP_ERROR_INVALID_REQUEST,
    JB_HTTP_ERROR_UNAUTHORIZED,
    JB_HTTP_ERROR_MEDIA_TYPE,
    JB_HTTP_ERROR_ADMISSION,
    JB_HTTP_ERROR_UNAVAILABLE,
    JB_HTTP_ERROR_DEADLINE,
    JB_HTTP_ERROR_TRANSPORT,
    JB_HTTP_ERROR_INVALID_OUTPUT,
    JB_HTTP_ERROR_RESULT_LIMIT,
    JB_HTTP_ERROR_BACKEND
};

enum {
    JB_HTTP_PENDING,
    JB_HTTP_COMPLETED,
    JB_HTTP_REJECTION,
    JB_HTTP_CANCELLED,
    JB_HTTP_DEADLINE,
    JB_HTTP_RESULT_LIMIT,
    JB_HTTP_BACKEND_FAILURE,
    JB_HTTP_DISCONNECTED,
    JB_HTTP_FAILED,
    JB_HTTP_SHUTDOWN
};

typedef struct {
    char request_id[80], build_id[65], model_id[65];
    uint32_t event, route, outcome, error_code, http_status, response_complete;
    uint32_t native_called, native_reason, native_status, close_status, native_state;
    uint32_t cleanup_complete, usage_valid, first_output, first_response, elapsed_valid;
    uint64_t elapsed_ns, queue_ns, first_output_ns, first_response_ns, run_ns;
    uint64_t input_tokens, prefill_tokens, result_bytes;
} jb_http_observation;

const char *jb_http_event_name(uint32_t);
const char *jb_http_route_name(uint32_t);
const char *jb_http_outcome_name(uint32_t);
const char *jb_http_error_name(uint32_t);

typedef struct {
    size_t struct_size;
    jb_serving_config serving;
    jb_transport_config transport;
    const jb_transport_api_v1 *network;
    /* The served model name (copied, bounded ASCII). Requests may also name
     * it openjev-latest, openjev-0.1, jev-latest or jev-preview; responses
     * always carry this name. Description and release date are listed by
     * GET /v1/models; NULL uses defaults. */
    const char *model_alias, *model_description, *model_release_date;
    uint32_t max_questions; /* per request, 1..1024 */
    size_t answer_bytes;    /* bounded rendered response */
    /* After jb_http_stop, admitted decisions keep running for shutdown_ns; what
     * remains is then cancelled and given at most min(shutdown_ns, 5 s) to
     * retire. A second stop, or a session that becomes unusable, cancels at
     * once. */
    uint64_t deadline_ns, stall_ns, shutdown_ns;
    /* Caller-owned worker: signal work, never run provider methods on the loop. */
    void (*dispatch)(void *);
    void *worker_context;
    /* Optional credential policy writes a verified principal (1..64 bytes) from
     * a nonempty Authorization header; zero means wrong credentials (401). With
     * a policy, a missing header is refused (403), as OpenJev does. Without one,
     * every request is one anonymous loopback principal and Authorization is
     * ignored. prefix_cache requires this policy. */
    int (*authorize)(void *, jb_infer_bytes, char *, size_t, size_t *);
    void *authorization_context;
    void (*listening)(void *, uint16_t); /* context = worker_context */
    /* Optional nonblocking loop observer, same context; never reenter the server.
     * live is nonzero while the server is ready or still finishing admitted
     * decisions after a stop; zero once it cancels or the session is unusable. */
    void (*pulse)(void *, int live);
    /* Copied, bounded safe ASCII. Namespace <=32 bytes; caller supplies a unique
     * process/replica namespace for globally unique IDs. Default is server-local.
     * Build/model IDs <=64 bytes are operator identity labels, not attestations. */
    const char *request_namespace, *build_id, *model_id;
    /* Optional, copied: device "cpu" (default) or "cuda", the GPU UUID (<=40
     * bytes, identity ASCII) and math "strict" or "fast" (default unknown).
     * /metrics reports them as jb_serving_device{kind,uuid,math} 1. */
    const char *device, *device_uuid, *math;
    /* Optional, copied identity strings (<=24 bytes): the library's CPU kernel
     * tier and the transport's event backend, reported as
     * jb_serving_build_info{kernels,event_backend} 1 ("unknown" when unset). */
    const char *kernels, *event_backend;
    /* Optional loop-only sink: copy the borrowed record, return promptly without
     * reentry. Zero accepts; nonzero drops and increments a bounded-cardinality
     * metric. Sink failure must not alter request admission/execution. */
    int (*observe)(void *, const jb_http_observation *);
    void *observation_context;
} jb_http_config;

jb_serving_status jb_http_create(const jb_http_config *, jb_http_server **);
jb_serving *jb_http_core(jb_http_server *); /* worker bind/bootstrap accessor */
uint16_t jb_http_port(const jb_http_server *);
jb_serving_status jb_http_run(jb_http_server *);
/* Thread-safe request; not a signal-handler API. The first closes admission
 * and lets admitted decisions finish; a second cancels them. */
void jb_http_stop(jb_http_server *);
/* After jb_http_run: nonzero if it stopped because the session became unusable. */
int jb_http_unusable(const jb_http_server *);
/* Requires joined/unbound worker; BUSY retains all storage on incomplete cleanup. */
jb_serving_status jb_http_destroy(jb_http_server **);
#ifdef __cplusplus
}
#endif
#endif
