/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 src/serving/http/server.c; shared-component candidate.
 * Adapted: the generic skeleton (auth, health, metrics, observations, admission,
 * pump, stall detection, shutdown) is kept; chat parsing, SSE framing, tools
 * and /tokenize are replaced by OpenJev's decision routes (openjev.c). One
 * collected JSON response per request, no streaming. */
#define _POSIX_C_SOURCE 200809L
#include <serving/jb_http.h>
#include "openjev.h"
#include <inttypes.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#define JB_HTTP_WRITE 65536u
/* Upper bound for cancelled decisions to retire once the drain cancels them. */
#define JB_HTTP_CANCEL_GRACE_NS UINT64_C(5000000000)

typedef struct {
    jb_serving_allocator allocator;
    jb_infer_input_v1 input;
    jb_infer_request_config_v1 request;
    size_t bytes;
    char json[];
} jb_http_owner;

typedef struct {
    bool used, closed, begun, terminal, finishing, retired, received, collected, armed, failed,
        aborted;
    uint32_t route;
    jb_transport_id connection;
    jb_serving_id job;
    char *memory, *event, *original;
    size_t event_bytes, original_bytes;
    jb_openjev_reply answer;
    size_t offset;
    uint64_t stamp, progress, arrival_ns;
    jb_http_observation observation;
} jb_http_job;

static const unsigned jb_http_error_codes[] = {400, 401, 403, 415, 422, 503, 504, 529};
#define JB_HTTP_ERROR_STATUSES (sizeof jb_http_error_codes / sizeof *jb_http_error_codes)

struct jb_http_server {
    jb_http_config config;
    jb_serving *core;
    jb_transport *transport;
    jb_http_job *jobs;
    yyjson_alc alc;
    jb_openjev_policy policy;
    char alias[128], description[512], release_date[32];
    char request_namespace[33], build_id[65], model_id[65];
    char device[5], device_uuid[41], math[8], kernels[25], event_backend[25];
    atomic_uint stop; /* stop requests: the first closes admission, a second cancels */
    /* closing: no admission, admitted decisions finish; cancelling: the core was
     * shut down (or failed) and every remaining job is being cancelled. */
    bool closing, cancelling, unusable, running, failed, pumping;
    uint64_t shutdown_at, cancel_at;
    uint64_t requests, decision_requests, completed_responses, aborted_responses, result_limits,
        observation_drops, errors[JB_HTTP_ERROR_STATUSES];
};

const char *jb_http_event_name(uint32_t value) {
    static const char *const names[] = {"admitted", "rejected", "finished"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

const char *jb_http_route_name(uint32_t value) {
    static const char *const names[] = {"none", "systemone", "decisions"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

const char *jb_http_outcome_name(uint32_t value) {
    static const char *const names[] = {
        "pending",      "completed",       "rejected",     "cancelled", "deadline",
        "result_limit", "backend_failure", "disconnected", "failed",    "shutdown"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

const char *jb_http_error_name(uint32_t value) {
    static const char *const names[] = {"none",
                                        "invalid_request",
                                        "unauthorized",
                                        "unsupported_media_type",
                                        "admission_limited",
                                        "unavailable",
                                        "deadline_exceeded",
                                        "transport_error",
                                        "invalid_output",
                                        "result_limit",
                                        "backend_failure"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

static jb_http_job *jb_http_lookup(jb_http_server *, jb_transport_id); /* defined below */
static const jb_transport_route jb_http_routes[] = {
    {"GET", "/health"},  {"GET", "/health/live"},   {"GET", "/health/ready"}, {"GET", "/v1/models"},
    {"GET", "/metrics"}, {"POST", "/v1/systemone"}, {"POST", "/v1/decisions"}};

static void *jb_http_alloc(jb_http_server *s, size_t bytes) {
    return s->config.serving.allocator.allocate(s->config.serving.allocator.context, bytes);
}

static void jb_http_free(jb_http_server *s, void *p) {
    if (p)
        s->config.serving.allocator.release(s->config.serving.allocator.context, p);
}

/* yyjson through the injected allocator. The serving allocator has no
 * reallocation, so growth copies. */
static void *jb_http_json_malloc(void *context, size_t bytes) {
    return jb_http_alloc(context, bytes ? bytes : 1);
}

static void *jb_http_json_realloc(void *context, void *old, size_t old_bytes, size_t bytes) {
    void *p = jb_http_alloc(context, bytes ? bytes : 1);
    if (p && old)
        memcpy(p, old, old_bytes < bytes ? old_bytes : bytes);
    if (p)
        jb_http_free(context, old);
    return p;
}

static void jb_http_json_free(void *context, void *p) {
    jb_http_free(context, p);
}

static void jb_http_owner_free(void *context, void *pointer) {
    (void)context;
    jb_http_owner *o = pointer;
    o->allocator.release(o->allocator.context, o);
}

static uint64_t jb_http_now(jb_http_server *s) {
    return s->config.serving.now_ns(s->config.serving.context);
}

static int jb_http_notify(void *context) {
    jb_http_server *s = context;
    return s->config.network->wake(s->transport);
}

static uint64_t jb_http_core_now(void *context) {
    return jb_http_now(context);
}

static bool jb_http_equal(jb_infer_bytes b, const char *text) {
    return b.bytes == strlen(text) && (!b.bytes || !memcmp(b.data, text, (size_t)b.bytes));
}

static void jb_http_increment(uint64_t *value) {
    if (*value != UINT64_MAX)
        (*value)++;
}

static void jb_http_count_error(jb_http_server *s, unsigned status) {
    for (unsigned i = 0; i < JB_HTTP_ERROR_STATUSES; i++)
        if (jb_http_error_codes[i] == status)
            jb_http_increment(&s->errors[i]);
}

/* Response identity and timing, as OpenJev sends them. Timing is omitted for
 * refusals made before a route runs (authentication), as OpenJev does. */
typedef struct {
    const char *request_id;
    uint64_t started_ns, model_ns;
    bool timing;
} jb_http_meta;

static bool jb_http_begin(jb_http_server *s, jb_transport_id id, unsigned status, const char *type,
                          const char *retry_after, const jb_http_meta *meta) {
    char timing[160];
    jb_transport_header headers[6] = {{"Cache-Control", "no-store"}};
    size_t count = 1;
    if (retry_after)
        headers[count++] = (jb_transport_header){"Retry-After", retry_after};
    if (meta && meta->request_id && meta->request_id[0]) {
        headers[count++] = (jb_transport_header){"X-Request-ID", meta->request_id};
        headers[count++] = (jb_transport_header){"X-TypeSafe-Request-ID", meta->request_id};
    }
    if (meta && meta->timing) {
        uint64_t now = jb_http_now(s);
        uint64_t total = meta->started_ns && now >= meta->started_ns ? now - meta->started_ns : 0;
        uint64_t model = meta->model_ns < total ? meta->model_ns : total;
        snprintf(timing, sizeof timing, "model;dur=%.1f, server;dur=%.1f, total;dur=%.1f",
                 (double)model / 1e6, (double)(total - model) / 1e6, (double)total / 1e6);
        headers[count++] = (jb_transport_header){"Server-Timing", timing};
    }
    return s->config.network->begin(s->transport, id, status, type, headers, count) ==
           JB_TRANSPORT_OK;
}

static void jb_http_send(jb_http_server *s, jb_transport_id id, unsigned status, const char *type,
                         const char *body, size_t bytes, const char *retry_after,
                         const jb_http_meta *meta) {
    const jb_transport_api_v1 *n = s->config.network;
    if (!jb_http_begin(s, id, status, type, retry_after, meta) ||
        n->write(s->transport, id, body, bytes) != JB_TRANSPORT_OK ||
        n->finish(s->transport, id) != JB_TRANSPORT_OK)
        (void)n->abort_response(s->transport, id);
}

static void jb_http_send_reply(jb_http_server *s, jb_transport_id id, jb_openjev_reply *reply,
                               const jb_http_meta *meta) {
    if (reply->status >= 400)
        jb_http_count_error(s, reply->status);
    jb_http_send(s, id, reply->status, "application/json", reply->body, reply->bytes,
                 reply->retry_after, meta);
    jb_openjev_reply_free(&s->policy, reply);
}

/* An error in the route's OpenJev shape; memory exhaustion aborts the response. */
static void jb_http_error_reply(jb_http_server *s, jb_transport_id id, uint32_t route,
                                unsigned status, const char *error_type, const char *message,
                                const jb_http_meta *meta) {
    jb_openjev_reply reply;
    if (!jb_openjev_error(&s->policy, route, status, error_type, message, &reply)) {
        jb_http_count_error(s, status);
        (void)s->config.network->abort_response(s->transport, id);
        return;
    }
    jb_http_send_reply(s, id, &reply, meta);
}

/* clang-format 18.1.3 and 22 lay out an attribute under #if differently. */
#if defined(__GNUC__) || defined(__clang__)
#define JB_HTTP_PRINTF __attribute__((format(printf, 4, 5)))
#else
#define JB_HTTP_PRINTF
#endif

/* Fixed-capacity text exposition: names/labels are compile-time policy only. */
JB_HTTP_PRINTF static bool jb_http_metric_text(char *out, size_t cap, size_t *used,
                                               const char *format, ...) {
    va_list args;
    va_start(args, format);
    int n = vsnprintf(out + *used, cap - *used, format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= cap - *used)
        return false;
    *used += (size_t)n;
    return true;
}

static bool jb_http_histogram(char *out, size_t cap, size_t *used, const char *name,
                              const jb_serving_histogram *h) {
    if (!jb_http_metric_text(out, cap, used, "# TYPE %s histogram\n", name))
        return false;
    for (unsigned i = 0; i < JB_SERVING_METRIC_BUCKETS; i++) {
        uint64_t bound = jb_serving_histogram_bound_ns(i);
        char label[32];
        if (bound == UINT64_MAX)
            memcpy(label, "+Inf", 5);
        else
            snprintf(label, sizeof label, "%.9g", (double)bound / 1e9);
        if (!jb_http_metric_text(out, cap, used, "%s_bucket{le=\"%s\"} %" PRIu64 "\n", name, label,
                                 h->buckets[i]))
            return false;
    }
    return jb_http_metric_text(out, cap, used, "%s_sum %.9g\n%s_count %" PRIu64 "\n", name,
                               (double)h->sum_ns / 1e9, name, h->count);
}

static void jb_http_metrics_reply(jb_http_server *s, jb_transport_id id, const jb_http_meta *meta) {
    jb_serving_metrics m;
    if (jb_serving_metrics_get(s->core, &m) != JB_SERVING_OK) {
        (void)s->config.network->abort_response(s->transport, id);
        return;
    }
    uint64_t responses = 0;
    for (uint32_t i = 0; i < s->config.serving.retained; i++)
        responses += s->jobs[i].used ? 1 : 0;
    char text[16384];
    size_t used = 0;

    const struct {
        const char *name;
        uint64_t value;
    } gauges[] = {{"jb_http_retained_responses", responses},
                  {"jb_serving_ready", m.ready && !s->closing},
                  {"jb_serving_prefix_cache_enabled", m.prefix_cache_enabled},
                  {"jb_serving_active_jobs", m.active},
                  {"jb_serving_queued_jobs", m.queued},
                  {"jb_serving_retained_jobs", m.retained},
                  {"jb_serving_queue_capacity", m.queue_capacity},
                  {"jb_serving_retained_capacity", m.retained_capacity}},
      counters[] = {{"jb_serving_jobs_admitted_total", m.admitted},
                    {"jb_serving_jobs_retired_total", m.retired},
                    {"jb_serving_input_tokens_total", m.input_tokens},
                    {"jb_serving_prefill_tokens_total", m.prefill_tokens},
                    {"jb_serving_prefix_reused_tokens_total", m.prefix_reused_tokens},
                    {"jb_serving_prefix_reuse_requests_total", m.prefix_reuse_requests},
                    {"jb_serving_prefix_clears_total", m.prefix_clears},
                    {"jb_http_requests_total", s->requests},
                    {"jb_http_decision_requests_total", s->decision_requests},
                    {"jb_http_responses_completed_total", s->completed_responses},
                    {"jb_http_responses_aborted_total", s->aborted_responses},
                    {"jb_http_result_limits_total", s->result_limits},
                    {"jb_http_observation_dropped_total", s->observation_drops}};

    for (size_t i = 0; i < sizeof gauges / sizeof *gauges; i++)
        if (!jb_http_metric_text(text, sizeof text, &used, "# TYPE %s gauge\n%s %" PRIu64 "\n",
                                 gauges[i].name, gauges[i].name, gauges[i].value))
            goto failed;
    for (size_t i = 0; i < sizeof counters / sizeof *counters; i++)
        if (!jb_http_metric_text(text, sizeof text, &used, "# TYPE %s counter\n%s %" PRIu64 "\n",
                                 counters[i].name, counters[i].name, counters[i].value))
            goto failed;
    static const char *const outcomes[] = {"ok",       "cancelled", "deadline",     "backpressure",
                                           "shutdown", "provider",  "notification", "rejected"};
    _Static_assert(sizeof outcomes / sizeof *outcomes == JB_SERVING_REASON_REJECTED + 1,
                   "Outcome labels follow the public reasons");
    if (!jb_http_metric_text(text, sizeof text, &used, "# TYPE jb_serving_jobs_total counter\n"))
        goto failed;
    for (unsigned i = 0; i <= JB_SERVING_REASON_REJECTED; i++)
        if (!jb_http_metric_text(text, sizeof text, &used,
                                 "jb_serving_jobs_total{outcome=\"%s\"} %" PRIu64 "\n", outcomes[i],
                                 m.outcomes[i]))
            goto failed;
    if (!jb_http_metric_text(text, sizeof text, &used, "# TYPE jb_http_errors_total counter\n"))
        goto failed;
    for (unsigned i = 0; i < JB_HTTP_ERROR_STATUSES; i++)
        if (!jb_http_metric_text(text, sizeof text, &used,
                                 "jb_http_errors_total{status=\"%u\"} %" PRIu64 "\n",
                                 jb_http_error_codes[i], s->errors[i]))
            goto failed;
    if (!jb_http_metric_text(text, sizeof text, &used,
                             "# TYPE jb_serving_prefill_seconds_total "
                             "counter\njb_serving_prefill_seconds_total %.9g\n",
                             (double)m.prefill_ns / 1e9) ||
        !jb_http_histogram(text, sizeof text, &used, "jb_serving_queue_wait_seconds",
                           &m.queue_wait) ||
        !jb_http_histogram(text, sizeof text, &used, "jb_serving_first_output_seconds",
                           &m.first_output) ||
        !jb_http_histogram(text, sizeof text, &used, "jb_serving_run_seconds", &m.run) ||
        !jb_http_metric_text(text, sizeof text, &used,
                             "# TYPE jb_serving_device gauge\njb_serving_device{kind=\"%s\","
                             "uuid=\"%s\",math=\"%s\"} 1\n",
                             s->device, s->device_uuid, s->math) ||
        !jb_http_metric_text(text, sizeof text, &used,
                             "# TYPE jb_serving_build_info gauge\njb_serving_build_info{"
                             "kernels=\"%s\",event_backend=\"%s\"} 1\n",
                             s->kernels, s->event_backend))
        goto failed;
    jb_http_send(s, id, 200, "text/plain; version=0.0.4; charset=utf-8", text, used, NULL, meta);
    return;
failed:
    (void)s->config.network->abort_response(s->transport, id);
}

static uint32_t jb_http_status_code(unsigned status) {
    return status == 400 || status == 422   ? JB_HTTP_ERROR_INVALID_REQUEST
           : status == 401 || status == 403 ? JB_HTTP_ERROR_UNAUTHORIZED
           : status == 415                  ? JB_HTTP_ERROR_MEDIA_TYPE
           : status == 429 || status == 529 ? JB_HTTP_ERROR_ADMISSION
           : status == 504                  ? JB_HTTP_ERROR_DEADLINE
                                            : JB_HTTP_ERROR_UNAVAILABLE;
}

static void jb_http_observe(jb_http_server *s, const jb_http_observation *record) {
    if (s->config.observe && s->config.observe(s->config.observation_context, record))
        jb_http_increment(&s->observation_drops);
}

static uint32_t jb_http_outcome(const jb_http_observation *o) {
    if (o->event == JB_HTTP_REJECTED)
        return JB_HTTP_REJECTION;
    if (o->event == JB_HTTP_ADMITTED)
        return JB_HTTP_PENDING;
    if (o->native_reason == JB_SERVING_REASON_DEADLINE)
        return JB_HTTP_DEADLINE;
    if (o->native_reason == JB_SERVING_REASON_CANCEL)
        return JB_HTTP_CANCELLED;
    if (o->native_reason == JB_SERVING_REASON_SHUTDOWN)
        return JB_HTTP_SHUTDOWN;
    if (o->native_reason == JB_SERVING_REASON_REJECTED ||
        o->error_code == JB_HTTP_ERROR_INVALID_REQUEST)
        return JB_HTTP_REJECTION;
    if (o->error_code == JB_HTTP_ERROR_RESULT_LIMIT)
        return JB_HTTP_RESULT_LIMIT;
    if ((o->native_status && o->native_status != JB_ERROR_CANCELLED) || o->close_status ||
        o->native_reason == JB_SERVING_REASON_PROVIDER || o->error_code == JB_HTTP_ERROR_BACKEND)
        return JB_HTTP_BACKEND_FAILURE;
    if (o->error_code == JB_HTTP_ERROR_DEADLINE)
        return JB_HTTP_DEADLINE;
    if (o->error_code || o->native_reason)
        return JB_HTTP_FAILED;
    if (!o->response_complete)
        return JB_HTTP_DISCONNECTED;
    return JB_HTTP_COMPLETED;
}

static void jb_http_finished(jb_http_server *s, jb_http_job *job) {
    jb_http_observation *o = &job->observation;
    o->event = JB_HTTP_FINISHED;
    uint64_t now = jb_http_now(s);
    o->elapsed_valid = job->arrival_ns && now >= job->arrival_ns;
    o->elapsed_ns = o->elapsed_valid ? now - job->arrival_ns : 0;
    o->outcome = jb_http_outcome(o);
    jb_http_observe(s, o);
}

static void jb_http_retired(void *context, jb_serving_id id, const jb_serving_result *r) {
    jb_http_server *s = context;
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        jb_http_job *job = &s->jobs[i];
        if (!job->used || job->job.slot != id.slot || job->job.generation != id.generation)
            continue;
        jb_http_observation *o = &job->observation;
        o->native_called = r->native_called;
        o->native_reason = r->reason;
        o->native_status = r->native_status;
        o->close_status = r->close_status;
        o->native_state = r->native_state;
        o->cleanup_complete = r->cleanup_complete;
        o->usage_valid = r->usage_valid;
        o->input_tokens = r->input_tokens;
        o->prefill_tokens = r->prefill_tokens;
        o->result_bytes = r->result_bytes;
        o->queue_ns = r->queue_ns;
        o->first_output = r->first_output;
        o->first_output_ns = r->first_output_ns;
        o->run_ns = r->run_ns;
        break;
    }
    if (s->config.serving.retired)
        s->config.serving.retired(s->config.serving.context, id, r);
}

/* Refuse a decision request before admission, observing it when it had an
 * identity. A NULL reply renders the given OpenJev error. */
static void jb_http_reject(jb_http_server *s, jb_transport_id id, jb_http_observation *o,
                           const jb_http_meta *meta, uint32_t route, jb_openjev_reply *reply,
                           unsigned status, const char *error_type, const char *message) {
    if (reply)
        status = reply->status;
    o->event = JB_HTTP_REJECTED;
    o->http_status = status;
    o->error_code = jb_http_status_code(status);
    o->outcome = JB_HTTP_REJECTION;
    uint64_t now = jb_http_now(s);
    o->elapsed_valid = meta->started_ns && now >= meta->started_ns;
    o->elapsed_ns = o->elapsed_valid ? now - meta->started_ns : 0;
    if (reply)
        jb_http_send_reply(s, id, reply, meta);
    else
        jb_http_error_reply(s, id, route, status, error_type, message, meta);
    if (o->route)
        jb_http_observe(s, o);
}

static jb_http_job *jb_http_lookup(jb_http_server *s, jb_transport_id id) {
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        jb_http_job *j = &s->jobs[i];
        if (j->used && j->connection.slot == id.slot && j->connection.generation == id.generation)
            return j;
    }
    return NULL;
}

static void jb_http_closed(void *context, jb_transport_id id, int completed) {
    jb_http_server *s = context;
    jb_http_job *j = jb_http_lookup(context, id);
    if (j && !j->closed) {
        j->closed = true;
        j->observation.response_complete = completed != 0;
        jb_http_increment(completed ? &s->completed_responses : &s->aborted_responses);
    }
}

static void jb_http_pump(void *);

static void jb_http_writable(void *context, jb_transport_id id) {
    (void)id;
    jb_http_pump(context);
}

static void jb_http_listening(void *context, uint16_t port) {
    jb_http_server *s = context;
    if (s->config.listening)
        s->config.listening(s->config.worker_context, port);
}

/* Absent, or application/json or an application +json type, with parameters
 * (FastAPI's rule). Case-insensitive, as media types are. */
static bool jb_http_json_type(jb_infer_bytes type) {
    const char *t = type.data;
    size_t n = (size_t)type.bytes, end = 0;
    if (!n)
        return true;
    while (end < n && t[end] != ';' && t[end] != ' ')
        end++;
    static const char prefix[] = "application/";
    if (end < sizeof prefix - 1)
        return false;
    for (size_t i = 0; i < sizeof prefix - 1; i++)
        if ((t[i] | 0x20) != prefix[i])
            return false;
    const char *sub = t + sizeof prefix - 1;
    size_t bytes = end - (sizeof prefix - 1);
    bool json = bytes == 4 || (bytes > 5 && sub[bytes - 5] == '+');
    if (!json)
        return false;
    const char *tail = sub + bytes - 4; /* only formed when bytes >= 4 */
    return (tail[0] | 0x20) == 'j' && (tail[1] | 0x20) == 's' && (tail[2] | 0x20) == 'o' &&
           (tail[3] | 0x20) == 'n';
}

static void jb_http_request(void *context, jb_transport_id id, const jb_transport_request *req) {
    jb_http_server *s = context;
    jb_http_observation observation = {0};
    jb_http_increment(&s->requests);
    snprintf(observation.request_id, sizeof observation.request_id, "req-%s-%" PRIu64,
             s->request_namespace, s->requests);
    jb_http_meta meta = {observation.request_id, req->started_ns, 0, true};
    if (jb_http_equal(req->path, "/health/live")) {
        static const char body[] = "{\"status\":\"live\"}";
        jb_http_send(s, id, 200, "application/json", body, sizeof body - 1, NULL, &meta);
        return;
    }
    bool openjev = jb_http_equal(req->path, "/health");
    if (openjev || jb_http_equal(req->path, "/health/ready")) {
        /* OpenJev's /health: ok, or 503 engine_dead when the engine cannot serve.
         * A stop that is finishing admitted work says draining on both routes. */
        bool ready = !s->closing && jb_serving_ready(s->core);
        bool draining = !ready && s->closing && !s->unusable && !jb_serving_failed(s->core);
        const char *body = ready      ? (openjev ? "{\"status\":\"ok\"}" : "{\"status\":\"ready\"}")
                           : draining ? "{\"status\":\"draining\"}"
                           : openjev  ? "{\"status\":\"engine_dead\"}"
                                      : "{\"status\":\"unready\"}";
        jb_http_send(s, id, ready ? 200 : 503, "application/json", body, strlen(body), NULL, &meta);
        return;
    }
    uint32_t route = jb_http_equal(req->path, "/v1/systemone")   ? JB_HTTP_ROUTE_SYSTEMONE
                     : jb_http_equal(req->path, "/v1/decisions") ? JB_HTTP_ROUTE_DECISIONS
                                                                 : JB_HTTP_ROUTE_NONE;
    if (route) {
        jb_http_increment(&s->decision_requests);
        observation.route = route;
        memcpy(observation.build_id, s->build_id, sizeof observation.build_id);
        memcpy(observation.model_id, s->model_id, sizeof observation.model_id);
    }
    /* OpenJev authenticates every /v1/ route before it runs; health is open.
     * Its refusals carry the System One shape and no timing on every route. */
    char principal[64] = "loopback";
    size_t principal_bytes = 8;
    if (s->config.authorize) {
        jb_http_meta early = meta;
        early.timing = false;
        if (!req->authorization.bytes) {
            jb_http_reject(s, id, &observation, &early, JB_HTTP_ROUTE_NONE, NULL, 403,
                           "authentication_error",
                           "Must supply an API key! Check your request and try again.");
            return;
        }
        principal_bytes = 0;
        if (!s->config.authorize(s->config.authorization_context, req->authorization, principal,
                                 sizeof principal, &principal_bytes) ||
            !principal_bytes || principal_bytes > sizeof principal) {
            jb_http_reject(s, id, &observation, &early, JB_HTTP_ROUTE_NONE, NULL, 401,
                           "authentication_error",
                           "Cannot authenticate with the server. Please check your API key and "
                           "try again.");
            return;
        }
    }
    if (jb_http_equal(req->path, "/metrics")) {
        jb_http_metrics_reply(s, id, &meta);
        return;
    }
    if (jb_http_equal(req->path, "/v1/models")) {
        jb_openjev_reply reply;
        if (!jb_openjev_models(&s->policy, s->description, s->release_date, &reply))
            (void)s->config.network->abort_response(s->transport, id);
        else
            jb_http_send_reply(s, id, &reply, &meta);
        return;
    }
    if (!route) {
        jb_http_error_reply(s, id, JB_HTTP_ROUTE_NONE, 404, NULL, "Not Found", &meta);
        return;
    }
    if (s->closing) {
        jb_http_reject(s, id, &observation, &meta, route, NULL, 503, "api_error",
                       s->unusable ? "inference backend unavailable: worker not ready"
                                   : "inference backend unavailable: server draining");
        return;
    }
    jb_http_job *job = NULL;
    for (uint32_t i = 0; i < s->config.serving.retained; i++)
        if (!s->jobs[i].used) {
            job = &s->jobs[i];
            break;
        }
    if (!job) {
        jb_http_reject(s, id, &observation, &meta, route, NULL, 529, "overloaded_error",
                       "Jev Bush is at capacity. Retry shortly.");
        return;
    }
    uint64_t arrival = req->started_ns;
    if (!arrival || arrival > jb_http_now(s) || s->config.deadline_ns > UINT64_MAX - arrival ||
        jb_http_now(s) >= arrival + s->config.deadline_ns) {
        jb_http_reject(s, id, &observation, &meta, route, NULL, 504, "api_error",
                       "Request deadline expired");
        return;
    }
    jb_openjev_reply checked;
    if (!jb_openjev_request(&s->policy, route, req->body.data, (size_t)req->body.bytes,
                            jb_http_json_type(req->content_type), &checked)) {
        jb_http_reject(s, id, &observation, &meta, route, NULL, 503, "api_error",
                       "inference backend unavailable: request memory");
        return;
    }
    if (checked.status) {
        jb_http_reject(s, id, &observation, &meta, route, &checked, 0, NULL, NULL);
        return;
    }
    /* The library runs the System One body as sent, or the translated one. */
    const char *json = checked.body ? checked.body : req->body.data;
    size_t json_bytes = checked.body ? checked.bytes : (size_t)req->body.bytes;
    size_t original = route == JB_HTTP_ROUTE_DECISIONS ? (size_t)req->body.bytes : 0;
    size_t event = s->config.serving.event_bytes;
    jb_http_owner *owner = jb_http_alloc(s, sizeof *owner + json_bytes);
    char *memory = owner ? jb_http_alloc(s, event + original + 1) : NULL;
    if (!memory) {
        jb_http_free(s, owner);
        jb_openjev_reply_free(&s->policy, &checked);
        jb_http_reject(s, id, &observation, &meta, route, NULL, 503, "api_error",
                       "inference backend unavailable: response budget");
        return;
    }
    memset(owner, 0, sizeof *owner);
    owner->allocator = s->config.serving.allocator;
    JB_INFER_INIT(owner->input);
    JB_INFER_INIT(owner->request);
    owner->bytes = json_bytes;
    memcpy(owner->json, json, json_bytes);
    owner->input.kind = JB_INFER_INPUT_JSON;
    owner->input.json = (jb_infer_bytes){owner->json, json_bytes};
    jb_openjev_reply_free(&s->policy, &checked);
    memset(job, 0, sizeof *job);
    job->used = true;
    job->route = route;
    job->observation = observation;
    job->arrival_ns = arrival;
    job->connection = id;
    job->memory = job->event = memory;
    job->original = memory + event;
    job->original_bytes = original;
    if (original)
        memcpy(job->original, req->body.data, original);
    job->stamp = jb_http_now(s);
    jb_serving_envelope envelope = {&owner->input,
                                    &owner->request,
                                    owner,
                                    jb_http_owner_free,
                                    sizeof *owner + json_bytes,
                                    {principal, principal_bytes},
                                    req->started_ns + s->config.deadline_ns,
                                    NULL};
    jb_serving_status status = jb_serving_submit(s->core, &envelope, &job->job);
    if (status != JB_SERVING_OK) {
        job->used = false;
        jb_http_free(s, memory);
        jb_http_owner_free(owner, owner);
        bool expired = jb_http_now(s) >= envelope.deadline_ns;
        bool full = status == JB_SERVING_GLOBAL_FULL || status == JB_SERVING_PRINCIPAL_FULL;
        jb_http_reject(s, id, &observation, &meta, route, NULL,
                       expired ? 504
                       : full  ? 529
                               : 503,
                       expired ? "api_error"
                       : full  ? "overloaded_error"
                               : "api_error",
                       expired ? "Request deadline expired"
                       : full  ? "Jev Bush is at capacity. Retry shortly."
                               : "inference backend unavailable: worker not ready");
        return;
    }
    job->observation.event = JB_HTTP_ADMITTED;
    job->observation.outcome = JB_HTTP_PENDING;
    uint64_t accepted = jb_http_now(s);
    job->observation.elapsed_valid = accepted >= arrival;
    job->observation.elapsed_ns = accepted >= arrival ? accepted - arrival : 0;
    jb_http_observe(s, &job->observation);
    jb_http_pump(s);
}

static void jb_http_fail(jb_http_server *s, jb_http_job *j, unsigned status, uint32_t code,
                         const char *error_type, const char *message) {
    /* A response fails once: later stall ticks while the close is deferred must
     * neither abort again nor re-cancel nor rewrite the first cause (found by
     * formal/http-flow). An error reply that then stalls is still aborted, once. */
    if (j->failed) {
        if (!j->closed && !j->aborted) {
            j->aborted = true;
            (void)s->config.network->abort_response(s->transport, j->connection);
        }
        return;
    }
    j->failed = true;
    if (code == JB_HTTP_ERROR_RESULT_LIMIT && j->observation.error_code != code)
        jb_http_increment(&s->result_limits);
    j->observation.error_code = code;
    if (!j->closed) {
        if (j->begun) {
            j->aborted = true;
            (void)s->config.network->abort_response(s->transport, j->connection);
        } else {
            j->observation.http_status = status;
            jb_http_meta meta = {j->observation.request_id, j->arrival_ns, j->observation.run_ns,
                                 true};
            jb_http_error_reply(s, j->connection, j->route, status, error_type, message, &meta);
        }
    }
    j->begun = true;
    j->terminal = true;
    j->finishing = true;
    if (!j->closed)
        (void)jb_serving_cancel(s->core, j->job, JB_SERVING_REASON_BACKPRESSURE, NULL, NULL);
}

static bool jb_http_stalled(jb_http_server *s, jb_http_job *j, uint64_t now) {
    size_t pending = j->begun ? s->config.network->pending(s->transport, j->connection) : 0;
    uint64_t progress = j->begun ? s->config.network->progress(s->transport, j->connection) : 0;
    bool waiting = pending || (j->collected && j->offset < j->answer.bytes);
    if (progress > j->progress || (waiting && !j->armed))
        j->stamp = now;
    j->progress = progress;
    j->armed = waiting;
    return waiting && now - j->stamp >= s->config.stall_ns;
}

/* Bytes in the longest valid UTF-8 prefix of s. */
static size_t jb_http_utf8_prefix(const unsigned char *s, size_t n) {
    size_t at = 0;
    while (at < n) {
        unsigned c = s[at];
        size_t more = c < 0x80 ? 0 : c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc2 ? 1 : 4;
        if (more == 4 || c > 0xf4 || n - at <= more)
            break;
        uint32_t v = more ? c & (0x7fu >> more) : c;
        size_t k = 1;
        for (; k <= more && (s[at + k] & 0xc0) == 0x80; k++)
            v = v << 6 | (s[at + k] & 0x3f);
        if (k <= more || (more == 2 && v < 0x800) || (more == 3 && v < 0x10000) || v > 0x10ffff ||
            (v >= 0xd800 && v <= 0xdfff))
            break;
        at += more + 1;
    }
    return at;
}

/* A failed result: the library's request error goes back to the client;
 * everything else is the server's. */
static void jb_http_failed_result(jb_http_server *s, jb_http_job *j, const jb_serving_result *r) {
    if (r->reason == JB_SERVING_REASON_DEADLINE) {
        jb_http_fail(s, j, 504, JB_HTTP_ERROR_DEADLINE, "api_error", "Request deadline exceeded");
        return;
    }
    if (r->reason == JB_SERVING_REASON_REJECTED) {
        char message[sizeof r->error.message + 1];
        size_t n = r->error.message_bytes < sizeof r->error.message ? r->error.message_bytes
                                                                    : sizeof r->error.message;
        memcpy(message, r->error.message, n);
        message[n] = 0;
        /* JSON needs valid UTF-8. A copy cut at the buffer may end inside a
         * character, which is dropped; anything else invalid is replaced. */
        size_t valid = jb_http_utf8_prefix((const unsigned char *)message, n);
        int cut_tail = n == sizeof r->error.message && n - valid < 4;
        if (valid < n && cut_tail)
            message[n = valid] = 0;
        if (!n || memchr(message, 0, n) || valid < n)
            snprintf(message, sizeof message, "the model rejected this request");
        jb_http_fail(s, j, 400, JB_HTTP_ERROR_INVALID_REQUEST, NULL, message);
        return;
    }
    if (r->reason == JB_SERVING_REASON_BACKPRESSURE && r->native_status == JB_OK) {
        jb_http_fail(s, j, 400, JB_HTTP_ERROR_RESULT_LIMIT, NULL,
                     "the decision result exceeds this server's response limit; ask fewer "
                     "questions per request");
        return;
    }
    jb_http_fail(s, j, 503, JB_HTTP_ERROR_BACKEND, "api_error", "inference backend unavailable");
}

static void jb_http_pump(void *context) {
    jb_http_server *s = context;
    if (s->pumping)
        return;
    s->pumping = true;
    const jb_transport_api_v1 *n = s->config.network;
    uint64_t now = jb_http_now(s);
    unsigned stops = atomic_load(&s->stop);
    if (stops && !s->closing) {
        s->closing = true;
        s->shutdown_at = now;
    }
    /* An unusable session never dispatches again: stop admitting, let the core
     * fail what it holds, and leave the loop so the process is replaced. */
    if (!s->unusable && jb_serving_failed(s->core)) {
        s->unusable = true;
        if (!s->closing) {
            s->closing = true;
            s->shutdown_at = now;
        }
    }
    if (s->closing && !s->cancelling &&
        (s->unusable || stops > 1 || now - s->shutdown_at >= s->config.shutdown_ns)) {
        s->cancelling = true;
        s->cancel_at = now;
        if (!s->unusable)
            jb_serving_shutdown(s->core); /* a failed core cancels its jobs itself */
    }
    jb_serving_poll(s->core);
    for (uint32_t index = 0; index < s->config.serving.retained; index++) {
        jb_http_job *j = &s->jobs[index];
        if (!j->used)
            continue;
        if (j->closed && !j->retired) {
            (void)jb_serving_retire(s->core, j->job);
            j->retired = true;
        }
        if (j->retired) {
            jb_serving_result r;
            if (jb_serving_result_get(s->core, j->job, &r) == JB_SERVING_STALE) {
                jb_http_finished(s, j);
                jb_openjev_reply_free(&s->policy, &j->answer);
                jb_http_free(s, j->memory);
                j->used = false;
            }
            continue;
        }
        jb_serving_result result;
        bool ready = jb_serving_result_get(s->core, j->job, &result) == JB_SERVING_OK;
        if (ready)
            j->observation.run_ns = result.run_ns;
        if (!j->finishing && ready &&
            (result.reason || result.native_status != JB_OK || result.close_status)) {
            jb_http_failed_result(s, j, &result);
            continue;
        }
        if (jb_http_stalled(s, j, now)) {
            jb_http_fail(s, j, 504, JB_HTTP_ERROR_DEADLINE, "api_error", "Output stalled");
            continue;
        }
        if (j->finishing)
            continue;
        if (!j->received) {
            size_t bytes = 0;
            uint32_t kind = 0;
            uint64_t sequence = 0;
            jb_serving_status got = jb_serving_read(
                s->core, j->job, j->event, s->config.serving.event_bytes, &bytes, &kind, &sequence);
            if (got == JB_SERVING_OK) {
                if (kind != JB_INFER_EVENT_RESULT || sequence) {
                    jb_http_fail(s, j, 503, JB_HTTP_ERROR_INVALID_OUTPUT, "api_error",
                                 "inference backend unavailable: invalid result");
                    continue;
                }
                j->received = true;
                j->event_bytes = bytes;
            } else if (got != JB_SERVING_EMPTY) {
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_INVALID_OUTPUT, "api_error",
                             "inference backend unavailable: invalid result");
                continue;
            }
        }
        if (!j->collected) {
            if (!ready || !result.cleanup_complete)
                continue;
            if (!j->received) {
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_INVALID_OUTPUT, "api_error",
                             "inference backend unavailable: missing result");
                continue;
            }
            if (!jb_openjev_result(&s->policy, j->route, j->original, j->original_bytes, j->event,
                                   j->event_bytes, &j->answer)) {
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_INVALID_OUTPUT, "api_error",
                             "inference backend unavailable: invalid result");
                continue;
            }
            if (j->answer.bytes > s->config.answer_bytes) {
                jb_openjev_reply_free(&s->policy, &j->answer);
                jb_http_fail(s, j, 400, JB_HTTP_ERROR_RESULT_LIMIT, NULL,
                             "the decision result exceeds this server's response limit; ask "
                             "fewer questions per request");
                continue;
            }
            j->collected = true;
        }
        if (!j->begun) {
            /* A failed begin may already have committed a wire prefix. Never try
             * a second response on this connection. */
            j->begun = true;
            j->observation.http_status = 200;
            jb_http_meta meta = {j->observation.request_id, j->arrival_ns, result.run_ns, true};
            if (!jb_http_begin(s, j->connection, 200, "application/json", NULL, &meta)) {
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_TRANSPORT, "api_error",
                             "Cannot start response");
                continue;
            }
        }
        /* Bounded work per loop turn. */
        for (unsigned batch = 0; batch < 16 && j->offset < j->answer.bytes; batch++) {
            size_t bytes = j->answer.bytes - j->offset;
            if (bytes > JB_HTTP_WRITE)
                bytes = JB_HTTP_WRITE;
            jb_transport_status status =
                n->write(s->transport, j->connection, j->answer.body + j->offset, bytes);
            if (status == JB_TRANSPORT_BLOCKED)
                break;
            if (status != JB_TRANSPORT_OK) {
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_TRANSPORT, "api_error",
                             "Transport write failed");
                break;
            }
            if (!j->observation.first_response) {
                j->observation.first_response = 1;
                uint64_t sent = jb_http_now(s);
                j->observation.first_response_ns = sent >= j->arrival_ns ? sent - j->arrival_ns : 0;
            }
            j->offset += bytes;
        }
        if (!j->finishing && j->offset == j->answer.bytes) {
            if (n->finish(s->transport, j->connection) != JB_TRANSPORT_OK)
                jb_http_fail(s, j, 503, JB_HTTP_ERROR_TRANSPORT, "api_error",
                             "Cannot finish response");
            else
                j->finishing = j->terminal = true;
        }
        if (!j->closed && jb_http_stalled(s, j, now))
            jb_http_fail(s, j, 504, JB_HTTP_ERROR_DEADLINE, "api_error", "Output stalled");
    }
    (void)jb_serving_ack(s->core);
    if (!s->cancelling) { /* admitted work still runs while closing */
        jb_serving_id id;
        if (jb_serving_dispatch(s->core, &id) == JB_SERVING_OK)
            s->config.dispatch(s->config.worker_context);
    }
    if (s->closing) {
        bool jobs = false;
        for (uint32_t i = 0; i < s->config.serving.retained; i++)
            jobs |= s->jobs[i].used;
        uint64_t grace = s->config.shutdown_ns < JB_HTTP_CANCEL_GRACE_NS ? s->config.shutdown_ns
                                                                         : JB_HTTP_CANCEL_GRACE_NS;
        if (!jobs || (s->cancelling && now - s->cancel_at >= grace)) {
            s->failed = s->failed || jobs || s->unusable;
            n->stop(s->transport);
        }
    }
    if (s->config.pulse)
        s->config.pulse(s->config.worker_context,
                        !s->cancelling && !s->unusable && jb_serving_ready(s->core));
    s->pumping = false;
}

static bool jb_http_identity(const char *text, size_t capacity) {
    if (!text)
        return true;
    size_t n = strnlen(text, capacity);
    if (!n || n == capacity)
        return false;
    for (size_t i = 0; i < n; i++)
        if (!((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z') ||
              (text[i] >= '0' && text[i] <= '9') || text[i] == '-' || text[i] == '_' ||
              text[i] == '.'))
            return false;
    return true;
}

/* Printable ASCII, for the model listing. */
static bool jb_http_printable(const char *text, size_t capacity) {
    if (!text)
        return true;
    size_t n = strnlen(text, capacity);
    if (n == capacity)
        return false;
    for (size_t i = 0; i < n; i++)
        if (text[i] < 0x20 || text[i] > 0x7e)
            return false;
    return true;
}

static const char jb_http_default_description[] =
    "DiffusionGemma 26B-A4B by Google (Apache-2.0), NVFP4 weights "
    "(huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4): typed reads on CPU through Jev "
    "Bush. Text only.";

jb_serving_status jb_http_create(const jb_http_config *c, jb_http_server **out) {
    if (out)
        *out = NULL;
    if (!out || !c || c->struct_size != sizeof *c || !c->network ||
        c->network->struct_size < sizeof *c->network || c->network->major != 1 ||
        !c->network->create || !c->network->run || !c->network->port || !c->network->wake ||
        !c->network->begin || !c->network->write || !c->network->finish || !c->network->progress ||
        !c->network->pending || !c->network->abort_response || !c->network->stop ||
        !c->network->destroy || !c->serving.allocator.allocate || !c->serving.allocator.release ||
        !c->serving.now_ns || !c->dispatch || !c->model_alias || !c->deadline_ns || !c->stall_ns ||
        !c->shutdown_ns || c->answer_bytes < 1024 || c->answer_bytes > 16 * 1024 * 1024 ||
        c->serving.event_bytes < 1024 || c->serving.event_bytes > 16 * 1024 * 1024 ||
        c->transport.output_bytes < JB_HTTP_WRITE + 1024 || !c->serving.retained ||
        c->serving.retained > 1024 || !c->max_questions || c->max_questions > 1024 ||
        (c->serving.prefix_cache && !c->authorize))
        return JB_SERVING_INVALID;
    if (!jb_http_identity(c->request_namespace, 33) || !jb_http_identity(c->build_id, 65) ||
        !jb_http_identity(c->model_id, 65) || !jb_http_identity(c->model_alias, 128) ||
        !jb_http_printable(c->model_description, 512) ||
        !jb_http_printable(c->model_release_date, 32) ||
        (c->device && strcmp(c->device, "cpu") && strcmp(c->device, "cuda")) ||
        !jb_http_identity(c->device_uuid, 41) ||
        (c->math && strcmp(c->math, "strict") && strcmp(c->math, "fast")) ||
        !jb_http_identity(c->kernels, 25) || !jb_http_identity(c->event_backend, 25))
        return JB_SERVING_INVALID;
    jb_http_server *s = c->serving.allocator.allocate(c->serving.allocator.context, sizeof *s);
    if (!s)
        return JB_SERVING_MEMORY;
    memset(s, 0, sizeof *s);
    s->config = *c;
    strcpy(s->alias, c->model_alias);
    strcpy(s->description,
           c->model_description ? c->model_description : jb_http_default_description);
    strcpy(s->release_date, c->model_release_date ? c->model_release_date : "2026-09-18");
    strcpy(s->request_namespace, c->request_namespace ? c->request_namespace : "local");
    strcpy(s->build_id, c->build_id ? c->build_id : "unknown");
    strcpy(s->model_id, c->model_id ? c->model_id : "unknown");
    strcpy(s->device, c->device ? c->device : "cpu");
    strcpy(s->device_uuid, c->device_uuid ? c->device_uuid : "");
    strcpy(s->math, c->math ? c->math : "unknown");
    strcpy(s->kernels, c->kernels && *c->kernels ? c->kernels : "unknown");
    strcpy(s->event_backend, c->event_backend && *c->event_backend ? c->event_backend : "unknown");
    s->alc = (yyjson_alc){jb_http_json_malloc, jb_http_json_realloc, jb_http_json_free, s};
    s->policy = (jb_openjev_policy){&s->alc, s->alias, c->max_questions};
    atomic_init(&s->stop, 0);
    s->jobs = jb_http_alloc(s, sizeof *s->jobs * c->serving.retained);
    if (!s->jobs) {
        jb_http_free(s, s);
        return JB_SERVING_MEMORY;
    }
    memset(s->jobs, 0, sizeof *s->jobs * c->serving.retained);
    jb_transport_config tc = c->transport;
    tc.now_ns = c->serving.now_ns;
    tc.clock_context = c->serving.context;
    tc.allocator = c->serving.allocator;
    tc.routes = jb_http_routes;
    tc.route_count = sizeof jb_http_routes / sizeof *jb_http_routes;
    tc.callbacks = (jb_transport_callbacks){.request = jb_http_request,
                                            .writable = jb_http_writable,
                                            .closed = jb_http_closed,
                                            .listening = jb_http_listening,
                                            .tick = jb_http_pump,
                                            .context = s};
    if (c->network->create(&tc, &s->transport) != JB_TRANSPORT_OK) {
        jb_http_free(s, s->jobs);
        jb_http_free(s, s);
        return JB_SERVING_INVALID;
    }
    jb_serving_config sc = c->serving;
    sc.now_ns = jb_http_core_now;
    sc.notify = jb_http_notify;
    sc.context = s;
    sc.retired = c->observe || c->serving.retired ? jb_http_retired : NULL;
    jb_serving_status status = jb_serving_create(&sc, &s->core);
    if (status != JB_SERVING_OK) {
        c->network->destroy(&s->transport);
        jb_http_free(s, s->jobs);
        jb_http_free(s, s);
        return status;
    }
    *out = s;
    return JB_SERVING_OK;
}

jb_serving *jb_http_core(jb_http_server *s) {
    return s ? s->core : NULL;
}

uint16_t jb_http_port(const jb_http_server *s) {
    return s ? s->config.network->port(s->transport) : 0;
}

jb_serving_status jb_http_run(jb_http_server *s) {
    if (!s || s->running)
        return JB_SERVING_INVALID;
    s->running = true;
    jb_transport_status status = s->config.network->run(s->transport);
    s->running = false;
    return status == JB_TRANSPORT_OK && !s->failed ? JB_SERVING_OK : JB_SERVING_PROVIDER_ERROR;
}

void jb_http_stop(jb_http_server *s) {
    if (s) {
        unsigned stops = atomic_load(&s->stop);
        while (stops < 2 && !atomic_compare_exchange_weak(&s->stop, &stops, stops + 1)) {
        }
        (void)s->config.network->wake(s->transport);
    }
}

int jb_http_unusable(const jb_http_server *s) {
    return s && s->unusable;
}

jb_serving_status jb_http_destroy(jb_http_server **pointer) {
    if (!pointer)
        return JB_SERVING_INVALID;
    jb_http_server *s = *pointer;
    if (!s)
        return JB_SERVING_OK;
    if (s->running)
        return JB_SERVING_BUSY;
    jb_serving_shutdown(s->core);
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        jb_http_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        if (!j->closed)
            (void)s->config.network->abort_response(s->transport, j->connection);
        if (!j->retired) {
            (void)jb_serving_retire(s->core, j->job);
            j->retired = true;
        }
    }
    jb_serving_poll(s->core);
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        jb_http_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        jb_serving_result result;
        if (jb_serving_result_get(s->core, j->job, &result) != JB_SERVING_STALE)
            return JB_SERVING_BUSY;
        jb_http_finished(s, j);
        jb_openjev_reply_free(&s->policy, &j->answer);
        jb_http_free(s, j->memory);
        j->used = false;
    }
    (void)jb_serving_ack(s->core);
    jb_serving_status status = jb_serving_destroy(&s->core);
    if (status != JB_SERVING_OK)
        return status;
    s->config.network->destroy(&s->transport);
    jb_http_free(s, s->jobs);
    jb_http_free(s, s);
    *pointer = NULL;
    return JB_SERVING_OK;
}
