/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 src/serving/transports/keel/transport.c; shared-component
 * candidate. */
#include <serving/jb_transport_keel.h>
#include "deadline.h"
#include <keel/keel.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#if KL_VERSION_NUMBER != 30600
#error "This adapter is qualified against pinned Keel 3.6.0"
#endif
#include <string.h>

typedef struct {
    KlHttpBodyReader base;
    KlAllocator *allocator;
    /* The request line and headers the coordinator needs, copied whole into
     * fields: a long Authorization or Content-Type reaches the coordinator,
     * which answers it, instead of failing the body reader (Keel's bare
     * 415). Keel's header buffer bounds their size. */
    char *fields;
    size_t fields_bytes;
    jb_infer_bytes method, path, content_type, authorization;
    unsigned char *data;
    size_t bytes, capacity, maximum;
    uint64_t started_ns;
} jb_keel_body;

typedef struct {
    struct jb_transport *transport;
    KlAsyncOp operation;
    KlHttpResponse *response;
    uint64_t generation, accepted_wire;
    bool used, begun, finishing, ended;
} jb_keel_response;

struct jb_transport {
    jb_transport_config config;
    KlAllocator allocator;
    KlHttpServer server;
    KlWakeup wakeup;
    jb_keel_response *responses;
    uint64_t generation;
    int64_t timer;
    bool initialized, watching, running, stopped, announced, failed;
};

static void *jb_keel_allocate(void *context, size_t bytes) {
    jb_transport *t = context;
    return t->config.allocator.allocate(t->config.allocator.context, bytes);
}

static void jb_keel_release(void *context, void *p, size_t bytes) {
    (void)bytes;
    jb_transport *t = context;
    t->config.allocator.release(t->config.allocator.context, p);
}

static void *jb_keel_resize(void *context, void *p, size_t old, size_t bytes) {
    void *next = jb_keel_allocate(context, bytes);
    if (next) {
        if (p)
            memcpy(next, p, old < bytes ? old : bytes);
        if (p)
            jb_keel_release(context, p, old);
    }
    return next;
}

static jb_keel_response *jb_keel_lookup(jb_transport *t, jb_transport_id id) {
    if (!t || id.slot >= t->config.connections)
        return NULL;
    jb_keel_response *r = &t->responses[id.slot];
    return r->used && r->generation == id.generation ? r : NULL;
}

static jb_transport_id jb_keel_id(jb_keel_response *r) {
    return (jb_transport_id){(uint32_t)(r - r->transport->responses), r->generation};
}

static void jb_keel_retired(jb_keel_response *r, int completed) {
    jb_transport *t = r->transport;
    jb_transport_id id = jb_keel_id(r);
    r->used = false;
    r->response = NULL;
    t->config.callbacks.closed(t->config.callbacks.context, id, completed);
}

static void jb_keel_resume(KlAsyncOp *op, void *context) {
    (void)op;
    jb_keel_retired(context, 1);
}

static void jb_keel_cancel(KlAsyncOp *op, void *context) {
    (void)op;
    jb_keel_response *r = context;
    /* A response already finished, ended and drained meets the completion
     * test of jb_keel_complete, which runs only on the next tick. On a
     * completion backend the drain finishes asynchronously, so a client that
     * read the answer and closed can be seen first: it is still complete. */
    if (r->used)
        jb_keel_retired(r, r->finishing && r->ended && r->response &&
                               !kl_http_response_stream_pending(r->response));
}

static void jb_keel_writable(void *context) {
    jb_keel_response *r = context;
    if (r->used)
        r->transport->config.callbacks.writable(r->transport->config.callbacks.context,
                                                jb_keel_id(r));
}

static int jb_keel_body_data(KlHttpBodyReader *base, const char *data, size_t bytes) {
    jb_keel_body *b = (void *)base;
    if (bytes > b->maximum - b->bytes)
        return -1;
    size_t needed = b->bytes + bytes;
    if (needed > b->capacity) {
        size_t capacity = b->capacity ? b->capacity : 4096;
        if (capacity > b->maximum)
            capacity = b->maximum;
        while (capacity < needed)
            capacity = capacity > b->maximum / 2 ? b->maximum : capacity * 2;
        unsigned char *p = kl_realloc(b->allocator, b->data, b->capacity, capacity);
        if (!p)
            return -1;
        b->data = p;
        b->capacity = capacity;
    }
    if (bytes)
        memcpy(b->data + b->bytes, data, bytes);
    b->bytes += bytes;
    return 0;
}

static void jb_keel_body_end(KlHttpBodyReader *base) {
    (void)base;
}

static void jb_keel_body_destroy(KlHttpBodyReader *base) {
    jb_keel_body *b = (void *)base;
    kl_free(b->allocator, b->data, b->capacity);
    kl_free(b->allocator, b->fields, b->fields_bytes);
    kl_free(b->allocator, b, sizeof *b);
}

/* Copy bytes to *cursor, NUL-terminated, and return where they went. */
static jb_infer_bytes jb_keel_copy(char **cursor, const char *text, size_t bytes) {
    char *out = *cursor;
    if (bytes)
        memcpy(out, text, bytes);
    out[bytes] = 0;
    *cursor += bytes + 1;
    return (jb_infer_bytes){out, bytes};
}

static KlHttpBodyReader *jb_keel_body_create(KlAllocator *allocator, const KlHttpRequest *req,
                                             void *context) {
    jb_transport *t = context;
    jb_keel_body *b = kl_malloc(allocator, sizeof *b);
    if (!b)
        return NULL;
    memset(b, 0, sizeof *b);
    b->allocator = allocator;
    b->maximum = t->config.body_bytes;
    b->started_ns = t->config.now_ns(t->config.clock_context);
    b->base = (KlHttpBodyReader){jb_keel_body_data, jb_keel_body_end, jb_keel_body_end,
                                 jb_keel_body_destroy};
    size_t ct_bytes = 0, auth_bytes = 0;
    const char *ct = kl_http_request_header_len(req, "Content-Type", &ct_bytes);
    const char *auth = kl_http_request_header_len(req, "Authorization", &auth_bytes);
    size_t parts[4] = {req->method_len, req->path_len, ct ? ct_bytes : 0, auth ? auth_bytes : 0};
    size_t total = 0;
    for (int i = 0; i < 4; i++) {
        if (parts[i] > SIZE_MAX - total - 1) {
            jb_keel_body_destroy(&b->base);
            return NULL;
        }
        total += parts[i] + 1;
    }
    b->fields = kl_malloc(allocator, total);
    if (!b->fields || (parts[0] && !req->method) || (parts[1] && !req->path)) {
        jb_keel_body_destroy(&b->base);
        return NULL;
    }
    b->fields_bytes = total;
    char *cursor = b->fields;
    b->method = jb_keel_copy(&cursor, req->method, parts[0]);
    b->path = jb_keel_copy(&cursor, req->path, parts[1]);
    b->content_type = jb_keel_copy(&cursor, ct, parts[2]);
    b->authorization = jb_keel_copy(&cursor, auth, parts[3]);
    return &b->base;
}

static void jb_keel_deadline(KlAsyncOp *, void *);

static void jb_keel_request(KlHttpRequest *req, KlHttpResponse *res, void *context) {
    jb_transport *t = context;
    jb_keel_response *r = NULL;
    for (uint32_t i = 0; i < t->config.connections; i++)
        if (!t->responses[i].used) {
            r = &t->responses[i];
            break;
        }
    if (!r || t->generation == UINT64_MAX) {
        (void)kl_http_response_error(res, 503, "Capacity exceeded");
        return;
    }
    memset(r, 0, sizeof *r);
    r->used = true;
    r->transport = t;
    r->response = res;
    r->generation = ++t->generation;
    jb_transport_request request = {0};
    request.started_ns = t->config.now_ns(t->config.clock_context);
    if (req->body_reader) {
        jb_keel_body *b = (void *)req->body_reader;
        request.started_ns = b->started_ns;
        request.method = b->method;
        request.path = b->path;
        request.content_type = b->content_type;
        request.authorization = b->authorization;
        request.body = (jb_infer_bytes){b->data, b->bytes};
    } else {
        request.method = (jb_infer_bytes){req->method, req->method_len};
        request.path = (jb_infer_bytes){req->path, req->path_len};
        size_t bytes = 0;
        const char *s = kl_http_request_header_len(req, "Content-Type", &bytes);
        request.content_type = (jb_infer_bytes){s, bytes};
        bytes = 0;
        s = kl_http_request_header_len(req, "Authorization", &bytes);
        request.authorization = (jb_infer_bytes){s, bytes};
    }
    /* The safety timer is sampled after the request timestamp, including the
     * no-body path. It must not turn a serving deadline into generic disconnect. */
    r->operation.on_cancel = jb_keel_cancel;
    r->operation.on_resume = jb_keel_resume;
    r->operation.user_data = r;
    if (!jb_keel_deadline_after(kl_monotonic_ms(), t->config.request_timeout_ms,
                                &r->operation.deadline_ms)) {
        r->used = false;
        r->response = NULL;
        (void)kl_http_response_error(res, 503, "Cannot schedule request timeout");
        return;
    }
    r->operation.on_deadline = jb_keel_deadline;
    if (kl_async_suspend(&t->server, kl_http_request_conn(req), &r->operation)) {
        r->used = false;
        r->response = NULL;
        (void)kl_http_response_error(res, 503, "Cannot suspend");
        return;
    }
    t->config.callbacks.request(t->config.callbacks.context, jb_keel_id(r), &request);
}

static void jb_keel_deadline(KlAsyncOp *operation, void *context) {
    jb_keel_response *r = context;
    kl_async_cancel(&r->transport->server, operation);
}

/* Complete every response the coordinator has finished whose output has left
 * the adapter. */
static void jb_keel_complete(jb_transport *t) {
    for (uint32_t i = 0; i < t->config.connections; i++) {
        jb_keel_response *r = &t->responses[i];
        if (!r->used || !r->finishing || kl_http_response_stream_pending(r->response))
            continue;
        if (!r->ended) {
            if (kl_http_response_end_stream(r->response)) {
                kl_async_cancel(&t->server, &r->operation);
                continue;
            }
            r->accepted_wire += r->response->head_request ? 0 : 5;
            r->ended = true;
            if (kl_http_response_stream_pending(r->response))
                continue;
        }
        /* All owned output left the adapter, not an assertion of peer receipt. */
        kl_async_complete(&t->server, &r->operation);
    }
}

static void jb_keel_progress(jb_transport *t) {
    if (!t->announced && kl_http_server_bound_port(&t->server) > 0) {
        t->announced = true;
        if (t->config.callbacks.listening)
            t->config.callbacks.listening(t->config.callbacks.context,
                                          (uint16_t)kl_http_server_bound_port(&t->server));
    }
    jb_keel_complete(t);
    t->config.callbacks.tick(t->config.callbacks.context);
    /* The pump may finish responses; complete them now rather than one tick later
     * (an idle keep-alive client otherwise waited for the next timer tick). */
    jb_keel_complete(t);
}

static void jb_keel_tick(void *context) {
    jb_transport *t = context;
    jb_keel_progress(t);
    if (!t->stopped) {
        t->timer =
            kl_timer_add(kl_http_server_event_ctx(&t->server), t->config.tick_ms, jb_keel_tick, t);
        if (t->timer < 0) {
            t->failed = true;
            t->stopped = true;
            kl_http_server_stop(&t->server);
        }
    }
}

static void jb_keel_wake_event(KlSocketHandle fd, KlEventMask ready, void *context) {
    (void)fd;
    (void)ready;
    jb_transport *t = context;
    kl_wakeup_drain(&t->wakeup);
    jb_keel_progress(t);
}

static void jb_keel_destroy(jb_transport **pointer) {
    if (!pointer || !*pointer)
        return;
    jb_transport *t = *pointer;
    if (t->running)
        return;
    if (t->initialized) {
        if (t->timer >= 0)
            kl_timer_cancel(kl_http_server_event_ctx(&t->server), t->timer);
        if (t->watching)
            kl_watcher_del(kl_http_server_event_ctx(&t->server), t->wakeup.rd);
        kl_http_server_free(&t->server);
    }
    kl_wakeup_close(&t->wakeup);
    jb_serving_allocator allocator = t->config.allocator;
    if (t->responses)
        allocator.release(allocator.context, t->responses);
    allocator.release(allocator.context, t);
    *pointer = NULL;
}

static jb_transport_status jb_keel_create(const jb_transport_config *c, jb_transport **out) {
    if (out)
        *out = NULL;
    if (strcmp(kl_version(), "3.6.0"))
        return JB_TRANSPORT_ERROR;
    if (!c || !out || c->struct_size != sizeof *c || !c->bind_address ||
        (strcmp(c->bind_address, "127.0.0.1") && strcmp(c->bind_address, "::1")) || !c->now_ns ||
        !c->allocator.allocate || !c->allocator.release || !c->connections ||
        c->connections > 1024 || !c->read_timeout_ms || c->read_timeout_ms > INT_MAX ||
        !c->request_timeout_ms || c->request_timeout_ms > INT_MAX || !c->tick_ms ||
        c->tick_ms > 1000 || !c->body_bytes || c->body_bytes > 1024 * 1024 ||
        c->output_bytes < 1024 || c->output_bytes > 4 * 1024 * 1024 || !c->routes ||
        !c->route_count || c->route_count > 64 || !c->callbacks.request || !c->callbacks.closed ||
        !c->callbacks.writable || !c->callbacks.tick)
        return JB_TRANSPORT_INVALID;
    jb_transport *t = c->allocator.allocate(c->allocator.context, sizeof *t);
    if (!t)
        return JB_TRANSPORT_ERROR;
    memset(t, 0, sizeof *t);
    t->config = *c;
    t->timer = -1;
    t->wakeup.rd = t->wakeup.wr = KL_INVALID_SOCKET;
    t->allocator = (KlAllocator){jb_keel_allocate, jb_keel_resize, jb_keel_release, t};
    t->responses = jb_keel_allocate(t, sizeof *t->responses * c->connections);
    if (!t->responses) {
        jb_keel_destroy(&t);
        return JB_TRANSPORT_ERROR;
    }
    memset(t->responses, 0, sizeof *t->responses * c->connections);
    KlHttpServerConfig config;
    memset(&config, 0, sizeof config);
    /* Only literal loopback values are allowed; do not retain caller storage. */
    config.bind_addr = !strcmp(c->bind_address, "::1") ? "::1" : "127.0.0.1";
    config.port = c->port;
    config.max_connections = (int)c->connections;
    config.alloc = &t->allocator;
    config.read_timeout_ms = (int)c->read_timeout_ms;
    config.body_timeout_ms = (int)c->read_timeout_ms;
    config.header_timeout_ms = (int)c->read_timeout_ms;
    config.max_body_size = c->body_bytes;
    config.stream_capacity = c->output_bytes;
    config.suspended_hangup = KL_HTTP_SUSPEND_HANGUP_CANCEL;
    if (kl_http_server_init(&t->server, &config)) {
        jb_keel_destroy(&t);
        return JB_TRANSPORT_ERROR;
    }
    t->initialized = true;
    for (size_t i = 0; i < c->route_count; i++)
        if (kl_http_server_route(&t->server, c->routes[i].method, c->routes[i].path,
                                 jb_keel_request, t, jb_keel_body_create)) {
            jb_keel_destroy(&t);
            return JB_TRANSPORT_ERROR;
        }
    if (kl_wakeup_open(&t->wakeup) ||
        kl_watcher_add(kl_http_server_event_ctx(&t->server), t->wakeup.rd, KL_EVENT_READ,
                       jb_keel_wake_event, t)) {
        jb_keel_destroy(&t);
        return JB_TRANSPORT_ERROR;
    }
    t->watching = true;
    t->timer = kl_timer_add(kl_http_server_event_ctx(&t->server), c->tick_ms, jb_keel_tick, t);
    if (t->timer < 0) {
        jb_keel_destroy(&t);
        return JB_TRANSPORT_ERROR;
    }
    *out = t;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_keel_run(jb_transport *t) {
    if (!t || t->running)
        return JB_TRANSPORT_INVALID;
    t->running = true;
    int status = kl_http_server_run(&t->server);
    t->running = false;
    return status || t->failed ? JB_TRANSPORT_ERROR : JB_TRANSPORT_OK;
}

static uint16_t jb_keel_port(const jb_transport *t) {
    return t ? (uint16_t)kl_http_server_bound_port(&t->server) : 0;
}

static int jb_keel_wake(jb_transport *t) {
    if (!t)
        return -1;
    kl_wakeup_signal(&t->wakeup);
    return 0;
}

static jb_transport_status jb_keel_begin(jb_transport *t, jb_transport_id id, unsigned status,
                                         const char *type, const jb_transport_header *headers,
                                         size_t count) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    if (!r)
        return JB_TRANSPORT_CLOSED;
    if (r->begun || status < 200 || status > 599 || !type || count > 16 || (count && !headers))
        return JB_TRANSPORT_INVALID;
    kl_http_response_status(r->response, (int)status);
    if (kl_http_response_header(r->response, "Content-Type", type))
        return JB_TRANSPORT_ERROR;
    for (size_t i = 0; i < count; i++) {
        if (!headers[i].name || !headers[i].value || strlen(headers[i].name) > 128 ||
            strlen(headers[i].value) > 1024 ||
            kl_http_response_header(r->response, headers[i].name, headers[i].value))
            return JB_TRANSPORT_ERROR;
    }
    KlHttpResponseWriteFn writer;
    void *context;
    if (kl_http_response_begin_stream(r->response, (int)status, &writer, &context))
        return JB_TRANSPORT_ERROR;
    r->accepted_wire = kl_http_response_stream_pending(r->response);
    r->begun = true;
    return JB_TRANSPORT_OK;
}

static jb_transport_status jb_keel_write(jb_transport *t, jb_transport_id id, const void *data,
                                         size_t bytes) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    if (!r)
        return JB_TRANSPORT_CLOSED;
    if (!r->begun || r->finishing || (!data && bytes))
        return JB_TRANSPORT_INVALID;
    KlHttpStreamStatus status = kl_http_response_stream_try_write(r->response, data, bytes);
    if (status == KL_HTTP_STREAM_ACCEPTED) {
        if (bytes && !r->response->head_request) {
            size_t digits = 1, size = bytes;
            while (size >= 16) {
                digits++;
                size >>= 4;
            }
            r->accepted_wire += bytes + digits + 4; /* HTTP/1.1 chunk size + CRLFs */
        }
        return JB_TRANSPORT_OK;
    }
    if (status == KL_HTTP_STREAM_WOULD_BLOCK) {
        if (kl_http_response_stream_on_writable(r->response, jb_keel_writable, r))
            return JB_TRANSPORT_ERROR;
        return JB_TRANSPORT_BLOCKED;
    }
    if (status == KL_HTTP_STREAM_TOO_LARGE)
        return JB_TRANSPORT_LIMIT;
    return status == KL_HTTP_STREAM_CLOSED ? JB_TRANSPORT_CLOSED : JB_TRANSPORT_ERROR;
}

static jb_transport_status jb_keel_finish(jb_transport *t, jb_transport_id id) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    if (!r)
        return JB_TRANSPORT_CLOSED;
    if (!r->begun)
        return JB_TRANSPORT_INVALID;
    r->finishing = true;
    return JB_TRANSPORT_OK;
}

static uint64_t jb_keel_progress_bytes(jb_transport *t, jb_transport_id id) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    if (!r || !r->begun)
        return 0;
    size_t pending = kl_http_response_stream_pending(r->response);
    return r->accepted_wire >= pending ? r->accepted_wire - pending : 0;
}

static size_t jb_keel_pending(jb_transport *t, jb_transport_id id) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    return r && r->begun ? kl_http_response_stream_pending(r->response) : 0;
}

static jb_transport_status jb_keel_abort(jb_transport *t, jb_transport_id id) {
    jb_keel_response *r = jb_keel_lookup(t, id);
    if (!r)
        return JB_TRANSPORT_CLOSED;
    kl_async_cancel(&t->server, &r->operation);
    return JB_TRANSPORT_OK;
}

static void jb_keel_stop(jb_transport *t) {
    if (t) {
        t->stopped = true;
        kl_http_server_stop(&t->server);
    }
}

const jb_transport_api_v1 *jb_transport_keel_api(void) {
    static const jb_transport_api_v1 api = {.struct_size = sizeof api,
                                            .major = 1,
                                            .minor = 0,
                                            .backend = "artalis.keel",
                                            .version = "3.6.0",
                                            .create = jb_keel_create,
                                            .run = jb_keel_run,
                                            .port = jb_keel_port,
                                            .wake = jb_keel_wake,
                                            .begin = jb_keel_begin,
                                            .write = jb_keel_write,
                                            .finish = jb_keel_finish,
                                            .progress = jb_keel_progress_bytes,
                                            .pending = jb_keel_pending,
                                            .abort_response = jb_keel_abort,
                                            .stop = jb_keel_stop,
                                            .destroy = jb_keel_destroy};
    return &api;
}
