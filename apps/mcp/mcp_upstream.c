/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* A tools/call's life against jb-serve: POST, then answer, retry or fail.
 * Retries follow docs/serving-operations.md#overload-and-retries: 529, 503
 * and transport failures, waiting at least Retry-After with full-jitter
 * backoff, only while the call's deadline allows; never a 4xx or 504, and
 * never another model or endpoint. Cancelling closes the connection, which
 * cancels the decision in jb-serve. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "mcp.h"

#define RESPONSE_BYTES ((size_t)4 << 20)
#define MESSAGE_BYTES 1024

static const char *const route_paths[] = {"/v1/decisions", "/v1/systemone"};

static void attempt(McpServer *s, McpCall *c);

static void call_finish(McpServer *s, McpCall *c) {
    if (c->client) {
        kl_http_client_cancel(c->client);
        kl_http_client_free(c->client);
        c->client = NULL;
    }
    if (c->deadline_timer >= 0)
        kl_timer_cancel(&s->loop, c->deadline_timer);
    if (c->retry_timer >= 0)
        kl_timer_cancel(&s->loop, c->retry_timer);
    if (c->prev)
        c->prev->next = c->next;
    else
        s->calls = c->next;
    if (c->next)
        c->next->prev = c->prev;
    s->inflight--;
    s->config.endpoints[s->config.models[c->model].endpoint].active--;
    free(c->id);
    free(c->body);
    free(c);
}

void mcp_call_cancel(McpServer *s, McpCall *c) {
    call_finish(s, c);
}

static void fail(McpServer *s, McpCall *c, const char *code, const char *message) {
    mcp_send_tool_error(s, c->id, c->id_size, code, message);
    call_finish(s, c);
}

static void on_deadline(void *user_data) {
    McpCall *c = user_data;
    c->deadline_timer = -1;
    char message[256];
    if (c->retry_timer >= 0 && c->retry_code) {
        /* Waiting to retry: report what the call was retrying. */
        snprintf(message, sizeof message, "%s after %d attempt%s; the deadline passed",
                 c->retry_what, c->attempts, c->attempts == 1 ? "" : "s");
        fail(c->server, c, c->retry_code, message);
        return;
    }
    snprintf(message, sizeof message, "no answer within the call's timeout_ms (%d attempt%s)",
             c->attempts, c->attempts == 1 ? "" : "s");
    fail(c->server, c, "timeout", message);
}

static void on_retry(void *user_data) {
    McpCall *c = user_data;
    c->retry_timer = -1;
    attempt(c->server, c);
}

static uint64_t next_random(McpServer *s) {
    /* xorshift64*: jitter only, not security. */
    s->random ^= s->random >> 12;
    s->random ^= s->random << 25;
    s->random ^= s->random >> 27;
    return s->random * 2685821657736338717ull;
}

/* Wait before the next attempt, or fail with code when the deadline cannot
 * cover it. retry_after_ms is the server's floor (0 when it gave none). */
static void retry_or_fail(McpServer *s, McpCall *c, const char *code, const char *what,
                          uint64_t retry_after_ms) {
    uint64_t cap = 500ull << (c->attempts < 7 ? c->attempts - 1 : 6);
    if (cap > 30000)
        cap = 30000;
    uint64_t wait = next_random(s) % (cap + 1);
    uint64_t floor = retry_after_ms ? retry_after_ms : 250;
    if (wait < floor)
        wait = floor;
    uint64_t now = mcp_now_ms();
    if (now + wait >= c->deadline_ms) {
        char message[256];
        snprintf(message, sizeof message,
                 "%s after %d attempt%s; the deadline leaves no time to retry", what, c->attempts,
                 c->attempts == 1 ? "" : "s");
        fail(s, c, code, message);
        return;
    }
    c->retry_code = code;
    c->retry_what = what;
    c->retry_timer = kl_timer_add(&s->loop, wait, on_retry, c);
    if (c->retry_timer < 0)
        fail(s, c, code, what);
}

static const char *header(const KlHttpClientResponse *r, const char *name) {
    for (int i = 0; i < r->num_headers; i++)
        if (r->headers[i].name && !strcasecmp(r->headers[i].name, name))
            return r->headers[i].value;
    return NULL;
}

static uint64_t retry_after(const KlHttpClientResponse *r) {
    const char *v = header(r, "Retry-After");
    if (!v || !*v || strlen(v) > 4 || strspn(v, "0123456789") != strlen(v))
        return 0;
    return (uint64_t)atoi(v) * 1000;
}

/* Drop a character that snprintf cut in half at the end of s: the message
 * goes to the client as JSON, which needs whole UTF-8 characters. */
static void utf8_tail(char *s) {
    size_t n = strlen(s), k = n;
    while (k && ((unsigned char)s[k - 1] & 0xc0) == 0x80 && n - k < 3)
        k--;
    if (k && (unsigned char)s[k - 1] >= 0xc0) {
        unsigned char lead = (unsigned char)s[k - 1];
        size_t want = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : 2;
        if (n - (k - 1) < want)
            s[k - 1] = 0;
    }
}

/* Copy text into a message, ending on a UTF-8 boundary if it is cut. */
static void clip(char *out, size_t size, const char *text) {
    size_t n = strlen(text);
    if (n >= size) {
        n = size - 1;
        while (n && ((unsigned char)text[n] & 0xc0) == 0x80)
            n--;
    }
    memcpy(out, text, n);
    out[n] = 0;
}

/* The server's own words for a 400 or 422, in either route's error shape,
 * without the request text a 422 echoes back. */
static void rejection(const McpDoc *doc, char *out, size_t size) {
    char text[MESSAGE_BYTES];
    int error = mcp_json_get(doc, 0, "error"), detail = mcp_json_get(doc, 0, "detail");
    int message = -1;
    if (error >= 0)
        message = mcp_json_get(doc, error, "message");
    else if (mcp_json_type(doc, detail) == MCP_JSON_STRING)
        message = detail;
    else if (mcp_json_type(doc, detail) == MCP_JSON_OBJECT)
        message = mcp_json_get(doc, detail, "message");
    if (message >= 0 && !mcp_json_string(doc, message, text, sizeof text)) {
        int param = error >= 0 ? mcp_json_get(doc, error, "param") : -1;
        char where[256];
        if (mcp_json_type(doc, param) == MCP_JSON_STRING &&
            !mcp_json_string(doc, param, where, sizeof where))
            snprintf(out, size, "%s (at %s)", text, where);
        else
            clip(out, size, text);
        utf8_tail(out);
        return;
    }
    if (mcp_json_type(doc, detail) == MCP_JSON_ARRAY && mcp_json_size(doc, detail) > 0) {
        int first = mcp_json_child(doc, detail);
        int msg = mcp_json_get(doc, first, "msg"), loc = mcp_json_get(doc, first, "loc");
        if (mcp_json_string(doc, msg, text, sizeof text))
            snprintf(text, sizeof text, "invalid request");
        char where[256] = "";
        size_t used = 0;
        int remaining = mcp_json_size(doc, loc);
        for (int i = mcp_json_child(doc, loc); remaining-- > 0; i = mcp_json_skip(doc, i)) {
            char part[64];
            size_t n;
            if (mcp_json_type(doc, i) == MCP_JSON_STRING) {
                if (mcp_json_string(doc, i, part, sizeof part) || !strcmp(part, "body"))
                    continue;
            } else if (mcp_json_type(doc, i) == MCP_JSON_NUMBER) {
                const char *raw = mcp_json_raw(doc, i, &n);
                if (n >= sizeof part)
                    continue;
                memcpy(part, raw, n);
                part[n] = 0;
            } else
                continue;
            int w = snprintf(where + used, sizeof where - used, "%s%s", used ? "." : "", part);
            if (w < 0 || (size_t)w >= sizeof where - used)
                break;
            used += (size_t)w;
        }
        utf8_tail(where);
        int more = mcp_json_size(doc, detail) - 1;
        char tail[48] = "";
        if (more > 0)
            snprintf(tail, sizeof tail, " (and %d more)", more);
        if (*where)
            snprintf(out, size, "%s: %s%s", text, where, tail);
        else
            snprintf(out, size, "%s%s", text, tail);
        utf8_tail(out);
        return;
    }
    snprintf(out, size, "jb-serve refused the request");
}

static int printable(const char *v) {
    if (!v || !*v || strlen(v) > 128)
        return 0;
    for (const char *p = v; *p; p++)
        if ((unsigned char)*p < 0x21 || (unsigned char)*p > 0x7e)
            return 0;
    return 1;
}

static void answer(McpServer *s, McpCall *c, const KlHttpClientResponse *r) {
    McpDoc doc;
    char error[256];
    if (!r->body || mcp_json_parse(&doc, r->body, r->body_len, 64, error, sizeof error)) {
        fail(s, c, "protocol", "jb-serve answered 200 without valid JSON");
        return;
    }
    int answers = mcp_json_get(&doc, 0, "answers");
    int type = mcp_json_type(&doc, answers);
    if (type != (c->route == MCP_ROUTE_DECISIONS ? MCP_JSON_ARRAY : MCP_JSON_OBJECT)) {
        mcp_json_free(&doc);
        fail(s, c, "protocol", "jb-serve answered 200 without answers");
        return;
    }
    McpBuf b = {0};
    size_t n;
    const char *raw;
    mcp_buf_text(&b, "{\"model\":");
    mcp_buf_cstring(&b, s->config.models[c->model].alias);
    int served = mcp_json_get(&doc, 0, "model");
    if (mcp_json_type(&doc, served) == MCP_JSON_STRING) {
        mcp_buf_text(&b, ",\"served_model\":");
        raw = mcp_json_raw(&doc, served, &n);
        mcp_buf_raw(&b, raw, n);
    }
    mcp_buf_text(&b, ",\"answers\":");
    raw = mcp_json_raw(&doc, answers, &n);
    mcp_buf_raw(&b, raw, n);
    int usage = mcp_json_get(&doc, 0, "usage");
    if (mcp_json_type(&doc, usage) == MCP_JSON_OBJECT) {
        mcp_buf_text(&b, ",\"usage\":");
        raw = mcp_json_raw(&doc, usage, &n);
        mcp_buf_raw(&b, raw, n);
    }
    mcp_buf_text(&b, ",\"elapsed_ms\":");
    mcp_buf_int(&b, (int64_t)(mcp_now_ms() - c->started_ms));
    mcp_buf_text(&b, ",\"attempts\":");
    mcp_buf_int(&b, c->attempts);
    const char *request_id = header(r, "X-Request-ID");
    if (printable(request_id)) {
        mcp_buf_text(&b, ",\"request_id\":");
        mcp_buf_cstring(&b, request_id);
    }
    mcp_buf_text(&b, "}");
    mcp_json_free(&doc);
    if (b.failed)
        fail(s, c, "protocol", "the answer is too large to return");
    else {
        mcp_send_tool_result(s, c->id, c->id_size, &b, 0);
        call_finish(s, c);
    }
    mcp_buf_free(&b);
}

static void on_done(KlHttpClient *client, void *user_data) {
    McpCall *c = user_data;
    McpServer *s = c->server;
    char message[MESSAGE_BYTES];
    if (kl_http_client_error(client)) {
        KlError e = kl_http_client_last_error(client);
        kl_http_client_free(client);
        c->client = NULL;
        if (e == KL_ERR_TIMEOUT)
            fail(s, c, "timeout", "no answer within the call's timeout_ms");
        else if (e == KL_ERR_TOO_LARGE || e == KL_ERR_PARSE)
            fail(s, c, "protocol", "jb-serve sent an invalid or oversized HTTP response");
        else
            retry_or_fail(s, c, "unavailable", "cannot reach jb-serve", 0);
        return;
    }
    const KlHttpClientResponse *r = kl_http_client_response(client);
    int status = r ? r->status : 0;
    if (status == 200) {
        answer(s, c, r);
        return;
    }
    uint64_t after = r ? retry_after(r) : 0;
    McpDoc doc;
    char error[64];
    int parsed = r && r->body && status != 529 && status != 503 &&
                 !mcp_json_parse(&doc, r->body, r->body_len, 64, error, sizeof error);
    if (status == 400 || status == 422) {
        if (parsed)
            rejection(&doc, message, sizeof message);
        else
            snprintf(message, sizeof message, "jb-serve refused the request (HTTP %d)", status);
    }
    if (parsed)
        mcp_json_free(&doc);
    kl_http_client_free(client);
    c->client = NULL;
    switch (status) {
    case 400:
    case 422:
        fail(s, c, "rejected", message);
        break;
    case 413:
        fail(s, c, "rejected", "the request is larger than jb-serve accepts");
        break;
    case 401:
    case 403:
        fail(s, c, "unauthorized", "jb-serve refused the configured key for this endpoint");
        break;
    case 529:
        retry_or_fail(s, c, "busy", "jb-serve is at capacity (HTTP 529)", after);
        break;
    case 503:
        retry_or_fail(s, c, "unavailable", "jb-serve is unavailable or draining (HTTP 503)", after);
        break;
    case 504:
        fail(s, c, "timeout", "jb-serve passed its own deadline (HTTP 504)");
        break;
    default:
        snprintf(message, sizeof message, "unexpected HTTP status %d from jb-serve", status);
        fail(s, c, "protocol", message);
    }
}

static void attempt(McpServer *s, McpCall *c) {
    const McpModel *m = &s->config.models[c->model];
    const McpEndpoint *e = &s->config.endpoints[m->endpoint];
    uint64_t now = mcp_now_ms();
    if (now >= c->deadline_ms) {
        /* A retry timer that fires just after the deadline: the reason is
         * what made the call retry, not a slow answer. */
        if (c->retry_code) {
            char message[256];
            snprintf(message, sizeof message, "%s after %d attempt%s; the deadline passed",
                     c->retry_what, c->attempts, c->attempts == 1 ? "" : "s");
            fail(s, c, c->retry_code, message);
        } else
            fail(s, c, "timeout", "no answer within the call's timeout_ms");
        return;
    }
    c->attempts++;
    char url[96];
    snprintf(url, sizeof url, "%s%s", e->origin, route_paths[c->route]);
    KlHttpClientHeader headers[3] = {{"Content-Type", "application/json"},
                                     {"Accept", "application/json"},
                                     {"Authorization", e->authorization}};
    /* Keel's own deadline is a backstop; the call's timer answers first. */
    KlHttpClientConfig cfg = {0};
    cfg.timeout_ms = (int)(c->deadline_ms - now) + 1000;
    cfg.max_response_size = RESPONSE_BYTES;
    c->client = kl_http_client_start(&s->loop, &s->alloc, &cfg, "POST", url, headers,
                                     e->authorization ? 3 : 2, c->body, c->body_size, on_done, c);
    if (!c->client)
        retry_or_fail(s, c, "unavailable", "cannot start a request to jb-serve", 0);
}

void mcp_call_start(McpServer *s, McpCall *c) {
    c->retry_timer = -1;
    c->deadline_timer = kl_timer_add(&s->loop, c->deadline_ms - c->started_ms, on_deadline, c);
    if (c->deadline_timer < 0) {
        fail(s, c, "unavailable", "cannot schedule the call's deadline");
        return;
    }
    attempt(s, c);
}
