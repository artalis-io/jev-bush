/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* jb-mcp: an MCP server over stdio for a loopback jb-serve. See
 * docs/design/mcp-adapter.md. stdout carries only JSON-RPC messages, one per
 * line; stderr gets a line at start, stop and on a configuration error, and
 * never request text, answers or keys. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "mcp.h"

#ifndef JB_MCP_VERSION
#define JB_MCP_VERSION "unknown"
#endif

#define READ_BYTES 65536
#define MAX_DEPTH 64

static const char *const protocol_versions[] = {"2025-11-25", "2025-06-18", "2025-03-26"};

enum {
    RPC_PARSE = -32700,
    RPC_INVALID = -32600,
    RPC_METHOD = -32601,
    RPC_PARAMS = -32602,
    RPC_INTERNAL = -32603,
    RPC_NOT_INITIALIZED = -32002
};

typedef struct {
    char *data;
    size_t size, capacity, limit;
    size_t scanned; /* bytes already searched for a newline */
    int discarding;
} Input;

typedef struct {
    McpServer server;
    Input input;
} State;

uint64_t mcp_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000u + (uint64_t)t.tv_nsec / 1000000u;
}

static int write_all(const char *data, size_t size) {
    while (size) {
        ssize_t w = write(STDOUT_FILENO, data, size);
        if (w < 0 && errno == EINTR)
            continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            /* A non-blocking stdout: wait until the client reads. */
            struct pollfd p = {STDOUT_FILENO, POLLOUT, 0};
            if (poll(&p, 1, -1) < 0 && errno != EINTR)
                return -1;
            continue;
        }
        if (w <= 0)
            return -1;
        data += w;
        size -= (size_t)w;
    }
    return 0;
}

void mcp_send(McpServer *s, const McpBuf *message) {
    if (s->write_failed || message->failed)
        return;
    if (write_all(message->data, message->size) || write_all("\n", 1))
        s->write_failed = 1;
}

static void begin_reply(McpBuf *b, const char *id, size_t id_size) {
    mcp_buf_text(b, "{\"jsonrpc\":\"2.0\",\"id\":");
    if (id)
        mcp_buf_raw(b, id, id_size);
    else
        mcp_buf_text(b, "null");
}

static void send_error(McpServer *s, const char *id, size_t id_size, int code,
                       const char *message) {
    McpBuf b = {0};
    begin_reply(&b, id, id_size);
    mcp_buf_text(&b, ",\"error\":{\"code\":");
    mcp_buf_int(&b, code);
    mcp_buf_text(&b, ",\"message\":");
    mcp_buf_cstring(&b, message);
    mcp_buf_text(&b, "}}");
    mcp_send(s, &b);
    mcp_buf_free(&b);
}

static void send_result(McpServer *s, const char *id, size_t id_size, const McpBuf *result) {
    if (result->failed) {
        send_error(s, id, id_size, RPC_INTERNAL, "out of memory");
        return;
    }
    McpBuf b = {0};
    begin_reply(&b, id, id_size);
    mcp_buf_text(&b, ",\"result\":");
    mcp_buf_raw(&b, result->data, result->size);
    mcp_buf_text(&b, "}");
    if (b.failed)
        send_error(s, id, id_size, RPC_INTERNAL, "out of memory");
    else
        mcp_send(s, &b);
    mcp_buf_free(&b);
}

void mcp_send_tool_result(McpServer *s, const char *id, size_t id_size, const McpBuf *structured,
                          int is_error) {
    McpBuf b = {0};
    mcp_buf_text(&b, "{\"content\":[{\"type\":\"text\",\"text\":");
    mcp_buf_string(&b, structured->data, structured->size);
    mcp_buf_text(&b, "}],\"structuredContent\":");
    mcp_buf_raw(&b, structured->data, structured->size);
    mcp_buf_text(&b, is_error ? ",\"isError\":true}" : ",\"isError\":false}");
    send_result(s, id, id_size, &b);
    mcp_buf_free(&b);
}

void mcp_send_tool_error(McpServer *s, const char *id, size_t id_size, const char *code,
                         const char *message) {
    McpBuf b = {0};
    mcp_buf_text(&b, "{\"code\":");
    mcp_buf_cstring(&b, code);
    mcp_buf_text(&b, ",\"message\":");
    mcp_buf_cstring(&b, message);
    mcp_buf_text(&b, "}");
    mcp_send_tool_result(s, id, id_size, &b, 1);
    mcp_buf_free(&b);
}

/* ── Tool definitions ──────────────────────────────────────────────── */

static void schema_common(McpBuf *b, const McpConfig *c) {
    mcp_buf_text(b, ",\"model\":{\"type\":\"string\",\"description\":\"A model alias from "
                    "list_jev_bush_models. Omit for the default.\"},"
                    "\"samples\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":");
    mcp_buf_int(b, c->max_samples);
    mcp_buf_text(b, ",\"description\":\"Noise-averaged reads. 1 (the default) is exact and "
                    "fastest.\"},\"timeout_ms\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":");
    mcp_buf_int(b, c->max_timeout_ms);
    mcp_buf_text(b, ",\"description\":\"Time for the whole call, retries included. Default ");
    mcp_buf_int(b, c->max_timeout_ms);
    mcp_buf_text(b, ".\"}}}");
}

static void tool_decide(McpBuf *b, const McpConfig *c) {
    mcp_buf_text(
        b,
        "{\"name\":\"decide_with_jev_bush\",\"title\":\"Decide with Jev Bush\","
        "\"description\":\"Ask Jev Bush structured questions about a text and get calibrated "
        "answers: a probability for each predicate, and a distribution and confidence for each "
        "choice or score. Strict answers are reproducible: the same request gives the same "
        "answer. Use it to classify, route, triage or score text against a fixed rubric. The "
        "text and questions go to the configured jb-serve; nothing is generated.\","
        "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,"
        "\"required\":[\"input\",\"questions\"],\"properties\":{"
        "\"input\":{\"type\":\"string\",\"description\":\"The text to read, for example a ticket, "
        "log excerpt or review comment.\"},"
        "\"questions\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":");
    mcp_buf_int(b, c->max_questions);
    mcp_buf_text(
        b,
        ",\"description\":\"Questions about input, answered in this order.\",\"items\":{"
        "\"type\":\"object\",\"required\":[\"type\",\"instructions\"],\"properties\":{"
        "\"name\":{\"type\":\"string\",\"description\":\"A key returned with the answer.\"},"
        "\"type\":{\"type\":\"string\",\"enum\":[\"predicate\",\"choice\",\"score\"],"
        "\"description\":\"predicate: true or false. choice: one of choices. score: one of "
        "levels, ordered.\"},"
        "\"instructions\":{\"type\":\"string\",\"description\":\"The statement to judge or the "
        "question to answer.\"},"
        "\"choices\":{\"type\":\"array\",\"description\":\"For choice: the candidates, values "
        "unique.\",\"items\":{\"type\":\"object\",\"required\":[\"value\",\"description\"],"
        "\"properties\":{\"value\":{\"type\":[\"string\",\"boolean\"]},"
        "\"description\":{\"type\":\"string\"}}}},"
        "\"levels\":{\"type\":\"array\",\"description\":\"For score: the levels, lowest first.\","
        "\"items\":{\"type\":\"object\",\"required\":[\"label\",\"description\"],\"properties\":{"
        "\"label\":{\"type\":\"string\"},\"description\":{\"type\":\"string\"}}}}}}}");
    schema_common(b, c);
    mcp_buf_text(b, ",\"annotations\":{\"readOnlyHint\":true,\"destructiveHint\":false,"
                    "\"idempotentHint\":true,\"openWorldHint\":false}}");
}

static void tool_system_one(McpBuf *b, const McpConfig *c) {
    mcp_buf_text(
        b, "{\"name\":\"system_one_with_jev_bush\",\"title\":\"Jev Bush System One request\","
           "\"description\":\"Send an OpenJev System One request (state and a questions object "
           "of noul, choice and score questions with criteria) to Jev Bush and get its answers. "
           "Prefer decide_with_jev_bush unless you already hold System One requests.\","
           "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,"
           "\"required\":[\"state\",\"questions\"],\"properties\":{"
           "\"state\":{\"type\":\"string\",\"description\":\"The text to read.\"},"
           "\"questions\":{\"type\":\"object\",\"minProperties\":1,\"maxProperties\":");
    mcp_buf_int(b, c->max_questions);
    mcp_buf_text(b,
                 ",\"description\":\"Questions keyed by name.\",\"additionalProperties\":{"
                 "\"type\":\"object\",\"required\":[\"type\",\"instructions\"],\"properties\":{"
                 "\"type\":{\"type\":\"string\",\"enum\":[\"noul\",\"choice\",\"score\"]},"
                 "\"instructions\":{\"type\":\"string\"},"
                 "\"criteria\":{\"type\":[\"object\",\"array\"],\"description\":\"noul: optional "
                 "{true, false}. choice: {value: description}. score: descriptions, lowest "
                 "first.\"}}}}");
    schema_common(b, c);
    mcp_buf_text(b, ",\"annotations\":{\"readOnlyHint\":true,\"destructiveHint\":false,"
                    "\"idempotentHint\":true,\"openWorldHint\":false}}");
}

static void tool_list(McpBuf *b) {
    mcp_buf_text(b, "{\"name\":\"list_jev_bush_models\",\"title\":\"List Jev Bush models\","
                    "\"description\":\"List the model aliases decide_with_jev_bush and "
                    "system_one_with_jev_bush accept, and the default. Does not contact the "
                    "server.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{},"
                    "\"additionalProperties\":false},\"annotations\":{\"readOnlyHint\":true,"
                    "\"destructiveHint\":false,\"idempotentHint\":true,\"openWorldHint\":false}}");
}

/* ── Requests ──────────────────────────────────────────────────────── */

static void handle_initialize(McpServer *s, const McpDoc *doc, int params, const char *id,
                              size_t id_size) {
    const char *version = protocol_versions[0];
    int requested = mcp_json_get(doc, params, "protocolVersion");
    for (size_t i = 0; i < sizeof protocol_versions / sizeof *protocol_versions; i++) {
        size_t n;
        const char *raw = mcp_json_raw(doc, requested, &n);
        if (mcp_json_type(doc, requested) == MCP_JSON_STRING &&
            n == strlen(protocol_versions[i]) + 2 && !memcmp(raw + 1, protocol_versions[i], n - 2))
            version = protocol_versions[i];
    }
    McpBuf b = {0};
    mcp_buf_text(&b, "{\"protocolVersion\":");
    mcp_buf_cstring(&b, version);
    mcp_buf_text(&b, ",\"capabilities\":{\"tools\":{\"listChanged\":false}},"
                     "\"serverInfo\":{\"name\":\"jb-mcp\",\"title\":\"Jev Bush\",\"version\":");
    mcp_buf_cstring(&b, JB_MCP_VERSION);
    mcp_buf_text(&b, "},\"instructions\":\"Jev Bush answers structured questions about text "
                     "with calibrated probabilities. Use decide_with_jev_bush; "
                     "list_jev_bush_models shows the model aliases.\"}");
    send_result(s, id, id_size, &b);
    mcp_buf_free(&b);
    s->initialized = 1;
}

static void handle_list_models(McpServer *s, const char *id, size_t id_size) {
    const McpConfig *c = &s->config;
    McpBuf b = {0};
    mcp_buf_text(&b, "{\"default_model\":");
    mcp_buf_cstring(&b, c->models[c->default_model].alias);
    mcp_buf_text(&b, ",\"models\":[");
    for (int i = 0; i < c->model_count; i++) {
        mcp_buf_text(&b, i ? ",{\"model\":" : "{\"model\":");
        mcp_buf_cstring(&b, c->models[i].alias);
        mcp_buf_text(&b, ",\"description\":");
        mcp_buf_cstring(&b, c->models[i].description);
        mcp_buf_text(&b, "}");
    }
    mcp_buf_text(&b, "]}");
    mcp_send_tool_result(s, id, id_size, &b, 0);
    mcp_buf_free(&b);
}

/* 1 if an argument is not one of names. */
static int unknown_argument(const McpDoc *doc, int args, const char *const *names) {
    int remaining = mcp_json_size(doc, args);
    for (int key = args + 1; remaining-- > 0; key = mcp_json_skip(doc, key + 1)) {
        int known = 0;
        for (const char *const *n = names; *n && !known; n++)
            known = mcp_json_key_is(doc, key, *n);
        if (!known)
            return 1;
    }
    return 0;
}

static void handle_decision(McpServer *s, const McpDoc *doc, int args, int route, const char *id,
                            size_t id_size) {
    static const char *const decide_names[] = {"input",   "questions",  "model",
                                               "samples", "timeout_ms", NULL};
    static const char *const system_one_names[] = {"state",   "questions",  "model",
                                                   "samples", "timeout_ms", NULL};
    const McpConfig *c = &s->config;
    const char *text_name = route == MCP_ROUTE_DECISIONS ? "input" : "state";
    char message[256];
#define INVALID(...)                                                                               \
    do {                                                                                           \
        snprintf(message, sizeof message, __VA_ARGS__);                                            \
        mcp_send_tool_error(s, id, id_size, "invalid_arguments", message);                         \
        return;                                                                                    \
    } while (0)
    if (args < 0 || mcp_json_type(doc, args) != MCP_JSON_OBJECT)
        INVALID("arguments must be an object");
    if (unknown_argument(doc, args, route == MCP_ROUTE_DECISIONS ? decide_names : system_one_names))
        INVALID("unknown argument; this tool takes %s, questions, model, samples and timeout_ms",
                text_name);
    int text = mcp_json_get(doc, args, text_name), questions = mcp_json_get(doc, args, "questions");
    if (mcp_json_type(doc, text) != MCP_JSON_STRING)
        INVALID("%s must be a string", text_name);
    int want = route == MCP_ROUTE_DECISIONS ? MCP_JSON_ARRAY : MCP_JSON_OBJECT;
    int count = mcp_json_size(doc, questions);
    if (mcp_json_type(doc, questions) != want || count < 1 || count > c->max_questions)
        INVALID("questions must be %s of 1 to %lld questions",
                want == MCP_JSON_ARRAY ? "an array" : "an object", (long long)c->max_questions);
    int item = mcp_json_child(doc, questions);
    for (int k = 0; k < count; k++) {
        if (want == MCP_JSON_OBJECT)
            item++; /* the value after the name */
        if (mcp_json_type(doc, item) != MCP_JSON_OBJECT)
            INVALID("each question must be an object");
        item = mcp_json_skip(doc, item);
    }
    int model = c->default_model;
    int m = mcp_json_get(doc, args, "model");
    if (m >= 0) {
        char alias[MCP_NAME_BYTES + 1];
        if (mcp_json_type(doc, m) != MCP_JSON_STRING)
            INVALID("model must be a string");
        if (mcp_json_string(doc, m, alias, sizeof alias) ||
            (model = mcp_config_model(c, alias)) < 0) {
            mcp_send_tool_error(s, id, id_size, "unknown_model",
                                "no such model alias; list_jev_bush_models lists them");
            return;
        }
    }
    int64_t samples = 0, timeout = c->max_timeout_ms;
    int v = mcp_json_get(doc, args, "samples");
    if (v >= 0 && mcp_json_integer(doc, v, 1, c->max_samples, &samples))
        INVALID("samples must be an integer from 1 to %lld", (long long)c->max_samples);
    v = mcp_json_get(doc, args, "timeout_ms");
    if (v >= 0 && mcp_json_integer(doc, v, 1, c->max_timeout_ms, &timeout))
        INVALID("timeout_ms must be an integer from 1 to %lld", (long long)c->max_timeout_ms);
    for (const McpCall *other = s->calls; other; other = other->next)
        if (other->id_size == id_size && !memcmp(other->id, id, id_size)) {
            send_error(s, id, id_size, RPC_INVALID, "Request id already in use");
            return;
        }
    const McpEndpoint *e = &c->endpoints[c->models[model].endpoint];
    if (s->inflight >= c->max_inflight || e->active >= e->concurrency) {
        mcp_send_tool_error(s, id, id_size, "busy",
                            "jb-mcp already has its limit of calls in flight; retry when one ends");
        return;
    }
    McpBuf body = {0};
    size_t n;
    const char *raw;
    mcp_buf_text(&body, "{\"model\":");
    mcp_buf_cstring(&body, c->models[model].upstream_model);
    mcp_buf_text(&body, route == MCP_ROUTE_DECISIONS ? ",\"input\":" : ",\"state\":");
    raw = mcp_json_raw(doc, text, &n);
    mcp_buf_raw(&body, raw, n);
    mcp_buf_text(&body, ",\"questions\":");
    raw = mcp_json_raw(doc, questions, &n);
    mcp_buf_raw(&body, raw, n);
    if (samples) {
        mcp_buf_text(&body, ",\"samples\":");
        mcp_buf_int(&body, samples);
    }
    mcp_buf_text(&body, "}");
    if (body.failed || (int64_t)body.size > c->max_request_bytes) {
        mcp_buf_free(&body);
        INVALID("the request is larger than max_request_bytes (%lld)",
                (long long)c->max_request_bytes);
    }
#undef INVALID
    McpCall *call = calloc(1, sizeof *call);
    char *call_id = malloc(id_size);
    if (!call || !call_id) {
        free(call);
        free(call_id);
        mcp_buf_free(&body);
        send_error(s, id, id_size, RPC_INTERNAL, "out of memory");
        return;
    }
    memcpy(call_id, id, id_size);
    call->server = s;
    call->id = call_id;
    call->id_size = id_size;
    call->route = route;
    call->model = model;
    call->body = body.data;
    call->body_size = body.size;
    call->started_ms = mcp_now_ms();
    call->deadline_ms = call->started_ms + (uint64_t)timeout;
    call->deadline_timer = call->retry_timer = -1;
    call->next = s->calls;
    if (s->calls)
        s->calls->prev = call;
    s->calls = call;
    s->inflight++;
    s->config.endpoints[c->models[model].endpoint].active++;
    mcp_call_start(s, call);
}

static void handle_tools_call(McpServer *s, const McpDoc *doc, int params, const char *id,
                              size_t id_size) {
    int name = mcp_json_get(doc, params, "name"), args = mcp_json_get(doc, params, "arguments");
    if (mcp_json_key_is(doc, name, "decide_with_jev_bush"))
        handle_decision(s, doc, args, MCP_ROUTE_DECISIONS, id, id_size);
    else if (mcp_json_key_is(doc, name, "system_one_with_jev_bush"))
        handle_decision(s, doc, args, MCP_ROUTE_SYSTEMONE, id, id_size);
    else if (mcp_json_key_is(doc, name, "list_jev_bush_models")) {
        if (args >= 0 && (mcp_json_type(doc, args) != MCP_JSON_OBJECT || mcp_json_size(doc, args)))
            mcp_send_tool_error(s, id, id_size, "invalid_arguments",
                                "this tool takes no arguments");
        else
            handle_list_models(s, id, id_size);
    } else
        send_error(s, id, id_size, RPC_PARAMS, "Unknown tool");
}

static void handle_cancelled(McpServer *s, const McpDoc *doc, int params) {
    int request = mcp_json_get(doc, params, "requestId");
    if (request < 0)
        return;
    size_t n;
    const char *raw = mcp_json_raw(doc, request, &n);
    for (McpCall *c = s->calls; c; c = c->next)
        if (c->id_size == n && !memcmp(c->id, raw, n)) {
            mcp_call_cancel(s, c);
            return;
        }
}

static void handle_message(McpServer *s, const char *line, size_t size) {
    McpDoc doc;
    char error[256];
    if (mcp_json_parse(&doc, line, size, MAX_DEPTH, error, sizeof error)) {
        send_error(s, NULL, 0, RPC_PARSE, "Parse error");
        return;
    }
    int type = mcp_json_type(&doc, 0);
    int version = mcp_json_get(&doc, 0, "jsonrpc"), method = mcp_json_get(&doc, 0, "method");
    int id = mcp_json_get(&doc, 0, "id"), params = mcp_json_get(&doc, 0, "params");
    size_t id_size = 0;
    const char *id_raw = NULL;
    if (id >= 0 &&
        (mcp_json_type(&doc, id) == MCP_JSON_STRING || mcp_json_type(&doc, id) == MCP_JSON_NUMBER))
        id_raw = mcp_json_raw(&doc, id, &id_size);
    if (type != MCP_JSON_OBJECT || !mcp_json_key_is(&doc, version, "2.0") ||
        (method >= 0 && mcp_json_type(&doc, method) != MCP_JSON_STRING) || (id >= 0 && !id_raw) ||
        (params >= 0 && mcp_json_type(&doc, params) != MCP_JSON_OBJECT)) {
        if (type == MCP_JSON_ARRAY)
            send_error(s, NULL, 0, RPC_INVALID, "Batches are not supported");
        else
            send_error(s, id_raw, id_size, RPC_INVALID, "Invalid Request");
        mcp_json_free(&doc);
        return;
    }
    if (method < 0) {
        /* A response to a request jb-mcp never sends: ignore it. */
        if (!id_raw)
            send_error(s, NULL, 0, RPC_INVALID, "Invalid Request");
        mcp_json_free(&doc);
        return;
    }
    if (!id_raw) {
        if (mcp_json_key_is(&doc, method, "notifications/cancelled"))
            handle_cancelled(s, &doc, params);
        mcp_json_free(&doc); /* other notifications need nothing */
        return;
    }
    if (mcp_json_key_is(&doc, method, "initialize"))
        handle_initialize(s, &doc, params, id_raw, id_size);
    else if (mcp_json_key_is(&doc, method, "ping")) {
        McpBuf empty = {0};
        mcp_buf_text(&empty, "{}");
        send_result(s, id_raw, id_size, &empty);
        mcp_buf_free(&empty);
    } else if (!s->initialized)
        send_error(s, id_raw, id_size, RPC_NOT_INITIALIZED, "Server not initialized");
    else if (mcp_json_key_is(&doc, method, "tools/list")) {
        McpBuf b = {0};
        mcp_buf_text(&b, "{\"tools\":[");
        tool_decide(&b, &s->config);
        mcp_buf_text(&b, ",");
        tool_system_one(&b, &s->config);
        mcp_buf_text(&b, ",");
        tool_list(&b);
        mcp_buf_text(&b, "]}");
        send_result(s, id_raw, id_size, &b);
        mcp_buf_free(&b);
    } else if (mcp_json_key_is(&doc, method, "tools/call")) {
        if (params < 0)
            send_error(s, id_raw, id_size, RPC_PARAMS, "Invalid params");
        else
            handle_tools_call(s, &doc, params, id_raw, id_size);
    } else
        send_error(s, id_raw, id_size, RPC_METHOD, "Method not found");
    mcp_json_free(&doc);
}

/* ── stdin ─────────────────────────────────────────────────────────── */

static void take_lines(McpServer *s, Input *in) {
    size_t start = 0;
    /* Only new bytes are searched, so a slowly written line costs O(n). */
    for (size_t i = in->scanned; i < in->size && !s->write_failed; i++) {
        if (in->data[i] != '\n')
            continue;
        size_t end = i;
        if (end > start && in->data[end - 1] == '\r')
            end--;
        if (in->discarding)
            in->discarding = 0;
        else if (end - start > in->limit)
            send_error(s, NULL, 0, RPC_INVALID, "Message too large");
        else if (end > start && strspn(in->data + start, " \t\r") < end - start)
            handle_message(s, in->data + start, end - start);
        start = i + 1;
    }
    memmove(in->data, in->data + start, in->size - start);
    in->size -= start;
    in->scanned = in->size;
    if (in->size > in->limit) {
        /* An oversized message: refuse it once and drop it up to its newline. */
        if (!in->discarding)
            send_error(s, NULL, 0, RPC_INVALID, "Message too large");
        in->discarding = 1;
        in->size = in->scanned = 0;
    }
}

static void on_stdin(KlSocketHandle fd, KlEventMask ready, void *user_data) {
    State *state = user_data;
    McpServer *s = &state->server;
    Input *in = &state->input;
    (void)ready;
    if (in->capacity - in->size < READ_BYTES) {
        /* Doubling keeps a long line's growth linear. */
        size_t capacity =
            in->capacity * 2 > in->size + READ_BYTES ? in->capacity * 2 : in->size + READ_BYTES;
        char *data = realloc(in->data, capacity);
        if (!data) {
            send_error(s, NULL, 0, RPC_INTERNAL, "out of memory");
            in->size = in->scanned = 0;
            in->discarding = 1;
            return;
        }
        in->data = data;
        in->capacity = capacity;
    }
    ssize_t n = read((int)fd, in->data + in->size, READ_BYTES);
    if (n < 0 && (errno == EINTR || errno == EAGAIN))
        return;
    if (n <= 0) {
        s->input_closed = 1;
        return;
    }
    in->size += (size_t)n;
    take_lines(s, in);
}

static int usage(const char *program) {
    fprintf(stderr,
            "usage: %s --config FILE        serve MCP over stdin and stdout\n"
            "       %s --check-config --config FILE\n"
            "       %s --version\n",
            program, program, program);
    return 2;
}

int main(int argc, char **argv) {
    const char *config_path = NULL;
    int check_only = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--version") && argc == 2) {
            printf("Jev Bush MCP %s\n", JB_MCP_VERSION);
            return 0;
        } else if (!strcmp(argv[i], "--check-config"))
            check_only = 1;
        else if (!strcmp(argv[i], "--config") && i + 1 < argc)
            config_path = argv[++i];
        else
            return usage(argv[0]);
    }
    if (!config_path)
        return usage(argv[0]);

    State *state = calloc(1, sizeof *state);
    if (!state) {
        fprintf(stderr, "jb-mcp: out of memory\n");
        return 1;
    }
    McpServer *s = &state->server;
    char message[256];
    if (mcp_config_load(&s->config, config_path, message, sizeof message)) {
        fprintf(stderr, "jb-mcp: %s: %s\n", config_path, message);
        free(state);
        return 2;
    }
    if (check_only) {
        printf("{\"check\":\"ok\",\"models\":%d,\"endpoints\":%d}\n", s->config.model_count,
               s->config.endpoint_count);
        mcp_config_free(&s->config);
        free(state);
        return 0;
    }
    state->input.limit = (size_t)s->config.max_request_bytes * 2 + 65536;
    signal(SIGPIPE, SIG_IGN);
    s->random = (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ mcp_now_ms();
    if (!s->random)
        s->random = 1;
    s->alloc = kl_allocator_default();
    int status = 0;
    if (kl_event_ctx_init(&s->loop, &s->alloc)) {
        fprintf(stderr, "jb-mcp: cannot start the event loop\n");
        status = 1;
    } else if (kl_watcher_add(&s->loop, STDIN_FILENO, KL_EVENT_READ, on_stdin, state)) {
        fprintf(stderr, "jb-mcp: cannot watch stdin; run it with stdin a pipe or socket\n");
        status = 1;
    } else {
        fprintf(stderr, "jb-mcp %s: ready, %d model%s\n", JB_MCP_VERSION, s->config.model_count,
                s->config.model_count == 1 ? "" : "s");
        while (!s->input_closed && !s->write_failed)
            if (kl_event_ctx_run(&s->loop, 64, -1) < 0 && errno != EINTR) {
                fprintf(stderr, "jb-mcp: the event loop failed\n");
                status = 1;
                break;
            }
        /* Closing every connection cancels its decision in jb-serve. */
        while (s->calls)
            mcp_call_cancel(s, s->calls);
        kl_watcher_del(&s->loop, STDIN_FILENO);
        if (s->write_failed && !status)
            status = 1;
        fprintf(stderr, "jb-mcp: %s; stopping\n",
                s->write_failed ? "stdout closed"
                : status        ? "error"
                                : "stdin closed");
    }
    kl_event_ctx_free(&s->loop);
    free(state->input.data);
    mcp_config_free(&s->config);
    free(state);
    return status;
}
