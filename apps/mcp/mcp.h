/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_MCP_H
#define JB_MCP_H

/* jb-mcp: one thread, one Keel event loop. It reads MCP JSON-RPC lines from
 * stdin and forwards decision tool calls to a configured loopback jb-serve. */
#include <keel/keel.h>

#include "mcp_config.h"
#include "mcp_json.h"

enum { MCP_ROUTE_DECISIONS, MCP_ROUTE_SYSTEMONE };

typedef struct McpServer McpServer;

/* One tools/call in flight: admitted, then waiting on HTTP or a retry timer,
 * until it answers, fails, is cancelled or the deadline passes. */
typedef struct McpCall {
    McpServer *server;
    struct McpCall *prev, *next;
    char *id; /* the request's JSON-RPC id, exactly as sent */
    size_t id_size;
    int route, model, attempts;
    char *body;
    size_t body_size;
    uint64_t started_ms, deadline_ms;
    KlHttpClient *client;
    int64_t deadline_timer, retry_timer;
    /* Why the last retry was scheduled, reported if the deadline then passes. */
    const char *retry_code, *retry_what;
} McpCall;

struct McpServer {
    McpConfig config;
    KlAllocator alloc;
    KlEventCtx loop;
    McpCall *calls;
    int inflight, initialized, input_closed, write_failed;
    uint64_t random;
};

uint64_t mcp_now_ms(void);
/* Write one JSON-RPC message and its newline to stdout. */
void mcp_send(McpServer *server, const McpBuf *message);
/* A tools/call result: structured is the answer, or with is_error the
 * {"code","message"} object. */
void mcp_send_tool_result(McpServer *server, const char *id, size_t id_size,
                          const McpBuf *structured, int is_error);
void mcp_send_tool_error(McpServer *server, const char *id, size_t id_size, const char *code,
                         const char *message);

/* mcp_upstream.c: start a call's first attempt, or end it with no reply. */
void mcp_call_start(McpServer *server, McpCall *call);
void mcp_call_cancel(McpServer *server, McpCall *call);

#endif
