/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_MCP_CONFIG_H
#define JB_MCP_CONFIG_H

#include <stddef.h>
#include <stdint.h>

#define MCP_NAME_BYTES 64

/* An operator-configured jb-serve. Only plain HTTP to a literal loopback IP
 * is accepted, so a tool call can never send text or a key off the host. */
typedef struct {
    char name[MCP_NAME_BYTES + 1];
    char origin[64];     /* "http://127.0.0.1:8080" or "http://[::1]:8080" */
    char *authorization; /* "Bearer <key>", or NULL when anonymous */
    int concurrency, active;
} McpEndpoint;

typedef struct {
    char alias[MCP_NAME_BYTES + 1];
    char *upstream_model;
    char *description;
    int endpoint;
} McpModel;

typedef struct {
    McpModel *models;
    McpEndpoint *endpoints;
    int model_count, endpoint_count, default_model;
    int64_t max_request_bytes, max_questions, max_samples, max_timeout_ms, max_inflight;
} McpConfig;

/* 0, or -1 with a message that names the setting but never a value. */
int mcp_config_load(McpConfig *config, const char *path, char *message, size_t message_size);
void mcp_config_free(McpConfig *config);
int mcp_config_model(const McpConfig *config, const char *alias);

#endif
