/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_MCP_JSON_H
#define JB_MCP_JSON_H

/* jb-mcp's JSON: reading through the library's scanner (src/core/json_scan.c,
 * without libjb's error frames) and a growable writer. Only mcp_json.c sees
 * the library's private headers. */
#include <stddef.h>
#include <stdint.h>

enum {
    MCP_JSON_OBJECT = 1,
    MCP_JSON_ARRAY,
    MCP_JSON_STRING,
    MCP_JSON_NUMBER,
    MCP_JSON_TRUE,
    MCP_JSON_FALSE,
    MCP_JSON_NULL
};

/* A parsed document. Every string was decoded once while scanning, so escapes,
 * surrogates and UTF-8 are known to be valid. Tokens are in document order:
 * an object's members are key, value, key, value. */
typedef struct {
    const char *text;
    size_t size;
    void *tokens;
    int count;
} McpDoc;

int mcp_json_parse(McpDoc *doc, const char *text, size_t size, int max_depth, char *message,
                   size_t message_size);
void mcp_json_free(McpDoc *doc);

int mcp_json_type(const McpDoc *doc, int i);
int mcp_json_size(const McpDoc *doc, int i);  /* members or elements */
int mcp_json_skip(const McpDoc *doc, int i);  /* first token after i's subtree */
int mcp_json_child(const McpDoc *doc, int i); /* first key or element, or -1 */
int mcp_json_get(const McpDoc *doc, int object, const char *key); /* value, or -1 */
int mcp_json_key_is(const McpDoc *doc, int i, const char *key);
/* The value's exact source bytes; for a string, with its quotes. */
const char *mcp_json_raw(const McpDoc *doc, int i, size_t *length);
/* A decoded string in out (NUL-terminated); 0, or -1 if it is not a string or
 * does not fit. */
int mcp_json_string(const McpDoc *doc, int i, char *out, size_t capacity);
/* A plain integer (no fraction or exponent) in [minimum, maximum]. */
int mcp_json_integer(const McpDoc *doc, int i, int64_t minimum, int64_t maximum, int64_t *value);
/* As mcp_json_string, but allocated; NULL if not a string or out of memory. */
char *mcp_json_string_dup(const McpDoc *doc, int i);

typedef struct {
    char *data;
    size_t size, capacity;
    int failed; /* allocation failed or a limit was passed; the content is unusable */
} McpBuf;

void mcp_buf_raw(McpBuf *b, const char *data, size_t size);
void mcp_buf_text(McpBuf *b, const char *text);
void mcp_buf_string(McpBuf *b, const char *data, size_t size); /* quoted and escaped */
void mcp_buf_cstring(McpBuf *b, const char *text);
void mcp_buf_int(McpBuf *b, int64_t value);
void mcp_buf_free(McpBuf *b);

#endif
