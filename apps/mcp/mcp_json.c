/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

#include "mcp_json.h"

/* Nothing jb-mcp writes comes near this; it stops a runaway buffer. */
#define MCP_BUF_LIMIT ((size_t)64 << 20)

static void *mcp_grow(void *context, void *pointer, size_t bytes) {
    (void)context;
    if (!bytes) {
        free(pointer);
        return NULL;
    }
    return realloc(pointer, bytes);
}

int mcp_json_parse(McpDoc *doc, const char *text, size_t size, int max_depth, char *message,
                   size_t message_size) {
    JsonScan scan = {mcp_grow, NULL, MCP_BUF_LIMIT, max_depth, 1, {0}};
    JTok *tokens;
    int count;
    memset(doc, 0, sizeof *doc);
    if (json_scan(&scan, text, size, &tokens, &count)) {
        snprintf(message, message_size, "%s", scan.message);
        return -1;
    }
    doc->text = text;
    doc->size = size;
    doc->tokens = tokens;
    doc->count = count;
    return 0;
}

void mcp_json_free(McpDoc *doc) {
    free(doc->tokens);
    memset(doc, 0, sizeof *doc);
}

static const JTok *token(const McpDoc *doc, int i) {
    return i >= 0 && i < doc->count ? (const JTok *)doc->tokens + i : NULL;
}

int mcp_json_type(const McpDoc *doc, int i) {
    const JTok *t = token(doc, i);
    if (!t)
        return 0;
    switch (t->type) {
    case JT_OBJECT:
        return MCP_JSON_OBJECT;
    case JT_ARRAY:
        return MCP_JSON_ARRAY;
    case JT_STRING:
        return MCP_JSON_STRING;
    default:
        break;
    }
    const char *s = doc->text + t->start;
    return *s == 't'   ? MCP_JSON_TRUE
           : *s == 'f' ? MCP_JSON_FALSE
           : *s == 'n' ? MCP_JSON_NULL
                       : MCP_JSON_NUMBER;
}

int mcp_json_size(const McpDoc *doc, int i) {
    const JTok *t = token(doc, i);
    if (!t)
        return 0;
    /* The scanner counts an object's keys and values as children. */
    return t->type == JT_OBJECT ? t->size / 2 : t->size;
}

int mcp_json_skip(const McpDoc *doc, int i) {
    const JTok *t = token(doc, i);
    if (!t)
        return doc->count;
    int j = i + 1;
    if (t->type == JT_OBJECT || t->type == JT_ARRAY)
        while (j < doc->count && ((const JTok *)doc->tokens)[j].start < t->end)
            j++;
    return j;
}

int mcp_json_child(const McpDoc *doc, int i) {
    const JTok *t = token(doc, i);
    return t && (t->type == JT_OBJECT || t->type == JT_ARRAY) && t->size ? i + 1 : -1;
}

int mcp_json_key_is(const McpDoc *doc, int i, const char *key) {
    const JTok *t = token(doc, i);
    if (!t || t->type != JT_STRING)
        return 0;
    size_t n = (size_t)(t->end - t->start), k = strlen(key);
    if (!memchr(doc->text + t->start, '\\', n))
        return n == k && !memcmp(doc->text + t->start, key, n);
    /* Decoding never lengthens a string, so a longer key cannot match. */
    if (k > n)
        return 0;
    char *decoded = malloc(n + 1);
    size_t length;
    int equal = decoded && !json_decode(doc->text, t, decoded, &length) && length == k &&
                !memcmp(decoded, key, k);
    free(decoded);
    return equal;
}

int mcp_json_get(const McpDoc *doc, int object, const char *key) {
    if (mcp_json_type(doc, object) != MCP_JSON_OBJECT)
        return -1;
    int remaining = mcp_json_size(doc, object);
    for (int i = object + 1; remaining-- > 0;) {
        int value = i + 1;
        if (mcp_json_key_is(doc, i, key))
            return value;
        i = mcp_json_skip(doc, value);
    }
    return -1;
}

const char *mcp_json_raw(const McpDoc *doc, int i, size_t *length) {
    const JTok *t = token(doc, i);
    if (!t) {
        *length = 0;
        return "";
    }
    int start = t->type == JT_STRING ? t->start - 1 : t->start;
    int end = t->type == JT_STRING ? t->end + 1 : t->end;
    *length = (size_t)(end - start);
    return doc->text + start;
}

int mcp_json_string(const McpDoc *doc, int i, char *out, size_t capacity) {
    const JTok *t = token(doc, i);
    if (!t || t->type != JT_STRING || capacity <= (size_t)(t->end - t->start))
        return -1;
    size_t length;
    return json_decode(doc->text, t, out, &length) ? -1 : 0;
}

char *mcp_json_string_dup(const McpDoc *doc, int i) {
    const JTok *t = token(doc, i);
    if (!t || t->type != JT_STRING)
        return NULL;
    size_t capacity = (size_t)(t->end - t->start) + 1;
    char *out = malloc(capacity);
    if (out && mcp_json_string(doc, i, out, capacity)) {
        free(out);
        return NULL;
    }
    return out;
}

int mcp_json_integer(const McpDoc *doc, int i, int64_t minimum, int64_t maximum, int64_t *value) {
    const JTok *t = token(doc, i);
    if (!t || t->type != JT_PRIMITIVE)
        return -1;
    const char *s = doc->text + t->start;
    int n = t->end - t->start, k = 0, negative = 0;
    if (k < n && s[k] == '-') {
        negative = 1;
        k++;
    }
    if (k == n || n - k > 18)
        return -1;
    int64_t v = 0;
    for (; k < n; k++) {
        if (s[k] < '0' || s[k] > '9')
            return -1;
        v = v * 10 + (s[k] - '0');
    }
    if (negative)
        v = -v;
    if (v < minimum || v > maximum)
        return -1;
    *value = v;
    return 0;
}

static int mcp_buf_reserve(McpBuf *b, size_t more) {
    if (b->failed)
        return -1;
    if (more > MCP_BUF_LIMIT - b->size) {
        b->failed = 1;
        return -1;
    }
    size_t need = b->size + more;
    if (need <= b->capacity)
        return 0;
    size_t capacity = b->capacity ? b->capacity : 256;
    while (capacity < need)
        capacity = capacity > MCP_BUF_LIMIT / 2 ? MCP_BUF_LIMIT : capacity * 2;
    char *data = realloc(b->data, capacity);
    if (!data) {
        b->failed = 1;
        return -1;
    }
    b->data = data;
    b->capacity = capacity;
    return 0;
}

void mcp_buf_raw(McpBuf *b, const char *data, size_t size) {
    if (!size || mcp_buf_reserve(b, size))
        return;
    memcpy(b->data + b->size, data, size);
    b->size += size;
}

void mcp_buf_text(McpBuf *b, const char *text) {
    mcp_buf_raw(b, text, strlen(text));
}

/* The input is valid UTF-8 (decoded JSON, configuration or our own text);
 * only quotes, backslashes and control bytes need escapes. */
void mcp_buf_string(McpBuf *b, const char *data, size_t size) {
    static const char hex[] = "0123456789abcdef";
    mcp_buf_raw(b, "\"", 1);
    size_t run = 0;
    for (size_t i = 0; i < size; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c >= 0x20 && c != '"' && c != '\\')
            continue;
        mcp_buf_raw(b, data + run, i - run);
        run = i + 1;
        char escape[6] = {'\\', 0, 0, 0, 0, 0};
        size_t n = 2;
        switch (c) {
        case '"':
        case '\\':
            escape[1] = (char)c;
            break;
        case '\n':
            escape[1] = 'n';
            break;
        case '\r':
            escape[1] = 'r';
            break;
        case '\t':
            escape[1] = 't';
            break;
        default:
            memcpy(escape + 1, "u00", 3);
            escape[4] = hex[c >> 4];
            escape[5] = hex[c & 15];
            n = 6;
        }
        mcp_buf_raw(b, escape, n);
    }
    mcp_buf_raw(b, data + run, size - run);
    mcp_buf_raw(b, "\"", 1);
}

void mcp_buf_cstring(McpBuf *b, const char *text) {
    mcp_buf_string(b, text, strlen(text));
}

void mcp_buf_int(McpBuf *b, int64_t value) {
    char digits[24];
    int n = snprintf(digits, sizeof digits, "%lld", (long long)value);
    mcp_buf_raw(b, digits, (size_t)n);
}

void mcp_buf_free(McpBuf *b) {
    free(b->data);
    memset(b, 0, sizeof *b);
}
