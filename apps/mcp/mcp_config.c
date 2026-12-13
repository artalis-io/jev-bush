/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "mcp_config.h"

#include <arpa/inet.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mcp_json.h"

#define CONFIG_BYTES 65536
#define MAX_ROUTES 32

typedef struct {
    const McpDoc *doc;
    char *message;
    size_t message_size;
} Loader;

#if defined(__GNUC__) || defined(__clang__)
#define MCP_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define MCP_PRINTF(a, b)
#endif

static int fail(Loader *l, const char *format, ...) MCP_PRINTF(2, 3);

static int fail(Loader *l, const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(l->message, l->message_size, format, args);
    va_end(args);
    return -1;
}

static int valid_name(const McpDoc *doc, int key, char *out) {
    if (mcp_json_string(doc, key, out, MCP_NAME_BYTES + 1))
        return 0;
    if (!*out)
        return 0;
    for (const char *c = out; *c; c++) {
        int alnum =
            (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9');
        if (!alnum && (c == out || !strchr("._-", *c)))
            return 0;
    }
    return 1;
}

/* Every key of an object must be one of the names given. */
static int known_keys(Loader *l, int object, const char *where, const char *const *names) {
    int remaining = mcp_json_size(l->doc, object);
    for (int key = object + 1; remaining-- > 0; key = mcp_json_skip(l->doc, key + 1)) {
        int known = 0;
        for (const char *const *n = names; *n && !known; n++)
            known = mcp_json_key_is(l->doc, key, *n);
        if (!known) {
            char name[MCP_NAME_BYTES + 1];
            if (mcp_json_string(l->doc, key, name, sizeof name))
                snprintf(name, sizeof name, "(long key)");
            for (char *c = name; *c; c++) /* never a control byte on the terminal */
                if ((unsigned char)*c < 0x20 || *c == 0x7f)
                    *c = '?';
            return fail(l, "%sunknown setting %s", where, name);
        }
    }
    return 0;
}

static int integer(Loader *l, int object, const char *key, int64_t minimum, int64_t maximum,
                   int64_t fallback, int64_t *out, const char *where) {
    int v = mcp_json_get(l->doc, object, key);
    if (v < 0) {
        *out = fallback;
        return 0;
    }
    if (mcp_json_integer(l->doc, v, minimum, maximum, out))
        return fail(l, "%s%s: must be an integer from %lld to %lld", where, key, (long long)minimum,
                    (long long)maximum);
    return 0;
}

static int text(Loader *l, int object, const char *key, size_t minimum, size_t maximum, char **out,
                const char *where) {
    int v = mcp_json_get(l->doc, object, key);
    if (v < 0 && !minimum) {
        *out = calloc(1, 1);
        return *out ? 0 : fail(l, "out of memory");
    }
    char *s = v < 0 ? NULL : mcp_json_string_dup(l->doc, v);
    if (!s || strlen(s) < minimum || strlen(s) > maximum) {
        free(s);
        return fail(l, "%s%s: must be a string of %zu to %zu bytes", where, key, minimum, maximum);
    }
    *out = s;
    return 0;
}

/* "http://<IPv4 loopback>:<port>" or "http://[::1]:<port>", optional "/". */
static int parse_origin(const char *url, char *origin, size_t size) {
    static const char scheme[] = "http://";
    if (strncmp(url, scheme, sizeof scheme - 1))
        return -1;
    const char *host = url + sizeof scheme - 1, *colon;
    char address[INET6_ADDRSTRLEN];
    int v6 = *host == '[';
    if (v6) {
        const char *close = strchr(host, ']');
        if (!close || close[1] != ':' || (size_t)(close - host - 1) >= sizeof address)
            return -1;
        memcpy(address, host + 1, (size_t)(close - host - 1));
        address[close - host - 1] = 0;
        colon = close + 1;
    } else {
        colon = strchr(host, ':');
        if (!colon || (size_t)(colon - host) >= sizeof address)
            return -1;
        memcpy(address, host, (size_t)(colon - host));
        address[colon - host] = 0;
    }
    /* Only address characters: macOS inet_pton accepts "::1%<anything>" (a
     * zone), which Keel would then resolve as a host name. */
    if (!*address || strspn(address, "0123456789abcdefABCDEF:.") != strlen(address))
        return -1;
    unsigned char bytes[16];
    if (v6) {
        static const unsigned char loopback[16] = {[15] = 1};
        if (inet_pton(AF_INET6, address, bytes) != 1 || memcmp(bytes, loopback, 16))
            return -1;
    } else if (inet_pton(AF_INET, address, bytes) != 1 || bytes[0] != 127)
        return -1;
    const char *p = colon + 1;
    long port = 0;
    int digits = 0;
    for (; *p >= '0' && *p <= '9' && digits < 6; p++, digits++)
        port = port * 10 + (*p - '0');
    if (!digits || port < 1 || port > 65535 || (*p && strcmp(p, "/")))
        return -1;
    /* The origin is rebuilt from the parsed address, never the text. */
    char canonical[INET6_ADDRSTRLEN];
    if (!inet_ntop(v6 ? AF_INET6 : AF_INET, bytes, canonical, sizeof canonical))
        return -1;
    int n = v6 ? snprintf(origin, size, "http://[%s]:%ld", canonical, port)
               : snprintf(origin, size, "http://%s:%ld", canonical, port);
    return n > 0 && (size_t)n < size ? 0 : -1;
}

static int load_endpoint(Loader *l, int key, int value, McpEndpoint *e) {
    static const char *const names[] = {"base_url", "api_key_env", "allow_anonymous", "concurrency",
                                        NULL};
    char where[160];
    if (!valid_name(l->doc, key, e->name))
        return fail(l, "endpoints: names are 1-64 letters, digits, '.', '_' or '-'");
    snprintf(where, sizeof where, "endpoints.%s: ", e->name);
    if (mcp_json_type(l->doc, value) != MCP_JSON_OBJECT)
        return fail(l, "endpoints.%s: must be an object", e->name);
    if (known_keys(l, value, where, names))
        return -1;
    char *url = NULL;
    if (text(l, value, "base_url", 1, 128, &url, where))
        return -1;
    int bad = parse_origin(url, e->origin, sizeof e->origin);
    free(url);
    if (bad)
        return fail(l, "%sbase_url: must be http:// to a literal loopback IP with a port", where);
    int64_t concurrency;
    if (integer(l, value, "concurrency", 1, 32, 2, &concurrency, where))
        return -1;
    e->concurrency = (int)concurrency;
    int anonymous = mcp_json_get(l->doc, value, "allow_anonymous");
    int key_env = mcp_json_get(l->doc, value, "api_key_env");
    if (anonymous >= 0 && mcp_json_type(l->doc, anonymous) != MCP_JSON_TRUE &&
        mcp_json_type(l->doc, anonymous) != MCP_JSON_FALSE)
        return fail(l, "%sallow_anonymous: must be true or false", where);
    if (anonymous >= 0 && mcp_json_type(l->doc, anonymous) == MCP_JSON_TRUE) {
        if (key_env >= 0)
            return fail(l, "%sset api_key_env or allow_anonymous, not both", where);
        return 0;
    }
    char variable[MCP_NAME_BYTES + 1];
    if (key_env < 0 || mcp_json_string(l->doc, key_env, variable, sizeof variable) || !*variable ||
        (*variable >= '0' && *variable <= '9') ||
        strspn(variable, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") !=
            strlen(variable))
        return fail(l,
                    "%sapi_key_env: must name an environment variable "
                    "(or set allow_anonymous: true)",
                    where);
    const char *secret = getenv(variable);
    if (!secret || !*secret)
        return fail(l, "%sapi_key_env: %s is not set", where, variable);
    size_t n = strlen(secret);
    for (size_t i = 0; i < n; i++)
        if ((unsigned char)secret[i] < 0x21 || (unsigned char)secret[i] > 0x7e)
            return fail(l, "%sapi_key_env: %s holds a character a bearer key cannot", where,
                        variable);
    if (n > 4096)
        return fail(l, "%sapi_key_env: %s is longer than 4096 bytes", where, variable);
    e->authorization = malloc(n + 8);
    if (!e->authorization)
        return fail(l, "out of memory");
    memcpy(e->authorization, "Bearer ", 7);
    memcpy(e->authorization + 7, secret, n + 1);
    return 0;
}

static int find_endpoint(const McpConfig *c, const char *name) {
    for (int i = 0; i < c->endpoint_count; i++)
        if (!strcmp(c->endpoints[i].name, name))
            return i;
    return -1;
}

static int load_model(Loader *l, McpConfig *c, int key, int value, McpModel *m) {
    static const char *const names[] = {"endpoint", "upstream_model", "description", NULL};
    char where[160], endpoint[MCP_NAME_BYTES + 1];
    if (!valid_name(l->doc, key, m->alias))
        return fail(l, "models: aliases are 1-64 letters, digits, '.', '_' or '-'");
    snprintf(where, sizeof where, "models.%s: ", m->alias);
    if (mcp_json_type(l->doc, value) != MCP_JSON_OBJECT)
        return fail(l, "models.%s: must be an object", m->alias);
    if (known_keys(l, value, where, names) ||
        text(l, value, "upstream_model", 1, 256, &m->upstream_model, where) ||
        text(l, value, "description", 0, 256, &m->description, where))
        return -1;
    int e = mcp_json_get(l->doc, value, "endpoint");
    if (e < 0 || mcp_json_string(l->doc, e, endpoint, sizeof endpoint) ||
        (m->endpoint = find_endpoint(c, endpoint)) < 0)
        return fail(l, "%sendpoint: must name a configured endpoint", where);
    return 0;
}

static int load(Loader *l, McpConfig *c) {
    static const char *const names[] = {"default_model", "max_request_bytes", "max_questions",
                                        "max_samples",   "max_timeout_ms",    "max_inflight",
                                        "models",        "endpoints",         NULL};
    const McpDoc *doc = l->doc;
    if (mcp_json_type(doc, 0) != MCP_JSON_OBJECT)
        return fail(l, "the configuration must be a JSON object");
    if (known_keys(l, 0, "", names) ||
        integer(l, 0, "max_request_bytes", 1, 1 << 20, 65536, &c->max_request_bytes, "") ||
        integer(l, 0, "max_questions", 1, 256, 32, &c->max_questions, "") ||
        integer(l, 0, "max_samples", 1, 32, 1, &c->max_samples, "") ||
        integer(l, 0, "max_timeout_ms", 1, 600000, 60000, &c->max_timeout_ms, "") ||
        integer(l, 0, "max_inflight", 1, 64, 4, &c->max_inflight, ""))
        return -1;
    int endpoints = mcp_json_get(doc, 0, "endpoints"), models = mcp_json_get(doc, 0, "models");
    if (mcp_json_type(doc, endpoints) != MCP_JSON_OBJECT || !mcp_json_size(doc, endpoints) ||
        mcp_json_size(doc, endpoints) > MAX_ROUTES)
        return fail(l, "endpoints: must be an object of 1 to %d endpoints", MAX_ROUTES);
    if (mcp_json_type(doc, models) != MCP_JSON_OBJECT || !mcp_json_size(doc, models) ||
        mcp_json_size(doc, models) > MAX_ROUTES)
        return fail(l, "models: must be an object of 1 to %d models", MAX_ROUTES);
    c->endpoints = calloc((size_t)mcp_json_size(doc, endpoints), sizeof *c->endpoints);
    c->models = calloc((size_t)mcp_json_size(doc, models), sizeof *c->models);
    if (!c->endpoints || !c->models)
        return fail(l, "out of memory");
    int remaining = mcp_json_size(doc, endpoints);
    for (int key = endpoints + 1; remaining-- > 0; key = mcp_json_skip(doc, key + 1)) {
        McpEndpoint *e = &c->endpoints[c->endpoint_count++];
        if (load_endpoint(l, key, key + 1, e))
            return -1;
    }
    remaining = mcp_json_size(doc, models);
    for (int key = models + 1; remaining-- > 0; key = mcp_json_skip(doc, key + 1)) {
        McpModel *m = &c->models[c->model_count++];
        if (load_model(l, c, key, key + 1, m))
            return -1;
    }
    int d = mcp_json_get(doc, 0, "default_model");
    char alias[MCP_NAME_BYTES + 1];
    if (d < 0 || mcp_json_string(doc, d, alias, sizeof alias) ||
        (c->default_model = mcp_config_model(c, alias)) < 0)
        return fail(l, "default_model: must name a configured model");
    return 0;
}

int mcp_config_load(McpConfig *config, const char *path, char *message, size_t message_size) {
    memset(config, 0, sizeof *config);
    Loader l = {NULL, message, message_size};
    FILE *f = fopen(path, "rb");
    if (!f)
        return fail(&l, "cannot open the configuration file");
    char *data = malloc(CONFIG_BYTES + 1);
    size_t n = data ? fread(data, 1, CONFIG_BYTES + 1, f) : 0;
    int read_error = ferror(f);
    fclose(f);
    if (!data || read_error || n > CONFIG_BYTES) {
        free(data);
        return fail(&l, data ? "the configuration file is unreadable or larger than 64 KiB"
                             : "out of memory");
    }
    McpDoc doc;
    char error[256];
    if (mcp_json_parse(&doc, data, n, 16, error, sizeof error)) {
        free(data);
        return fail(&l, "invalid JSON: %s", error);
    }
    l.doc = &doc;
    int status = load(&l, config);
    mcp_json_free(&doc);
    free(data);
    if (status)
        mcp_config_free(config);
    return status;
}

void mcp_config_free(McpConfig *config) {
    for (int i = 0; i < config->endpoint_count; i++)
        if (config->endpoints[i].authorization) {
            /* The key leaves memory with the process, but not through a reuse. */
            volatile char *key = config->endpoints[i].authorization;
            for (size_t k = 0; key[k]; k++)
                key[k] = 0;
            free(config->endpoints[i].authorization);
        }
    for (int i = 0; i < config->model_count; i++) {
        free(config->models[i].upstream_model);
        free(config->models[i].description);
    }
    free(config->endpoints);
    free(config->models);
    memset(config, 0, sizeof *config);
}

int mcp_config_model(const McpConfig *config, const char *alias) {
    for (int i = 0; i < config->model_count; i++)
        if (!strcmp(config->models[i].alias, alias))
            return i;
    return -1;
}
