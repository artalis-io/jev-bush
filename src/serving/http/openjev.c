/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* OpenJev-compatible request validation and rendering (see openjev.h).
 *
 * POST /v1/systemone validates like OpenJev's pydantic model: field errors are
 * 422 with FastAPI's detail list, an unknown question type is 400 "Invalid
 * request.", semantic errors are 400 with a plain string detail. A valid body
 * runs exactly as sent, so the library sees the same bytes as `jb decide`.
 * POST /v1/decisions takes OpenAI's Decisions shape, translates it into a
 * System One request the way openjev/decisions.py does, and translates the
 * answers back; its errors use OpenAI's {"error": {...}} shape. */
#include "openjev.h"
#include <inttypes.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define JB_OPENJEV_LOC 16
#define JB_OPENJEV_ERRORS 32
#define JB_OPENJEV_CHOICES 255
#define JB_OPENJEV_DEPTH 64

/* ------------------------------------------------------------------------ */
/* Locations and the FastAPI error list                                      */

typedef struct {
    const char *key[JB_OPENJEV_LOC];
    size_t key_bytes[JB_OPENJEV_LOC];
    int64_t index[JB_OPENJEV_LOC];
    size_t depth;
} jb_openjev_loc;

typedef struct {
    yyjson_mut_doc *doc;
    yyjson_mut_val *list;
    size_t count;
    bool oom, unknown_tag;
    jb_openjev_loc loc;
    /* First error, for OpenAI-shaped reports. */
    char first_message[256];
    char first_param[256];
} jb_openjev_errors;

static void jb_openjev_push_key(jb_openjev_errors *e, const char *key, size_t bytes) {
    if (e->loc.depth < JB_OPENJEV_LOC) {
        e->loc.key[e->loc.depth] = key;
        e->loc.key_bytes[e->loc.depth] = bytes;
    }
    e->loc.depth++;
}

static void jb_openjev_push_name(jb_openjev_errors *e, const char *key) {
    jb_openjev_push_key(e, key, strlen(key));
}

static void jb_openjev_push_index(jb_openjev_errors *e, int64_t index) {
    if (e->loc.depth < JB_OPENJEV_LOC) {
        e->loc.key[e->loc.depth] = NULL;
        e->loc.index[e->loc.depth] = index;
    }
    e->loc.depth++;
}

static void jb_openjev_pop(jb_openjev_errors *e) {
    e->loc.depth--;
}

/* The length of one valid UTF-8 sequence at s, or 0. */
static size_t jb_openjev_utf8_sequence(const unsigned char *s, size_t n) {
    if (!n)
        return 0;
    if (s[0] < 0x80)
        return 1;
    size_t more = s[0] >= 0xf0 ? 3 : s[0] >= 0xe0 ? 2 : s[0] >= 0xc2 ? 1 : 0;
    if (!more || s[0] > 0xf4 || n <= more)
        return 0;
    uint32_t v = s[0] & (0x7f >> more);
    for (size_t k = 1; k <= more; k++) {
        if ((s[k] & 0xc0) != 0x80)
            return 0;
        v = v << 6 | (s[k] & 0x3f);
    }
    if ((more == 2 && v < 0x800) || (more == 3 && v < 0x10000) || v > 0x10ffff ||
        (v >= 0xd800 && v <= 0xdfff))
        return 0;
    return more + 1;
}

/* Bytes in the first `points` code points of valid UTF-8, as Python slices a
 * string: echoed text is never cut inside a character, which yyjson would
 * refuse to write. */
static size_t jb_openjev_points(const char *text, size_t n, size_t points) {
    const unsigned char *s = (const unsigned char *)text;
    size_t at = 0;
    while (at < n && points--) {
        size_t k = jb_openjev_utf8_sequence(s + at, n - at);
        at += k ? k : 1;
    }
    return at;
}

/* OpenJev echoes a trimmed copy of the offending value. */
static yyjson_mut_val *jb_openjev_trim(yyjson_mut_doc *doc, yyjson_val *v, unsigned depth) {
    if (!v)
        return yyjson_mut_obj(doc);
    if (yyjson_is_str(v)) {
        size_t n = yyjson_get_len(v);
        if (n <= 500)
            return yyjson_mut_strncpy(doc, yyjson_get_str(v), n);
        /* Python slices code points; cut at a UTF-8 boundary near 500. */
        const unsigned char *s = (const unsigned char *)yyjson_get_str(v);
        size_t at = 0, points = 0;
        while (at < n && points < 500) {
            at++;
            while (at < n && (s[at] & 0xc0) == 0x80)
                at++;
            points++;
        }
        char buffer[2052];
        memcpy(buffer, s, at);
        memcpy(buffer + at, "...", 3);
        return yyjson_mut_strncpy(doc, buffer, at + 3);
    }
    if (yyjson_is_obj(v) || yyjson_is_arr(v)) {
        if (depth >= 4)
            return yyjson_mut_str(doc, "...");
        size_t i, count;
        if (yyjson_is_obj(v)) {
            yyjson_mut_val *out = yyjson_mut_obj(doc);
            yyjson_val *key, *value;
            yyjson_obj_foreach(v, i, count, key, value) {
                if (i == 20) {
                    char more[48];
                    snprintf(more, sizeof more, "%zu more", count - 20);
                    yyjson_mut_obj_add_strcpy(doc, out, "...", more);
                    break;
                }
                yyjson_mut_obj_add(
                    out, yyjson_mut_strncpy(doc, yyjson_get_str(key), yyjson_get_len(key)),
                    jb_openjev_trim(doc, value, depth + 1));
            }
            return out;
        }
        yyjson_mut_val *out = yyjson_mut_arr(doc);
        yyjson_val *value;
        yyjson_arr_foreach(v, i, count, value) {
            if (i == 20) {
                yyjson_mut_arr_add_str(doc, out, "...");
                break;
            }
            yyjson_mut_arr_append(out, jb_openjev_trim(doc, value, depth + 1));
        }
        return out;
    }
    return yyjson_val_mut_copy(doc, v);
}

enum { JB_CTX_NONE, JB_CTX_GE, JB_CTX_LE, JB_CTX_SHORT_DICT, JB_CTX_SHORT_LIST, JB_CTX_TAG };

/* Record one error at the current location plus an optional suffix. */
static void jb_openjev_fail(jb_openjev_errors *e, yyjson_val *input, const char *suffix,
                            const char *type, const char *message, int ctx, int64_t limit) {
    if (e->count >= JB_OPENJEV_ERRORS)
        return;
    yyjson_mut_doc *doc = e->doc;
    yyjson_mut_val *item = yyjson_mut_obj(doc), *loc = yyjson_mut_arr(doc);
    if (!item || !loc) {
        e->oom = true;
        return;
    }
    size_t used = 0;
    char *param = e->first_param;
    if (!e->count)
        param[0] = 0;
    yyjson_mut_arr_add_str(doc, loc, "body");
    size_t depth = e->loc.depth < JB_OPENJEV_LOC ? e->loc.depth : JB_OPENJEV_LOC;
    for (size_t i = 0; i <= depth; i++) {
        char part[96];
        size_t bytes = 0;
        const char *text = NULL;
        if (i == depth) {
            if (!suffix)
                break;
            yyjson_mut_arr_add_str(doc, loc, suffix);
            text = suffix;
            bytes = strlen(suffix);
        } else if (e->loc.key[i]) {
            yyjson_mut_arr_append(loc, yyjson_mut_strncpy(doc, e->loc.key[i], e->loc.key_bytes[i]));
            text = e->loc.key[i];
            bytes = e->loc.key_bytes[i];
        } else {
            yyjson_mut_arr_add_sint(doc, loc, e->loc.index[i]);
            bytes = (size_t)snprintf(part, sizeof part, "%" PRId64, e->loc.index[i]);
            text = part;
        }
        if (!e->count && used + bytes + 2 < sizeof e->first_param) {
            if (used)
                param[used++] = '.';
            memcpy(param + used, text, bytes);
            used += bytes;
            param[used] = 0;
        }
    }
    yyjson_mut_obj_add_str(doc, item, "type", type);
    yyjson_mut_obj_add_val(doc, item, "loc", loc);
    yyjson_mut_obj_add_strcpy(doc, item, "msg", message);
    yyjson_mut_obj_add_val(doc, item, "input", jb_openjev_trim(doc, input, 0));
    if (ctx != JB_CTX_NONE) {
        yyjson_mut_val *c = yyjson_mut_obj(doc);
        if (ctx == JB_CTX_GE)
            yyjson_mut_obj_add_sint(doc, c, "ge", limit);
        else if (ctx == JB_CTX_LE)
            yyjson_mut_obj_add_sint(doc, c, "le", limit);
        else if (ctx == JB_CTX_TAG)
            yyjson_mut_obj_add_str(doc, c, "discriminator", "'type'");
        else {
            yyjson_mut_obj_add_sint(doc, c, "actual_length", 0);
            yyjson_mut_obj_add_str(doc, c, "field_type",
                                   ctx == JB_CTX_SHORT_DICT ? "Dictionary" : "List");
            yyjson_mut_obj_add_sint(doc, c, "min_length", 1);
        }
        yyjson_mut_obj_add_val(doc, item, "ctx", c);
    }
    if (!e->count)
        snprintf(e->first_message, sizeof e->first_message, "%s", message);
    if (!yyjson_mut_arr_append(e->list, item))
        e->oom = true;
    e->count++;
}

static void jb_openjev_missing(jb_openjev_errors *e, yyjson_val *parent, const char *name) {
    jb_openjev_push_name(e, name);
    jb_openjev_fail(e, parent, NULL, "missing", "Field required", JB_CTX_NONE, 0);
    jb_openjev_pop(e);
}

/* ------------------------------------------------------------------------ */
/* Field validators                                                          */

static bool jb_openjev_is_content(yyjson_val *v) {
    return yyjson_is_str(v) || yyjson_is_obj(v) || yyjson_is_arr(v);
}

/* Union[str, dict[str, Any], list[Any]] (+ None when optional). */
static void jb_openjev_content(jb_openjev_errors *e, yyjson_val *v, bool optional) {
    if (!v || (optional && yyjson_is_null(v)) || jb_openjev_is_content(v))
        return;
    jb_openjev_fail(e, v, "str", "string_type", "Input should be a valid string", JB_CTX_NONE, 0);
    jb_openjev_fail(e, v, "dict[str,any]", "dict_type", "Input should be a valid dictionary",
                    JB_CTX_NONE, 0);
    jb_openjev_fail(e, v, "list[any]", "list_type", "Input should be a valid list", JB_CTX_NONE, 0);
}

static void jb_openjev_described(jb_openjev_errors *e, yyjson_val *object, const char *name) {
    yyjson_val *v = yyjson_obj_get(object, name);
    jb_openjev_push_name(e, name);
    jb_openjev_content(e, v, true);
    jb_openjev_pop(e);
}

/* int | None with bounds. Integral reals pass as pydantic's lax mode does. */
static bool jb_openjev_int(jb_openjev_errors *e, yyjson_val *object, const char *name,
                           int64_t minimum, int64_t maximum, int64_t *out) {
    yyjson_val *v = yyjson_obj_get(object, name);
    *out = 0;
    if (!v || yyjson_is_null(v))
        return false;
    jb_openjev_push_name(e, name);
    bool ok = true;
    int64_t value = 0;
    if (yyjson_is_sint(v))
        value = yyjson_get_sint(v);
    else if (yyjson_is_uint(v)) {
        if (yyjson_get_uint(v) > (uint64_t)INT64_MAX) {
            jb_openjev_fail(e, v, NULL, "less_than_equal",
                            "Input should be less than or equal to 9223372036854775807", JB_CTX_LE,
                            INT64_MAX);
            ok = false;
        } else
            value = (int64_t)yyjson_get_uint(v);
    } else if (yyjson_is_real(v)) {
        double d = yyjson_get_real(v);
        if (!isfinite(d) || floor(d) != d || d < -9.2e18 || d > 9.2e18) {
            jb_openjev_fail(e, v, NULL, "int_from_float",
                            "Input should be a valid integer, got a number with a fractional part",
                            JB_CTX_NONE, 0);
            ok = false;
        } else
            value = (int64_t)d;
    } else {
        jb_openjev_fail(e, v, NULL, "int_type", "Input should be a valid integer", JB_CTX_NONE, 0);
        ok = false;
    }
    if (ok && value < minimum) {
        char message[96];
        snprintf(message, sizeof message, "Input should be greater than or equal to %" PRId64,
                 minimum);
        jb_openjev_fail(e, v, NULL, "greater_than_equal", message, JB_CTX_GE, minimum);
        ok = false;
    } else if (ok && value > maximum) {
        char message[96];
        snprintf(message, sizeof message, "Input should be less than or equal to %" PRId64,
                 maximum);
        jb_openjev_fail(e, v, NULL, "less_than_equal", message, JB_CTX_LE, maximum);
        ok = false;
    }
    jb_openjev_pop(e);
    *out = value;
    return ok;
}

static void jb_openjev_bool(jb_openjev_errors *e, yyjson_val *object, const char *name) {
    yyjson_val *v = yyjson_obj_get(object, name);
    if (!v || yyjson_is_null(v) || yyjson_is_bool(v))
        return;
    if (yyjson_is_int(v) && (yyjson_get_sint(v) == 0 || yyjson_get_sint(v) == 1))
        return;
    jb_openjev_push_name(e, name);
    jb_openjev_fail(e, v, NULL, "bool_type", "Input should be a valid boolean", JB_CTX_NONE, 0);
    jb_openjev_pop(e);
}

/* Options shared by both routes. */
typedef struct {
    int64_t steps, samples, think, priority;
    bool has_steps, has_think;
} jb_openjev_options;

static void jb_openjev_options_check(jb_openjev_errors *e, yyjson_val *root,
                                     jb_openjev_options *o) {
    memset(o, 0, sizeof *o);
    o->has_steps = jb_openjev_int(e, root, "steps", 1, 8, &o->steps);
    (void)jb_openjev_int(e, root, "samples", 1, 32, &o->samples);
    o->has_think = jb_openjev_int(e, root, "think", 0, 4096, &o->think);
    jb_openjev_bool(e, root, "sequential");
    (void)jb_openjev_int(e, root, "priority", INT64_MIN, INT64_MAX, &o->priority);
}

static bool jb_openjev_string_field(jb_openjev_errors *e, yyjson_val *object, const char *name,
                                    bool required) {
    yyjson_val *v = yyjson_obj_get(object, name);
    if (!v) {
        if (required)
            jb_openjev_missing(e, object, name);
        return false;
    }
    if (!required && yyjson_is_null(v))
        return false;
    if (!yyjson_is_str(v)) {
        jb_openjev_push_name(e, name);
        jb_openjev_fail(e, v, NULL, "string_type", "Input should be a valid string", JB_CTX_NONE,
                        0);
        jb_openjev_pop(e);
        return false;
    }
    return true;
}

static const char jb_openjev_object_message[] =
    "Input should be a valid dictionary or object to extract fields from";

/* A tagged question: returns the tag index or -1. */
static int jb_openjev_tag(jb_openjev_errors *e, yyjson_val *q, const char *const *tags,
                          size_t count, const char *expected) {
    if (!yyjson_is_obj(q)) {
        jb_openjev_fail(e, q, NULL, "model_attributes_type", jb_openjev_object_message, JB_CTX_NONE,
                        0);
        return -1;
    }
    yyjson_val *type = yyjson_obj_get(q, "type");
    if (!type) {
        jb_openjev_fail(e, q, NULL, "union_tag_not_found",
                        "Unable to extract tag using discriminator 'type'", JB_CTX_TAG, 0);
        return -1;
    }
    for (size_t i = 0; i < count; i++)
        if (yyjson_equals_str(type, tags[i]))
            return (int)i;
    e->unknown_tag = true;
    char message[512];
    char tag[4 * 48 + 1] = ""; /* 48 code points */
    if (yyjson_is_str(type))
        snprintf(tag, sizeof tag, "%.*s",
                 (int)jb_openjev_points(yyjson_get_str(type), yyjson_get_len(type), 48),
                 yyjson_get_str(type));
    snprintf(message, sizeof message,
             "Input tag '%s' found using 'type' does not match any of the expected tags: %s", tag,
             expected);
    jb_openjev_fail(e, q, NULL, "union_tag_invalid", message, JB_CTX_NONE, 0);
    return -1;
}

static void jb_openjev_list_min(jb_openjev_errors *e, yyjson_val *object, const char *name,
                                yyjson_val **out) {
    yyjson_val *v = yyjson_obj_get(object, name);
    *out = NULL;
    if (!v) {
        jb_openjev_missing(e, object, name);
        return;
    }
    jb_openjev_push_name(e, name);
    if (!yyjson_is_arr(v))
        jb_openjev_fail(e, v, NULL, "list_type", "Input should be a valid list", JB_CTX_NONE, 0);
    else if (!yyjson_arr_size(v))
        jb_openjev_fail(e, v, NULL, "too_short",
                        "List should have at least 1 item after validation, not 0",
                        JB_CTX_SHORT_LIST, 0);
    else
        *out = v;
    jb_openjev_pop(e);
}

/* ------------------------------------------------------------------------ */
/* Allocation and documents                                                  */

static bool jb_openjev_write(const jb_openjev_policy *p, yyjson_mut_doc *doc,
                             jb_openjev_reply *reply) {
    size_t bytes = 0;
    char *text = yyjson_mut_write_opts(doc, YYJSON_WRITE_NOFLAG, p->alc, &bytes, NULL);
    if (!text)
        return false;
    reply->body = text;
    reply->bytes = bytes;
    return true;
}

void jb_openjev_reply_free(const jb_openjev_policy *p, jb_openjev_reply *reply) {
    if (reply->body)
        p->alc->free(p->alc->ctx, reply->body);
    reply->body = NULL;
    reply->bytes = 0;
}

static const char *jb_openjev_oai_type(unsigned status) {
    switch (status) {
    case 400:
    case 413:
    case 422:
        return "invalid_request_error";
    case 401:
        return "authentication_error";
    case 403:
        return "permission_error";
    case 404:
        return "not_found_error";
    case 429:
        return "rate_limit_error";
    default:
        return "server_error";
    }
}

static const char *jb_openjev_retry(unsigned status) {
    return status == 529 ? "1" : status == 503 ? "2" : NULL;
}

static bool jb_openjev_oai_error(const jb_openjev_policy *p, unsigned status, const char *code,
                                 const char *message, const char *param, jb_openjev_reply *reply) {
    yyjson_mut_doc *doc = yyjson_mut_doc_new(p->alc);
    if (!doc)
        return false;
    yyjson_mut_val *root = yyjson_mut_obj(doc), *error = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_val(doc, root, "error", error);
    yyjson_mut_obj_add_strcpy(doc, error, "message", message);
    yyjson_mut_obj_add_str(doc, error, "type", jb_openjev_oai_type(status));
    if (param && param[0])
        yyjson_mut_obj_add_strcpy(doc, error, "param", param);
    else
        yyjson_mut_obj_add_null(doc, error, "param");
    if (code)
        yyjson_mut_obj_add_strcpy(doc, error, "code", code);
    else
        yyjson_mut_obj_add_null(doc, error, "code");
    reply->status = status;
    reply->retry_after = jb_openjev_retry(status);
    bool ok = jb_openjev_write(p, doc, reply);
    yyjson_mut_doc_free(doc);
    return ok;
}

bool jb_openjev_error(const jb_openjev_policy *p, uint32_t route, unsigned status,
                      const char *error_type, const char *message, jb_openjev_reply *reply) {
    memset(reply, 0, sizeof *reply);
    if (route == JB_HTTP_ROUTE_DECISIONS)
        return jb_openjev_oai_error(p, status, error_type, message, NULL, reply);
    yyjson_mut_doc *doc = yyjson_mut_doc_new(p->alc);
    if (!doc)
        return false;
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    if (error_type) {
        yyjson_mut_val *detail = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_val(doc, root, "detail", detail);
        yyjson_mut_obj_add_strcpy(doc, detail, "error_type", error_type);
        yyjson_mut_obj_add_strcpy(doc, detail, "message", message);
    } else
        yyjson_mut_obj_add_strcpy(doc, root, "detail", message);
    reply->status = status;
    reply->retry_after = jb_openjev_retry(status);
    bool ok = jb_openjev_write(p, doc, reply);
    yyjson_mut_doc_free(doc);
    return ok;
}

bool jb_openjev_models(const jb_openjev_policy *p, const char *description,
                       const char *release_date, jb_openjev_reply *reply) {
    memset(reply, 0, sizeof *reply);
    yyjson_mut_doc *doc = yyjson_mut_doc_new(p->alc);
    if (!doc)
        return false;
    yyjson_mut_val *root = yyjson_mut_obj(doc), *models = yyjson_mut_arr(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_val(doc, root, "models", models);
    char latest[256];
    snprintf(latest, sizeof latest, "This server's default model. Currently %s.", p->alias);
    yyjson_mut_val *a = yyjson_mut_arr_add_obj(doc, models);
    yyjson_mut_obj_add_str(doc, a, "name", "openjev-latest");
    yyjson_mut_obj_add_strcpy(doc, a, "description", latest);
    yyjson_mut_obj_add_strcpy(doc, a, "release_date", release_date);
    yyjson_mut_val *b = yyjson_mut_arr_add_obj(doc, models);
    yyjson_mut_obj_add_strcpy(doc, b, "name", p->alias);
    yyjson_mut_obj_add_strcpy(doc, b, "description", description);
    yyjson_mut_obj_add_strcpy(doc, b, "release_date", release_date);
    reply->status = 200;
    bool ok = jb_openjev_write(p, doc, reply);
    yyjson_mut_doc_free(doc);
    return ok;
}

/* Byte strings with their position, for duplicate detection in n log n:
 * request bodies are bounded but a quadratic scan of one would still stall the
 * serving loop. */
typedef struct {
    const char *text;
    size_t bytes, index;
} jb_openjev_span;

static int jb_openjev_span_order(const void *left, const void *right) {
    const jb_openjev_span *a = left, *b = right;
    if (a->bytes != b->bytes)
        return a->bytes < b->bytes ? -1 : 1;
    int order = a->bytes ? memcmp(a->text, b->text, a->bytes) : 0;
    if (order)
        return order;
    return a->index < b->index ? -1 : a->index > b->index;
}

/* The smallest index equal to an earlier span, or SIZE_MAX when all differ.
 * Indices are the spans' own positions (question numbers), not array slots,
 * so no count can serve as the sentinel. */
static size_t jb_openjev_first_repeat(jb_openjev_span *spans, size_t count) {
    qsort(spans, count, sizeof *spans, jb_openjev_span_order);
    size_t first = SIZE_MAX;
    for (size_t i = 1; i < count; i++)
        if (spans[i].bytes == spans[i - 1].bytes &&
            (!spans[i].bytes || !memcmp(spans[i].text, spans[i - 1].text, spans[i].bytes)) &&
            spans[i].index < first)
            first = spans[i].index;
    return first;
}

/* Reject duplicate object keys anywhere and bound nesting: Python keeps the
 * last duplicate and the library the first, so a duplicate would make the
 * validated and the executed request differ. 1: unambiguous, 0: not, -1: no
 * memory. */
static int jb_openjev_unambiguous(const yyjson_alc *alc, yyjson_val *v, unsigned depth) {
    if (depth > JB_OPENJEV_DEPTH)
        return 0;
    size_t i, count;
    if (yyjson_is_arr(v)) {
        yyjson_val *item;
        yyjson_arr_foreach(v, i, count, item) {
            int ok = jb_openjev_unambiguous(alc, item, depth + 1);
            if (ok != 1)
                return ok;
        }
        return 1;
    }
    if (!yyjson_is_obj(v))
        return 1;
    count = yyjson_obj_size(v);
    jb_openjev_span local[32], *spans = local;
    if (count > 32 && !(spans = alc->malloc(alc->ctx, count * sizeof *spans)))
        return -1;
    yyjson_val *key, *value;
    size_t n;
    yyjson_obj_foreach(v, i, n, key, value) {
        (void)value;
        spans[i] = (jb_openjev_span){yyjson_get_str(key), yyjson_get_len(key), i};
    }
    int ok = jb_openjev_first_repeat(spans, count) == SIZE_MAX;
    if (spans != local)
        alc->free(alc->ctx, spans);
    yyjson_obj_foreach(v, i, n, key, value) {
        if (!ok)
            break;
        ok = jb_openjev_unambiguous(alc, value, depth + 1);
    }
    return ok;
}

static bool jb_openjev_accepted_model(const jb_openjev_policy *p, yyjson_val *model) {
    static const char *const aliases[] = {"openjev-latest", "openjev-0.1", "jev-latest",
                                          "jev-preview"};
    if (yyjson_equals_str(model, p->alias))
        return true;
    for (size_t i = 0; i < sizeof aliases / sizeof *aliases; i++)
        if (yyjson_equals_str(model, aliases[i]))
            return true;
    return false;
}

/* Python's repr of a short string, as OpenJev's messages print names. */
static void jb_openjev_repr(char *out, size_t capacity, const char *s, size_t n) {
    bool single = memchr(s, '\'', n) != NULL, dbl = memchr(s, '"', n) != NULL;
    char quote = single && !dbl ? '"' : '\'';
    size_t used = 0;
    if (capacity < 8)
        return;
    out[used++] = quote;
    for (size_t i = 0; i < n && used + 6 < capacity; i++) {
        unsigned char c = (unsigned char)s[i];
        size_t k = c >= 0x80 ? jb_openjev_utf8_sequence((const unsigned char *)s + i, n - i) : 0;
        if (k) {
            /* A whole character or nothing, so the result stays UTF-8. */
            if (used + k + 2 > capacity)
                break;
            memcpy(out + used, s + i, k);
            used += k;
            i += k - 1;
        } else if (c == '\\' || c == (unsigned char)quote) {
            out[used++] = '\\';
            out[used++] = (char)c;
        } else if (c == '\n' || c == '\r' || c == '\t') {
            out[used++] = '\\';
            out[used++] = c == '\n' ? 'n' : c == '\r' ? 'r' : 't';
        } else if (c < 0x20 || c == 0x7f)
            used += (size_t)snprintf(out + used, capacity - used, "\\x%02x", c);
        else
            out[used++] = (char)c;
    }
    out[used++] = quote;
    out[used] = 0;
}

/* Semantic checks shared by both routes, after field validation. */
static bool jb_openjev_semantic(const jb_openjev_policy *p, uint32_t route, yyjson_val *model,
                                size_t questions, const jb_openjev_options *o, bool images,
                                jb_openjev_reply *reply, bool *refused) {
    *refused = true;
    if (!jb_openjev_accepted_model(p, model)) {
        char message[4 * 200 + 32];
        snprintf(message, sizeof message, "Unknown model: %.*s",
                 (int)jb_openjev_points(yyjson_get_str(model), yyjson_get_len(model), 200),
                 yyjson_get_str(model));
        return jb_openjev_error(p, route, 400, "api_usage_error", message, reply);
    }
    char message[128];
    if (questions > p->max_questions) {
        snprintf(message, sizeof message, "at most %u questions per request", p->max_questions);
        return jb_openjev_error(p, route, 400, NULL, message, reply);
    }
    if (images)
        return jb_openjev_error(p, route, 400, NULL, "images are not supported by this model",
                                reply);
    if (o->has_think && o->think)
        return jb_openjev_error(p, route, 400, NULL, "think is not supported by this model", reply);
    if (o->has_steps && o->steps != 1)
        return jb_openjev_error(p, route, 400, NULL,
                                "only one-step DiffusionGemma reads are supported", reply);
    *refused = false;
    return true;
}

/* ------------------------------------------------------------------------ */
/* POST /v1/systemone                                                       */

static void jb_openjev_systemone_question(jb_openjev_errors *e, yyjson_val *q) {
    static const char *const tags[] = {"noul", "choice", "score"};
    int tag = jb_openjev_tag(e, q, tags, 3, "'noul', 'choice', 'score'");
    if (tag < 0)
        return;
    jb_openjev_push_name(e, tags[tag]);
    jb_openjev_described(e, q, "instructions");
    yyjson_val *criteria = yyjson_obj_get(q, "criteria");
    if (tag == 0) {
        if (criteria && !yyjson_is_null(criteria)) {
            jb_openjev_push_name(e, "criteria");
            if (!yyjson_is_obj(criteria))
                jb_openjev_fail(e, criteria, NULL, "model_attributes_type",
                                jb_openjev_object_message, JB_CTX_NONE, 0);
            else {
                jb_openjev_described(e, criteria, "true");
                jb_openjev_described(e, criteria, "false");
            }
            jb_openjev_pop(e);
        }
    } else if (tag == 1) {
        if (!criteria)
            jb_openjev_missing(e, q, "criteria");
        else {
            jb_openjev_push_name(e, "criteria");
            if (!yyjson_is_obj(criteria))
                jb_openjev_fail(e, criteria, NULL, "dict_type",
                                "Input should be a valid dictionary", JB_CTX_NONE, 0);
            else {
                size_t i, count;
                yyjson_val *key, *value;
                yyjson_obj_foreach(criteria, i, count, key, value) {
                    jb_openjev_push_key(e, yyjson_get_str(key), yyjson_get_len(key));
                    jb_openjev_content(e, value, true);
                    jb_openjev_pop(e);
                }
            }
            jb_openjev_pop(e);
        }
    } else {
        yyjson_val *levels;
        jb_openjev_list_min(e, q, "criteria", &levels);
        if (levels) {
            jb_openjev_push_name(e, "criteria");
            size_t i, count;
            yyjson_val *value;
            yyjson_arr_foreach(levels, i, count, value) {
                jb_openjev_push_index(e, (int64_t)i);
                jb_openjev_content(e, value, false);
                jb_openjev_pop(e);
            }
            jb_openjev_pop(e);
        }
    }
    jb_openjev_pop(e);
}

static bool jb_openjev_systemone(const jb_openjev_policy *p, yyjson_val *root, jb_openjev_errors *e,
                                 jb_openjev_reply *reply) {
    if (!yyjson_is_obj(root)) {
        jb_openjev_fail(e, root, NULL, "model_attributes_type", jb_openjev_object_message,
                        JB_CTX_NONE, 0);
        return true;
    }
    yyjson_val *state = yyjson_obj_get(root, "state");
    if (!state)
        jb_openjev_missing(e, root, "state");
    else {
        jb_openjev_push_name(e, "state");
        jb_openjev_content(e, state, false);
        jb_openjev_pop(e);
    }
    bool model_ok = jb_openjev_string_field(e, root, "model", true);
    yyjson_val *questions = yyjson_obj_get(root, "questions");
    if (!questions)
        jb_openjev_missing(e, root, "questions");
    else {
        jb_openjev_push_name(e, "questions");
        if (!yyjson_is_obj(questions))
            jb_openjev_fail(e, questions, NULL, "dict_type", "Input should be a valid dictionary",
                            JB_CTX_NONE, 0);
        else if (!yyjson_obj_size(questions))
            jb_openjev_fail(e, questions, NULL, "too_short",
                            "Dictionary should have at least 1 item after validation, not 0",
                            JB_CTX_SHORT_DICT, 0);
        else {
            size_t i, count;
            yyjson_val *key, *value;
            yyjson_obj_foreach(questions, i, count, key, value) {
                jb_openjev_push_key(e, yyjson_get_str(key), yyjson_get_len(key));
                jb_openjev_systemone_question(e, value);
                jb_openjev_pop(e);
            }
        }
        jb_openjev_pop(e);
    }
    yyjson_val *images = yyjson_obj_get(root, "images");
    if (images && !yyjson_is_null(images) && !yyjson_is_arr(images)) {
        jb_openjev_push_name(e, "images");
        jb_openjev_fail(e, images, NULL, "list_type", "Input should be a valid list", JB_CTX_NONE,
                        0);
        jb_openjev_pop(e);
    }
    jb_openjev_options o;
    jb_openjev_options_check(e, root, &o);
    if (e->unknown_tag || e->count || e->oom || !model_ok)
        return true;
    bool refused;
    if (!jb_openjev_semantic(
            p, JB_HTTP_ROUTE_SYSTEMONE, yyjson_obj_get(root, "model"), yyjson_obj_size(questions),
            &o, images && yyjson_is_arr(images) && yyjson_arr_size(images), reply, &refused))
        return false;
    if (!refused)
        reply->status = 0;
    return true;
}

/* ------------------------------------------------------------------------ */
/* POST /v1/decisions                                                       */

typedef struct {
    const char *text;
    size_t bytes;
    char marked[24];
} jb_openjev_key;

/* openjev.decisions.choice_keys: a boolean reads as true/false, marked when a
 * string option already has that text. */
static void jb_openjev_choice_keys(yyjson_val *choices, jb_openjev_key *keys) {
    bool text_true = false, text_false = false;
    size_t i, count;
    yyjson_val *c;
    yyjson_arr_foreach(choices, i, count, c) {
        yyjson_val *v = yyjson_obj_get(c, "value");
        text_true |= yyjson_equals_str(v, "true");
        text_false |= yyjson_equals_str(v, "false");
    }
    yyjson_arr_foreach(choices, i, count, c) {
        yyjson_val *v = yyjson_obj_get(c, "value");
        jb_openjev_key *k = &keys[i];
        if (yyjson_is_bool(v)) {
            bool b = yyjson_get_bool(v);
            snprintf(k->marked, sizeof k->marked, "%s%s", b ? "true" : "false",
                     (b ? text_true : text_false) ? " (boolean)" : "");
            k->text = k->marked;
            k->bytes = strlen(k->marked);
        } else {
            k->text = yyjson_get_str(v);
            k->bytes = yyjson_get_len(v);
        }
    }
}

static void jb_openjev_decision_question(jb_openjev_errors *e, yyjson_val *q) {
    static const char *const tags[] = {"predicate", "choice", "score"};
    int tag = jb_openjev_tag(e, q, tags, 3, "'predicate', 'choice', 'score'");
    if (tag < 0)
        return;
    jb_openjev_push_name(e, tags[tag]);
    (void)jb_openjev_string_field(e, q, "name", false);
    jb_openjev_described(e, q, "instructions");
    if (tag == 1) {
        yyjson_val *choices;
        jb_openjev_list_min(e, q, "choices", &choices);
        if (choices) {
            jb_openjev_push_name(e, "choices");
            size_t i, count;
            yyjson_val *c;
            yyjson_arr_foreach(choices, i, count, c) {
                jb_openjev_push_index(e, (int64_t)i);
                if (!yyjson_is_obj(c))
                    jb_openjev_fail(e, c, NULL, "model_attributes_type", jb_openjev_object_message,
                                    JB_CTX_NONE, 0);
                else {
                    yyjson_val *v = yyjson_obj_get(c, "value");
                    if (!v)
                        jb_openjev_missing(e, c, "value");
                    else if (!yyjson_is_bool(v) && !yyjson_is_str(v)) {
                        jb_openjev_push_name(e, "value");
                        jb_openjev_fail(e, v, "bool", "bool_type",
                                        "Input should be a valid boolean", JB_CTX_NONE, 0);
                        jb_openjev_fail(e, v, "str", "string_type",
                                        "Input should be a valid string", JB_CTX_NONE, 0);
                        jb_openjev_pop(e);
                    }
                    jb_openjev_described(e, c, "description");
                }
                jb_openjev_pop(e);
            }
            jb_openjev_pop(e);
        }
    } else if (tag == 2) {
        yyjson_val *levels;
        jb_openjev_list_min(e, q, "levels", &levels);
        if (levels) {
            jb_openjev_push_name(e, "levels");
            size_t i, count;
            yyjson_val *l;
            yyjson_arr_foreach(levels, i, count, l) {
                jb_openjev_push_index(e, (int64_t)i);
                if (!yyjson_is_obj(l))
                    jb_openjev_fail(e, l, NULL, "model_attributes_type", jb_openjev_object_message,
                                    JB_CTX_NONE, 0);
                else {
                    (void)jb_openjev_string_field(e, l, "label", true);
                    jb_openjev_described(e, l, "description");
                }
                jb_openjev_pop(e);
            }
            jb_openjev_pop(e);
        }
    }
    jb_openjev_pop(e);
}

static void jb_openjev_decision_input(jb_openjev_errors *e, yyjson_val *input) {
    if (yyjson_is_str(input))
        return;
    jb_openjev_push_name(e, "input");
    if (!yyjson_is_arr(input)) {
        jb_openjev_fail(e, input, "str", "string_type", "Input should be a valid string",
                        JB_CTX_NONE, 0);
        jb_openjev_fail(e, input, "list[Message]", "list_type", "Input should be a valid list",
                        JB_CTX_NONE, 0);
        jb_openjev_pop(e);
        return;
    }
    jb_openjev_push_name(e, "list[Message]");
    size_t i, count;
    yyjson_val *m;
    yyjson_arr_foreach(input, i, count, m) {
        jb_openjev_push_index(e, (int64_t)i);
        if (!yyjson_is_obj(m))
            jb_openjev_fail(e, m, NULL, "model_attributes_type", jb_openjev_object_message,
                            JB_CTX_NONE, 0);
        else {
            (void)jb_openjev_string_field(e, m, "role", true);
            yyjson_val *content = yyjson_obj_get(m, "content");
            if (!content)
                jb_openjev_missing(e, m, "content");
            else if (!yyjson_is_str(content)) {
                jb_openjev_push_name(e, "content");
                if (!yyjson_is_arr(content)) {
                    jb_openjev_fail(e, content, "str", "string_type",
                                    "Input should be a valid string", JB_CTX_NONE, 0);
                    jb_openjev_fail(e, content, "list[tagged-union[InputText,InputImage]]",
                                    "list_type", "Input should be a valid list", JB_CTX_NONE, 0);
                } else {
                    jb_openjev_push_name(e, "list[tagged-union[InputText,InputImage]]");
                    static const char *const tags[] = {"input_text", "input_image"};
                    size_t j, n;
                    yyjson_val *part;
                    yyjson_arr_foreach(content, j, n, part) {
                        jb_openjev_push_index(e, (int64_t)j);
                        int tag = jb_openjev_tag(e, part, tags, 2, "'input_text', 'input_image'");
                        if (tag == 0) {
                            jb_openjev_push_name(e, "input_text");
                            (void)jb_openjev_string_field(e, part, "text", true);
                            jb_openjev_pop(e);
                        } else if (tag == 1) {
                            jb_openjev_push_name(e, "input_image");
                            (void)jb_openjev_string_field(e, part, "image_url", false);
                            (void)jb_openjev_string_field(e, part, "file_id", false);
                            (void)jb_openjev_string_field(e, part, "detail", false);
                            jb_openjev_pop(e);
                        }
                        jb_openjev_pop(e);
                    }
                    jb_openjev_pop(e);
                }
                jb_openjev_pop(e);
            }
            yyjson_val *type = yyjson_obj_get(m, "type");
            if (type && !yyjson_is_null(type) && !yyjson_equals_str(type, "message")) {
                jb_openjev_push_name(e, "type");
                jb_openjev_fail(e, type, NULL, "literal_error", "Input should be 'message'",
                                JB_CTX_NONE, 0);
                jb_openjev_pop(e);
            }
        }
        jb_openjev_pop(e);
    }
    jb_openjev_pop(e);
    jb_openjev_pop(e);
}

/* A level's text as the model reads it (openjev.decisions.level_text). */
static yyjson_mut_val *jb_openjev_level(const yyjson_alc *alc, yyjson_mut_doc *doc,
                                        yyjson_val *level) {
    yyjson_val *label = yyjson_obj_get(level, "label"),
               *description = yyjson_obj_get(level, "description");
    if (!description || yyjson_is_null(description))
        return yyjson_mut_strncpy(doc, yyjson_get_str(label), yyjson_get_len(label));
    if (yyjson_is_str(description)) {
        const char *s = yyjson_get_str(description);
        size_t n = yyjson_get_len(description);
        /* str.strip(): ASCII whitespace and the common Unicode spaces are rare
         * in labels; strip ASCII whitespace as Python does for it. */
        while (n &&
               (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\f' || *s == '\v')) {
            s++;
            n--;
        }
        while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r' ||
                     s[n - 1] == '\f' || s[n - 1] == '\v'))
            n--;
        size_t label_bytes = yyjson_get_len(label), total = label_bytes + 2 + n;
        char *text = alc->malloc(alc->ctx, total + 1);
        if (!text)
            return NULL;
        memcpy(text, yyjson_get_str(label), label_bytes);
        memcpy(text + label_bytes, ": ", 2);
        memcpy(text + label_bytes + 2, s, n);
        yyjson_mut_val *out = yyjson_mut_strncpy(doc, text, total);
        alc->free(alc->ctx, text);
        return out;
    }
    yyjson_mut_val *object = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, object, "label", yyjson_val_mut_copy(doc, label));
    yyjson_mut_obj_add_val(doc, object, "description", yyjson_val_mut_copy(doc, description));
    return object;
}

static bool jb_openjev_decisions(const jb_openjev_policy *p, yyjson_val *root, jb_openjev_errors *e,
                                 jb_openjev_reply *reply) {
    if (!yyjson_is_obj(root)) {
        jb_openjev_fail(e, root, NULL, "model_attributes_type", jb_openjev_object_message,
                        JB_CTX_NONE, 0);
        return true;
    }
    (void)jb_openjev_string_field(e, root, "model", true);
    yyjson_val *input = yyjson_obj_get(root, "input");
    if (!input)
        jb_openjev_missing(e, root, "input");
    else
        jb_openjev_decision_input(e, input);
    yyjson_val *questions;
    jb_openjev_list_min(e, root, "questions", &questions);
    if (questions) {
        jb_openjev_push_name(e, "questions");
        size_t i, count;
        yyjson_val *q;
        yyjson_arr_foreach(questions, i, count, q) {
            jb_openjev_push_index(e, (int64_t)i);
            jb_openjev_decision_question(e, q);
            jb_openjev_pop(e);
        }
        jb_openjev_pop(e);
    }
    (void)jb_openjev_string_field(e, root, "safety_identifier", false);
    jb_openjev_options o;
    jb_openjev_options_check(e, root, &o);
    if (e->count || e->oom)
        return true;
    /* to_systemone: semantic errors carry their location as OpenAI's param. */
    /* Names are shown as up to 200 code points, each up to 4 bytes. */
    char message[1024], param[96], name[4 * 200 + 8];
    yyjson_mut_doc *doc = yyjson_mut_doc_new(p->alc);
    if (!doc)
        return false;
    yyjson_mut_val *body = yyjson_mut_obj(doc), *qs = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, body);
    bool images = false;
    size_t state_bytes = 0, texts = 0;
    if (yyjson_is_str(input)) {
        state_bytes = yyjson_get_len(input);
        texts = 1;
    } else {
        size_t i, count;
        yyjson_val *m;
        yyjson_arr_foreach(input, i, count, m) {
            yyjson_val *role = yyjson_obj_get(m, "role");
            if (!yyjson_equals_str(role, "user")) {
                char shown[4 * 100 + 8];
                jb_openjev_repr(shown, sizeof shown, yyjson_get_str(role),
                                jb_openjev_points(yyjson_get_str(role), yyjson_get_len(role), 100));
                snprintf(message, sizeof message, "input messages must have role 'user', not %s",
                         shown);
                snprintf(param, sizeof param, "input.%zu.role", i);
                yyjson_mut_doc_free(doc);
                return jb_openjev_oai_error(p, 400, NULL, message, param, reply);
            }
            yyjson_val *content = yyjson_obj_get(m, "content");
            if (yyjson_is_str(content)) {
                state_bytes += yyjson_get_len(content);
                texts++;
                continue;
            }
            size_t j, n;
            yyjson_val *part;
            yyjson_arr_foreach(content, j, n, part) {
                if (yyjson_equals_str(yyjson_obj_get(part, "type"), "input_text")) {
                    state_bytes += yyjson_get_len(yyjson_obj_get(part, "text"));
                    texts++;
                    continue;
                }
                yyjson_val *url = yyjson_obj_get(part, "image_url");
                if (yyjson_is_str(url) && yyjson_get_len(url) >= 5 &&
                    !memcmp(yyjson_get_str(url), "data:", 5)) {
                    images = true;
                    continue;
                }
                snprintf(param, sizeof param, "input.%zu.content.%zu", i, j);
                yyjson_mut_doc_free(doc);
                return jb_openjev_oai_error(p, 400, NULL,
                                            "an input_image must be a base64 data URL; hosted "
                                            "URLs and file_id are not supported",
                                            param, reply);
            }
        }
    }
    size_t i, count = yyjson_arr_size(questions);
    yyjson_val *q;
    /* Question names are unique; OpenJev reports the first repeat. */
    jb_openjev_span *names = p->alc->malloc(p->alc->ctx, (count ? count : 1) * sizeof *names);
    if (!names) {
        yyjson_mut_doc_free(doc);
        return false;
    }
    size_t named = 0, qn;
    yyjson_arr_foreach(questions, i, qn, q) {
        yyjson_val *qname = yyjson_obj_get(q, "name");
        if (yyjson_is_str(qname))
            names[named++] = (jb_openjev_span){yyjson_get_str(qname), yyjson_get_len(qname), i};
    }
    size_t repeat = jb_openjev_first_repeat(names, named), at = named;
    for (size_t k = 0; k < named; k++)
        if (names[k].index == repeat)
            at = k;
    if (at < named) {
        jb_openjev_repr(name, sizeof name, names[at].text,
                        jb_openjev_points(names[at].text, names[at].bytes, 200));
        snprintf(message, sizeof message, "question names must be unique: %s", name);
        snprintf(param, sizeof param, "questions.%zu.name", repeat);
        p->alc->free(p->alc->ctx, names);
        yyjson_mut_doc_free(doc);
        return jb_openjev_oai_error(p, 400, NULL, message, param, reply);
    }
    p->alc->free(p->alc->ctx, names);
    yyjson_arr_foreach(questions, i, qn, q) {
        yyjson_val *qname = yyjson_obj_get(q, "name");
        char key[24];
        snprintf(key, sizeof key, "%zu", i);
        yyjson_mut_val *out = yyjson_mut_obj(doc);
        yyjson_mut_obj_add(qs, yyjson_mut_strcpy(doc, key), out);
        yyjson_val *type = yyjson_obj_get(q, "type");
        yyjson_val *instructions = yyjson_obj_get(q, "instructions");
        yyjson_mut_val *copied =
            instructions ? yyjson_val_mut_copy(doc, instructions) : yyjson_mut_null(doc);
        if (yyjson_equals_str(type, "predicate")) {
            yyjson_mut_obj_add_str(doc, out, "type", "noul");
            yyjson_mut_obj_add_val(doc, out, "instructions", copied);
            continue;
        }
        if (yyjson_equals_str(type, "choice")) {
            yyjson_val *choices = yyjson_obj_get(q, "choices");
            size_t n = yyjson_arr_size(choices);
            snprintf(param, sizeof param, "questions.%zu.choices", i);
            if (n > JB_OPENJEV_CHOICES) {
                yyjson_mut_doc_free(doc);
                return jb_openjev_oai_error(
                    p, 400, NULL, "Too many choices. Must have at most 255 choices.", param, reply);
            }
            jb_openjev_key keys[JB_OPENJEV_CHOICES];
            jb_openjev_choice_keys(choices, keys);
            for (size_t a = 0; a < n; a++)
                for (size_t b = 0; b < a; b++)
                    if (keys[a].bytes == keys[b].bytes &&
                        !memcmp(keys[a].text, keys[b].text, keys[a].bytes)) {
                        if (yyjson_is_str(qname))
                            jb_openjev_repr(name, sizeof name, yyjson_get_str(qname),
                                            jb_openjev_points(yyjson_get_str(qname),
                                                              yyjson_get_len(qname), 200));
                        else
                            snprintf(name, sizeof name, "%zu", i);
                        snprintf(message, sizeof message,
                                 "choice values must be unique in question %s", name);
                        yyjson_mut_doc_free(doc);
                        return jb_openjev_oai_error(p, 400, NULL, message, param, reply);
                    }
            yyjson_mut_val *criteria = yyjson_mut_obj(doc);
            size_t c, m;
            yyjson_val *choice;
            yyjson_arr_foreach(choices, c, m, choice) {
                yyjson_val *description = yyjson_obj_get(choice, "description");
                yyjson_mut_obj_add(criteria, yyjson_mut_strncpy(doc, keys[c].text, keys[c].bytes),
                                   description ? yyjson_val_mut_copy(doc, description)
                                               : yyjson_mut_null(doc));
            }
            yyjson_mut_obj_add_str(doc, out, "type", "choice");
            yyjson_mut_obj_add_val(doc, out, "instructions", copied);
            yyjson_mut_obj_add_val(doc, out, "criteria", criteria);
            continue;
        }
        yyjson_mut_val *criteria = yyjson_mut_arr(doc);
        size_t l, m;
        yyjson_val *level;
        yyjson_arr_foreach(yyjson_obj_get(q, "levels"), l, m, level)
            yyjson_mut_arr_append(criteria, jb_openjev_level(p->alc, doc, level));
        yyjson_mut_obj_add_str(doc, out, "type", "score");
        yyjson_mut_obj_add_val(doc, out, "instructions", copied);
        yyjson_mut_obj_add_val(doc, out, "criteria", criteria);
    }
    /* The state: every text joined by a blank line. */
    size_t total = state_bytes + (texts ? 2 * (texts - 1) : 0);
    char *state = p->alc->malloc(p->alc->ctx, total + 1);
    if (!state) {
        yyjson_mut_doc_free(doc);
        return false;
    }
    /* As Python's "\n\n".join: a separator before every text but the first,
     * even after an empty one. */
    size_t used = 0, joined = 0;
    if (yyjson_is_str(input)) {
        memcpy(state, yyjson_get_str(input), state_bytes);
        used = state_bytes;
    } else {
        size_t mi, mn;
        yyjson_val *m;
        yyjson_arr_foreach(input, mi, mn, m) {
            yyjson_val *content = yyjson_obj_get(m, "content");
            size_t j, n;
            yyjson_val *part;
            if (yyjson_is_str(content)) {
                if (joined++)
                    memcpy(state + used, "\n\n", 2), used += 2;
                memcpy(state + used, yyjson_get_str(content), yyjson_get_len(content));
                used += yyjson_get_len(content);
                continue;
            }
            yyjson_arr_foreach(content, j, n, part) {
                if (!yyjson_equals_str(yyjson_obj_get(part, "type"), "input_text"))
                    continue;
                yyjson_val *text = yyjson_obj_get(part, "text");
                if (joined++)
                    memcpy(state + used, "\n\n", 2), used += 2;
                memcpy(state + used, yyjson_get_str(text), yyjson_get_len(text));
                used += yyjson_get_len(text);
            }
        }
    }
    yyjson_mut_obj_add_val(doc, body, "model",
                           yyjson_val_mut_copy(doc, yyjson_obj_get(root, "model")));
    yyjson_mut_obj_add_val(doc, body, "state", yyjson_mut_strncpy(doc, state, used));
    p->alc->free(p->alc->ctx, state);
    yyjson_mut_obj_add_val(doc, body, "questions", qs);
    static const char *const options[] = {"steps", "samples", "think", "sequential", "priority"};
    for (size_t k = 0; k < sizeof options / sizeof *options; k++) {
        yyjson_val *v = yyjson_obj_get(root, options[k]);
        if (v && !yyjson_is_null(v))
            yyjson_mut_obj_add_val(doc, body, options[k], yyjson_val_mut_copy(doc, v));
    }
    bool refused;
    if (!jb_openjev_semantic(p, JB_HTTP_ROUTE_DECISIONS, yyjson_obj_get(root, "model"), count, &o,
                             images, reply, &refused)) {
        yyjson_mut_doc_free(doc);
        return false;
    }
    if (refused) {
        yyjson_mut_doc_free(doc);
        return true;
    }
    reply->status = 0;
    bool ok = jb_openjev_write(p, doc, reply);
    yyjson_mut_doc_free(doc);
    return ok;
}

bool jb_openjev_request(const jb_openjev_policy *p, uint32_t route, const void *body, size_t bytes,
                        bool json_content, jb_openjev_reply *reply) {
    memset(reply, 0, sizeof *reply);
    if (!json_content && route != JB_HTTP_ROUTE_DECISIONS) {
        /* FastAPI validates the raw text against the model. */
        yyjson_mut_doc *d = yyjson_mut_doc_new(p->alc);
        if (!d)
            return false;
        yyjson_mut_val *top = yyjson_mut_obj(d), *list = yyjson_mut_arr(d),
                       *item = yyjson_mut_arr_add_obj(d, list), *loc = yyjson_mut_arr(d);
        yyjson_mut_doc_set_root(d, top);
        yyjson_mut_obj_add_val(d, top, "detail", list);
        yyjson_mut_arr_add_str(d, loc, "body");
        yyjson_mut_obj_add_str(d, item, "type", "model_attributes_type");
        yyjson_mut_obj_add_val(d, item, "loc", loc);
        yyjson_mut_obj_add_str(d, item, "msg", jb_openjev_object_message);
        /* The first 500 code points of the raw body; a byte that is not valid
         * UTF-8 is shown as U+FFFD, as Python decodes with errors="replace". */
        char shown[4 * 500];
        size_t used = 0;
        const unsigned char *raw = (const unsigned char *)(body ? body : "");
        for (size_t at = 0, points = 0; at < bytes && points < 500; points++) {
            size_t k = jb_openjev_utf8_sequence(raw + at, bytes - at);
            if (k)
                memcpy(shown + used, raw + at, k);
            else
                memcpy(shown + used, "\xef\xbf\xbd", 3);
            used += k ? k : 3;
            at += k ? k : 1;
        }
        yyjson_mut_obj_add_strncpy(d, item, "input", shown, used);
        reply->status = 422;
        bool ok = jb_openjev_write(p, d, reply);
        yyjson_mut_doc_free(d);
        return ok;
    }
    yyjson_read_err error;
    yyjson_doc *doc = yyjson_read_opts((char *)body, bytes, YYJSON_READ_NOFLAG, p->alc, &error);
    jb_openjev_errors e;
    memset(&e, 0, sizeof e);
    e.doc = yyjson_mut_doc_new(p->alc);
    e.list = e.doc ? yyjson_mut_arr(e.doc) : NULL;
    if (!e.list) {
        yyjson_doc_free(doc);
        yyjson_mut_doc_free(e.doc);
        return false;
    }
    bool ok = true;
    yyjson_val *root = doc ? yyjson_doc_get_root(doc) : NULL;
    int unambiguous = doc ? jb_openjev_unambiguous(p->alc, root, 0) : 0;
    if (unambiguous < 0) {
        yyjson_mut_doc_free(e.doc);
        yyjson_doc_free(doc);
        return false;
    }
    if (!doc || !unambiguous) {
        if (route == JB_HTTP_ROUTE_DECISIONS)
            ok = jb_openjev_oai_error(p, 400, NULL,
                                      doc ? "The request body has a duplicate key or is nested too "
                                            "deeply."
                                          : "The request body is not valid JSON.",
                                      NULL, reply);
        else {
            /* FastAPI: json_invalid at the error position, input {}. */
            yyjson_mut_doc *d = e.doc;
            yyjson_mut_val *item = yyjson_mut_obj(d), *loc = yyjson_mut_arr(d),
                           *ctx = yyjson_mut_obj(d);
            yyjson_mut_arr_add_str(d, loc, "body");
            yyjson_mut_arr_add_uint(d, loc, doc ? 0 : error.pos);
            yyjson_mut_obj_add_str(d, item, "type", "json_invalid");
            yyjson_mut_obj_add_val(d, item, "loc", loc);
            yyjson_mut_obj_add_str(d, item, "msg", "JSON decode error");
            yyjson_mut_obj_add_val(d, item, "input", yyjson_mut_obj(d));
            yyjson_mut_obj_add_strcpy(d, ctx, "error",
                                      doc ? "Duplicate object key or nesting too deep" : error.msg);
            yyjson_mut_obj_add_val(d, item, "ctx", ctx);
            yyjson_mut_arr_append(e.list, item);
            e.count = 1;
        }
    } else if (route == JB_HTTP_ROUTE_DECISIONS)
        ok = jb_openjev_decisions(p, root, &e, reply);
    else
        ok = jb_openjev_systemone(p, root, &e, reply);
    if (ok && !reply->body && reply->status == 0 && route == JB_HTTP_ROUTE_DECISIONS &&
        (e.count || e.unknown_tag))
        ok = jb_openjev_oai_error(p, 400, NULL, e.first_message, e.first_param, reply);
    else if (ok && !reply->body && route != JB_HTTP_ROUTE_DECISIONS && e.unknown_tag)
        ok = jb_openjev_error(p, route, 400, "api_usage_error", "Invalid request.", reply);
    else if (ok && !reply->body && route != JB_HTTP_ROUTE_DECISIONS && e.count) {
        yyjson_mut_val *top = yyjson_mut_obj(e.doc);
        yyjson_mut_doc_set_root(e.doc, top);
        yyjson_mut_obj_add_val(e.doc, top, "detail", e.list);
        reply->status = 422;
        ok = !e.oom && jb_openjev_write(p, e.doc, reply);
    }
    if (e.oom)
        ok = false;
    if (!ok)
        jb_openjev_reply_free(p, reply);
    yyjson_mut_doc_free(e.doc);
    yyjson_doc_free(doc);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* Rendering                                                                */

static yyjson_mut_val *jb_openjev_copy(yyjson_mut_doc *doc, yyjson_val *v, bool *ok) {
    if (!v) {
        *ok = false;
        return yyjson_mut_null(doc);
    }
    return yyjson_val_mut_copy(doc, v);
}

static bool jb_openjev_render_systemone(const jb_openjev_policy *p, yyjson_mut_doc *doc,
                                        yyjson_val *result) {
    bool ok = true;
    yyjson_val *answers = yyjson_obj_get(result, "answers"),
               *usage = yyjson_obj_get(result, "usage");
    if (!yyjson_is_obj(answers) || !yyjson_is_uint(yyjson_obj_get(usage, "input_tokens")))
        return false;
    yyjson_mut_val *root = yyjson_mut_obj(doc), *out = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "model", p->alias);
    yyjson_mut_obj_add_val(doc, root, "answers", out);
    size_t i, count;
    yyjson_val *key, *a;
    yyjson_obj_foreach(answers, i, count, key, a) {
        yyjson_val *type = yyjson_obj_get(a, "type");
        yyjson_mut_val *item = yyjson_mut_obj(doc);
        yyjson_mut_obj_add(out, yyjson_val_mut_copy(doc, key), item);
        yyjson_mut_obj_add_val(doc, item, "type", jb_openjev_copy(doc, type, &ok));
        if (yyjson_equals_str(type, "noul"))
            yyjson_mut_obj_add_val(doc, item, "noul",
                                   jb_openjev_copy(doc, yyjson_obj_get(a, "noul"), &ok));
        else if (yyjson_equals_str(type, "choice")) {
            static const char *const fields[] = {"choice", "probabilities", "confidence"};
            for (size_t f = 0; f < 3; f++)
                yyjson_mut_obj_add_val(doc, item, fields[f],
                                       jb_openjev_copy(doc, yyjson_obj_get(a, fields[f]), &ok));
        } else if (yyjson_equals_str(type, "score")) {
            static const char *const fields[] = {"score", "legend", "probabilities", "confidence"};
            for (size_t f = 0; f < 4; f++)
                yyjson_mut_obj_add_val(doc, item, fields[f],
                                       jb_openjev_copy(doc, yyjson_obj_get(a, fields[f]), &ok));
        } else
            ok = false;
    }
    yyjson_mut_val *u = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "usage", u);
    yyjson_mut_obj_add_uint(doc, u, "input_tokens",
                            yyjson_get_uint(yyjson_obj_get(usage, "input_tokens")));
    yyjson_mut_obj_add_uint(doc, u, "output_tokens", 0);
    return ok;
}

static bool jb_openjev_render_decisions(const jb_openjev_policy *p, yyjson_mut_doc *doc,
                                        yyjson_val *request, yyjson_val *result) {
    bool ok = true;
    yyjson_val *answers = yyjson_obj_get(result, "answers"),
               *usage = yyjson_obj_get(result, "usage"),
               *questions = yyjson_obj_get(request, "questions");
    if (!yyjson_is_obj(answers) || !yyjson_is_arr(questions) ||
        !yyjson_is_uint(yyjson_obj_get(usage, "input_tokens")))
        return false;
    yyjson_mut_val *root = yyjson_mut_obj(doc), *out = yyjson_mut_arr(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "model", p->alias);
    yyjson_mut_obj_add_val(doc, root, "answers", out);
    size_t i, count;
    yyjson_val *q;
    yyjson_arr_foreach(questions, i, count, q) {
        char key[24];
        snprintf(key, sizeof key, "%zu", i);
        yyjson_val *a = yyjson_obj_get(answers, key), *type = yyjson_obj_get(q, "type"),
                   *name = yyjson_obj_get(q, "name");
        if (!yyjson_is_obj(a))
            return false;
        yyjson_mut_val *item = yyjson_mut_arr_add_obj(doc, out);
        yyjson_mut_obj_add_val(doc, item, "type", yyjson_val_mut_copy(doc, type));
        if (yyjson_is_str(name))
            yyjson_mut_obj_add_val(doc, item, "name", yyjson_val_mut_copy(doc, name));
        yyjson_val *probabilities = yyjson_obj_get(a, "probabilities");
        if (yyjson_equals_str(type, "predicate")) {
            yyjson_mut_obj_add_val(doc, item, "probability",
                                   jb_openjev_copy(doc, yyjson_obj_get(a, "noul"), &ok));
            continue;
        }
        yyjson_mut_val *list = yyjson_mut_arr(doc);
        if (yyjson_equals_str(type, "choice")) {
            yyjson_val *choices = yyjson_obj_get(q, "choices"),
                       *chosen = yyjson_obj_get(a, "choice");
            size_t n = yyjson_arr_size(choices);
            if (n > JB_OPENJEV_CHOICES || !yyjson_is_str(chosen))
                return false;
            jb_openjev_key keys[JB_OPENJEV_CHOICES];
            jb_openjev_choice_keys(choices, keys);
            size_t c, m, index = n;
            yyjson_val *choice;
            for (c = 0; c < n && index == n; c++)
                if (keys[c].bytes == yyjson_get_len(chosen) &&
                    !memcmp(keys[c].text, yyjson_get_str(chosen), keys[c].bytes))
                    index = c;
            if (index == n)
                return false;
            yyjson_mut_obj_add_val(
                doc, item, "choice",
                yyjson_val_mut_copy(doc, yyjson_obj_get(yyjson_arr_get(choices, index), "value")));
            yyjson_arr_foreach(choices, c, m, choice) {
                yyjson_mut_val *entry = yyjson_mut_arr_add_obj(doc, list);
                yyjson_mut_obj_add_val(doc, entry, "value",
                                       yyjson_val_mut_copy(doc, yyjson_obj_get(choice, "value")));
                yyjson_val *pv = yyjson_obj_getn(probabilities, keys[c].text, keys[c].bytes);
                yyjson_mut_obj_add_val(doc, entry, "probability",
                                       pv ? yyjson_val_mut_copy(doc, pv)
                                          : yyjson_mut_real(doc, 0.0));
            }
            yyjson_mut_obj_add_val(doc, item, "probabilities", list);
        } else {
            yyjson_mut_obj_add_val(doc, item, "score",
                                   jb_openjev_copy(doc, yyjson_obj_get(a, "score"), &ok));
            size_t l, m;
            yyjson_val *level;
            yyjson_arr_foreach(yyjson_obj_get(q, "levels"), l, m, level) {
                char index[24];
                snprintf(index, sizeof index, "%zu", l);
                yyjson_mut_val *entry = yyjson_mut_arr_add_obj(doc, list);
                yyjson_mut_obj_add_uint(doc, entry, "value", l);
                yyjson_mut_obj_add_val(doc, entry, "label",
                                       yyjson_val_mut_copy(doc, yyjson_obj_get(level, "label")));
                yyjson_val *pv = yyjson_obj_get(probabilities, index);
                yyjson_mut_obj_add_val(doc, entry, "probability",
                                       pv ? yyjson_val_mut_copy(doc, pv)
                                          : yyjson_mut_real(doc, 0.0));
            }
            yyjson_mut_obj_add_val(doc, item, "probabilities", list);
        }
        yyjson_mut_obj_add_val(doc, item, "confidence",
                               jb_openjev_copy(doc, yyjson_obj_get(a, "confidence"), &ok));
    }
    uint64_t input = yyjson_get_uint(yyjson_obj_get(usage, "input_tokens"));
    yyjson_mut_val *u = yyjson_mut_obj(doc), *in = yyjson_mut_obj(doc), *outd = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "usage", u);
    yyjson_mut_obj_add_uint(doc, u, "input_tokens", input);
    yyjson_mut_obj_add_val(doc, u, "input_tokens_details", in);
    yyjson_mut_obj_add_uint(doc, in, "cached_tokens", 0);
    yyjson_mut_obj_add_uint(doc, in, "cache_write_tokens", 0);
    yyjson_mut_obj_add_uint(doc, u, "output_tokens", 0);
    yyjson_mut_obj_add_val(doc, u, "output_tokens_details", outd);
    yyjson_mut_obj_add_uint(doc, outd, "reasoning_tokens", 0);
    yyjson_mut_obj_add_uint(doc, u, "total_tokens", input);
    return ok;
}

bool jb_openjev_result(const jb_openjev_policy *p, uint32_t route, const void *original,
                       size_t original_bytes, const void *result, size_t result_bytes,
                       jb_openjev_reply *reply) {
    memset(reply, 0, sizeof *reply);
    yyjson_doc *r =
        yyjson_read_opts((char *)result, result_bytes, YYJSON_READ_NOFLAG, p->alc, NULL);
    yyjson_doc *q =
        route == JB_HTTP_ROUTE_DECISIONS
            ? yyjson_read_opts((char *)original, original_bytes, YYJSON_READ_NOFLAG, p->alc, NULL)
            : NULL;
    yyjson_mut_doc *doc = yyjson_mut_doc_new(p->alc);
    bool ok = r && doc && (route != JB_HTTP_ROUTE_DECISIONS || q);
    if (ok)
        ok = route == JB_HTTP_ROUTE_DECISIONS
                 ? jb_openjev_render_decisions(p, doc, yyjson_doc_get_root(q),
                                               yyjson_doc_get_root(r))
                 : jb_openjev_render_systemone(p, doc, yyjson_doc_get_root(r));
    if (ok) {
        reply->status = 200;
        ok = jb_openjev_write(p, doc, reply);
    }
    yyjson_mut_doc_free(doc);
    yyjson_doc_free(q);
    yyjson_doc_free(r);
    return ok;
}
