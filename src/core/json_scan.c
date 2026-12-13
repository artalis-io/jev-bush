/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* The JSON tokenizer without the library's error frames: errors come back as
 * a message, memory through the caller's grow callback, and nothing else here
 * calls into the library. core/json.c wraps it with die() and the tracked
 * allocator; jb-mcp links this file alone. Messages and the order in which
 * errors are found are the library's. */
#include "core/internal.h"

typedef struct {
    JsonScan *scan;
    const char *s;
    size_t n, pos;
    JTok *t;
    int nt, cap, depth;
} JsonParser;

/* Every failure records its message and unwinds through return codes. */
static int json_fail(JsonParser *p, const char *message) {
    snprintf(p->scan->message, sizeof p->scan->message, "%s", message);
    return -1;
}

static int json_new_token(JsonParser *p, int type, int start, int parent) {
    if (p->nt == p->cap) {
        if (p->cap > INT32_MAX / 2)
            return json_fail(p, "JSON token array size overflow");
        int cap = p->cap ? p->cap * 2 : 256;
        JTok *t = p->scan->grow(p->scan->context, p->t, (size_t)cap * sizeof *t);
        if (!t)
            return json_fail(p, "out of memory");
        p->t = t;
        p->cap = cap;
    }
    int i = p->nt++;
    p->t[i] = (JTok){type, start, -1, parent, 0, 0};
    if (parent >= 0)
        p->t[parent].size++;
    return i;
}

static int json_value(JsonParser *p, int parent);

static int json_primitive_valid(const char *s, size_t n) {
    if ((n == 4 && (!memcmp(s, "true", 4) || !memcmp(s, "null", 4))) ||
        (n == 5 && !memcmp(s, "false", 5)))
        return 1;
    size_t i = 0;
    if (i < n && s[i] == '-')
        i++;
    if (i >= n)
        return 0;
    if (s[i] == '0')
        i++;
    else {
        if (s[i] < '1' || s[i] > '9')
            return 0;
        while (i < n && isdigit((unsigned char)s[i]))
            i++;
    }
    if (i < n && s[i] == '.') {
        i++;
        size_t begin = i;
        while (i < n && isdigit((unsigned char)s[i]))
            i++;
        if (i == begin)
            return 0;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-'))
            i++;
        size_t begin = i;
        while (i < n && isdigit((unsigned char)s[i]))
            i++;
        if (i == begin)
            return 0;
    }
    return i == n;
}

static int json_string_token(JsonParser *p, int parent) {
    int i = json_new_token(p, JT_STRING, (int)++p->pos, parent);
    if (i < 0)
        return -1;
    while (p->pos < p->n) {
        unsigned char c = (unsigned char)p->s[p->pos++];
        if (c == '\"') {
            p->t[i].end = (int)p->pos - 1;
            return i;
        }
        if (c == '\\') {
            if (p->pos >= p->n)
                return json_fail(p, "bad JSON escape");
            c = (unsigned char)p->s[p->pos++];
            if (c == 'u') {
                for (int k = 0; k < 4; k++)
                    if (p->pos >= p->n || !isxdigit((unsigned char)p->s[p->pos++]))
                        return json_fail(p, "bad JSON unicode escape");
            } else if (!c || !strchr("\"\\/bfnrt", c))
                return json_fail(p, "bad JSON escape");
        } else if (c < 0x20)
            return json_fail(p, "control byte in JSON string");
    }
    return json_fail(p, "unterminated JSON string");
}

/* JSON's four whitespace bytes only; isspace would also take \v and \f,
 * which Python's json and yyjson refuse. */
static int json_is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static void json_space(JsonParser *p) {
    while (p->pos < p->n && json_is_space(p->s[p->pos]))
        p->pos++;
}

static int json_value(JsonParser *p, int parent) {
    json_space(p);
    if (p->pos >= p->n)
        return json_fail(p, "missing JSON value");
    char c = p->s[p->pos];
    if (c == '\"')
        return json_string_token(p, parent);
    if (c == '{' || c == '[') {
        int ty = c == '{' ? JT_OBJECT : JT_ARRAY, i = json_new_token(p, ty, (int)p->pos++, parent);
        if (i < 0)
            return -1;
        if (++p->depth > p->scan->max_depth)
            return json_fail(p, "JSON nesting too deep");
        while (1) {
            json_space(p);
            if (p->pos >= p->n)
                return json_fail(p, "unterminated JSON container");
            if (p->s[p->pos] == (ty == JT_OBJECT ? '}' : ']')) {
                p->t[i].end = (int)++p->pos;
                p->depth--;
                return i;
            }
            if (p->t[i].size) {
                if (p->s[p->pos++] != ',')
                    return json_fail(p, "expected JSON comma");
                json_space(p);
            }
            if (ty == JT_OBJECT) {
                if (p->pos >= p->n || p->s[p->pos] != '\"')
                    return json_fail(p, "JSON object key must be a string");
                if (json_string_token(p, i) < 0)
                    return -1;
                json_space(p);
                if (p->pos >= p->n || p->s[p->pos++] != ':')
                    return json_fail(p, "expected JSON colon");
            }
            if (json_value(p, i) < 0)
                return -1;
        }
    }
    int i = json_new_token(p, JT_PRIMITIVE, (int)p->pos, parent);
    if (i < 0)
        return -1;
    while (p->pos < p->n && !json_is_space(p->s[p->pos]) && !strchr(",]}:", p->s[p->pos]))
        p->pos++;
    p->t[i].end = (int)p->pos;
    if (p->t[i].end == p->t[i].start)
        return json_fail(p, "bad JSON primitive");
    if (!json_primitive_valid(p->s + p->t[i].start, (size_t)(p->t[i].end - p->t[i].start)))
        return json_fail(p, "bad JSON primitive");
    return i;
}

static unsigned json_hex4(const char *s) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        v <<= 4;
        v += (unsigned)(s[i] <= '9' ? s[i] - '0' : (tolower((unsigned char)s[i]) - 'a' + 10));
    }
    return v;
}

static int json_put_utf8(uint32_t c, char *z) {
    if (c <= 0x7f) {
        z[0] = (char)c;
        return 1;
    }
    if (c <= 0x7ff) {
        z[0] = (char)(0xc0 | c >> 6);
        z[1] = (char)(0x80 | (c & 63));
        return 2;
    }
    if (c <= 0xffff) {
        z[0] = (char)(0xe0 | c >> 12);
        z[1] = (char)(0x80 | ((c >> 6) & 63));
        z[2] = (char)(0x80 | (c & 63));
        return 3;
    }
    z[0] = (char)(0xf0 | c >> 18);
    z[1] = (char)(0x80 | ((c >> 12) & 63));
    z[2] = (char)(0x80 | ((c >> 6) & 63));
    z[3] = (char)(0x80 | (c & 63));
    return 4;
}

/* The same acceptance as the library's next_cp(): shortest form, no
 * surrogates, nothing above U+10FFFF. */
JB_INTERNAL int json_utf8_valid(const char *text, size_t n) {
    const unsigned char *s = (const unsigned char *)text;
    for (size_t i = 0; i < n;) {
        size_t p = i++;
        uint32_t c = s[p];
        if (c < 0x80)
            continue;
        int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc2 ? 1 : -1;
        if (more < 0 || p + (size_t)more >= n)
            return 0;
        uint32_t v = c & (0x7f >> more);
        for (int k = 0; k < more; k++) {
            unsigned q = s[i++];
            if ((q & 0xc0) != 0x80)
                return 0;
            v = (v << 6) | (q & 63);
        }
        if ((more == 1 && v < 0x80) || (more == 2 && v < 0x800) || (more == 3 && v < 0x10000) ||
            v > 0x10ffff || (v >= 0xd800 && v <= 0xdfff))
            return 0;
    }
    return 1;
}

JB_INTERNAL const char *json_decode(const char *j, const JTok *t, char *out, size_t *length) {
    char *o = out;
    if (t->type != JT_STRING) {
        size_t n = (size_t)(t->end - t->start);
        memcpy(out, j + t->start, n);
        out[n] = 0;
        *length = n;
        return NULL;
    }
    for (int i = t->start; i < t->end; i++) {
        unsigned c = (unsigned char)j[i];
        if (c != '\\') {
            *o++ = (char)c;
            continue;
        }
        c = (unsigned char)j[++i];
        if (c == 'u') {
            uint32_t u = json_hex4(j + i + 1);
            i += 4;
            if (u >= 0xd800 && u <= 0xdbff) {
                if (i + 6 >= t->end || j[i + 1] != '\\' || j[i + 2] != 'u')
                    return "unpaired JSON surrogate";
                uint32_t v = json_hex4(j + i + 3);
                if (v < 0xdc00 || v > 0xdfff)
                    return "unpaired JSON surrogate";
                u = 0x10000 + ((u - 0xd800) << 10) + (v - 0xdc00);
                i += 6;
            } else if (u >= 0xdc00 && u <= 0xdfff)
                return "unpaired JSON surrogate";
            else if (!u)
                return "NUL in JSON string is unsupported";
            o += json_put_utf8(u, o);
        } else {
            switch (c) {
            case 'b':
                *o++ = '\b';
                break;
            case 'f':
                *o++ = '\f';
                break;
            case 'n':
                *o++ = '\n';
                break;
            case 'r':
                *o++ = '\r';
                break;
            case 't':
                *o++ = '\t';
                break;
            default:
                *o++ = (char)c;
            }
        }
    }
    *o = 0;
    *length = (size_t)(o - out);
    return json_utf8_valid(out, *length) ? NULL : "invalid UTF-8";
}

/* A long key is cut at a byte; drop a character cut in half. */
static void json_message_trim(char *s) {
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

static int json_compare(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int json_size_add(JsonParser *p, size_t *total, size_t n) {
    if (n > SIZE_MAX - *total)
        return json_fail(p, "allocation size overflow");
    *total += n;
    return 0;
}

/* Duplicate keys are rejected: lookups would take the first value where
 * Python's json keeps the last, and canonical seeds would diverge. An
 * object's size counts keys and values, so every object with two or more
 * members is checked. */
static int json_check_keys(JsonParser *p) {
    JsonScan *scan = p->scan;
    const JTok *t = p->t;
    int nt = p->nt, cap = 0, status = 0;
    char **keys = NULL;
    for (int obj = 0; obj < nt && !status; obj++) {
        if (t[obj].type != JT_OBJECT || t[obj].size < 4)
            continue;
        int nk = 0;
        size_t slab_bytes = 0;
        /* Keys only: each value's subtree is stepped over, so the check is
         * linear however deep the nesting. */
        for (int i = obj + 1; i < t[obj].skip && !status; i = t[i + 1].skip) {
            if (nk == cap) {
                if (cap > INT32_MAX / 2) {
                    status = json_fail(p, "JSON key array size overflow");
                    break;
                }
                int grown = cap ? cap * 2 : 64;
                char **k = scan->grow(scan->context, keys, (size_t)grown * sizeof *keys);
                if (!k) {
                    status = json_fail(p, "out of memory");
                    break;
                }
                keys = k;
                cap = grown;
            }
            size_t key_bytes = (size_t)(t[i].end - t[i].start);
            if (key_bytes > (SIZE_MAX - 1) / 3)
                status = json_fail(p, "allocation size overflow");
            else
                status = json_size_add(p, &slab_bytes, key_bytes * 3 + 1);
            nk++;
        }
        if (status)
            break;
        char local_slab[4096];
        char *slab = local_slab;
        if (slab_bytes > sizeof local_slab &&
            !(slab = scan->grow(scan->context, NULL, slab_bytes))) {
            status = json_fail(p, "out of memory");
            break;
        }
        char *cursor = slab;
        nk = 0;
        for (int i = obj + 1; i < t[obj].skip; i = t[i + 1].skip) {
            size_t length;
            const char *error = json_decode(p->s, &t[i], cursor, &length);
            if (error) {
                status = json_fail(p, error);
                break;
            }
            keys[nk++] = cursor;
            cursor += length + 1;
        }
        if (!status) {
            if (nk > 1)
                qsort(keys, (size_t)nk, sizeof *keys, json_compare);
            for (int i = 1; i < nk; i++)
                if (!strcmp(keys[i - 1], keys[i])) {
                    snprintf(scan->message, sizeof scan->message, "duplicate JSON object key: %s",
                             keys[i]);
                    json_message_trim(scan->message);
                    status = -1;
                    break;
                }
        }
        if (slab != local_slab)
            scan->grow(scan->context, slab, 0);
    }
    if (keys)
        scan->grow(scan->context, keys, 0);
    return status;
}

/* Optional: decode every string now, so a consumer can trust them all. */
static int json_check_strings(JsonParser *p) {
    size_t longest = 0;
    for (int i = 0; i < p->nt; i++)
        if (p->t[i].type == JT_STRING && (size_t)(p->t[i].end - p->t[i].start) > longest)
            longest = (size_t)(p->t[i].end - p->t[i].start);
    /* Decoding never lengthens a string: an escape is at least as long as
     * the UTF-8 it stands for. */
    char *buffer = p->scan->grow(p->scan->context, NULL, longest + 1);
    if (!buffer)
        return json_fail(p, "out of memory");
    int status = 0;
    for (int i = 0; i < p->nt && !status; i++)
        if (p->t[i].type == JT_STRING) {
            size_t length;
            const char *error = json_decode(p->s, &p->t[i], buffer, &length);
            if (error)
                status = json_fail(p, error);
        }
    p->scan->grow(p->scan->context, buffer, 0);
    return status;
}

JB_INTERNAL int json_scan(JsonScan *scan, const char *s, size_t n, JTok **tokens, int *count) {
    JsonParser parser = {scan, s, n, 0, NULL, 0, 0, 0};
    JsonParser *p = &parser;
    int status = 0;
    scan->message[0] = 0;
    /* Token offsets are int; every caller also enforces this limit earlier. */
    if (n > scan->max_bytes || n > (size_t)INT32_MAX)
        status = json_fail(p, "JSON input is too large");
    else if (json_value(p, -1) < 0)
        status = -1;
    else {
        json_space(p);
        if (p->pos != n)
            status = json_fail(p, "trailing JSON data");
        else {
            /* Children follow their parent, so one backward pass gives each
             * token the end of its subtree. */
            for (int i = p->nt - 1; i >= 0; i--) {
                if (!p->t[i].skip)
                    p->t[i].skip = i + 1;
                int parent = p->t[i].parent;
                if (parent >= 0 && p->t[i].skip > p->t[parent].skip)
                    p->t[parent].skip = p->t[i].skip;
            }
            status = json_check_keys(p);
        }
        if (!status && scan->check_strings)
            status = json_check_strings(p);
    }
    if (status) {
        if (p->t)
            scan->grow(scan->context, p->t, 0);
        *tokens = NULL;
        *count = 0;
        return -1;
    }
    *tokens = p->t;
    *count = p->nt;
    return 0;
}
