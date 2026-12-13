/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CORE_JSON_H
#define JB_CORE_JSON_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

enum { JT_UNDEF, JT_OBJECT, JT_ARRAY, JT_STRING, JT_PRIMITIVE };

/* skip is the index just past the token's subtree, so a walk over an
 * object's members or an array's elements goes from sibling to sibling. */
typedef struct {
    int type, start, end, parent, size, skip;
} JTok;

/* json_scan() reports errors in message instead of calling die(), and gets
 * memory from grow: grow(context, pointer, bytes) resizes like realloc, and
 * frees when bytes is 0; NULL means out of memory. check_strings also decodes
 * every string, refusing bad escapes, surrogates and UTF-8 before any use. */
typedef void *(*JsonGrow)(void *context, void *pointer, size_t bytes);

typedef struct {
    JsonGrow grow;
    void *context;
    size_t max_bytes;
    int max_depth, check_strings;
    char message[256];
} JsonScan;

JB_INTERNAL int json_scan(JsonScan *scan, const char *s, size_t n, JTok **tokens, int *count);
JB_INTERNAL const char *json_decode(const char *j, const JTok *t, char *out, size_t *length);
JB_INTERNAL int json_utf8_valid(const char *s, size_t n);

JB_INTERNAL JTok *json_tokens(const char *s, size_t n, int *nt);
JB_INTERNAL int jt_eq(const char *j, const JTok *t, const char *z);
JB_INTERNAL int jt_literal(const char *j, const JTok *t, const char *z);
JB_INTERNAL int jt_obj_get(const char *j, JTok *t, int nt, int obj, const char *key);
JB_INTERNAL int jt_nonnegative_int(const char *j, const JTok *t, const char *name);
JB_INTERNAL size_t jt_string_copy(const char *j, const JTok *t, char *out);
JB_INTERNAL char *jt_string(const char *j, const JTok *t);

#endif
