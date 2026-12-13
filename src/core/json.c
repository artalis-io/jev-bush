/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

/* The tokenizer is core/json_scan.c; these wrappers give it the tracked
 * allocator and turn its errors into die(), as before the split. */
static void *json_grow(void *context, void *pointer, size_t bytes) {
    (void)context;
    if (!bytes) {
        jb_release(pointer);
        return NULL;
    }
    return xrealloc(pointer, bytes);
}

JB_INTERNAL JTok *json_tokens(const char *s, size_t n, int *nt) {
    JsonScan scan = {json_grow, NULL, JB_MAX_JSON, JB_MAX_DEPTH, 0, {0}};
    JTok *t;
    if (json_scan(&scan, s, n, &t, nt))
        die(scan.message);
    return t;
}

JB_INTERNAL int jt_eq(const char *j, const JTok *t, const char *z) {
    if (t->type != JT_STRING)
        return 0;
    size_t n = (size_t)(t->end - t->start);
    if (!memchr(j + t->start, '\\', n))
        return n == strlen(z) && !memcmp(j + t->start, z, n);
    char *s = jt_string(j, t);
    int eq = !strcmp(s, z);
    jb_release(s);
    return eq;
}

JB_INTERNAL int jt_literal(const char *j, const JTok *t, const char *z) {
    return t->type == JT_PRIMITIVE && t->end - t->start == (int)strlen(z) &&
           !memcmp(j + t->start, z, strlen(z));
}

JB_INTERNAL int jt_obj_get(const char *j, JTok *t, int nt, int obj, const char *key) {
    if (obj < 0 || obj >= nt || t[obj].type != JT_OBJECT)
        return -1;
    for (int i = obj + 1; i + 1 < nt; i++) {
        if (t[i].parent < obj)
            break;
        if (t[i].parent == obj && t[i].type == JT_STRING) {
            if (jt_eq(j, &t[i], key))
                return i + 1;
            i++;
        }
    }
    return -1;
}

JB_INTERNAL int jt_nonnegative_int(const char *j, const JTok *t, const char *name) {
    if (t->type != JT_PRIMITIVE || t->end <= t->start || t->end - t->start > 9)
        die2("expected non-negative integer", name);
    int v = 0;
    for (int i = t->start; i < t->end; i++) {
        if (j[i] < '0' || j[i] > '9')
            die2("expected non-negative integer", name);
        v = v * 10 + j[i] - '0';
    }
    return v;
}

JB_INTERNAL size_t jt_string_copy(const char *j, const JTok *t, char *out) {
    size_t n;
    const char *error = json_decode(j, t, out, &n);
    if (error)
        die(error);
    return n;
}

JB_INTERNAL char *jt_string(const char *j, const JTok *t) {
    size_t capacity = (size_t)(t->end - t->start) * 3 + 1;
    char *z = xmalloc(capacity);
    (void)jt_string_copy(j, t, z);
    return z;
}
