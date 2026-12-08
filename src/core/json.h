/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CORE_JSON_H
#define JB_CORE_JSON_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

enum { JT_UNDEF, JT_OBJECT, JT_ARRAY, JT_STRING, JT_PRIMITIVE };

typedef struct {
    int type, start, end, parent, size;
} JTok;

typedef struct {
    const char *s;
    size_t n, pos;
    JTok *t;
    int nt, cap, depth;
} JParser;

JB_INTERNAL JTok *json_tokens(const char *s, size_t n, int *nt);
JB_INTERNAL int jt_eq(const char *j, const JTok *t, const char *z);
JB_INTERNAL int jt_literal(const char *j, const JTok *t, const char *z);
JB_INTERNAL int jt_obj_get(const char *j, JTok *t, int nt, int obj, const char *key);
JB_INTERNAL int jt_nonnegative_int(const char *j, const JTok *t, const char *name);
JB_INTERNAL size_t jt_string_copy(const char *j, const JTok *t, char *out);
JB_INTERNAL char *jt_string(const char *j, const JTok *t);

#endif
