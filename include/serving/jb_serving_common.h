/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* The two primitives the copied serving contracts need beyond jb_infer.h.
 * Inkleberry Finn keeps them in ifn_infer.h; a shared serving library would
 * own this header (docs/design/shared-serving-components.md). */
#ifndef JB_SERVING_COMMON_H
#define JB_SERVING_COMMON_H
#include <jb_infer.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef void *(*jb_serving_allocate_fn)(void *, size_t);
typedef void (*jb_serving_release_fn)(void *, void *);

/* Same layout as Inkleberry's ifn_infer_allocator: storage is aligned for
 * every C type, and the context outlives every allocation made through it. */
typedef struct {
    void *context;
    jb_serving_allocate_fn allocate;
    jb_serving_release_fn release;
} jb_serving_allocator;

#ifdef __cplusplus
}
#endif
#endif
