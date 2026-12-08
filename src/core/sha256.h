/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CORE_SHA256_H
#define JB_CORE_SHA256_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

JB_INTERNAL void dg_sha256(const uint8_t *p, size_t n, uint8_t out[32]);
JB_INTERNAL int dg_sha256_matches(const uint8_t digest[32], const char *hex);

#endif
