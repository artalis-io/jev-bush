/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 apps/serve/serve_log.h; shared-component candidate. */
#ifndef JB_SERVE_LOG_H
#define JB_SERVE_LOG_H
#include <serving/jb_http.h>
typedef struct jb_serve_log jb_serve_log;
/* Composition-root sink, not a serving/provider dependency. fd is borrowed.
 * One serialized loop calls observe; one owned writer consumes the SPSC queue.
 * stop requires the producer to be quiescent. */
jb_serve_log *jb_serve_log_start(int fd);
int jb_serve_log_observe(void *, const jb_http_observation *);
/* Best-effort 100ms flush, then cancel/join only the diagnostics writer at its
 * write cancellation point. No GPU/request resources enter that thread. Never
 * free live writer state. Call after the serving sink can no longer be invoked. */
int jb_serve_log_stop(jb_serve_log **);
/* Pure bounded JSONL formatter. Zero rejects invalid labels or insufficient space. */
size_t jb_serve_log_format(const jb_http_observation *, char *, size_t);
int jb_serve_log_namespace(char out[33]);
#endif
