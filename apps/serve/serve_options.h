/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 23eecb5 apps/serve/serve_options.h; shared-component candidate.
 * Adapted: JB_SERVE_* knobs, per-shard weight hashes, the device and CUDA math
 * mode instead of GPU profiles; no policy knobs.
 * Composition-root policy only; no native engine or concrete transport types. */
#ifndef JB_SERVE_OPTIONS_H
#define JB_SERVE_OPTIONS_H
#include <stddef.h>
#include <stdint.h>

#define JB_SERVE_MAX_SHARDS 64

typedef struct {
    const char *model, *model_name, *key, *build_id;
    char credential[257];
    const char *tokenizer_sha256;
    /* JB_WEIGHTS_SHA256: comma-separated, one per shard in shard order. */
    const char *shard_sha256[JB_SERVE_MAX_SHARDS];
    uint32_t shards, prefix_cache, max_questions;
    uint32_t port, connections, retained, queued, per_principal;
    uint32_t queue_ms, deadline_ms, stall_ms, shutdown_ms;
    /* JB_SERVE_DEVICE cpu (default) or cuda; cuda needs a CUDA build and
     * CUDA_VISIBLE_DEVICES set to one GPU UUID. JB_SERVE_CUDA_MATH names the
     * build's math mode (strict or fast) and must match it. */
    uint32_t cuda, fast_math, gpu_margin_mib, device_set;
    char gpu_uuid[41];
    uint64_t watchdog_ns, notified_at;
    char hashes[JB_SERVE_MAX_SHARDS * 65];
} jb_serve_options;

void jb_serve_options_defaults(jb_serve_options *);
/* Optional in development mode, required for --serve. */
int jb_serve_options_hashes(jb_serve_options *, int required);
/* Packaged service mode: every setting from the environment. Loads nothing.
 * accelerator: the library was built with CUDA (provider compiled features). */
int jb_serve_options_environment(jb_serve_options *, int accelerator);
/* JB_SERVE_DEVICE, JB_SERVE_CUDA_MATH, JB_SERVE_GPU_MARGIN_MIB and the GPU
 * UUID; part of the environment above, and honoured in development mode
 * when JB_SERVE_DEVICE is set (device_set). */
int jb_serve_options_device(jb_serve_options *, int accelerator);
/* Nonblocking datagram, no libsystemd dependency. Missing NOTIFY_SOCKET is a no-op. */
int jb_serve_notify(const char *message);
#endif
