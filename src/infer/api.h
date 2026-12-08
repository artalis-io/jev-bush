/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_INFER_API_H
#define JB_INFER_API_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

struct jb_model {
    DGModel model;
    DGTokenizer tokenizer;
    atomic_uint references;
    jb_allocator allocator;
    void *log_context;
    jb_log_fn log;
    JBAccelContext load_context;
    int load_context_entered;
};

typedef struct {
    jb_session *session;
    int accelerator_locked;
    JBAccelContext accelerator_context;
} JBCallCleanup;

struct jb_session {
    jb_model *model;
    atomic_flag busy;
    int poisoned;
    DGPrefixCache prefix;
    DGWorkspace workspace;
    char *questions_json;
    size_t questions_length;
    JBCallCleanup call_cleanup;
    /* The most recent call's error, readable from any thread. */
    char error[JB_ERROR_MESSAGE_BYTES];
};

JB_INTERNAL jb_status jb_model_load_manifest(const char *model_directory, jb_allocator allocator,
                                             void *log_context, jb_log_fn log,
                                             const DGArtifactManifest *manifest,
                                             jb_model **out_model);
JB_INTERNAL void jb_model_memory(const jb_model *model, uint64_t *mapped, uint64_t *owned);
JB_INTERNAL jb_status jb_session_run_json(jb_session *session, const char *request_json,
                                          size_t request_length, const atomic_uint *cancel,
                                          char **out_json, size_t *out_length, DGCallStats *stats);

#endif
