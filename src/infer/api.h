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

#endif
