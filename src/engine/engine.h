/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_ENGINE_ENGINE_H
#define JB_ENGINE_ENGINE_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

/* What the last completed decision on a workspace measured. */
typedef struct {
    uint64_t input_tokens, prefill_tokens;
    uint64_t total_ns, prefill_ns, candidate_ns;
} DGCallStats;

typedef struct {
    JBArena arena;
    JBArena kv_arena;
    JBArena control_arena;
    size_t capacity, kv_capacity, control_capacity;
    int active, kv_active, control_active;
    /* The session's accelerator activations, or 0, and page-locked host
     * memory for the staged K/V output, both from accel. */
    const DGAccelOps *accel;
    DGDevice device;
    size_t device_bytes;
    float *pinned;
    size_t pinned_bytes;
    /* Device scratch for work outside a forward pass, from accel. */
    DGDevice scratch;
    size_t scratch_bytes;
#ifdef JB_PROFILE
    JBProfile profile;
#endif
    /* The running call's cancellation flag, or NULL; set per call. */
    const atomic_uint *cancel;
    DGCallStats last;
} DGWorkspace;

JB_INTERNAL DGTensor *dg_layer_tensor(DGModel *m, int l, const char *tail);
JB_INTERNAL void dg_rope(float *x, int heads, int hd, const float *cv, const float *sv);
JB_INTERNAL void jb_workspace_plan(size_t *used, size_t count, size_t element_size);
JB_INTERNAL JBArena *dg_workspace_begin(DGWorkspace *workspace, size_t required);
JB_INTERNAL void dg_workspace_end(DGWorkspace *workspace);
JB_INTERNAL void dg_check_cancel(const DGWorkspace *workspace);
JB_INTERNAL void dg_workspace_destroy(DGWorkspace *workspace);
JB_INTERNAL DGDevice dg_device_scratch(DGWorkspace *owner, size_t bytes);
JB_INTERNAL JBArena *dg_control_begin(DGWorkspace *workspace, size_t required);
JB_INTERNAL void dg_control_end(DGWorkspace *workspace);
JB_INTERNAL int dg_kv_width(int layer);
JB_INTERNAL void dg_kv_init(JBArena *storage, DGKV *kv, int documents, const int *lengths);
JB_INTERNAL void dg_worker_kv_begin(DGWorkspace *workspace, DGKV *kv, int documents,
                                    const int *lengths);
JB_INTERNAL void dg_worker_kv_end(DGWorkspace *workspace, DGKV *kv, int documents);
JB_INTERNAL void dg_route_token(const float *rt, const DGTensor *re, int *top, float *tw);
JB_INTERNAL void dg_prefill(DGModel *m, const int *prompt, int np, DGKV kv[DG_L],
                            DGWorkspace *owner);
JB_INTERNAL void dg_prefill_suffix(DGModel *m, const int *token, int n, const DGKV prefix[DG_L],
                                   DGKV kv[DG_L], DGWorkspace *owner);
JB_INTERNAL float *dg_decode(DGModel *m, DGKV kv[DG_L], int np, const int *canvas, int nc,
                             int batch, size_t tail, DGWorkspace *owner);
JB_INTERNAL void dg_prefill_suffix_multi(DGModel *m, const int *token, const int *lens, int batch,
                                         int seq, const DGKV prefix[DG_L], DGKV *kv,
                                         const DGKV **cache, DGKV *out, DGWorkspace *owner);
JB_INTERNAL float *dg_decode_multi(DGModel *m, DGKV *kv, const int *doc, int segments, int seq,
                                   const int *canvas, const DGKV **cache, int *lens, size_t tail,
                                   DGWorkspace *owner);
JB_INTERNAL void dg_decode_end(DGWorkspace *workspace);
JB_INTERNAL void dg_prefix_free(DGPrefixCache *c);

#endif
