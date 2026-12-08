/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CUDA_CUDA_H
#define JB_CUDA_CUDA_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

/* A device address; 0 is none. */
typedef uint64_t DGDevice;

typedef struct DGAccelMatrix DGAccelMatrix;

/* An optional accelerator for the transformer layers, bit-identical to the
 * reference in strict builds and about as close as fast math in fast ones.
 * The caller places weights in device memory (alloc, to_device) and runs
 * each step of a layer on device addresses, in the order it issues them;
 * to_host waits for the steps before it. dg_accel() returns NULL when
 * none is built or available; alloc returns 0 when the device is out of
 * memory. free, host_free and release never fail: they run on cleanup
 * paths, including a failed call's and ones without an error frame, and a
 * device left unusable by an earlier fault fails every later call. The other
 * operations report failures through die(). */
typedef struct {
    const char *name;
    /* A handle for an NVFP4 matrix whose packed weights and block scales the
     * caller placed at w and s; release frees the handle only. */
    DGAccelMatrix *(*matrix)(DGDevice w, DGDevice s, float global, int rows, int cols);
    void (*release)(DGAccelMatrix *m);
    DGDevice (*alloc)(size_t bytes);
    void (*free)(DGDevice p);
    void (*to_device)(DGDevice dst, const void *src, size_t bytes);
    void (*to_host)(void *dst, DGDevice src, size_t bytes);
    /* Page-locked host memory, which device copies reach directly; NULL
     * when unavailable. */
    void *(*host_alloc)(size_t bytes);
    void (*host_free)(void *p);
    /* Scratch nvfp4_mm needs for this many tokens. */
    size_t (*nvfp4_scratch)(int tokens);
    /* Row t of y = m[group[t]] times row t of x, as dg_nvfp4_mm_ref computes
     * it, with x as nvfp4_qdq writes it; all of m share rows and cols, and
     * group is host memory. */
    void (*nvfp4_mm)(const DGAccelMatrix *const *m, const int *group, int tokens, DGDevice x,
                     DGDevice y, DGDevice scratch);
    /* y = w x for a row-major BF16 w, as dg_mm_data_ref computes it. */
    void (*bf16_mm)(DGDevice w, DGDevice x, DGDevice y, int tokens, int rows, int cols);
    /* Per token, as dg_rms_ref and its callers compute it: y = x * q * scale
     * (BF16; 1 when 0), then times factor / divisor (BF16 factor, when not
     * 0), then plus add (when not 0). y may be x. */
    void (*rms)(DGDevice y, DGDevice x, DGDevice scale, DGDevice factor, float divisor,
                DGDevice add, int tokens, int n);
    /* out = dg_gelu(g) * u over n values; out may be g or u. */
    void (*gelu_mul)(DGDevice out, DGDevice g, DGDevice u, size_t n);
    /* dg_nvfp4_qdq_ref, setting the device int *flag on a non-finite input
     * instead of failing. Rows are written as nvfp4_row(cols) 4-byte words
     * each: the reference's floats, or a packed form the products read. */
    void (*nvfp4_qdq)(DGDevice out, DGDevice in, int tokens, int cols, float base, DGDevice flag);
    size_t (*nvfp4_row)(int cols);
    /* Row i of dst = row index[i] of src, index being device ints. */
    void (*gather)(DGDevice dst, DGDevice src, DGDevice index, int rows, int cols);
    void (*copy)(DGDevice dst, DGDevice src, size_t bytes);
    /* dg_rope on rows of heads * hd values, stride apart per token; table
     * holds each token's cosines then sines, DG_FULL_HEAD_DIM apart. */
    void (*rope)(DGDevice x, DGDevice table, int tokens, int heads, int hd, int stride);
    /* The middle of dg_attention_segments for n = segments * seq tokens:
     * scores against a segment's cached keys, rows seg_base[s]... of k_old
     * and v_old (seg_old[s] of them), then its own, a softmax with dg_expf,
     * and the weighted values into a, each in the reference's order.
     * max_keys bounds any token's cached plus own keys; k_old holds old_rows
     * rows, and scratch (n + old_rows) * kvh * hd floats. */
    void (*attention)(DGDevice a, DGDevice q, DGDevice k, DGDevice v, DGDevice k_old,
                      DGDevice v_old, DGDevice seg_old, DGDevice seg_base, int n, int seq, int kvh,
                      int hd, int canvas, int full, int max_keys, int old_rows, DGDevice scratch);
    /* dg_ff's tail per token t: the routed experts' rows eo[slot[t, k]],
     * weighted by weight[t, k] and summed in k order, normalized by p2,
     * added to d, normalized by post, added to x, and x scaled by scalar. */
    void (*moe_tail)(DGDevice x, DGDevice eo, DGDevice slot, DGDevice weight, DGDevice d,
                     DGDevice p2, DGDevice post, float scalar, int tokens);
    /* A device table of count matrices, which matrix_table writes at dst;
     * nvfp4_grouped indexes it by expert. */
    size_t (*table_bytes)(int count);
    void (*matrix_table)(DGDevice dst, const DGAccelMatrix *const *m, int count);
    /* dg_route_token for each token's router logits: top experts and their
     * weights, DG_TOPK a token; a non-finite logit sets bit 2 of the device
     * int *flag. */
    void (*route)(DGDevice logits, DGDevice scale, int tokens, DGDevice top, DGDevice weight,
                  DGDevice flag);
    /* The routed rows grouped by expert in dg_ff's order: index[row] is a
     * row's token and slot[t, k] a token's row, and tiles, whose count goes
     * to the device int *ntiles, hold rows nvfp4_grouped multiplies
     * together. tiles holds nvfp4_scratch(tokens * DG_TOPK) bytes. */
    void (*group)(DGDevice top, int tokens, DGDevice index, DGDevice slot, DGDevice tiles,
                  DGDevice ntiles);
    /* nvfp4_mm from group's tiles, over routed rows of x. */
    void (*nvfp4_grouped)(DGDevice table, DGDevice tiles, DGDevice ntiles, int routed, DGDevice x,
                          DGDevice y, int rows, int cols);
} DGAccelOps;

struct DGModel;

typedef uintptr_t JBAccelContext;

JB_INTERNAL const DGAccelOps *dg_accel(void);
JB_INTERNAL int jb_accel_context_enter(JBAccelContext *previous);
JB_INTERNAL int jb_accel_context_enter_quiet(JBAccelContext *previous);
JB_INTERNAL void jb_accel_context_leave(int entered, JBAccelContext previous);
JB_INTERNAL int jb_accel_call_lock(const struct DGModel *model, JBAccelContext *previous);
JB_INTERNAL void jb_accel_call_unlock(int locked, JBAccelContext previous);
#if (!defined(JB_NO_MAIN))
JB_INTERNAL const char *dg_accel_failure(const char **log);
#endif

#endif
