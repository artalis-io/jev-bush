/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/*
 * libFuzzer target for checkpoint validation (dg_validate). Byte zero's low
 * bit selects the BF16 or NVFP4 checkpoint; the rest rewrites a valid tensor
 * table. Separate from fuzz_safetensors.c because each input copies and
 * checks a table of some 43,000 tensors.
 *
 * Build: clang -g -O1 -fsanitize=fuzzer,address,undefined \
 *        -fno-sanitize-recover=all fuzz/fuzz_validate.c -lm -o fuzz_validate
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__MINGW32__) && !defined(__USE_MINGW_SETJMP_NON_SEH)
#define __USE_MINGW_SETJMP_NON_SEH
#endif

#include <ctype.h>
#include <float.h>
#include <locale.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static long fuzz_live;
/* Set around checks that must not fail; a failure there aborts. */
static int fuzz_must_succeed;

static void *fuzz_malloc(size_t size) {
    void *allocation = malloc(size);
    fuzz_live += allocation != NULL;
    return allocation;
}

static void *fuzz_calloc(size_t count, size_t size) {
    void *allocation = calloc(count, size);
    fuzz_live += allocation != NULL;
    return allocation;
}

static void *fuzz_realloc(void *allocation, size_t size) {
    void *replacement = realloc(allocation, size);
    fuzz_live += replacement && !allocation;
    return replacement;
}

static void fuzz_free(void *allocation) {
    fuzz_live -= allocation != NULL;
    free(allocation);
}

static void fuzz_exit(int status) {
    (void)status;
    abort();
}

static int fuzz_fprintf(FILE *stream, const char *format, ...) {
    (void)stream;
    (void)format;
    return 0;
}

#define malloc fuzz_malloc
#define calloc fuzz_calloc
#define realloc fuzz_realloc
#define free fuzz_free
#define exit fuzz_exit
#define fprintf fuzz_fprintf
#define main jb_main
#include "../dist/jb.c"
#undef malloc
#undef calloc
#undef realloc
#undef free
#undef exit
#undef fprintf
#undef main

/* ── Model validation ─────────────────────────────────────────────────── *
 * A tensor table that passes dg_validate, built once for the BF16 and the
 * NVFP4 checkpoint, then changed by the input: dtypes, ranks, shapes and
 * sizes rewritten, tensors removed. Whatever dg_validate accepts, every
 * expert must pass the kernels' own shape check (audit 2026-12-13, H1). */

typedef struct {
    DGTensor *tensor;
    char *names;
    size_t count, cap, name_bytes, name_cap;
} FuzzTable;

static float fuzz_scalar[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

static void fuzz_add(FuzzTable *t, const char *name, int dtype, int nd, uint64_t a, uint64_t b,
                     uint64_t c) {
    size_t n = strlen(name) + 1;
    if (t->count == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 1024;
        t->tensor = realloc(t->tensor, t->cap * sizeof *t->tensor);
    }
    if (t->name_bytes + n > t->name_cap) {
        t->name_cap = (t->name_cap ? t->name_cap * 2 : 1 << 20) + n;
        t->names = realloc(t->names, t->name_cap);
    }
    if (!t->tensor || !t->names)
        abort();
    memcpy(t->names + t->name_bytes, name, n);
    static const uint64_t item[] = {2, 1, 1, 4};
    uint64_t shape[3] = {a, b, c}, count = 1;
    for (int i = 0; i < nd; i++)
        count *= shape[i];
    DGTensor *x = &t->tensor[t->count++];
    memset(x, 0, sizeof *x);
    x->name = (char *)(uintptr_t)t->name_bytes; /* an offset until the table is final */
    x->dtype = dtype;
    x->nd = nd;
    memcpy(x->shape, shape, sizeof shape);
    x->bytes = count * item[dtype];
    x->data = (const uint8_t *)fuzz_scalar;
    t->name_bytes += n;
}

static void fuzz_layer(FuzzTable *t, int l, const char *tail, int dtype, int nd, uint64_t a,
                       uint64_t b, uint64_t c) {
    char name[192];
    snprintf(name, sizeof name, "model.decoder.layers.%d.%s", l, tail);
    fuzz_add(t, name, dtype, nd, a, b, c);
}

static int fuzz_tensor_order(const void *a, const void *b) {
    return strcmp(((const DGTensor *)a)->name, ((const DGTensor *)b)->name);
}

/* The tensors dg_validate expects, as a valid checkpoint has them. */
static FuzzTable fuzz_skeleton(int nvfp4) {
    FuzzTable t = {0};
    fuzz_add(&t, "model.decoder.embed_tokens.weight", DG_BF16, 2, DG_VOCAB, DG_H, 0);
    fuzz_add(&t, "model.decoder.norm.weight", DG_BF16, 1, DG_H, 0, 0);
    for (int l = 0; l < DG_L; l++) {
        int full = l % DG_FULL_EVERY == DG_FULL_EVERY - 1;
        int hd = full ? DG_FULL_HEAD_DIM : DG_LOCAL_HEAD_DIM;
        int kn = (full ? DG_FULL_KV_HEADS : DG_LOCAL_KV_HEADS) * hd;
        fuzz_layer(&t, l, "self_attn.q_proj.weight", DG_BF16, 2, DG_HEADS * hd, DG_H, 0);
        fuzz_layer(&t, l, "self_attn.k_proj.weight", DG_BF16, 2, kn, DG_H, 0);
        if (!full)
            fuzz_layer(&t, l, "self_attn.v_proj.weight", DG_BF16, 2, kn, DG_H, 0);
        fuzz_layer(&t, l, "self_attn.o_proj.weight", DG_BF16, 2, DG_H, DG_HEADS * hd, 0);
        fuzz_layer(&t, l, "self_attn.q_norm.weight", DG_BF16, 1, hd, 0, 0);
        fuzz_layer(&t, l, "self_attn.k_norm.weight", DG_BF16, 1, hd, 0, 0);
        static const char *const norms[] = {"input_layernorm.weight",
                                            "post_attention_layernorm.weight",
                                            "pre_feedforward_layernorm.weight",
                                            "post_feedforward_layernorm_1.weight",
                                            "pre_feedforward_layernorm_2.weight",
                                            "post_feedforward_layernorm_2.weight",
                                            "post_feedforward_layernorm.weight",
                                            "router.scale"};
        for (size_t i = 0; i < sizeof norms / sizeof *norms; i++)
            fuzz_layer(&t, l, norms[i], DG_BF16, 1, DG_H, 0, 0);
        fuzz_layer(&t, l, "mlp.gate_proj.weight", DG_BF16, 2, DG_DENSE, DG_H, 0);
        fuzz_layer(&t, l, "mlp.up_proj.weight", DG_BF16, 2, DG_DENSE, DG_H, 0);
        fuzz_layer(&t, l, "mlp.down_proj.weight", DG_BF16, 2, DG_H, DG_DENSE, 0);
        fuzz_layer(&t, l, "router.proj.weight", DG_BF16, 2, DG_EXPERTS, DG_H, 0);
        fuzz_layer(&t, l, "router.per_expert_scale", DG_BF16, 1, DG_EXPERTS, 0, 0);
        fuzz_layer(&t, l, "layer_scalar", DG_BF16, 1, 1, 0, 0);
        if (!nvfp4) {
            fuzz_layer(&t, l, "experts.gate_up_proj", DG_BF16, 3, DG_EXPERTS, DG_EXPERT_PAIR, DG_H);
            fuzz_layer(&t, l, "experts.down_proj", DG_BF16, 3, DG_EXPERTS, DG_H, DG_MOE);
            continue;
        }
        for (int e = 0; e < DG_EXPERTS; e++) {
            char tail[96];

            static const struct {
                const char *part;
                int rows, cols;
            } proj[3] = {{"gate_proj", DG_MOE, DG_H},
                         {"up_proj", DG_MOE, DG_H},
                         {"down_proj", DG_H, DG_MOE}};

            for (int k = 0; k < 3; k++) {
                snprintf(tail, sizeof tail, "experts.%d.%s.weight", e, proj[k].part);
                fuzz_layer(&t, l, tail, DG_U8, 2, proj[k].rows, proj[k].cols / 2, 0);
                snprintf(tail, sizeof tail, "experts.%d.%s.weight_scale", e, proj[k].part);
                fuzz_layer(&t, l, tail, DG_F8E4M3, 2, proj[k].rows, proj[k].cols / 16, 0);
                snprintf(tail, sizeof tail, "experts.%d.%s.weight_scale_2", e, proj[k].part);
                fuzz_layer(&t, l, tail, DG_F32, 0, 0, 0, 0);
                if (k != 1) {
                    snprintf(tail, sizeof tail, "experts.%d.%s.input_scale", e, proj[k].part);
                    fuzz_layer(&t, l, tail, DG_F32, 0, 0, 0, 0);
                }
            }
        }
    }
    for (size_t i = 0; i < t.count; i++)
        t.tensor[i].name = t.names + (uintptr_t)t.tensor[i].name;
    qsort(t.tensor, t.count, sizeof *t.tensor, fuzz_tensor_order);
    return t;
}

static void fuzz_validate(const uint8_t *data, size_t size) {
    static FuzzTable skeleton[2];
    static DGTensor *work;
    static size_t work_cap;
    int nvfp4 = size && data[0] & 1;
    FuzzTable *s = &skeleton[nvfp4];
    if (!s->count) {
        *s = fuzz_skeleton(nvfp4);
        /* The table itself must validate, or the harness has drifted from
         * dg_validate's expectations. */
        DGModel model = {0};
        model.tensor = s->tensor;
        model.nt = s->count;
        model.nvfp4 = nvfp4;
        fuzz_must_succeed = 1;
        dg_validate(&model);
        fuzz_must_succeed = 0;
        jb_release(model.nvexpert);
    }
    if (work_cap < s->count) {
        work = realloc(work, s->count * sizeof *work);
        work_cap = s->count;
        if (!work)
            abort();
    }
    memcpy(work, s->tensor, s->count * sizeof *work);
    size_t count = s->count;
    /* Records of 8 bytes: tensor (4), operation, field, value (2). */
    for (size_t at = 1; at + 8 <= size && count; at += 8) {
        uint32_t index = (uint32_t)data[at] | (uint32_t)data[at + 1] << 8 |
                         (uint32_t)data[at + 2] << 16 | (uint32_t)data[at + 3] << 24;
        DGTensor *x = &work[index % count];
        unsigned op = data[at + 4] % 6, field = data[at + 5] % 3;
        uint64_t value = (uint64_t)data[at + 6] | (uint64_t)data[at + 7] << 8;
        if (op == 0)
            x->dtype = (int)(value % 5) - 1;
        else if (op == 1)
            x->nd = (int)(value % 5);
        else if (op == 2)
            x->shape[field] = value;
        else if (op == 3)
            x->shape[field] = x->shape[field] * 2 + (value & 1);
        else if (op == 4)
            x->bytes = value;
        else {
            size_t i = (size_t)(x - work);
            memmove(x, x + 1, (count - i - 1) * sizeof *x);
            count--;
        }
    }
    DGModel model = {0};
    model.tensor = work;
    model.nt = count;
    model.nvfp4 = nvfp4;
    dg_validate(&model);
    /* Accepted: every expert must satisfy the kernels' shape check. */
    fuzz_must_succeed = 1;
    for (int i = 0; nvfp4 && i < DG_L * DG_EXPERTS; i++) {
        DGNvExpert *v = &model.nvexpert[i];
        (void)dg_nvfp4_matrix(v->wg, v->sg, v->gg, DG_MOE, DG_H);
        (void)dg_nvfp4_matrix(v->wu, v->su, v->gu, DG_MOE, DG_H);
        (void)dg_nvfp4_matrix(v->wd, v->sd, v->gd, DG_H, DG_MOE);
    }
    fuzz_must_succeed = 0;
    jb_release(model.nvexpert);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    long baseline = fuzz_live;
    JBErrorFrame frame;
    jb_frame_enter(&frame, JB_ERROR_MODEL);
    if (setjmp(frame.jump)) {
        jb_frame_fail(&frame);
        if (fuzz_must_succeed)
            abort();
    } else {
        fuzz_validate(data, size);
        jb_frame_leave(&frame);
    }
    if (fuzz_live != baseline)
        abort();
    return 0;
}
