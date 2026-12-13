/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_KERNELS_KERNELS_H
#define JB_KERNELS_KERNELS_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

/* One NVFP4 weight matrix: packed E2M1 weights, E4M3 block scales, and the
 * global scale. */
typedef struct {
    const uint8_t *w, *s;
    const uint8_t *exact_w;
    const uint8_t *exact_s;
    float global;
} DGNvMatrix;

typedef struct {
    const char *name;
    void (*nvfp4_qdq)(float *, const float *, int, int, float);
    void (*nvfp4_layout)(float *, int, int);
    void (*nvfp4_mm)(const uint8_t *, const uint8_t *, float, const float *, float *, int, int,
                     int);
    /* h = gelu(gate x) * (up x), both products computed as nvfp4_mm does;
     * g is scratch for tokens * rows floats. */
    void (*nvfp4_gated)(const DGNvMatrix *gate, const DGNvMatrix *up, const float *x, float *g,
                        float *h, int tokens, int rows, int cols);
    void (*bf16_mm)(const uint8_t *, const float *, float *, int, int, int);
    void (*rms)(float *, const float *, const DGTensor *, int);
    double (*dot)(const float *, const float *, int);
    /* out[j] = (float)dot(a, b + j * stride, n) for j < keys. */
    void (*dots)(const float *a, const float *b, size_t stride, int keys, int n, float *out);
    /* Bit-identical to the reference kernels in strict builds. */
    int matches_reference;
} DGKernelOps;

/* Rows per strict AVX-512 weight-image block: one per vector lane. */
#if defined(JB_HAVE_AVX512) && JB_STRICT_MATH
enum { DG_EXACT_ROWS = 16 };
#endif

JB_INTERNAL float dg_f8e4m3_round(float x);
JB_INTERNAL float dg_e2m1_round(float x);
JB_INTERNAL void dg_nvfp4_qdq_ref(float *out, const float *in, int tokens, int cols, float base);
JB_INTERNAL void dg_nvfp4_qdq_parallel(float *out, const float *in, int tokens, int cols,
                                       float base);
JB_INTERNAL void dg_nvfp4_qdq(float *out, const float *in, int tokens, int cols, float base);
JB_INTERNAL void dg_nvfp4_mm_ref(const uint8_t *wd, const uint8_t *sd, float global, const float *x,
                                 float *y, int tokens, int rows, int cols);
JB_INTERNAL float dg_expf(float x);
JB_INTERNAL float dg_tanhf(float x);
#if (JB_STRICT_MATH)
JB_INTERNAL uint64_t dg_bits_double(double x);
#endif
JB_INTERNAL double dg_exp(double x);
JB_INTERNAL float dg_gelu(float x);
JB_INTERNAL DGNvMatrix dg_nvfp4_matrix(const DGTensor *w, const DGTensor *s, const DGTensor *g,
                                       int rows, int cols);
JB_INTERNAL void dg_nvfp4_mm(const DGTensor *w, const DGTensor *s, const DGTensor *g,
                             const float *x, float *y, int tokens, int rows, int cols);
JB_INTERNAL void dg_nvfp4_gated_each(const DGNvMatrix *gate, const DGNvMatrix *up, const float *x,
                                     float *g, float *h, int tokens, int rows, int cols);
JB_INTERNAL void dg_nvfp4_gated(const DGNvExpert *v, const float *x, float *g, float *h, int tokens,
                                int rows, int cols);
JB_INTERNAL void dg_mm_data_ref(const uint8_t *data, const float *x, float *y, int tokens, int rows,
                                int cols);
JB_INTERNAL void dg_mm_data(const uint8_t *data, const float *x, float *y, int tokens, int rows,
                            int cols);
JB_INTERNAL void dg_mm(const DGTensor *w, const float *x, float *y, int tokens, int rows, int cols);
JB_INTERNAL void dg_mv_slice(const DGTensor *w, uint64_t base, const float *x, float *y, int rows,
                             int cols);
JB_INTERNAL double dg_slot_logits_entropy(int n, int **label_ids, const int *label_n,
                                          double **label_score, float *logits, double *terms);
JB_INTERNAL float dg_rms_inverse(const float *x, int n);
JB_INTERNAL void dg_rms_ref(float *y, const float *x, const DGTensor *scale, int n);
JB_INTERNAL void dg_rms(float *y, const float *x, const DGTensor *scale, int n);
JB_INTERNAL double dg_dot_ref(const float *a, const float *b, int n);
JB_INTERNAL double dg_dot(const float *a, const float *b, int n);
JB_INTERNAL void dg_dots_each(const float *a, const float *b, size_t stride, int keys, int n,
                              float *out);
JB_INTERNAL void dg_dots(const float *a, const float *b, size_t stride, int keys, int n,
                         float *out);
#if (defined(JB_HAVE_AVX2))
JB_INTERNAL JB_TARGET_AVX2 void dg_mm_data_avx2(const uint8_t *data, const float *x, float *y,
                                                int tokens, int rows, int cols);
#endif
#if (defined(JB_HAVE_AVX2))
JB_INTERNAL JB_TARGET_AVX2 void dg_nvfp4_mm_avx2(const uint8_t *wd, const uint8_t *sd, float global,
                                                 const float *x, float *y, int tokens, int rows,
                                                 int cols);
#endif
#if (defined(JB_HAVE_AVX2))
JB_INTERNAL JB_TARGET_AVX2 void dg_rms_avx2(float *y, const float *x, const DGTensor *scale, int n);
#endif
#if (defined(JB_HAVE_AVX2))
JB_INTERNAL JB_TARGET_AVX2 double dg_dot_avx2(const float *a, const float *b, int n);
#endif
#if ((defined(JB_HAVE_AVX512) && JB_STRICT_MATH))
JB_INTERNAL void dg_exact_pack_bf16(DGTensor *t);
#endif
#if ((defined(JB_HAVE_AVX512) && JB_STRICT_MATH))
JB_INTERNAL void dg_exact_pack_nvfp4(DGTensor *w, DGTensor *s, int rows, int cols);
#endif
JB_INTERNAL void dg_prepare_exact_model(DGModel *m);
#if (defined(JB_HAVE_AVX512)) && (JB_STRICT_MATH)
JB_INTERNAL JB_TARGET_AVX512 void dg_mm_exact_avx512(const uint8_t *data, const float *x, float *y,
                                                     int tokens, int rows, int cols);
#endif
#if (defined(JB_HAVE_AVX512)) && (JB_STRICT_MATH) && (!defined(JB_NO_MAIN))
JB_INTERNAL JB_TARGET_AVX512 void dg_f8e4m3x16_store(float *out, const uint8_t *p);
#endif
#if (defined(JB_HAVE_AVX512)) && (JB_STRICT_MATH)
JB_INTERNAL JB_TARGET_AVX512 void dg_nvfp4_exact_avx512(const uint8_t *wd, const uint8_t *sd,
                                                        float global, const float *x, float *y,
                                                        int tokens, int rows, int cols);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL JB_TARGET_AVX512 void dg_mm_data_avx512(const uint8_t *data, const float *x, float *y,
                                                    int tokens, int rows, int cols);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL void dg_nvfp4_swizzle(float *out, int tokens, int cols);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL void dg_nvfp4_qdq_avx512(float *out, const float *in, int tokens, int cols, float base);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL JB_TARGET_AVX512 void dg_nvfp4_mm_avx512(const uint8_t *wd, const uint8_t *sd,
                                                     float global, const float *x, float *y,
                                                     int tokens, int rows, int cols);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL JB_TARGET_AVX512 void dg_rms_avx512(float *y, const float *x, const DGTensor *scale,
                                                int n);
JB_INTERNAL JB_TARGET_AVX512 void dg_rms_exact_avx512(float *y, const float *x,
                                                      const DGTensor *scale, int n);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL JB_TARGET_AVX512 double dg_dot_avx512(const float *a, const float *b, int n);
#endif
#if (defined(JB_NEON))
JB_INTERNAL void dg_mm_data_neon(const uint8_t *data, const float *x, float *y, int tokens,
                                 int rows, int cols);
#endif
#if (defined(JB_NEON))
JB_INTERNAL void dg_nvfp4_mm_neon(const uint8_t *wd, const uint8_t *sd, float global,
                                  const float *x, float *y, int tokens, int rows, int cols);
#endif
#if (defined(JB_NEON))
JB_INTERNAL void dg_nvfp4_gated_neon(const DGNvMatrix *gate, const DGNvMatrix *up, const float *x,
                                     float *g, float *h, int tokens, int rows, int cols);
#endif
#if (defined(JB_NEON))
JB_INTERNAL void dg_dots_neon(const float *a, const float *b, size_t stride, int keys, int n,
                              float *out);
#endif
#if (defined(JB_NEON))
JB_INTERNAL void dg_rms_neon(float *y, const float *x, const DGTensor *scale, int n);
#endif
#if (defined(JB_HAVE_AVX512))
JB_INTERNAL int jb_cpu_has_avx512(void);
#endif
JB_INTERNAL const DGKernelOps *dg_kernels(void);

#endif
