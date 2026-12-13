/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_MODEL_MODEL_H
#define JB_MODEL_MODEL_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

typedef struct {
    FileMap file;
    char path[768];
    char *names;
} DGShard;

typedef struct {
    char *name;
    const uint8_t *data;
    /* CPU-native strict AVX-512 image, owned by DGModel::exact_weights. */
    const uint8_t *exact;
    size_t exact_offset;
    uint64_t shape[4], bytes;
    int nd, dtype;
    /* The tensor's copy on the accelerator, or 0. */
    uint64_t device;
} DGTensor;

typedef struct {
    DGTensor *wg, *sg, *gg, *ag, *wu, *su, *gu, *wd, *sd, *gd, *ad;
    /* Gate, up and down on the accelerator, when the model uses one. */
    DGAccelMatrix *accel[3];
} DGNvExpert;

typedef struct DGModel {
    DGShard shard[11];
    DGTensor *tensor;
    size_t nt, cap;
    int nshard, nvfp4;
    DGNvExpert *nvexpert;
    float nv_a13[DG_L], nv_a2[DG_L];
    /* Set when every weight the layers use is on the accelerator, in the one
     * allocation weights; while the model loads, the accelerator any device
     * memory already placed belongs to. */
    const DGAccelOps *accel;
    DGDevice weights;
    /* The tied embedding on the accelerator in its own allocation, or 0:
     * optional, so a device without room for it keeps the layers. */
    DGDevice embedding;
    /* Each layer's gate, up and down matrices as device tables, inside
     * weights. */
    DGDevice expert_table[DG_L][3];
    /* One allocation containing all strict AVX-512 matrix images. */
    uint8_t *exact_weights;
    size_t exact_bytes;
} DGModel;

/* Expected SHA-256 digests (64 lowercase hex digits) of the checkpoint files,
 * from a trusted manifest. A NULL entry is not checked. */
typedef struct {
    const char *tokenizer_sha256;
    const char *const *shard_sha256;
    size_t shard_count;
} DGArtifactManifest;

enum { DG_UNKNOWN = -1, DG_BF16, DG_U8, DG_F8E4M3, DG_F32 };

typedef struct {
    Vocab *vocab, **by_id;
    Merge *merge;
    /* Special tokens sorted longest first, then by bytes; group g of equal
     * length is special[special_group[g]] up to special_group[g + 1]. */
    Vocab **special;
    uint32_t *special_group, special_groups;
    char *vocab_data;
    uint32_t nv, nm, ns, maxlen;
    uint8_t special_first[256];
} DGTokenizer;

typedef struct {
    float *k, *v;
    int n;
} DGKV;

typedef struct {
    char *schema;
    int *ids, n;
    DGKV kv[DG_L];
    JBArena metadata, kv_storage;
} DGPrefixCache;

typedef struct {
    uint32_t mt[624];
    int at;
} DGMT;

JB_INTERNAL DGTensor *dg_tensor(DGModel *m, const char *name);
JB_INTERNAL void dg_load_nvexpert(DGModel *m, int l, int e, DGNvExpert *v);
JB_INTERNAL void dg_verify_shards(const DGModel *m, const DGArtifactManifest *manifest);
JB_INTERNAL void dg_model_memory(const DGModel *m, uint64_t *mapped, uint64_t *owned);
JB_INTERNAL void dg_load(DGModel *m, const char *dir);
JB_INTERNAL void dg_validate(DGModel *m);
JB_INTERNAL void dg_unmap_shards(DGModel *m);
JB_INTERNAL void dg_release_accel(DGModel *m);
JB_INTERNAL void dg_upload_model(DGModel *m);
JB_INTERNAL void dg_free(DGModel *m);
JB_INTERNAL void dgt_parse(DGTokenizer *d, const char *j, size_t nj, uint32_t vocabulary_size);
JB_INTERNAL void dgt_load(DGTokenizer *d, const char *dir, const char *expected_sha256);
JB_INTERNAL void dgt_free(DGTokenizer *d);
JB_INTERNAL void dgt_index_specials(DGTokenizer *d);
JB_INTERNAL void dgt_sort_merges(DGTokenizer *d);
JB_INTERNAL Vocab *dgt_special_at(const DGTokenizer *d, const char *s, size_t n);
JB_INTERNAL Tokens dgt_tokenize(DGTokenizer *d, const char *s);
JB_INTERNAL void dg_mt_seed(DGMT *r, uint32_t seed);
JB_INTERNAL uint32_t dg_mt_vocab(DGMT *r);
JB_INTERNAL float dg_bf(const uint8_t *p);
JB_INTERNAL float dg_at(const DGTensor *t, uint64_t i);
JB_INTERNAL float dg_f8e4m3(uint8_t u);

#endif
