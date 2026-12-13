/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

static uint64_t dg_item(int dtype) {
    return dtype == DG_BF16 ? 2 : dtype == DG_F32 ? 4 : 1;
}

static uint64_t jt_u64(const char *j, const JTok *t, const char *name) {
    if (t->type != JT_PRIMITIVE || t->end <= t->start || t->end - t->start > 20)
        die2("expected unsigned integer", name);
    uint64_t v = 0;
    for (int i = t->start; i < t->end; i++) {
        unsigned d = (unsigned)(j[i] - '0');
        if (d > 9 || v > (UINT64_MAX - d) / 10)
            die2("bad unsigned integer", name);
        v = v * 10 + d;
    }
    return v;
}

static void dg_push_tensor(DGModel *m, DGTensor t) {
    if (m->nt == m->cap) {
        if (m->cap > SIZE_MAX / 2 / sizeof *m->tensor)
            die("tensor descriptor array size overflow");
        m->cap = m->cap ? m->cap * 2 : 1024;
        m->tensor = xrealloc(m->tensor, m->cap * sizeof *m->tensor);
    }
    m->tensor[m->nt++] = t;
}

static int dg_tensor_cmp(const void *a, const void *b) {
    const DGTensor *x = a, *y = b;
    return strcmp(x->name, y->name);
}

/* bsearch's comparison of a tensor name with a tensor. */
static int dg_tensor_key_cmp(const void *a, const void *b) {
    const DGTensor *y = b;
    return strcmp(a, y->name);
}

/* qsort and bsearch require a non-null array even for zero elements; an
 * empty header leaves the descriptor array unallocated. */
static void dg_finalize_tensor_index(DGModel *m) {
    if (m->nt > 1)
        qsort(m->tensor, m->nt, sizeof *m->tensor, dg_tensor_cmp);
    for (size_t i = 1; i < m->nt; i++)
        if (!strcmp(m->tensor[i - 1].name, m->tensor[i].name))
            die2("duplicate DiffusionGemma tensor", m->tensor[i].name);
}

static int dg_is_text(const char *name) {
    return !strncmp(name, "model.decoder.", 14) ||
           (!strncmp(name, "model.encoder.language_model.", 29) && strstr(name, ".layer_scalar"));
}

static void dg_parse_shard_data(DGModel *m, DGShard *s, const uint8_t *data, size_t size) {
    if (size < 9)
        die2("short safetensors file", s->path);
    uint64_t hn = 0;
    for (int i = 0; i < 8; i++)
        hn |= (uint64_t)data[i] << (8 * i);
    if (!hn || hn > size - 8 || hn > JB_MAX_JSON)
        die2("invalid safetensors header", s->path);
    const char *j = (const char *)data + 8;
    int nt = 0;
    JTok *tok = json_tokens(j, (size_t)hn, &nt);
    if (!nt || tok[0].type != JT_OBJECT)
        die2("invalid safetensors JSON", s->path);
    size_t names_bytes = 0;
    for (int key = 1; key < nt; key++)
        if (tok[key].parent == 0 && tok[key].type == JT_STRING) {
            names_bytes = jb_size_add(names_bytes,
                                      jb_size_add((size_t)(tok[key].end - tok[key].start) * 3, 1));
            key++;
        }
    s->names = xmalloc(names_bytes ? names_bytes : 1);
    char *name_cursor = s->names;
    for (int key = 1; key < nt; key++) {
        if (tok[key].parent != 0 || tok[key].type != JT_STRING)
            continue;
        char *name = name_cursor;
        name_cursor += jt_string_copy(j, &tok[key], name_cursor) + 1;
        int obj = key + 1;
        if (!strcmp(name, "__metadata__")) {
            /* Skip the value too: a string value is also a root-level string
             * token, and the sizing pass above reserved no name space for it. */
            key = obj;
            continue;
        }
        if (obj >= nt || tok[obj].type != JT_OBJECT)
            die2("bad safetensors descriptor", name);
        int dtype = jt_obj_get(j, tok, nt, obj, "dtype"),
            shape = jt_obj_get(j, tok, nt, obj, "shape"),
            offsets = jt_obj_get(j, tok, nt, obj, "data_offsets");
        if (dtype < 0 || shape < 0 || offsets < 0 || tok[shape].type != JT_ARRAY ||
            tok[offsets].type != JT_ARRAY)
            die2("incomplete safetensors descriptor", name);
        DGTensor t = {0};
        t.name = name;
        t.dtype = DG_UNKNOWN;
        if (jt_eq(j, &tok[dtype], "BF16"))
            t.dtype = DG_BF16;
        else if (jt_eq(j, &tok[dtype], "U8"))
            t.dtype = DG_U8;
        else if (jt_eq(j, &tok[dtype], "F8_E4M3"))
            t.dtype = DG_F8E4M3;
        else if (jt_eq(j, &tok[dtype], "F32"))
            t.dtype = DG_F32;
        else if (dg_is_text(name))
            die2("unsupported DiffusionGemma text dtype", name);
        if (dg_is_text(name) && t.dtype != DG_BF16 &&
            !(m->nvfp4 && strstr(name, ".experts.") &&
              (t.dtype == DG_U8 || t.dtype == DG_F8E4M3 || t.dtype == DG_F32)))
            die2("unsupported DiffusionGemma text tensor encoding", name);
        for (int k = shape + 1; k < nt && tok[k].parent >= shape; k++)
            if (tok[k].parent == shape) {
                if (t.nd == 4)
                    die2("too many safetensors dimensions", name);
                t.shape[t.nd++] = jt_u64(j, &tok[k], name);
            }
        uint64_t off[2] = {0};
        int no = 0;
        for (int k = offsets + 1; k < nt && tok[k].parent >= offsets; k++)
            if (tok[k].parent == offsets) {
                if (no == 2)
                    die2("bad safetensors offsets", name);
                off[no++] = jt_u64(j, &tok[k], name);
            }
        uint64_t base = 8 + hn;
        if (no != 2 || off[1] < off[0] || base > size || off[1] > size - base)
            die2("out-of-bounds safetensors data", name);
        t.data = data + base + off[0];
        t.bytes = off[1] - off[0];
        /* Every consumer indexes tensors by shape, so the byte span must
         * match it exactly or reads run past the tensor's data. */
        if (t.dtype != DG_UNKNOWN) {
            uint64_t count = 1;
            for (int i = 0; i < t.nd; i++) {
                if (t.shape[i] && count > UINT64_MAX / t.shape[i])
                    die2("safetensors tensor size overflow", name);
                count *= t.shape[i];
            }
            if (count > UINT64_MAX / dg_item(t.dtype) || t.bytes != count * dg_item(t.dtype))
                die2("safetensors byte size does not match shape", name);
        }
        dg_push_tensor(m, t);
    }
    jb_release(tok);
}

static void dg_parse_shard(DGModel *m, int si, const char *dir) {
    DGShard *s = &m->shard[si];
    jb_path(s->path, sizeof s->path, "%s/model-%05d-of-%05d.safetensors", dir, si + 1, m->nshard);
    map_file(&s->file, s->path);
    dg_parse_shard_data(m, s, s->file.map, s->file.size);
}

JB_INTERNAL DGTensor *dg_tensor(DGModel *m, const char *name) {
    DGTensor *t =
        m->nt ? bsearch(name, m->tensor, m->nt, sizeof *m->tensor, dg_tensor_key_cmp) : NULL;
    if (t)
        return t;
    die2("missing DiffusionGemma tensor", name);
    return NULL;
}

static DGTensor *dg_expert_tensor(DGModel *m, int l, int e, const char *tail) {
    char n[192];
    snprintf(n, sizeof n, "model.decoder.layers.%d.experts.%d.%s", l, e, tail);
    return dg_tensor(m, n);
}

static void dg_expect(DGModel *m, const char *name, int dtype, int nd, uint64_t a, uint64_t b,
                      uint64_t c) {
    DGTensor *t = dg_tensor(m, name);
    if (t->dtype != dtype || t->nd != nd || (nd > 0 && t->shape[0] != a) ||
        (nd > 1 && t->shape[1] != b) || (nd > 2 && t->shape[2] != c))
        die2("unexpected DiffusionGemma tensor shape", name);
    uint64_t n = 1;
    for (int i = 0; i < nd; i++) {
        if (t->shape[i] && n > UINT64_MAX / t->shape[i])
            die2("DiffusionGemma tensor size overflow", name);
        n *= t->shape[i];
    }
    if (t->bytes != n * dg_item(dtype))
        die2("unexpected DiffusionGemma tensor byte size", name);
}

/* Vectors are read as exactly `count` elements; their rank is not relied on. */
static void dg_expect_count(DGModel *m, const char *name, int dtype, uint64_t count) {
    DGTensor *t = dg_tensor(m, name);
    if (t->dtype != dtype || t->bytes != count * dg_item(dtype))
        die2("unexpected DiffusionGemma tensor size", name);
}

static void dg_expect_layer(DGModel *m, int l, const char *tail, int nd, uint64_t a, uint64_t b,
                            uint64_t c) {
    char n[192];
    jb_path(n, sizeof n, "model.decoder.layers.%d.%s", l, tail);
    dg_expect(m, n, DG_BF16, nd, a, b, c);
}

static void dg_expect_layer_count(DGModel *m, int l, const char *tail, uint64_t count) {
    char n[192];
    jb_path(n, sizeof n, "model.decoder.layers.%d.%s", l, tail);
    dg_expect_count(m, n, DG_BF16, count);
}

static float dg_positive_f32_scalar(const DGTensor *tensor, const char *what) {
    if (tensor->dtype != DG_F32 || tensor->nd != 0 || tensor->bytes != sizeof(float))
        die2(what, tensor->name);
    float value;
    memcpy(&value, tensor->data, sizeof value);
    if (!jb_finitef(value) || !(value > 0))
        die2(what, tensor->name);
    return value;
}

/* Checks each mapped shard against the manifest: the mapping is what the
 * engine reads, and mapped files must stay immutable while loaded. */
JB_INTERNAL void dg_verify_shards(const DGModel *m, const DGArtifactManifest *manifest) {
    if (manifest->shard_count != (size_t)m->nshard)
        die_status(JB_ERROR_MODEL, "artifact manifest and checkpoint shard counts differ");
    for (int i = 0; i < m->nshard; i++) {
        const char *expected = manifest->shard_sha256[i];
        if (!expected)
            continue;
        uint8_t digest[32];
        dg_sha256(m->shard[i].file.map, (size_t)m->shard[i].file.size, digest);
        if (!dg_sha256_matches(digest, expected))
            die2_status(JB_ERROR_MODEL, "checkpoint shard does not match its expected SHA-256",
                        m->shard[i].path);
    }
}

/* Checkpoint bytes mapped, and host bytes owned beyond the mapping. */
JB_INTERNAL void dg_model_memory(const DGModel *m, uint64_t *mapped, uint64_t *owned) {
    *mapped = 0;
    for (int i = 0; i < m->nshard; i++)
        *mapped += m->shard[i].file.size;
    *owned = m->exact_bytes;
}

/* Every expert is checked, not only the first: the kernels, the CUDA upload
 * and the exact AVX-512 packing all index these tensors with fixed shapes. */
JB_INTERNAL void dg_load_nvexpert(DGModel *m, int l, int e, DGNvExpert *v) {
    v->wg = dg_expert_tensor(m, l, e, "gate_proj.weight");
    v->sg = dg_expert_tensor(m, l, e, "gate_proj.weight_scale");
    v->gg = dg_expert_tensor(m, l, e, "gate_proj.weight_scale_2");
    v->ag = dg_expert_tensor(m, l, e, "gate_proj.input_scale");
    v->wu = dg_expert_tensor(m, l, e, "up_proj.weight");
    v->su = dg_expert_tensor(m, l, e, "up_proj.weight_scale");
    v->gu = dg_expert_tensor(m, l, e, "up_proj.weight_scale_2");
    v->wd = dg_expert_tensor(m, l, e, "down_proj.weight");
    v->sd = dg_expert_tensor(m, l, e, "down_proj.weight_scale");
    v->gd = dg_expert_tensor(m, l, e, "down_proj.weight_scale_2");
    v->ad = dg_expert_tensor(m, l, e, "down_proj.input_scale");
    (void)dg_nvfp4_matrix(v->wg, v->sg, v->gg, DG_MOE, DG_H);
    (void)dg_nvfp4_matrix(v->wu, v->su, v->gu, DG_MOE, DG_H);
    (void)dg_nvfp4_matrix(v->wd, v->sd, v->gd, DG_H, DG_MOE);
    (void)dg_positive_f32_scalar(v->gg, "bad NVFP4 global scale");
    (void)dg_positive_f32_scalar(v->gu, "bad NVFP4 global scale");
    (void)dg_positive_f32_scalar(v->gd, "bad NVFP4 global scale");
    float a13 = dg_positive_f32_scalar(v->ag, "bad NVFP4 input scale");
    float a2 = dg_positive_f32_scalar(v->ad, "bad NVFP4 input scale");
    if (a13 > m->nv_a13[l])
        m->nv_a13[l] = a13;
    if (a2 > m->nv_a2[l])
        m->nv_a2[l] = a2;
}

JB_INTERNAL void dg_load(DGModel *m, const char *dir) {
    memset(m, 0, sizeof *m);
    char probe[768];
    jb_path(probe, sizeof probe, "%s/model-00001-of-00002.safetensors", dir);
    FILE *pf = fopen(probe, "rb");
    if (pf) {
        fclose(pf);
        m->nshard = 2;
        m->nvfp4 = 1;
    } else
        m->nshard = 11;
    for (int i = 0; i < m->nshard; i++)
        dg_parse_shard(m, i, dir);
    dg_finalize_tensor_index(m);
    dg_validate(m);
}

/* Every tensor the kernels index, by name, dtype and shape. Split from
 * dg_load so the fuzz harness can check a tensor table without files. */
JB_INTERNAL void dg_validate(DGModel *m) {
    dg_expect(m, "model.decoder.embed_tokens.weight", DG_BF16, 2, DG_VOCAB, DG_H, 0);
    dg_expect_count(m, "model.decoder.norm.weight", DG_BF16, DG_H);
    /* Validate every layer, not a sample: kernels index these tensors by the
     * shapes below without further bounds checks. */
    for (int l = 0; l < DG_L; l++) {
        int full = l % DG_FULL_EVERY == DG_FULL_EVERY - 1;
        int hd = full ? DG_FULL_HEAD_DIM : DG_LOCAL_HEAD_DIM;
        int kn = (full ? DG_FULL_KV_HEADS : DG_LOCAL_KV_HEADS) * hd;
        dg_expect_layer(m, l, "self_attn.q_proj.weight", 2, DG_HEADS * hd, DG_H, 0);
        dg_expect_layer(m, l, "self_attn.k_proj.weight", 2, kn, DG_H, 0);
        if (!full)
            dg_expect_layer(m, l, "self_attn.v_proj.weight", 2, kn, DG_H, 0);
        dg_expect_layer(m, l, "self_attn.o_proj.weight", 2, DG_H, DG_HEADS * hd, 0);
        dg_expect_layer_count(m, l, "self_attn.q_norm.weight", hd);
        dg_expect_layer_count(m, l, "self_attn.k_norm.weight", hd);
        dg_expect_layer_count(m, l, "input_layernorm.weight", DG_H);
        dg_expect_layer_count(m, l, "post_attention_layernorm.weight", DG_H);
        dg_expect_layer_count(m, l, "pre_feedforward_layernorm.weight", DG_H);
        dg_expect_layer_count(m, l, "post_feedforward_layernorm_1.weight", DG_H);
        dg_expect_layer_count(m, l, "pre_feedforward_layernorm_2.weight", DG_H);
        dg_expect_layer_count(m, l, "post_feedforward_layernorm_2.weight", DG_H);
        dg_expect_layer_count(m, l, "post_feedforward_layernorm.weight", DG_H);
        dg_expect_layer(m, l, "mlp.gate_proj.weight", 2, DG_DENSE, DG_H, 0);
        dg_expect_layer(m, l, "mlp.up_proj.weight", 2, DG_DENSE, DG_H, 0);
        dg_expect_layer(m, l, "mlp.down_proj.weight", 2, DG_H, DG_DENSE, 0);
        dg_expect_layer(m, l, "router.proj.weight", 2, DG_EXPERTS, DG_H, 0);
        dg_expect_layer_count(m, l, "router.scale", DG_H);
        dg_expect_layer_count(m, l, "router.per_expert_scale", DG_EXPERTS);
        dg_expect_layer(m, l, "layer_scalar", 1, 1, 0, 0);
        if (!m->nvfp4) {
            dg_expect_layer(m, l, "experts.gate_up_proj", 3, DG_EXPERTS, DG_EXPERT_PAIR, DG_H);
            dg_expect_layer(m, l, "experts.down_proj", 3, DG_EXPERTS, DG_H, DG_MOE);
        }
    }
    if (m->nvfp4) {
        dg_expect(m, "model.decoder.layers.0.experts.0.gate_proj.weight", DG_U8, 2, DG_MOE,
                  DG_EXPERT_PAIR, 0);
        dg_expect(m, "model.decoder.layers.0.experts.0.gate_proj.weight_scale", DG_F8E4M3, 2,
                  DG_MOE, DG_MOE / 4, 0);
        dg_expect(m, "model.decoder.layers.0.experts.0.gate_proj.weight_scale_2", DG_F32, 0, 0, 0,
                  0);
        dg_expect(m, "model.decoder.layers.0.experts.0.down_proj.weight", DG_U8, 2, DG_H,
                  DG_MOE / 2, 0);
        m->nvexpert = xcalloc((size_t)DG_L * DG_EXPERTS, sizeof *m->nvexpert);
        for (int l = 0; l < DG_L; l++)
            for (int e = 0; e < DG_EXPERTS; e++)
                dg_load_nvexpert(m, l, e, &m->nvexpert[l * DG_EXPERTS + e]);
    }
}

JB_INTERNAL void dg_unmap_shards(DGModel *m) {
    for (int i = 0; i < m->nshard; i++)
        unmap_file(&m->shard[i].file);
    memset(m->shard, 0, sizeof m->shard);
}

/* Device memory is not tracked by error frames, so a failed load releases it
 * here, like the mapped shards. */
JB_INTERNAL void dg_release_accel(DGModel *m) {
    const DGAccelOps *a = m->accel;
    if (!a)
        return;
    if (m->nvexpert)
        for (int i = 0; i < DG_L * DG_EXPERTS; i++)
            for (int k = 0; k < 3; k++)
                if (m->nvexpert[i].accel[k]) {
                    a->release(m->nvexpert[i].accel[k]);
                    m->nvexpert[i].accel[k] = NULL;
                }
    for (size_t i = 0; i < m->nt; i++)
        m->tensor[i].device = 0;
    if (m->weights)
        a->free(m->weights);
    if (m->embedding)
        a->free(m->embedding);
    m->weights = m->embedding = 0;
    m->accel = NULL;
}

/* The BF16 tensors a layer uses on the accelerator. */
static const char *const dg_accel_tensors[] = {
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_feedforward_layernorm_1.weight",
    "pre_feedforward_layernorm_2.weight",
    "router.proj.weight",
    "router.scale",
    "router.per_expert_scale",
    "post_feedforward_layernorm_2.weight",
    "post_feedforward_layernorm.weight",
};

/* The next 256-byte-aligned place for bytes in the weights allocation at
 * base, copying src there; with base 0 it only advances *at, to size the
 * allocation. */
static DGDevice dg_place(const DGAccelOps *a, DGDevice base, size_t *at, const void *src,
                         size_t bytes) {
    *at = jb_align_up(*at, 256);
    DGDevice p = base ? base + *at : 0;
    if (base)
        a->to_device(p, src, bytes);
    *at = jb_size_add(*at, bytes);
    return p;
}

/* Places every expert matrix and every layer tensor in one device
 * allocation, or none: allocations are slow one at a time, and a device that
 * cannot hold them all leaves the model on the CPU kernels. A first pass
 * sizes the allocation and a second fills it. */
JB_INTERNAL void dg_upload_model(DGModel *m) {
    const DGAccelOps *a = m->nvfp4 ? dg_accel() : NULL;
    if (!a)
        return;
    m->accel = a;
    for (int pass = 0; pass < 2; pass++) {
        size_t at = 0;
        for (int i = 0; i < DG_L * DG_EXPERTS; i++) {
            DGNvExpert *v = &m->nvexpert[i];
            DGNvMatrix nv[3] = {dg_nvfp4_matrix(v->wg, v->sg, v->gg, DG_MOE, DG_H),
                                dg_nvfp4_matrix(v->wu, v->su, v->gu, DG_MOE, DG_H),
                                dg_nvfp4_matrix(v->wd, v->sd, v->gd, DG_H, DG_MOE)};
            for (int k = 0; k < 3; k++) {
                int rows = k < 2 ? DG_MOE : DG_H, cols = k < 2 ? DG_H : DG_MOE;
                DGDevice w = dg_place(a, m->weights, &at, nv[k].w, (size_t)rows * cols / 2),
                         sc = dg_place(a, m->weights, &at, nv[k].s, (size_t)rows * cols / 16);
                if (pass)
                    v->accel[k] = a->matrix(w, sc, nv[k].global, rows, cols);
            }
        }
        for (int l = 0; l < DG_L; l++) {
            int full = l % DG_FULL_EVERY == DG_FULL_EVERY - 1;
            for (size_t i = 0; i < sizeof dg_accel_tensors / sizeof *dg_accel_tensors; i++)
                if (!full || strcmp(dg_accel_tensors[i], "self_attn.v_proj.weight")) {
                    DGTensor *t = dg_layer_tensor(m, l, dg_accel_tensors[i]);
                    DGDevice p = dg_place(a, m->weights, &at, t->data, (size_t)t->bytes);
                    if (pass)
                        t->device = p;
                }
        }
        for (int l = 0; l < DG_L; l++)
            for (int k = 0; k < 3; k++) {
                at = jb_align_up(at, 256);
                if (pass) {
                    const DGAccelMatrix *list[DG_EXPERTS];
                    for (int e = 0; e < DG_EXPERTS; e++)
                        list[e] = m->nvexpert[l * DG_EXPERTS + e].accel[k];
                    m->expert_table[l][k] = m->weights + at;
                    a->matrix_table(m->expert_table[l][k], list, DG_EXPERTS);
                }
                at = jb_size_add(at, a->table_bytes(DG_EXPERTS));
            }
        if (!pass && !(m->weights = a->alloc(at))) {
            m->accel = NULL;
            return;
        }
    }
    /* The tied embedding, for the vocabulary logits of automatic reads, if
     * the device has room for it; otherwise the CPU computes them. */
    DGTensor *emb = dg_tensor(m, "model.decoder.embed_tokens.weight");
    if ((m->embedding = a->alloc((size_t)emb->bytes))) {
        a->to_device(m->embedding, emb->data, (size_t)emb->bytes);
        emb->device = m->embedding;
    }
}

JB_INTERNAL void dg_free(DGModel *m) {
    dg_release_accel(m);
    jb_release(m->exact_weights);
    for (int i = 0; i < m->nshard; i++)
        jb_release(m->shard[i].names);
    jb_release(m->tensor);
    jb_release(m->nvexpert);
    dg_unmap_shards(m);
}

static Vocab *dgt_vfind(DGTokenizer *d, const char *s, size_t n) {
    if (!d->nv)
        return NULL;
    VocabKey k = {s, (uint32_t)n};
    return bsearch(&k, d->vocab, d->nv, sizeof *d->vocab, cmp_vocab_key);
}

static Merge *dgt_mfind(DGTokenizer *d, uint32_t a, uint32_t b) {
    if (!d->nm)
        return NULL;
    Merge k = {a, b, 0};
    return bsearch(&k, d->merge, d->nm, sizeof *d->merge, cmp_merge);
}

/* Sort merges by pair for lookup. A pair listed twice would get an
 * unspecified rank (Hugging Face keeps the last), so refuse it. */
JB_INTERNAL void dgt_sort_merges(DGTokenizer *d) {
    if (d->nm > 1)
        qsort(d->merge, d->nm, sizeof *d->merge, cmp_merge);
    for (uint32_t i = 1; i < d->nm; i++)
        if (!cmp_merge(&d->merge[i - 1], &d->merge[i]))
            die("duplicate tokenizer merge");
}

static char *read_whole(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f)
        die2_status(JB_ERROR_IO, "cannot open", path);
    if (fseek(f, 0, SEEK_END) || (*n = (size_t)ftell(f)) > JB_MAX_JSON || fseek(f, 0, SEEK_SET)) {
        fclose(f);
        die2_status(JB_ERROR_IO, "invalid JSON file size", path);
    }
    char *p = jb_try_allocate(*n + 1, 0);
    if (!p) {
        fclose(f);
        jb_out_of_memory();
    }
    size_t got = fread(p, 1, *n, f);
    if (fclose(f) || got != *n)
        die2_status(JB_ERROR_IO, "cannot read", path);
    p[*n] = 0;
    return p;
}

static int dgt_string_field(const char *j, JTok *t, int nt, int object, const char *key,
                            const char *value) {
    int field = jt_obj_get(j, t, nt, object, key);
    return field >= 0 && jt_eq(j, &t[field], value);
}

static int dgt_literal_field(const char *j, JTok *t, int nt, int object, const char *key,
                             const char *value) {
    int field = jt_obj_get(j, t, nt, object, key);
    return field >= 0 && jt_literal(j, &t[field], value);
}

static void dgt_validate_configuration(const char *j, JTok *t, int nt) {
    int model = jt_obj_get(j, t, nt, 0, "model");
    int normalizer = jt_obj_get(j, t, nt, 0, "normalizer");
    int normalizer_pattern = jt_obj_get(j, t, nt, normalizer, "pattern");
    int pretokenizer = jt_obj_get(j, t, nt, 0, "pre_tokenizer");
    int pretokenizer_pattern = jt_obj_get(j, t, nt, pretokenizer, "pattern");
    if (model < 0 || !dgt_string_field(j, t, nt, 0, "version", "1.0") || normalizer < 0 ||
        normalizer_pattern < 0 || !dgt_string_field(j, t, nt, normalizer, "type", "Replace") ||
        !dgt_string_field(j, t, nt, normalizer_pattern, "String", " ") ||
        !dgt_string_field(j, t, nt, normalizer, "content", "▁") || pretokenizer < 0 ||
        pretokenizer_pattern < 0 || !dgt_string_field(j, t, nt, pretokenizer, "type", "Split") ||
        !dgt_string_field(j, t, nt, pretokenizer_pattern, "String", " ") ||
        !dgt_string_field(j, t, nt, pretokenizer, "behavior", "MergedWithPrevious") ||
        !dgt_literal_field(j, t, nt, pretokenizer, "invert", "false") ||
        !dgt_string_field(j, t, nt, model, "type", "BPE") ||
        !dgt_literal_field(j, t, nt, model, "dropout", "null") ||
        !dgt_string_field(j, t, nt, model, "unk_token", "<unk>") ||
        !dgt_literal_field(j, t, nt, model, "continuing_subword_prefix", "null") ||
        !dgt_literal_field(j, t, nt, model, "end_of_word_suffix", "null") ||
        !dgt_literal_field(j, t, nt, model, "fuse_unk", "true") ||
        !dgt_literal_field(j, t, nt, model, "byte_fallback", "true") ||
        !dgt_literal_field(j, t, nt, model, "ignore_merges", "false"))
        die("unsupported DiffusionGemma tokenizer configuration");
}

/* Longest first, then by bytes: the first match is the longest. */
static int dgt_special_order(const void *a, const void *b) {
    const Vocab *x = *(Vocab *const *)a, *y = *(Vocab *const *)b;
    if (x->n != y->n)
        return x->n > y->n ? -1 : 1;
    return memcmp(x->s, y->s, x->n);
}

/* Sort the special tokens and record where each length begins. */
JB_INTERNAL void dgt_index_specials(DGTokenizer *d) {
    if (d->ns > 1)
        qsort(d->special, d->ns, sizeof *d->special, dgt_special_order);
    d->special_group = xcalloc((size_t)d->ns + 1, sizeof *d->special_group);
    d->special_groups = 0;
    for (uint32_t q = 0; q < d->ns; q++)
        if (!q || d->special[q]->n != d->special[q - 1]->n)
            d->special_group[d->special_groups++] = q;
    d->special_group[d->special_groups] = d->ns;
}

/* tokenizer.json's bytes into d. vocabulary_size is DiffusionGemma's 262144;
 * 0 accepts 1 to 65536 entries, so the fuzz harness reaches what follows. */
JB_INTERNAL void dgt_parse(DGTokenizer *d, const char *j, size_t nj, uint32_t vocabulary_size) {
    memset(d, 0, sizeof *d);
    int nt;
    JTok *t = json_tokens(j, nj, &nt);
    int model = jt_obj_get(j, t, nt, 0, "model");
    int vocab = jt_obj_get(j, t, nt, model, "vocab");
    int merges = jt_obj_get(j, t, nt, model, "merges");
    int added = jt_obj_get(j, t, nt, 0, "added_tokens");
    if (model < 0 || vocab < 0 || merges < 0 || added < 0 || t[vocab].type != JT_OBJECT ||
        t[merges].type != JT_ARRAY || t[added].type != JT_ARRAY)
        die("unsupported DiffusionGemma tokenizer JSON");
    dgt_validate_configuration(j, t, nt);
    uint32_t nv = (uint32_t)(t[vocab].size / 2);
    if (vocabulary_size ? nv != vocabulary_size : !nv || nv > 65536)
        die("unexpected DiffusionGemma vocabulary size");
    d->vocab = xcalloc(nv, sizeof *d->vocab);
    d->nv = nv;
    size_t vocab_bytes = 0;
    for (int i = vocab + 1; i + 1 < nt; i++) {
        if (t[i].parent < vocab)
            break;
        if (t[i].parent == vocab) {
            vocab_bytes =
                jb_size_add(vocab_bytes, jb_size_add((size_t)(t[i].end - t[i].start) * 3, 1));
            i++;
        }
    }
    d->vocab_data = xmalloc(vocab_bytes ? vocab_bytes : 1);
    char *vocab_cursor = d->vocab_data;
    uint32_t vi = 0;
    for (int i = vocab + 1; i + 1 < nt; i++) {
        if (t[i].parent < vocab)
            break;
        if (t[i].parent != vocab)
            continue;
        if (vi == d->nv)
            die("too many DiffusionGemma vocabulary entries");
        d->vocab[vi].s = vocab_cursor;
        size_t token_length = jt_string_copy(j, &t[i], vocab_cursor);
        if (token_length > UINT32_MAX)
            die("DiffusionGemma vocabulary token is too large");
        d->vocab[vi].n = (uint32_t)token_length;
        vocab_cursor += token_length + 1;
        if (d->vocab[vi].n > d->maxlen)
            d->maxlen = d->vocab[vi].n;
        d->vocab[vi].id = jt_nonnegative_int(j, &t[i + 1], "vocabulary id");
        vi++;
        i++;
    }
    if (vi != d->nv)
        die("incomplete DiffusionGemma vocabulary");
    if (d->nv > 1)
        qsort(d->vocab, d->nv, sizeof *d->vocab, cmp_vocab);
    d->by_id = xcalloc(d->nv, sizeof *d->by_id);
    for (uint32_t i = 0; i < d->nv; i++) {
        int id = d->vocab[i].id;
        if (id < 0 || (uint32_t)id >= d->nv || d->by_id[id])
            die("invalid DiffusionGemma vocabulary id");
        d->by_id[id] = &d->vocab[i];
    }
    d->nm = (uint32_t)t[merges].size;
    d->merge = xcalloc(d->nm, sizeof *d->merge);
    char *merge_text = NULL;
    size_t merge_capacity = 0;
    uint32_t mi = 0;
    for (int i = merges + 1; i < nt; i++) {
        if (t[i].parent < merges)
            break;
        if (t[i].parent != merges)
            continue;
        int a = -1, b = -1;
        for (int k = i + 1; k < nt && t[k].parent >= i; k++)
            if (t[k].parent == i) {
                if (a < 0)
                    a = k;
                else if (b < 0)
                    b = k;
                else
                    die("bad tokenizer merge");
            }
        if (t[i].type != JT_ARRAY || a < 0 || b < 0)
            die("bad tokenizer merge");
        size_t a_capacity = jb_size_add((size_t)(t[a].end - t[a].start) * 3, 1);
        size_t b_capacity = jb_size_add((size_t)(t[b].end - t[b].start) * 3, 1);
        size_t needed = jb_size_add(a_capacity, b_capacity);
        if (needed > merge_capacity) {
            merge_text = xrealloc(merge_text, needed);
            merge_capacity = needed;
        }
        char *sa = merge_text, *sb = merge_text + a_capacity;
        size_t na = jt_string_copy(j, &t[a], sa), nb = jt_string_copy(j, &t[b], sb);
        Vocab *va = dgt_vfind(d, sa, na), *vb = dgt_vfind(d, sb, nb);
        if (!va || !vb || mi == d->nm)
            die("tokenizer merge references absent token");
        /* The pair's result must be a token too, found now rather than by
         * the first request that reaches this merge. sa and sb are adjacent
         * in merge_text only when a fills its slot, so join them here. */
        memmove(sa + na, sb, nb);
        if (!dgt_vfind(d, sa, na + nb))
            die("tokenizer merge produces absent token");
        d->merge[mi] = (Merge){(uint32_t)va->id, (uint32_t)vb->id, mi};
        mi++;
    }
    if (mi != d->nm)
        die("incomplete tokenizer merges");
    jb_release(merge_text);
    dgt_sort_merges(d);
    d->ns = (uint32_t)t[added].size;
    d->special = xcalloc(d->ns, sizeof *d->special);
    uint32_t si = 0;
    for (int i = added + 1; i < nt; i++) {
        if (t[i].parent < added)
            break;
        if (t[i].parent != added)
            continue;
        int content = jt_obj_get(j, t, nt, i, "content");
        int id = jt_obj_get(j, t, nt, i, "id");
        int special = jt_obj_get(j, t, nt, i, "special");
        if (content < 0 || t[content].type != JT_STRING || id < 0 || special < 0 ||
            !jt_literal(j, &t[special], "true") ||
            !dgt_literal_field(j, t, nt, i, "single_word", "false") ||
            !dgt_literal_field(j, t, nt, i, "lstrip", "false") ||
            !dgt_literal_field(j, t, nt, i, "rstrip", "false") ||
            !dgt_literal_field(j, t, nt, i, "normalized", "false"))
            die("unsupported added token");
        size_t content_capacity = jb_size_add((size_t)(t[content].end - t[content].start) * 3, 1);
        char *s = xmalloc(content_capacity);
        size_t sn = jt_string_copy(j, &t[content], s);
        Vocab *v = dgt_vfind(d, s, sn);
        jb_release(s);
        if (!v)
            die("added token absent from vocabulary");
        if (jt_nonnegative_int(j, &t[id], "added token id") != v->id)
            die("added token id does not match vocabulary");
        if (!v->n)
            die("empty added token");
        d->special_first[(unsigned char)v->s[0]] = 1;
        d->special[si++] = v;
    }
    d->ns = si;
    dgt_index_specials(d);
    jb_release(t);
}

JB_INTERNAL void dgt_load(DGTokenizer *d, const char *dir, const char *expected_sha256) {
    memset(d, 0, sizeof *d);
    char path[768];
    jb_path(path, sizeof path, "%s/tokenizer.json", dir);
    size_t nj;
    char *j = read_whole(path, &nj);
    if (expected_sha256) {
        /* The bytes parsed below are the bytes verified. */
        uint8_t digest[32];
        dg_sha256((const uint8_t *)j, nj, digest);
        if (!dg_sha256_matches(digest, expected_sha256))
            die2_status(JB_ERROR_MODEL, "tokenizer does not match its expected SHA-256", path);
    }
    dgt_parse(d, j, nj, 262144);
    jb_release(j);
}

JB_INTERNAL void dgt_free(DGTokenizer *d) {
    jb_release(d->special_group);
    jb_release(d->vocab_data);
    jb_release(d->vocab);
    jb_release(d->by_id);
    jb_release(d->merge);
    jb_release(d->special);
}

typedef struct {
    uint32_t rank, pos, a, b;
} DGBpeCand;

static int dgt_bpe_less(const DGBpeCand *x, const DGBpeCand *y) {
    return x->rank != y->rank ? x->rank < y->rank : x->pos < y->pos;
}

static void dgt_bpe_push(DGTokenizer *d, DGBpeCand *heap, size_t *nh, const uint32_t *ids,
                         uint32_t i, uint32_t j) {
    Merge *m = dgt_mfind(d, ids[i], ids[j]);
    if (!m)
        return;
    size_t at = (*nh)++;
    heap[at] = (DGBpeCand){m->rank, i, ids[i], ids[j]};
    while (at && dgt_bpe_less(&heap[at], &heap[(at - 1) / 2])) {
        DGBpeCand z = heap[at];
        heap[at] = heap[(at - 1) / 2];
        heap[(at - 1) / 2] = z;
        at = (at - 1) / 2;
    }
}

static void dgt_piece(DGTokenizer *d, const char *s, size_t n, Tokens *out) {
    size_t slots = n ? n : 1, bytes = 0;
    jb_workspace_plan(&bytes, slots, sizeof(uint32_t));
    jb_workspace_plan(&bytes, slots, sizeof(uint32_t));
    jb_workspace_plan(&bytes, slots, sizeof(uint32_t));
    jb_workspace_plan(&bytes, jb_size_mul(slots, 3), sizeof(DGBpeCand));
    jb_workspace_plan(&bytes, jb_size_mul((size_t)d->maxlen, 2), sizeof(char));
    JBArena scratch;
    jb_arena_init(&scratch, bytes);
    uint32_t *ids = jb_arena_alloc(&scratch, slots, sizeof *ids, 0);
    uint32_t *next = jb_arena_alloc(&scratch, slots, sizeof *next, 0);
    uint32_t *prev = jb_arena_alloc(&scratch, slots, sizeof *prev, 0);
    DGBpeCand *heap = jb_arena_alloc(&scratch, jb_size_mul(slots, 3), sizeof *heap, 0);
    char *joined = jb_arena_alloc(&scratch, jb_size_mul((size_t)d->maxlen, 2), sizeof *joined, 0);
    uint32_t k = 0;
    for (size_t p = 0; p < n;) {
        size_t q = p;
        next_cp((const unsigned char *)s, n, &q);
        Vocab *v = dgt_vfind(d, s + p, q - p);
        if (v)
            ids[k++] = (uint32_t)v->id;
        else {
            for (; p < q; p++) {
                char z[7];
                snprintf(z, sizeof z, "<0x%02X>", (unsigned char)s[p]);
                v = dgt_vfind(d, z, 6);
                if (!v)
                    die("DiffusionGemma byte fallback token absent");
                ids[k++] = (uint32_t)v->id;
            }
            continue;
        }
        p = q;
    }
    /* Repeatedly merge the lowest-rank adjacent pair, leftmost first. A heap
     * ordered by (rank, original position) with lazy invalidation picks the
     * same pair as a full rescan, in O(k log k) instead of O(k^2). */
    for (uint32_t i = 0; i < k; i++) {
        next[i] = i + 1 < k ? i + 1 : UINT32_MAX;
        prev[i] = i ? i - 1 : UINT32_MAX;
    }
    size_t nh = 0;
    for (uint32_t i = 0; i + 1 < k; i++)
        dgt_bpe_push(d, heap, &nh, ids, i, i + 1);
    while (nh) {
        DGBpeCand c = heap[0];
        heap[0] = heap[--nh];
        for (size_t i = 0;;) {
            size_t l = 2 * i + 1, r = l + 1, m = i;
            if (l < nh && dgt_bpe_less(&heap[l], &heap[m]))
                m = l;
            if (r < nh && dgt_bpe_less(&heap[r], &heap[m]))
                m = r;
            if (m == i)
                break;
            DGBpeCand z = heap[i];
            heap[i] = heap[m];
            heap[m] = z;
            i = m;
        }
        uint32_t at = c.pos, bt = next[at];
        if (ids[at] != c.a || bt == UINT32_MAX || ids[bt] != c.b)
            continue;
        Vocab *a = d->by_id[c.a], *b = d->by_id[c.b];
        size_t joined_n = jb_size_add((size_t)a->n, b->n);
        if (joined_n > (size_t)d->maxlen * 2)
            die("DiffusionGemma BPE merge exceeds tokenizer scratch");
        memcpy(joined, a->s, a->n);
        memcpy(joined + a->n, b->s, b->n);
        Vocab *v = dgt_vfind(d, joined, joined_n);
        if (!v)
            die("DiffusionGemma merged token absent");
        ids[at] = (uint32_t)v->id;
        ids[bt] = UINT32_MAX;
        next[at] = next[bt];
        if (next[at] != UINT32_MAX)
            prev[next[at]] = at;
        if (prev[at] != UINT32_MAX)
            dgt_bpe_push(d, heap, &nh, ids, prev[at], at);
        if (next[at] != UINT32_MAX)
            dgt_bpe_push(d, heap, &nh, ids, at, next[at]);
    }
    for (uint32_t i = 0; i < k; i = next[i])
        push(out, (int)ids[i]);
    jb_arena_free(&scratch);
}

/* The longest special token at the start of s (n bytes), or NULL: a binary
 * search per length, so the cost is set by the number of distinct lengths,
 * not of special tokens. */
JB_INTERNAL Vocab *dgt_special_at(const DGTokenizer *d, const char *s, size_t n) {
    for (uint32_t g = 0; g < d->special_groups; g++) {
        uint32_t lo = d->special_group[g], hi = d->special_group[g + 1];
        uint32_t len = d->special[lo]->n;
        if (len > n)
            continue;
        while (lo < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            int c = memcmp(s, d->special[mid]->s, len);
            if (!c)
                return d->special[mid];
            if (c < 0)
                hi = mid;
            else
                lo = mid + 1;
        }
    }
    return NULL;
}

JB_INTERNAL Tokens dgt_tokenize(DGTokenizer *d, const char *s) {
    Tokens out = {0};
    size_t n = strlen(s), plain = 0, i = 0;
    while (i < n) {
        Vocab *hit = NULL;
        if (!d->special_first[(unsigned char)s[i]]) {
            i++;
            continue;
        }
        hit = dgt_special_at(d, s + i, n - i);
        if (!hit) {
            i++;
            continue;
        }
        if (i > plain) {
            size_t zcap = (i - plain) * 3 + 1, zlen = 0;
            char *z = xmalloc(zcap);
            for (size_t q = plain; q < i; q++) {
                if (s[q] == ' ')
                    memcpy(z + zlen, "\xE2\x96\x81", 3), zlen += 3;
                else
                    z[zlen++] = s[q];
            }
            dgt_piece(d, z, zlen, &out);
            jb_release(z);
        }
        push(&out, hit->id);
        i += hit->n;
        plain = i;
    }
    if (plain < n) {
        size_t zcap = (n - plain) * 3 + 1, zlen = 0;
        char *z = xmalloc(zcap);
        for (size_t q = plain; q < n; q++) {
            if (s[q] == ' ')
                memcpy(z + zlen, "\xE2\x96\x81", 3), zlen += 3;
            else
                z[zlen++] = s[q];
        }
        dgt_piece(d, z, zlen, &out);
        jb_release(z);
    }
    return out;
}

JB_INTERNAL void dg_mt_seed(DGMT *r, uint32_t seed) {
    r->mt[0] = 19650218u;
    for (int i = 1; i < 624; i++)
        r->mt[i] = 1812433253u * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + i;
    int i = 1, j = 0;
    for (int q = 624; q; q--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1664525u)) + seed + j;
        i++;
        j++;
        if (i >= 624) {
            r->mt[0] = r->mt[623];
            i = 1;
        }
        if (j >= 1)
            j = 0;
    }
    for (int q = 623; q; q--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1566083941u)) - i;
        i++;
        if (i >= 624) {
            r->mt[0] = r->mt[623];
            i = 1;
        }
    }
    r->mt[0] = 0x80000000u;
    r->at = 624;
}

static uint32_t dg_mt_u32(DGMT *r) {
    if (r->at >= 624) {
        for (int i = 0; i < 624; i++) {
            uint32_t y = (r->mt[i] & 0x80000000u) | (r->mt[(i + 1) % 624] & 0x7fffffffu);
            r->mt[i] = r->mt[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
        }
        r->at = 0;
    }
    uint32_t y = r->mt[r->at++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

JB_INTERNAL uint32_t dg_mt_vocab(DGMT *r) {
    uint32_t x;
    do {
        x = dg_mt_u32(r) >> 13;
    } while (x >= DG_VOCAB);
    return x;
}

JB_INTERNAL float dg_bf(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] << 16 | (uint32_t)p[1] << 24;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

JB_INTERNAL float dg_at(const DGTensor *t, uint64_t i) {
    return dg_bf(t->data + i * 2);
}

/* E4M3 to float by assembling the bits: normal values rebias the exponent
 * (7 to 127) and move the mantissa up; subnormals are m * 2^-9. Every E4M3
 * value is exact in float, so this equals the ldexpf formulation for all 256
 * inputs (the selftest checks each), at a fraction of the cost on the NVFP4
 * scale and quantization paths. */
JB_INTERNAL float dg_f8e4m3(uint8_t u) {
    uint32_t e = (u >> 3) & 15, m = u & 7, bits;
    float x;
    if (e) {
        bits = ((e + 120) << 23) | (m << 20);
        memcpy(&x, &bits, sizeof x);
    } else
        x = (float)m * 0x1p-9f;
    return u >> 7 ? -x : x;
}
