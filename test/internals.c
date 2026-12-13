/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* White-box regressions for library internals that no public call can reach
 * without a full checkpoint: dist/jb.c is included, as the fuzz harnesses do,
 * and each case runs under an error frame. Findings from
 * docs/audits/2026-12-13-c-audit.md are named by their ids. */
#define main jb_main
#include "../dist/jb.c"
#undef main

static int failures;

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fputc('\n', stderr);                                                                   \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

/* Run fn under a frame; the failure message, or NULL when it succeeded. */
static const char *run(void (*fn)(void *), void *arg) {
    static char message[512];
    JBErrorFrame frame;
    jb_frame_enter(&frame, JB_ERROR_MODEL);
    if (setjmp(frame.jump)) {
        (void)jb_frame_fail(&frame);
        snprintf(message, sizeof message, "%s", jb_error_message);
        return message;
    }
    fn(arg);
    jb_frame_leave(&frame);
    return NULL;
}

/* ── H1: every NVFP4 expert is shape-checked at load ──────────────────── */

typedef struct {
    DGModel model;
    DGTensor tensors[11];
    char names[11][96];
    uint8_t scalar[4];
    DGNvExpert expert;
} Expert;

static int tensor_order(const void *a, const void *b) {
    return strcmp(((const DGTensor *)a)->name, ((const DGTensor *)b)->name);
}

static void expert_init(Expert *x, int l, int e) {
    static const struct {
        const char *tail;
        int dtype, nd;
        uint64_t a, b;
    } spec[11] = {
        {"gate_proj.weight", DG_U8, 2, DG_MOE, DG_H / 2},
        {"gate_proj.weight_scale", DG_F8E4M3, 2, DG_MOE, DG_H / 16},
        {"gate_proj.weight_scale_2", DG_F32, 0, 0, 0},
        {"gate_proj.input_scale", DG_F32, 0, 0, 0},
        {"up_proj.weight", DG_U8, 2, DG_MOE, DG_H / 2},
        {"up_proj.weight_scale", DG_F8E4M3, 2, DG_MOE, DG_H / 16},
        {"up_proj.weight_scale_2", DG_F32, 0, 0, 0},
        {"down_proj.weight", DG_U8, 2, DG_H, DG_MOE / 2},
        {"down_proj.weight_scale", DG_F8E4M3, 2, DG_H, DG_MOE / 16},
        {"down_proj.weight_scale_2", DG_F32, 0, 0, 0},
        {"down_proj.input_scale", DG_F32, 0, 0, 0},
    };

    memset(x, 0, sizeof *x);
    float one = 1.0f;
    memcpy(x->scalar, &one, 4);
    for (int i = 0; i < 11; i++) {
        DGTensor *t = &x->tensors[i];
        snprintf(x->names[i], sizeof x->names[i], "model.decoder.layers.%d.experts.%d.%s", l, e,
                 spec[i].tail);
        t->name = x->names[i];
        t->dtype = spec[i].dtype;
        t->nd = spec[i].nd;
        t->shape[0] = spec[i].a;
        t->shape[1] = spec[i].b;
        t->data = x->scalar; /* only the scalars are read here */
        t->bytes = spec[i].nd ? spec[i].a * spec[i].b : 4;
    }
    qsort(x->tensors, 11, sizeof *x->tensors, tensor_order);
    x->model.tensor = x->tensors;
    x->model.nt = 11;
}

static DGTensor *expert_tensor(Expert *x, const char *tail) {
    for (int i = 0; i < 11; i++) {
        const char *name = x->tensors[i].name;
        size_t n = strlen(name), k = strlen(tail);
        if (n > k && name[n - k - 1] == '.' && !strcmp(name + n - k, tail))
            return &x->tensors[i];
    }
    return NULL;
}

static void expert_load(void *arg) {
    Expert *x = arg;
    dg_load_nvexpert(&x->model, 5, 7, &x->expert);
}

static void test_nvfp4_experts(void) {
    static Expert x;
    expert_init(&x, 5, 7);
    CHECK(!run(expert_load, &x), "a well-formed expert is accepted");

    /* The shapes the audit found accepted for experts other than 0.0. */
    struct {
        const char *tail;
        int dtype, nd;
        uint64_t a, b;
    } bad[] = {
        {"gate_proj.weight", DG_U8, 1, 2, 0},         /* far too small: an over-read */
        {"up_proj.weight", DG_BF16, 2, DG_MOE, DG_H}, /* BF16 in the slot: an overflow write */
        {"down_proj.weight", DG_U8, 2, DG_MOE, DG_H / 2},
        {"down_proj.weight_scale", DG_F8E4M3, 2, DG_H, DG_MOE / 32},
        {"gate_proj.weight_scale_2", DG_F32, 1, 1, 0},
    };

    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        expert_init(&x, 5, 7);
        DGTensor *t = expert_tensor(&x, bad[i].tail);
        t->dtype = bad[i].dtype;
        t->nd = bad[i].nd;
        t->shape[0] = bad[i].a;
        t->shape[1] = bad[i].b;
        const char *message = run(expert_load, &x);
        CHECK(message && strstr(message, "bad NVFP4 expert tensor"), "%s refused, got %s",
              bad[i].tail, message ? message : "success");
    }
}

/* ── L4: a non-finite number is never written as invalid JSON ─────────── */

typedef struct {
    double value;
    DGBuf out;
} Number;

static void number_write(void *arg) {
    Number *n = arg;
    db_number(&n->out, n->value);
}

static void test_non_finite_numbers(void) {
    double values[] = {NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < 3; i++) {
        Number n = {values[i], {0}};
        const char *message = run(number_write, &n);
        CHECK(message && strstr(message, "non-finite"), "%g refused, got %s", values[i],
              message ? message : n.out.p);
    }
    Number n = {0.25, {0}};
    CHECK(!run(number_write, &n) && !strcmp(n.out.p, "0.25"), "0.25 written");
    jb_release(n.out.p);
}

/* ── M2: library messages that name user text stay valid UTF-8 ──────── */

static void duplicate_long_key(void *arg) {
    int count;
    JTok *t = json_tokens(arg, strlen(arg), &count);
    jb_release(t);
}

static void die_with_long_name(void *arg) {
    die2("cannot open", arg);
}

static void test_messages_stay_utf8(void) {
    /* A key or name long enough that the 256-byte message ends inside "é". */
    for (int pad = 220; pad < 250; pad++) {
        char key[300], json[700];
        memset(key, 'k', (size_t)pad);
        snprintf(key + pad, sizeof key - (size_t)pad, "\xc3\xa9\xc3\xa9\xc3\xa9");
        snprintf(json, sizeof json, "{\"%s\":1,\"%s\":2}", key, key);
        const char *message = run(duplicate_long_key, json);
        CHECK(message && strstr(message, "duplicate JSON object key"), "duplicate refused");
        CHECK(message && json_utf8_valid(message, strlen(message)), "pad %d: valid UTF-8", pad);
        message = run(die_with_long_name, key);
        CHECK(message && json_utf8_valid(message, strlen(message)), "die2 pad %d: valid UTF-8",
              pad);
    }
}

/* ── L6: special-token matching is the longest match, in bounded time ── */

static Vocab *linear_special(Vocab *const *special, uint32_t ns, const char *s, size_t n) {
    Vocab *hit = NULL;
    for (uint32_t q = 0; q < ns; q++)
        if (special[q]->n <= n && !memcmp(s, special[q]->s, special[q]->n) &&
            (!hit || special[q]->n > hit->n))
            hit = special[q];
    return hit;
}

static void index_specials(void *arg) {
    dgt_index_specials(arg);
}

static void test_special_tokens(void) {
    enum { count = 6000 };

    static Vocab vocab[count];
    static Vocab *special[count], *original[count];
    static char text[count][24];
    uint64_t rs = 7;
    for (int i = 0; i < count; i++) {
        /* Many tokens share "<", and lengths and prefixes overlap. */
        int len = snprintf(text[i], sizeof text[i], "<%x%s", (unsigned)(jb_rng(&rs) % 4096),
                           i % 3 ? ">" : "");
        vocab[i] = (Vocab){i, text[i], (uint32_t)len};
        special[i] = original[i] = &vocab[i];
    }
    DGTokenizer d = {0};
    d.special = special;
    d.ns = count;
    CHECK(!run(index_specials, &d), "specials indexed");
    char probe[32];
    for (int t = 0; t < 20000; t++) {
        snprintf(probe, sizeof probe, "<%x%s rest", (unsigned)(jb_rng(&rs) % 5000),
                 t % 2 ? ">" : "");
        size_t n = strlen(probe);
        Vocab *want = linear_special(original, count, probe, n),
              *got = dgt_special_at(&d, probe, n);
        CHECK(want == got ||
                  (want && got && want->n == got->n && !memcmp(want->s, got->s, want->n)),
              "longest special match for %s", probe);
    }
    /* The audit's case: a megabyte of "<" took about 18 s with 6000 tokens. */
    size_t n = 1 << 20;
    char *many = malloc(n + 1);
    memset(many, '<', n);
    many[n] = 0;
    uint64_t start = now_ns();
    size_t hits = 0;
    for (size_t i = 0; i < n; i++)
        hits += dgt_special_at(&d, many + i, n - i) != NULL;
    double seconds = (double)(now_ns() - start) / 1e9;
    CHECK(!hits && seconds < 2.0, "1 MiB of '<' scanned in %.2f s (%zu hits)", seconds, hits);
    free(many);
    jb_release(d.special_group);
}

/* ── L7: nested JSON is checked and canonicalized in linear time ──────── */

static void canonical_nested(void *arg) {
    const char *json = arg;
    int count;
    JTok *t = json_tokens(json, strlen(json), &count);
    char *c = dg_json_canonical(json, t, count, 0, 1, 0);
    jb_release(c);
    jb_release(t);
}

static void test_nested_json(void) {
    /* 250 nested objects of two members (the second at the end, so it
     * follows the whole inner subtree) around a large array: the audit's
     * shape, 12 s for 32 MB before. */
    enum { depth = 250, elements = 4000000 };

    size_t cap = (size_t)depth * 32 + (size_t)elements * 2 + 64, n = 0;
    char *json = malloc(cap);
    for (int d = 0; d < depth; d++)
        n += (size_t)snprintf(json + n, cap - n, "{\"a\":");
    json[n++] = '[';
    for (int e = 0; e < elements; e++) {
        json[n++] = '1';
        json[n++] = e + 1 < elements ? ',' : ']';
    }
    for (int d = 0; d < depth; d++)
        n += (size_t)snprintf(json + n, cap - n, ",\"b\":%d}", d);
    json[n] = 0;
    uint64_t start = now_ns();
    CHECK(!run(canonical_nested, json), "nested JSON canonicalizes");
    double seconds = (double)(now_ns() - start) / 1e9;
    CHECK(seconds < 1.0, "%zu bytes nested %d deep took %.2f s", n, depth, seconds);
    /* A duplicate two levels down, after a long first member, is still found. */
    const char *duplicate = "{\"x\":{\"long\":[1,2,[3,{\"k\":4}]],\"y\":1,\"y\":2},\"z\":0}";
    const char *message = run(canonical_nested, (void *)duplicate);
    CHECK(message && strstr(message, "duplicate JSON object key: y"), "nested duplicate found");
    free(json);
}

/* ── L8: a merge pair listed twice is refused ──────────────────────────── */

static void sort_merges(void *arg) {
    dgt_sort_merges(arg);
}

static void test_duplicate_merges(void) {
    Merge merges[4] = {{5, 6, 0}, {1, 2, 1}, {3, 4, 2}, {7, 8, 3}};
    DGTokenizer d = {0};
    d.merge = merges;
    d.nm = 4;
    CHECK(!run(sort_merges, &d), "distinct merges accepted");
    CHECK(merges[0].a == 1 && merges[3].a == 7, "merges sorted by pair");
    Merge repeated[3] = {{5, 6, 0}, {1, 2, 1}, {5, 6, 2}};
    d.merge = repeated;
    d.nm = 3;
    const char *message = run(sort_merges, &d);
    CHECK(message && strstr(message, "duplicate tokenizer merge"), "a repeated pair refused");
}

/* ── L10: a call made from an allocator callback owns its result ─────── */

static struct {
    jb_model *model;
    jb_session *inner;
    jb_status inner_status;
    int armed, live;
    void *blocks[4096];
} reentry;

static int reentry_live(const void *p) {
    for (int i = 0; i < reentry.live; i++)
        if (reentry.blocks[i] == p)
            return 1;
    return 0;
}

static void *reentry_allocate(void *context, size_t n) {
    (void)context;
    if (reentry.armed) {
        reentry.armed = 0;
        /* A host's allocator that calls back into the library. */
        reentry.inner_status = jb_session_create_json(reentry.model, NULL, 0, &reentry.inner);
    }
    void *p = malloc(n);
    if (p && reentry.live < 4096)
        reentry.blocks[reentry.live++] = p;
    return p;
}

static void *reentry_reallocate(void *context, void *old, size_t n) {
    (void)context;
    void *p = realloc(old, n);
    for (int i = 0; p && i < reentry.live; i++)
        if (reentry.blocks[i] == old)
            reentry.blocks[i] = p;
    return p;
}

static void reentry_release(void *context, void *p) {
    (void)context;
    for (int i = 0; i < reentry.live; i++)
        if (reentry.blocks[i] == p) {
            reentry.blocks[i] = reentry.blocks[--reentry.live];
            break;
        }
    free(p);
}

static void test_allocator_reentry(void) {
    jb_model *model = calloc(1, sizeof *model);
    model->allocator = (jb_allocator){sizeof(jb_allocator), NULL, reentry_allocate,
                                      reentry_reallocate, reentry_release};
    atomic_init(&model->references, 100);
    reentry.model = model;
    reentry.armed = 1;
    /* The outer call fails (no tokenizer) after the callback made a session. */
    jb_session *outer = NULL;
    jb_status status = jb_session_create_json(model, "{\"q\":{\"type\":\"noul\"}}", 20, &outer);
    CHECK(status != JB_OK && !outer, "the outer call fails");
    CHECK(reentry.inner_status == JB_OK && reentry.inner, "the inner call succeeded");
    CHECK(reentry.inner && reentry_live((JBAllocation *)reentry.inner - 1),
          "the outer failure did not free the inner call's session");
    jb_session_free(reentry.inner);
    free(model);
}

int main(void) {
    test_nvfp4_experts();
    test_non_finite_numbers();
    test_messages_stay_utf8();
    test_special_tokens();
    test_nested_json();
    test_duplicate_merges();
    test_allocator_reentry();
    if (failures) {
        fprintf(stderr, "%d internal check(s) failed\n", failures);
        return 1;
    }
    puts("{\"internals\":\"ok\"}");
    return 0;
}
