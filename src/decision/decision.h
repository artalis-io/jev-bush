/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_DECISION_DECISION_H
#define JB_DECISION_DECISION_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

typedef struct {
    char *p;
    size_t n, cap, limit;
} DGBuf;

typedef struct {
    int key, criteria, nc;
    char *kind;
    char **cand, **label;
    double *prob;
} DecisionWork;

typedef struct {
    const char *j, *qj;
    JTok *t, *qt;
    int nt, qnt, si, qroot, requested;
    int separate_qtokens;
    char *state, *reqid, *qowned;
} DGRequest;

JB_INTERNAL void db_mem(DGBuf *b, const char *p, size_t n);
JB_INTERNAL void db_ch(DGBuf *b, char c);
JB_INTERNAL void db_number(DGBuf *b, double value);
JB_INTERNAL void db_millis(DGBuf *b, double ms);
JB_INTERNAL void db_json_string(DGBuf *b, const char *s, int ascii);
JB_INTERNAL void dg_json_value(DGBuf *b, const char *j, JTok *t, int nt, int at, int sort_keys,
                               int ascii);
JB_INTERNAL char *dg_text_of(const char *j, JTok *t, int nt, int at);
JB_INTERNAL void dg_sha256(const uint8_t *p, size_t n, uint8_t out[32]);
#if (!defined(JB_NO_MAIN))
JB_INTERNAL char *read_all(const char *path, size_t *nn);
#endif
JB_INTERNAL void normalize_scores(const double *score, int n, double *prob);
JB_INTERNAL void dg_choice_candidate(int ci, char label[3]);
JB_INTERNAL char *dg_system_prompt(const char *qj, JTok *qt, int qnt, DecisionWork *w, int nq);
JB_INTERNAL void dg_request_parse(DGRequest *r, const char *j, size_t len);
JB_INTERNAL void dg_request_free(DGRequest *r);
JB_INTERNAL uint32_t dg_request_seed(const DGRequest *r);
JB_INTERNAL DecisionWork *dg_questions(const DGRequest *r, char **choice_label, int *nq_out);
JB_INTERNAL void dg_questions_free(DecisionWork *w, int nq);
JB_INTERNAL void dg_schema_validate(DGTokenizer *tokenizer, const char *json, size_t length);
#if (!defined(JB_NO_MAIN))
JB_INTERNAL char *dg_answer_template(DecisionWork *w, int nq, const int *pick);
#endif
JB_INTERNAL int dg_systemone(DGModel *m, DGTokenizer *tok, const char *j, size_t len,
                             DGPrefixCache *prefix_cache, DGWorkspace *workspace, char **output,
                             size_t *output_length, jb_result **typed_result);
JB_INTERNAL int dg_systemone_parts(DGModel *m, DGTokenizer *tok, const char *state_json,
                                   size_t state_length, const char *id, size_t id_length,
                                   const char *questions_json, size_t questions_length,
                                   uint32_t samples, DGPrefixCache *prefix_cache,
                                   DGWorkspace *workspace, jb_result **typed_result);
JB_INTERNAL int dg_system_batch(DGModel *m, DGTokenizer *tok, const char *const *row,
                                const size_t *len, int batch, DGPrefixCache *prefix,
                                DGWorkspace *workspace, char **output, size_t *output_length,
                                jb_result **typed_result);
JB_INTERNAL int dg_system_batch_parts(DGModel *m, DGTokenizer *tok, const jb_input *input,
                                      int batch, const char *questions_json,
                                      size_t questions_length, DGPrefixCache *prefix,
                                      DGWorkspace *workspace, jb_result **typed_result);

#endif
