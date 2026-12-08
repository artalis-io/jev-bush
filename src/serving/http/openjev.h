/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* OpenJev request validation and response rendering for the HTTP coordinator.
 * Jev Bush only: this is the product-specific half that a shared serving
 * library would take as a protocol plug-in. Shapes follow OpenJev 1.1.0
 * (razorback16/openjev 779a804); test/fixtures/openjev holds recorded cases. */
#ifndef JB_SERVING_OPENJEV_H
#define JB_SERVING_OPENJEV_H
#include <serving/jb_http.h>
#include <yyjson.h>
#include <stdbool.h>

typedef struct {
    const yyjson_alc *alc;
    const char *alias; /* served model name */
    uint32_t max_questions;
} jb_openjev_policy;

/* A rendered body, allocated through policy->alc. */
typedef struct {
    unsigned status;
    const char *retry_after; /* static or NULL */
    char *body;
    size_t bytes;
} jb_openjev_reply;

void jb_openjev_reply_free(const jb_openjev_policy *, jb_openjev_reply *);

/* Validate a request for route. On success returns true with reply->status 0
 * and reply->body the System One request JSON to run (NULL for System One:
 * run the body as sent). Otherwise reply holds the error response. false
 * means memory ran out and nothing was rendered. json_content: the request had
 * no Content-Type or a JSON one. As in OpenJev, System One reads other bodies
 * as text (a 422) and Decisions parses the body whatever its type. */
bool jb_openjev_request(const jb_openjev_policy *, uint32_t route, const void *body, size_t bytes,
                        bool json_content, jb_openjev_reply *reply);

/* Render a completed decision. original is the request as the client sent it;
 * result is the library's result JSON. false: the result is malformed or
 * memory ran out. */
bool jb_openjev_result(const jb_openjev_policy *, uint32_t route, const void *original,
                       size_t original_bytes, const void *result, size_t result_bytes,
                       jb_openjev_reply *reply);

/* An error in the route's shape. error_type NULL gives OpenJev's plain
 * {"detail": message}; route NONE always uses the System One shape. */
bool jb_openjev_error(const jb_openjev_policy *, uint32_t route, unsigned status,
                      const char *error_type, const char *message, jb_openjev_reply *reply);

/* GET /v1/models. */
bool jb_openjev_models(const jb_openjev_policy *, const char *description, const char *release_date,
                       jb_openjev_reply *reply);
#endif
