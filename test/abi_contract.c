/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Print the public ABI's layout as JSON; test/abi_contract.py compares it with
 * the recorded fixture. A change is an ABI break unless the fixture, the API
 * version and the release notes change together. */
#include "jb.h"
#include "jb_infer.h"

#include <stddef.h>
#include <stdio.h>

#define JB_ABI_SIZE(type) printf("\"%s\":%zu,", #type, sizeof(type))
#define JB_ABI_OFFSET(type, member) printf("\"%s.%s\":%zu,", #type, #member, offsetof(type, member))
#define JB_ABI_VALUE(name) printf("\"%s\":%u,", #name, (unsigned)(name))

int main(void) {
    if (sizeof(void *) != 8 || sizeof(size_t) != 8)
        return 2; /* the fixture records 64-bit layouts */
    putchar('{');
    JB_ABI_SIZE(jb_allocator);
    JB_ABI_SIZE(jb_model_options);
    JB_ABI_SIZE(jb_abi_info);
    JB_ABI_SIZE(jb_string);
    JB_ABI_SIZE(jb_model_info);
    JB_ABI_SIZE(jb_candidate);
    JB_ABI_SIZE(jb_question);
    JB_ABI_SIZE(jb_schema);
    JB_ABI_SIZE(jb_input);
    JB_ABI_SIZE(jb_probability);
    JB_ABI_SIZE(jb_answer);
    JB_ABI_SIZE(jb_result);
    JB_ABI_OFFSET(jb_allocator, release);
    JB_ABI_OFFSET(jb_model_options, log);
    JB_ABI_OFFSET(jb_abi_info, model_info_size);
    JB_ABI_OFFSET(jb_model_info, max_canvas_tokens);
    JB_ABI_OFFSET(jb_question, candidate_count);
    JB_ABI_OFFSET(jb_input, samples);
    JB_ABI_OFFSET(jb_answer, confidence);
    JB_ABI_OFFSET(jb_result, candidate_ms);
    JB_ABI_VALUE(JB_API_VERSION);
    JB_ABI_VALUE(JB_MAX_BATCH_INPUTS);
    JB_ABI_VALUE(JB_OK);
    JB_ABI_VALUE(JB_ERROR_INVALID_ARGUMENT);
    JB_ABI_VALUE(JB_ERROR_IO);
    JB_ABI_VALUE(JB_ERROR_MODEL);
    JB_ABI_VALUE(JB_ERROR_REQUEST);
    JB_ABI_VALUE(JB_ERROR_OUT_OF_MEMORY);
    JB_ABI_VALUE(JB_ERROR_INTERNAL);
    JB_ABI_VALUE(JB_ERROR_CANCELLED);
    JB_ABI_VALUE(JB_LOG_ERROR);
    JB_ABI_VALUE(JB_LOG_WARNING);
    JB_ABI_VALUE(JB_LOG_INFO);
    JB_ABI_VALUE(JB_DECISION_BOOLEAN);
    JB_ABI_VALUE(JB_DECISION_CHOICE);
    /* Provider ABI 1.0 */
    JB_ABI_VALUE(JB_INFER_ABI_MAJOR);
    JB_ABI_VALUE(JB_INFER_ABI_MISMATCH);
    JB_ABI_VALUE(JB_INFER_INVALID_STATE);
    JB_ABI_VALUE(JB_INFER_NOT_READY);
    JB_ABI_VALUE(JB_INFER_UNSUPPORTED);
    JB_ABI_VALUE(JB_INFER_EXT_LOGGER);
    JB_ABI_VALUE(JB_INFER_EXT_ARTIFACT_MANIFEST);
    JB_ABI_VALUE(JB_REQUEST_CANCELLED);
    JB_ABI_VALUE(JB_CANCEL_TOO_LATE);
    JB_ABI_SIZE(jb_infer_bytes);
    JB_ABI_SIZE(jb_infer_array);
    JB_ABI_SIZE(jb_infer_error_v1);
    JB_ABI_SIZE(jb_infer_backend_info_v1);
    JB_ABI_SIZE(jb_infer_extension_v1);
    JB_ABI_SIZE(jb_infer_artifact_manifest_v1);
    JB_ABI_SIZE(jb_infer_model_config_v1);
    JB_ABI_SIZE(jb_infer_source_v1);
    JB_ABI_SIZE(jb_infer_model_info_v1);
    JB_ABI_SIZE(jb_infer_memory_plan_v1);
    JB_ABI_SIZE(jb_infer_session_config_v1);
    JB_ABI_SIZE(jb_infer_input_v1);
    JB_ABI_SIZE(jb_infer_request_config_v1);
    JB_ABI_SIZE(jb_infer_event_v1);
    JB_ABI_SIZE(jb_infer_result_v1);
    JB_ABI_SIZE(jb_infer_api_v1);
    JB_ABI_OFFSET(jb_infer_api_v1, request_run);
    JB_ABI_OFFSET(jb_infer_api_v1, request_cancel);
    JB_ABI_OFFSET(jb_infer_api_v1, query_extension);
    JB_ABI_OFFSET(jb_infer_error_v1, message);
    /* The library must agree with the header it was built from. */
    jb_abi_info info = {sizeof info, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (jb_get_abi_info(&info) != JB_OK)
        return 1;
    printf("\"library.api_version\":%u,\"library.result_size\":%zu,", info.api_version,
           info.result_size);
    printf("\"JB_DECISION_SCORE\":%u}\n", (unsigned)JB_DECISION_SCORE);
    return 0;
}
