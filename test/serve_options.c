/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 test/serve_options.c; shared-component candidate.
 * Adapted: JB_TEST_ACCELERATOR stands in for a CUDA build's compiled features;
 * prints the device fields. */
#include "../apps/serve/serve_options.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    jb_serve_options options;
    jb_serve_options_defaults(&options);
    const char *accelerator = getenv("JB_TEST_ACCELERATOR");
    if (jb_serve_options_environment(&options, accelerator && *accelerator == '1'))
        return 2;
    if (jb_serve_notify("READY=1"))
        return 3;
    printf("valid %u %u %u %u %u %u %s %s %u %u %s\n", options.port, options.retained,
           options.shutdown_ms, options.shards, options.prefix_cache, options.max_questions,
           options.model_name, options.cuda ? "cuda" : "cpu", options.fast_math,
           options.gpu_margin_mib, options.gpu_uuid[0] ? options.gpu_uuid : "-");
    return 0;
}
