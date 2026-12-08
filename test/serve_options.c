/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 test/serve_options.c; shared-component candidate. */
#include "../apps/serve/serve_options.h"
#include <stdio.h>

int main(void) {
    jb_serve_options options;
    jb_serve_options_defaults(&options);
    if (jb_serve_options_environment(&options))
        return 2;
    if (jb_serve_notify("READY=1"))
        return 3;
    printf("valid %u %u %u %u %u %u %s\n", options.port, options.retained, options.shutdown_ms,
           options.shards, options.prefix_cache, options.max_questions, options.model_name);
    return 0;
}
