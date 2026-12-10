/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Runs jb-serve's startup device check once and prints its verdict as JSON,
 * for test/serve_device.py over test/fake_cuda.c.
 *     serve-device-test UUID MODEL_DIRECTORY MARGIN_MIB */
#include "../apps/serve/serve_device.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    jb_serve_device d;
    char why[160] = "";
    uint64_t checkpoint = jb_serve_checkpoint_bytes(argv[2]);
    int failed = jb_serve_device_check(
        argv[1], checkpoint, (uint64_t)strtoull(argv[3], NULL, 10) << 20, &d, why, sizeof why);
    /* The fake library stays loaded; ask it whether the context was released. */
    int balanced = -1;
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    void *symbol = cuda ? dlsym(cuda, "jb_fake_cuda_balanced") : NULL;
    if (symbol) {
        int (*check)(void);
        memcpy(&check, &symbol, sizeof symbol);
        balanced = check();
    }
    printf("{\"passed\":%s,\"why\":\"%s\",\"uuid\":\"%s\",\"driver\":%d,\"nvrtc\":%d,"
           "\"compute\":\"%d.%d\",\"free_mib\":%llu,\"checkpoint_bytes\":%llu,\"balanced\":%d}\n",
           failed ? "false" : "true", why, d.uuid, d.driver_version, d.nvrtc_version,
           d.compute_major, d.compute_minor, (unsigned long long)(d.free_bytes >> 20),
           (unsigned long long)checkpoint, balanced);
    return failed ? 1 : 0;
}
