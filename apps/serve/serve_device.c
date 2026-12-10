/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* The library loads CUDA with dlopen on first use and falls back to the CPU
 * quietly; a server asked for a GPU must not. So before the model loads,
 * jb-serve opens the same driver and NVRTC libraries, by the same names, and
 * checks the one device CUDA_VISIBLE_DEVICES leaves visible. It retains and
 * releases the device's primary context only to read free memory; the
 * library retains that same context later. Nothing here changes a setting. */
#define _POSIX_C_SOURCE 200809L
#include "serve_device.h"
#include <dirent.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

typedef int jb_cu_result;
typedef int jb_cu_device;
typedef struct jb_cu_context *jb_cu_context;

typedef struct {
    unsigned char bytes[16];
} jb_cu_uuid;

enum { JB_CU_COMPUTE_MAJOR = 75, JB_CU_COMPUTE_MINOR = 76 };

uint64_t jb_serve_checkpoint_bytes(const char *model) {
    DIR *directory = opendir(model);
    if (!directory)
        return 0;
    uint64_t total = 0;
    int failed = 0;
    for (struct dirent *e; (e = readdir(directory));) {
        size_t n = strlen(e->d_name);
        static const char suffix[] = ".safetensors";
        if (n < sizeof suffix || strcmp(e->d_name + n - (sizeof suffix - 1), suffix))
            continue;
        char path[4096];
        struct stat st;
        int written = snprintf(path, sizeof path, "%s/%s", model, e->d_name);
        if (written < 0 || (size_t)written >= sizeof path || stat(path, &st) ||
            !S_ISREG(st.st_mode) || st.st_size < 0) {
            failed = 1;
            break;
        }
        total += (uint64_t)st.st_size;
    }
    closedir(directory);
    return failed ? 0 : total;
}

static int jb_serve_device_fail(char *why, size_t capacity, const char *reason) {
    snprintf(why, capacity, "%s", reason);
    return -1;
}

/* Object pointer to function pointer, as dlsym requires on POSIX. */
static int jb_serve_symbol(void *library, const char *name, void *out) {
    void *symbol = library ? dlsym(library, name) : NULL;
    memcpy(out, &symbol, sizeof symbol);
    return symbol != NULL;
}

int jb_serve_device_check(const char *uuid, uint64_t checkpoint_bytes, uint64_t margin_bytes,
                          jb_serve_device *d, char *why, size_t capacity) {
    memset(d, 0, sizeof *d);
    d->checkpoint_bytes = checkpoint_bytes;
    d->margin_bytes = margin_bytes;
    jb_cu_result (*init)(unsigned), (*driver_version)(int *), (*count)(int *);
    jb_cu_result (*get)(jb_cu_device *, int), (*attribute)(int *, int, jb_cu_device);
    jb_cu_result (*get_uuid)(jb_cu_uuid *, jb_cu_device);
    jb_cu_result (*retain)(jb_cu_context *, jb_cu_device), (*release)(jb_cu_device);
    jb_cu_result (*current)(jb_cu_context *), (*set_current)(jb_cu_context);
    jb_cu_result (*memory)(size_t *, size_t *);
    int (*nvrtc_version)(int *, int *);
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!cuda)
        return jb_serve_device_fail(why, capacity,
                                    "the CUDA driver (libcuda.so.1) is not loadable");
    int loaded = jb_serve_symbol(cuda, "cuInit", &init) &
                 jb_serve_symbol(cuda, "cuDriverGetVersion", &driver_version) &
                 jb_serve_symbol(cuda, "cuDeviceGetCount", &count) &
                 jb_serve_symbol(cuda, "cuDeviceGet", &get) &
                 jb_serve_symbol(cuda, "cuDeviceGetAttribute", &attribute) &
                 jb_serve_symbol(cuda, "cuDevicePrimaryCtxRetain", &retain) &
                 jb_serve_symbol(cuda, "cuCtxGetCurrent", &current) &
                 jb_serve_symbol(cuda, "cuCtxSetCurrent", &set_current) &
                 jb_serve_symbol(cuda, "cuMemGetInfo_v2", &memory);
    if (!jb_serve_symbol(cuda, "cuDeviceGetUuid_v2", &get_uuid))
        loaded &= jb_serve_symbol(cuda, "cuDeviceGetUuid", &get_uuid);
    if (!jb_serve_symbol(cuda, "cuDevicePrimaryCtxRelease_v2", &release))
        loaded &= jb_serve_symbol(cuda, "cuDevicePrimaryCtxRelease", &release);
    if (!loaded)
        return jb_serve_device_fail(why, capacity, "the CUDA driver lacks a required entry point");
    int devices = 0;
    jb_cu_device device;
    jb_cu_uuid id;
    if (init(0) || driver_version(&d->driver_version) || count(&devices))
        return jb_serve_device_fail(why, capacity, "the CUDA driver did not initialize");
    if (devices != 1)
        return jb_serve_device_fail(why, capacity, "CUDA does not see exactly one device");
    if (get(&device, 0) || get_uuid(&id, device) ||
        attribute(&d->compute_major, JB_CU_COMPUTE_MAJOR, device) ||
        attribute(&d->compute_minor, JB_CU_COMPUTE_MINOR, device))
        return jb_serve_device_fail(why, capacity, "the CUDA device cannot be queried");
    const unsigned char *b = id.bytes;
    snprintf(d->uuid, sizeof d->uuid,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1],
             b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14],
             b[15]);
    if (strcmp(d->uuid, uuid))
        return jb_serve_device_fail(why, capacity, "the visible device is not the configured GPU");
    static const char *const names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"};
    void *nvrtc = NULL;
    for (size_t i = 0; i < sizeof names / sizeof *names && !nvrtc; i++)
        nvrtc = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    int major = 0, minor = 0;
    if (!jb_serve_symbol(nvrtc, "nvrtcVersion", &nvrtc_version) || nvrtc_version(&major, &minor))
        return jb_serve_device_fail(why, capacity, "NVRTC is not loadable");
    d->nvrtc_version = major * 1000 + minor * 10;
    /* Kernels from a newer NVRTC may not load on an older driver: NVRTC 13.2
     * with a CUDA 13.0 driver did not (README, CUDA evidence). */
    if (d->nvrtc_version > d->driver_version)
        return jb_serve_device_fail(why, capacity, "NVRTC is newer than the CUDA driver supports");
    jb_cu_context context, previous = NULL;
    size_t free_bytes = 0, total_bytes = 0;
    if (current(&previous) || retain(&context, device))
        return jb_serve_device_fail(why, capacity, "the CUDA device has no usable context");
    int queried = !set_current(context) && !memory(&free_bytes, &total_bytes);
    (void)set_current(previous);
    (void)release(device);
    if (!queried)
        return jb_serve_device_fail(why, capacity, "the CUDA device memory cannot be read");
    d->free_bytes = free_bytes;
    d->total_bytes = total_bytes;
    if (!checkpoint_bytes)
        return jb_serve_device_fail(why, capacity, "the checkpoint size is unknown");
    if (free_bytes < checkpoint_bytes || free_bytes - checkpoint_bytes < margin_bytes)
        return jb_serve_device_fail(why, capacity,
                                    "the GPU lacks free memory for the checkpoint and margin");
    return 0;
}
