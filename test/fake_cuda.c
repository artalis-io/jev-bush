/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* A stand-in for libcuda.so.1 and libnvrtc.so, built only for
 * test/serve_device.py and test/serve_fault_host.py, and found through the
 * library search path. Every
 * answer comes from JB_FAKE_CUDA_* variables; JB_FAKE_CUDA_FAIL names one
 * entry point that fails. Records nothing and touches no device. */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__GNUC__)
#define JB_FAKE_EXPORT __attribute__((visibility("default")))
#else
#define JB_FAKE_EXPORT
#endif

static int fake_fails(const char *name) {
    const char *fail = getenv("JB_FAKE_CUDA_FAIL");
    return fail && !strcmp(fail, name);
}

static long fake_number(const char *name, long fallback) {
    const char *value = getenv(name);
    return value ? strtol(value, NULL, 10) : fallback;
}

static int fake_context, fake_retained;

static void *fake_driver_thread(void *unused) {
    (void)unused;
    for (;;)
        pause();
    return NULL;
}

/* JB_FAKE_CUDA_THREAD=1: like the real driver, cuInit leaves a thread of its
 * own running, with the caller's signal mask. */
JB_FAKE_EXPORT int cuInit(unsigned flags) {
    if (fake_number("JB_FAKE_CUDA_THREAD", 0)) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, fake_driver_thread, NULL) || pthread_detach(thread))
            return 1;
    }
    return flags || fake_fails("cuInit");
}

JB_FAKE_EXPORT int cuDriverGetVersion(int *version) {
    *version = (int)fake_number("JB_FAKE_CUDA_DRIVER", 13000);
    return fake_fails("cuDriverGetVersion");
}

JB_FAKE_EXPORT int cuDeviceGetCount(int *count) {
    *count = (int)fake_number("JB_FAKE_CUDA_DEVICES", 1);
    return 0;
}

JB_FAKE_EXPORT int cuDeviceGet(int *device, int ordinal) {
    *device = ordinal;
    return ordinal != 0;
}

JB_FAKE_EXPORT int cuDeviceGetAttribute(int *value, int attribute, int device) {
    (void)device;
    *value = attribute == 75 ? 12 : 0;
    return 0;
}

/* The caller's own type names: a call through a pointer of another function
 * type is undefined, and clang's -fsanitize=function reports it. */
typedef struct {
    unsigned char bytes[16];
} jb_cu_uuid;
typedef struct jb_cu_context *jb_cu_context;

/* JB_FAKE_CUDA_UUID: 32 hex digits, the device's 16 UUID bytes. */
JB_FAKE_EXPORT int cuDeviceGetUuid_v2(jb_cu_uuid *uuid, int device) {
    (void)device;
    const char *hex = getenv("JB_FAKE_CUDA_UUID");
    if (!hex || strlen(hex) != 32)
        return 1;
    for (int i = 0; i < 16; i++) {
        unsigned value;
        if (sscanf(hex + 2 * i, "%2x", &value) != 1)
            return 1;
        uuid->bytes[i] = (unsigned char)value;
    }
    return 0;
}

JB_FAKE_EXPORT int cuDevicePrimaryCtxRetain(jb_cu_context *context, int device) {
    (void)device;
    if (fake_fails("cuDevicePrimaryCtxRetain"))
        return 1;
    *context = (jb_cu_context)&fake_context;
    fake_retained++;
    return 0;
}

JB_FAKE_EXPORT int cuDevicePrimaryCtxRelease_v2(int device) {
    (void)device;
    fake_retained--;
    return 0;
}

JB_FAKE_EXPORT int cuCtxGetCurrent(jb_cu_context *context) {
    *context = NULL;
    return 0;
}

JB_FAKE_EXPORT int cuCtxSetCurrent(jb_cu_context context) {
    (void)context;
    return 0;
}

JB_FAKE_EXPORT int cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes) {
    *free_bytes = (size_t)fake_number("JB_FAKE_CUDA_FREE_MIB", 0) << 20;
    *total_bytes = (size_t)98304 << 20;
    return fake_fails("cuMemGetInfo_v2");
}

/* NVRTC: JB_FAKE_NVRTC is MAJOR.MINOR. */
JB_FAKE_EXPORT int nvrtcVersion(int *major, int *minor) {
    const char *version = getenv("JB_FAKE_NVRTC");
    if (!version || sscanf(version, "%d.%d", major, minor) != 2)
        return 1;
    return 0;
}

/* Every retain was released, for the driver's final line. */
JB_FAKE_EXPORT int jb_fake_cuda_balanced(void) {
    return fake_retained == 0;
}
