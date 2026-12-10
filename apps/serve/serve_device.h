/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Startup device check for JB_SERVE_DEVICE=cuda (docs/design/cuda-serving.md §2).
 * Composition-root policy only: it reads the device, it never configures it. */
#ifndef JB_SERVE_DEVICE_H
#define JB_SERVE_DEVICE_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    char uuid[41];
    int driver_version, nvrtc_version; /* 13020 = 13.2; 0 when unknown */
    int compute_major, compute_minor;
    uint64_t free_bytes, total_bytes, checkpoint_bytes, margin_bytes;
} jb_serve_device;

/* Bytes of the model directory's *.safetensors files; 0 on error. */
uint64_t jb_serve_checkpoint_bytes(const char *model);
/* Loads the CUDA driver and NVRTC at run time and checks the one visible
 * device: its UUID equals uuid, NVRTC is not newer than the driver supports,
 * and free memory covers checkpoint_bytes plus margin_bytes. 0 passes;
 * otherwise why holds the reason. d is filled as far as the check got. */
int jb_serve_device_check(const char *uuid, uint64_t checkpoint_bytes, uint64_t margin_bytes,
                          jb_serve_device *d, char *why, size_t capacity);
#endif
