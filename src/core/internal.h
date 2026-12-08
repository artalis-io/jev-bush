/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CORE_INTERNAL_H
#define JB_CORE_INTERNAL_H

/* The library's private interface, in the order the modules depend on each
 * other. Every translation unit includes this header and nothing else from
 * src/, so each sees exactly what the former single translation unit made
 * visible before it. */
#include "core/foundation.h"
#include "platform/host.h"
#include "core/json.h"
#include "core/sha256.h"
#include "cuda/cuda.h"
#include "model/model.h"
#include "kernels/kernels.h"
#include "engine/engine.h"
#include "decision/decision.h"
#include "infer/api.h"

#endif
