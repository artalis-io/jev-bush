# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Canonical source groups shared by the modular build and tools/amalgamate.py.
# Keep LIBRARY_SOURCES in the order of tools/amalgamate.py SOURCES.

PUBLIC_HEADERS = include/jb.h
PRIVATE_HEADERS = src/core/internal.h src/core/foundation.h src/core/json.h \
	src/cuda/cuda.h src/model/model.h src/kernels/kernels.h src/engine/engine.h \
	src/decision/decision.h src/infer/api.h

LIBRARY_SOURCES = src/core/foundation.c src/core/json.c src/model/model.c \
	src/kernels/scalar.c src/kernels/avx2.c src/kernels/avx512.c src/kernels/neon.c \
	src/kernels/dispatch.c src/cuda/cuda.c src/engine/engine.c src/decision/decision.c \
	src/infer/api.c
CLI_SOURCES = cli/main.c

# Generated two-file distribution; every shipped binary and library builds
# from it, so internal functions stay static in one translation unit.
DIST = dist/jb.c dist/jb.h
