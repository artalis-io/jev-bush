# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Canonical source groups shared by the modular build and tools/amalgamate.py.
# Keep LIBRARY_SOURCES in the order of tools/amalgamate.py SOURCES.

PUBLIC_HEADERS = include/jb.h include/jb_infer.h
PRIVATE_HEADERS = src/core/internal.h src/core/foundation.h src/platform/host.h src/core/json.h \
	src/core/sha256.h \
	src/cuda/cuda.h src/model/model.h src/kernels/kernels.h src/engine/engine.h \
	src/decision/decision.h src/infer/api.h

LIBRARY_SOURCES = src/core/foundation.c src/platform/host_posix.c src/platform/host_win.c \
	src/core/json_scan.c src/core/json.c src/core/sha256.c src/model/model.c \
	src/kernels/scalar.c src/kernels/avx2.c src/kernels/avx512.c src/kernels/neon.c \
	src/kernels/dispatch.c src/cuda/cuda.c src/engine/engine.c src/decision/decision.c \
	src/infer/api.c src/infer/provider.c
CLI_SOURCES = cli/main.c

# Generated distribution: one source plus copies of the public headers. Every
# shipped binary and library builds from it, so internal functions stay static
# in one translation unit.
DIST = dist/jb.c dist/jb.h dist/jb_infer.h

# Optional POSIX serving stack (mk/serving.mk). Never part of libjb or the
# amalgamation. Copied components are registered in
# docs/design/shared-serving-components.md and config/shared-components.json.
SERVING = src/serving/core.c
SERVING_HEADERS = include/serving/jb_serving_common.h include/serving/jb_serving.h
SERVING_HTTP = src/serving/http/server.c src/serving/http/openjev.c
SERVING_HTTP_PRIVATE = src/serving/http/openjev.h
SERVING_HTTP_HEADERS = include/serving/jb_http.h include/serving/jb_transport.h
SERVING_KEEL = src/serving/transports/keel/transport.c
SERVING_KEEL_PRIVATE = src/serving/transports/keel/deadline.h
SERVING_KEEL_HEADERS = include/serving/jb_transport_keel.h
SERVE_SOURCES = apps/serve/serve.c apps/serve/serve_options.c apps/serve/serve_log.c \
	apps/serve/serve_device.c
SERVE_HEADERS = apps/serve/serve_options.h apps/serve/serve_log.h apps/serve/serve_device.h
# jb-mcp: MCP over stdio to a loopback jb-serve (docs/design/mcp-adapter.md).
# It links Keel and the library's JSON scanner, not libjb.
MCP_SOURCES = apps/mcp/mcp.c apps/mcp/mcp_config.c apps/mcp/mcp_json.c apps/mcp/mcp_upstream.c
MCP_HEADERS = apps/mcp/mcp.h apps/mcp/mcp_config.h apps/mcp/mcp_json.h
MCP_LIBRARY_SOURCES = src/core/json_scan.c
