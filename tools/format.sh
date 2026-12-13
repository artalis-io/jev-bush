#!/bin/sh
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
set -eu

mode=${1:-write}
if [ -n "${CLANG_FORMAT:-}" ]; then
    formatter=$CLANG_FORMAT
elif command -v clang-format-18 >/dev/null 2>&1; then
    formatter=clang-format-18
elif command -v clang-format >/dev/null 2>&1; then
    formatter=clang-format
else
    echo "clang-format 18 or newer is required" >&2
    exit 1
fi

version=$($formatter --version 2>/dev/null || true)
major=$(printf '%s\n' "$version" | sed -n 's/.*version \([0-9][0-9]*\).*/\1/p')
if [ -z "$major" ] || [ "$major" -lt 18 ]; then
    echo "clang-format 18 or newer is required (found: ${version:-unknown})" >&2
    exit 1
fi

set -- include/jb.h include/serving/*.h src/*/*.h src/*/*.c src/serving/http/*.[ch] \
    src/serving/transports/keel/*.[ch] apps/serve/*.[ch] apps/mcp/*.[ch] cli/*.c examples/*.c test/*.c test/*.h \
    test/*.cc fuzz/*.c
if [ "$mode" = --check ]; then
    "$formatter" --dry-run --Werror "$@"
elif [ "$mode" = write ]; then
    "$formatter" -i "$@"
    python3 tools/amalgamate.py
else
    echo "usage: $0 [write|--check]" >&2
    exit 2
fi
