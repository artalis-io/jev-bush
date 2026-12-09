#!/bin/sh
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
set -eu

tools/format.sh --check
python3 tools/amalgamate.py --check
python3 tools/check_version.py
python3 tools/check_error_boundaries.py dist/jb.c include/jb.h
python3 tools/check_parallel_regions.py dist/jb.c
python3 -m py_compile tools/*.py eval/*.py examples/http/*.py

for script in tools/*.sh .githooks/* examples/http/*.sh; do
    sh -n "$script"
done

${CC:-cc} -std=c11 -Wall -Wextra -pedantic -Wshadow -Wformat=2 -Werror \
    -fsyntax-only dist/jb.c
for source in src/*/*.c cli/*.c; do
    ${CC:-cc} -std=c11 -Wall -Wextra -pedantic -Wshadow -Wformat=2 -Werror \
        -Iinclude -Isrc -fsyntax-only "$source"
done
git diff --check
