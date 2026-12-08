#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Verify that VERSION is the single source for every embedded version string."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (path, pattern whose first group must equal VERSION)
SITES = (
    ("src/core/foundation.h", r'#define JB_VERSION "([^"]+)"'),
    ("test/library_api.c", r'strcmp\(jb_version\(\), "([^"]+)"\)'),
)


def main() -> None:
    version = (ROOT / "VERSION").read_text().strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", version):
        raise SystemExit(f"VERSION is not a semantic version: {version!r}")
    failures = []
    for path, pattern in SITES:
        found = re.findall(pattern, (ROOT / path).read_text())
        if found != [version]:
            failures.append(f"{path}: expected exactly one {version!r}, found {found}")
    if failures:
        raise SystemExit("version mismatch:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
