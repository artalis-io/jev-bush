#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Compare the library's SHA-256 with hashlib. Usage: test/sha256.py PROBE"""
import hashlib
import subprocess
import sys

LARGE = 1 << 20


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    data = bytes((i * 131 + (i >> 8)) & 0xFF for i in range(LARGE))
    lines = subprocess.check_output([sys.argv[1]], text=True).split()
    pairs = list(zip(lines[0::2], lines[1::2]))
    if len(pairs) != 302:
        raise SystemExit(f"expected 302 digests, got {len(pairs)}")
    for length, digest in pairs:
        expected = hashlib.sha256(data[: int(length)]).hexdigest()
        if digest != expected:
            raise SystemExit(f"SHA-256 of {length} bytes: got {digest}, expected {expected}")
    print("SHA-256 matches hashlib for 0..300 bytes and 1 MiB")


if __name__ == "__main__":
    main()
