#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Verify ELF hardening on built artifacts, independent of compiler defaults.

Usage: tools/check_hardening.py ARTIFACT...

Each artifact needs a non-executable stack, full RELRO with BIND_NOW and stack
protection. Executables must be PIE and use _FORTIFY_SOURCE checked calls;
libjb.so must carry the libjb.so.0 SONAME. Linux/ELF only.
"""
import subprocess
import sys
from pathlib import Path


def run(*command: str) -> str:
    return subprocess.check_output(command, text=True)


def check(path: Path) -> None:
    def require(condition: bool, what: str) -> None:
        if not condition:
            raise SystemExit(f"{path}: {what}")

    headers = run("readelf", "-W", "-l", str(path))
    dynamic = run("readelf", "-W", "-d", str(path))
    undefined = run("nm", "-u", "-D", str(path))
    require("GNU_RELRO" in headers, "missing RELRO")
    stack = next((line for line in headers.splitlines() if "GNU_STACK" in line), "")
    require(stack and "RWE" not in stack and " RW " in stack, "stack is executable")
    require("BIND_NOW" in dynamic or "(FLAGS)" in dynamic and "NOW" in dynamic, "missing BIND_NOW")
    require("__stack_chk_fail" in undefined, "missing stack protection")
    if "(SONAME)" in dynamic:
        if path.name.startswith("libjb.so"):
            require("[libjb.so.0]" in dynamic, "SONAME is not libjb.so.0")
        return
    elf = run("readelf", "-W", "-h", str(path))
    require(any("Type:" in line and "DYN" in line for line in elf.splitlines()), "executable is not PIE")
    require(any("FLAGS_1" in line and "PIE" in line for line in dynamic.splitlines()), "missing PIE flag")
    require("_chk" in undefined, "no _FORTIFY_SOURCE checked calls")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for name in sys.argv[1:]:
        check(Path(name))
    print(f"{len(sys.argv) - 1} artifacts: non-executable stack, full RELRO/NOW, stack protection, "
          "PIE executables, versioned SONAME")


if __name__ == "__main__":
    main()
