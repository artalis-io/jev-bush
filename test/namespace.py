#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Public names and exported symbols stay in the jb_/JB_ namespace.

Usage: test/namespace.py LIBRARY...

Checks that the public headers (include/*.h) declare only jb_ functions and
types and JB_ macros, and
that every defined external symbol in each given static or shared library is
a jb_ function. Internals are static in the amalgamation that libraries are
built from, so names such as die or xmalloc must never appear.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def header_names() -> set:
    functions = set()
    for header in sorted((ROOT / "include").glob("*.h")):
        functions |= header_names_in(header.read_text())
    return functions


def header_names_in(text: str) -> set:
    code = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    for name in re.findall(r"^#define\s+(\w+)", code, re.M):
        if name not in ("JEV_BUSH_H", "JEV_BUSH_INFER_H") and not name.startswith("JB_"):
            raise SystemExit(f"public header macro outside JB_: {name}")
    types = re.findall(r"^\}\s*(\w+)\s*;", code, re.M)
    types += re.findall(r"^typedef [^{;(]*?\b(\w+)\s*;", code, re.M)
    if len(types) < 5:
        raise SystemExit(f"public header type scan found only {len(types)} types; update the pattern")
    for name in types:
        if not name.startswith("jb_"):
            raise SystemExit(f"public header type outside jb_: {name}")
    for name in re.findall(r"\btypedef\b[^;{]*?\(\s*\*\s*(\w+)\s*\)\s*\(", code):
        if not name.startswith("jb_"):
            raise SystemExit(f"public header callback type outside jb_: {name}")
    declarations = re.sub(r"^#.*(?:\\\n.*)*$", "", code, flags=re.M)
    functions = set(re.findall(r"\bJB_API\b[^;(]*?\b(\w+)\s*\(", declarations))
    for name in functions:
        if not name.startswith("jb_"):
            raise SystemExit(f"public header function outside jb_: {name}")
    for name in re.findall(r"^\s*(\w+)\s*=", code, re.M):
        if not name.startswith("JB_"):
            raise SystemExit(f"public header enumerator outside JB_: {name}")
    return functions


def defined_symbols(path: str) -> set:
    output = subprocess.check_output(["nm", "-g", path], text=True, stderr=subprocess.DEVNULL)
    names = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[-2] in ("U", "u", "w", "v", "I", "i"):
            continue
        if len(fields) == 2 and fields[0] in ("U", "w", "v"):
            continue
        name = fields[-1]
        if sys.platform == "darwin" and name.startswith("_"):
            name = name[1:]
        names.add(name)
    return names


def main() -> None:
    functions = header_names()
    for library in sys.argv[1:]:
        names = defined_symbols(library)
        foreign = sorted(n for n in names if not n.startswith("jb_") and not n.startswith((".", "__")))
        if foreign:
            raise SystemExit(f"{library} exports names outside jb_: {', '.join(foreign[:20])}")
        undeclared = sorted(n for n in names if n.startswith("jb_") and n not in functions)
        if undeclared:
            raise SystemExit(f"{library} exports jb_ symbols absent from jb.h: {', '.join(undeclared)}")
        missing = sorted(functions - names)
        if missing:
            raise SystemExit(f"{library} lacks public functions: {', '.join(missing)}")
    print(f"jb.h namespace clean; {len(sys.argv) - 1} libraries export exactly the "
          f"{len(functions)} public jb_ functions")


if __name__ == "__main__":
    main()
