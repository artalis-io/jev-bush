#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Check that nothing inside an OpenMP parallel region can fail or allocate.

die() inside a parallel region exits the host process from a worker thread
or longjmps out of the region, and an allocation there escapes the error
frame's cleanup. jb.c aborts on both at run time; this finds them before
they run. It builds jb.c's call graph, marks every function that can reach
die() or an allocator, and reports any parallel region that calls one.

Calls through function pointers (the kernel dispatch table) are not
followed, so dispatched kernels are checked as their own functions.
Every definition of a name counts (a CUDA or AVX-512 variant and its
fallback stub), function-like macros are followed as calls, and a region's
statement is parsed through braceless loops and ifs.
Usage: tools/check_parallel_regions.py [dist/jb.c]
"""
import re
import sys

FAILS = {"die", "die2", "xmalloc", "xcalloc", "xrealloc", "xstrdup", "jb_allocate",
         "jb_try_allocate", "jb_arena_alloc", "jb_arena_init", "jb_size_mul",
         "jb_size_add", "jb_align_up"}
KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "defined", "_Pragma"}

# Calls through DGKernelOps are invisible to the regex call graph. These are
# the CPU callbacks reachable from parallel transformer regions and therefore
# must themselves remain allocation- and failure-free.
INDIRECT_PARALLEL_CALLBACKS = {
    "dg_dot_avx2", "dg_dot_avx512", "dg_dot_ref", "dg_dots_each", "dg_dots_neon",
    "dg_rms_avx2", "dg_rms_avx512", "dg_rms_exact_avx512", "dg_rms_neon", "dg_rms_ref",
}


def strip(source):
    """Blank comments and string/char literals, keeping offsets and lines."""
    out = list(source)
    i, n = 0, len(source)
    while i < n:
        if source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif source.startswith("//", i):
            j = source.find("\n", i)
            j = n if j < 0 else j
        elif source[i] in "\"'":
            quote, j = source[i], i + 1
            while j < n and source[j] != quote:
                j += 2 if source[j] == "\\" else 1
            j += 1
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def match(text, start, open_char, close_char):
    """Index just past the bracket that closes the one at start."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_char:
            depth += 1
        elif text[i] == close_char:
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError(f"unbalanced {open_char} at offset {start}")


def calls(text):
    return {name for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", text) if name not in KEYWORDS}


# A definition at the start of a line: an optional attribute macro call such as
# JB_PRINTF(2, 3), an optional return type, then the name and its parameters.
# The return type is optional so that a name at the start of the line (its
# type on the line before) is still found.
DEFINITION = re.compile(r"^(?:[A-Z_][A-Z0-9_]*\s*\([^()\n]*\)\s+)?"
                        r"(?:[A-Za-z_][\w \t\*]*?\b)?([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", re.M)


def definitions(text):
    """(name, start, body_start, end) for every function definition, keeping
    each of several definitions of one name (variants under #if)."""
    found = []
    for m in DEFINITION.finditer(text):
        if m.group(1) in KEYWORDS:
            continue
        body = m.end() - 1
        found.append((m.group(1), m.start(), body, match(text, body, "{", "}")))
    return found


def macro_calls(text):
    """Calls made by each function-like macro, so a macro use is followed."""
    graph = {}
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(", text, re.M):
        end = m.end()
        while True:
            line_end = text.find("\n", end)
            if line_end < 0:
                line_end = len(text)
            if text[line_end - 1:line_end] != "\\":
                break
            end = line_end + 1
        graph.setdefault(m.group(1), set()).update(calls(text[m.end():line_end]))
    return graph


def call_graph(text, found=None):
    """Callees of each function, across all its definitions, and of macros."""
    graph = macro_calls(text)
    for name, _, body, end in found if found is not None else definitions(text):
        graph.setdefault(name, set()).update(calls(text[body:end]))
    return graph


def statement_end(text, i):
    """Index just past the statement starting at or after i."""
    while text[i].isspace():
        i += 1
    if text[i] == "{":
        return match(text, i, "{", "}")
    keyword = re.match(r"(for|while|if|switch)\b", text[i:])
    if keyword:
        end = statement_end(text, match(text, text.index("(", i), "(", ")"))
        if keyword.group(1) == "if":
            j = end
            while j < len(text) and text[j].isspace():
                j += 1
            if re.match(r"else\b", text[j:]):
                end = statement_end(text, j + 4)
        return end
    if re.match(r"do\b", text[i:]):
        body = statement_end(text, i + 2)
        return text.index(";", body) + 1
    return text.index(";", i) + 1


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "dist/jb.c"
    text = strip(open(path, encoding="utf-8").read())
    found = definitions(text)
    functions = {name for name, _, _, _ in found}
    graph = call_graph(text, found)
    reach = {name: [name] for name in FAILS}
    changed = True
    while changed:
        changed = False
        for name, callees in graph.items():
            if name in reach:
                continue
            for callee in sorted(callees):
                if callee in reach:
                    reach[name] = [name] + reach[callee]
                    changed = True
                    break

    findings = 0
    for callback in sorted(INDIRECT_PARALLEL_CALLBACKS):
        if callback not in functions:
            continue
        if callback in reach:
            findings += 1
            print(f"{path}: indirect parallel callback can fail or allocate: "
                  f"{' -> '.join(reach[callback])}")
    for m in re.finditer(r"#\s*pragma\s+omp\s+parallel\b[^\n]*", text):
        i = m.end()
        # The governed statement follows any preprocessor lines, such as the
        # #endif that closes an #ifdef _OPENMP around the pragma.
        while True:
            while text[i].isspace():
                i += 1
            if text[i] != "#":
                break
            i = text.index("\n", i)
        region = text[i:statement_end(text, i)]
        line = text.count("\n", 0, m.start()) + 1
        owner = max(((s, f) for f, s, _, e in found if s <= m.start() < e), default=(0, "?"))[1]
        for callee in sorted(calls(region)):
            if callee in reach:
                findings += 1
                chain = " -> ".join(reach[callee])
                print(f"{path}:{line}: parallel region in {owner}() can fail or allocate: {chain}")
    regions = len(re.findall(r"#\s*pragma\s+omp\s+parallel\b", text))
    if findings:
        return 1
    print(f"{regions} parallel regions checked; none can fail or allocate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
