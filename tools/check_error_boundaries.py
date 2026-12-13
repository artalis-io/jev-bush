#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Verify that failure-capable call paths cross an error-frame boundary."""

import re
import sys

from check_parallel_regions import call_graph, calls, definitions, strip


DANGEROUS = {"die", "die2", "die_status", "die2_status", "jb_out_of_memory"}
NOFAIL_PUBLIC = {
    "jb_api_version",
    "jb_free",
    "jb_last_error",
    "jb_model_free",
    "jb_model_retain",
    "jb_result_free",
    "jb_results_free",
    "jb_session_free",
    "jb_session_last_error",
    "jb_status_string",
    "jb_version",
}


def provider_roots(text):
    """Functions in the jb_infer_api_v1 table: hosts call them through the
    table, so they are public entry points the header does not name."""
    m = re.search(r"\bjb_infer_api_v1\s+\w+\s*=\s*\{(.*?)\};", text, re.S)
    return set(re.findall(r"\b([A-Za-z_]\w*)\b", m.group(1))) if m else set()


def path_to(graph, root, targets, barriers=frozenset()):
    pending = [(root, [root])]
    seen = set()
    while pending:
        name, path = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in targets:
            return path
        if name in barriers and name != root:
            continue
        pending.extend((callee, path + [callee]) for callee in graph.get(name, ()))
    return None


def main():
    source_path = sys.argv[1] if len(sys.argv) > 1 else "dist/jb.c"
    header_path = sys.argv[2] if len(sys.argv) > 2 else "include/jb.h"
    source = strip(open(source_path, encoding="utf-8").read())
    found = definitions(source)
    graph = call_graph(source, found)
    bodies = {}
    for name, _, body, end in found:
        bodies.setdefault(name, []).append(source[body:end])
    # A name is framed only if every one of its definitions sets a frame.
    framed = {name for name, texts in bodies.items()
              if all("setjmp" in calls(body) for body in texts)}
    public = set(re.findall(r"\bJB_API\s+[^(;]+?\b(jb_[A-Za-z_]\w*)\s*\(",
                            open(header_path, encoding="utf-8").read()))
    provider = provider_roots(source) & set(bodies)
    if not provider:
        print(f"{source_path}: the jb_infer_api_v1 table was not found")
        return 1

    findings = []
    for root in sorted(NOFAIL_PUBLIC):
        path = path_to(graph, root, DANGEROUS)
        if path:
            findings.append(f"non-failing public function reaches failure: {' -> '.join(path)}")
    for root in sorted(public - NOFAIL_PUBLIC):
        path = path_to(graph, root, DANGEROUS, framed)
        if path and root not in framed:
            findings.append(f"public failure bypasses an error frame: {' -> '.join(path)}")
    for root in sorted(provider):
        path = path_to(graph, root, DANGEROUS, framed)
        if path:
            findings.append(f"provider failure bypasses an error frame: {' -> '.join(path)}")
    # Every frame leaves on success and fails or abandons on the error path.
    for name in sorted(framed):
        for body in bodies[name]:
            used = calls(body)
            if "jb_frame_enter" not in used or "jb_frame_leave" not in used or \
                    not used & {"jb_frame_fail", "jb_frame_abandon"}:
                findings.append(f"{name} does not enter, leave and fail its error frame")
    path = path_to(graph, "main", DANGEROUS, framed)
    if path and "main" not in framed:
        findings.append(f"CLI failure bypasses its root frame: {' -> '.join(path)}")

    expected_frames = {
        "dg_test_nonfinite_activation",
        "jb_model_load_impl",
        "jb_session_create",
        "jb_session_create_json",
        "jb_session_decide_batch_call",
        "jb_session_decide_call",
        "jb_session_decide_json_batch_call",
        "jb_session_decide_json_call",
        "main",
    }
    missing = expected_frames - framed
    if missing:
        findings.append("missing required error frames: " + ", ".join(sorted(missing)))
    unexpected = framed - expected_frames
    if unexpected:
        findings.append("unreviewed error frames: " + ", ".join(sorted(unexpected)))

    cleanup_frames = {
        "jb_model_load_impl": "jb_model_load_cleanup",
        "jb_session_decide_batch_call": "jb_call_cleanup",
        "jb_session_decide_call": "jb_call_cleanup",
        "jb_session_decide_json_batch_call": "jb_call_cleanup",
        "jb_session_decide_json_call": "jb_call_cleanup",
    }
    for name, cleanup in cleanup_frames.items():
        body = "".join(bodies.get(name, []))
        if not (re.search(rf"\bjb_cleanup_push\s*\([^;]*\b{cleanup}\b", body) and
                re.search(rf"\bjb_cleanup_disarm\s*\([^;]*\b{cleanup}\b", body)):
            findings.append(f"{name} does not arm and disarm {cleanup}")
    if findings:
        print("\n".join(f"{source_path}: {finding}" for finding in findings))
        return 1
    print(f"{len(public)} public functions, {len(provider)} provider functions and "
          f"{len(framed)} error frames checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
