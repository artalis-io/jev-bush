#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Compare the public ABI layout a probe prints with the recorded fixture.

Usage: test/abi_contract.py PROBE [FIXTURE]
       test/abi_contract.py --write PROBE [FIXTURE]

A recorded entry never changes within an API version: changing one needs a new
JB_API_VERSION and fixture. Additions (new statuses, provider records) are
compatible and are recorded with --write.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = sys.argv[1:]
    write = args[:1] == ["--write"]
    if write:
        args = args[1:]
    if not 1 <= len(args) <= 2:
        raise SystemExit(__doc__)
    probe = args[0]
    fixture = Path(args[1]) if len(args) == 2 else ROOT / "test/fixtures/abi-3.json"
    actual = json.loads(subprocess.check_output([probe], text=True))
    if write:
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        return
    expected = json.loads(fixture.read_text())
    if actual["JB_API_VERSION"] != expected["JB_API_VERSION"]:
        raise SystemExit(f"JB_API_VERSION is {actual['JB_API_VERSION']}; record a new fixture "
                         f"instead of editing {fixture.name}")
    changed = sorted(k for k in expected if expected[k] != actual.get(k))
    if changed:
        lines = [f"  {k}: recorded {expected[k]}, built {actual.get(k)}" for k in changed]
        raise SystemExit("public ABI differs from " + fixture.name + ":\n" + "\n".join(lines))
    # Additions are compatible but deliberate: record them with --write.
    added = sorted(actual.keys() - expected.keys())
    if added:
        raise SystemExit(f"new public ABI entries not in {fixture.name}; record them with "
                         f"--write: {', '.join(added)}")
    print(f"public ABI matches {fixture.name} ({len(expected)} entries)")


if __name__ == "__main__":
    main()
