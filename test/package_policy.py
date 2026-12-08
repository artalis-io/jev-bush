#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Package inputs are explicit, safe and complete."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release  # noqa: E402

POLICY = json.loads((ROOT / "config/package.json").read_text())


def excluded(name: str) -> bool:
    return any(name == e or (e.endswith("/") and name.startswith(e)) for e in POLICY["excluded"])


class PackagePolicy(unittest.TestCase):
    def test_every_tracked_file_has_a_decision(self):
        if not (ROOT / ".git").exists():
            self.skipTest("not a git checkout (extracted source package)")
        tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).split())
        source = set(POLICY["source_files"])
        undecided = sorted(n for n in tracked if n not in source and not excluded(n))
        self.assertEqual(undecided, [], "add these to config/package.json source_files or excluded")
        both = sorted(n for n in source if excluded(n))
        self.assertEqual(both, [], "files both packaged and excluded")
        stale = sorted(source - tracked)
        self.assertEqual(stale, [], "packaged files that are not tracked")

    def test_inputs_exist_and_are_safe(self):
        for name in POLICY["source_files"] + POLICY["embedding_files"]:
            with self.subTest(name=name):
                release.safe(name)
                self.assertTrue((ROOT / name).is_file(), name)
                self.assertFalse(name.endswith(release.FORBIDDEN_SUFFIXES))
        self.assertEqual(len(set(POLICY["source_files"])), len(POLICY["source_files"]))

    def test_source_package_builds_itself(self):
        needed = ["Makefile", "VERSION", "config/sources.mk", "mk/toolchain.mk", "jev-bush.pc.in",
                  "include/jb.h", "dist/jb.c", "dist/jb.h", "tools/amalgamate.py"]
        sources = (ROOT / "config/sources.mk").read_text().replace("\\\n", " ")
        needed += [w for w in sources.split() if w.endswith((".c", ".h"))]
        missing = sorted(set(needed) - set(POLICY["source_files"]))
        self.assertEqual(missing, [])

    def test_unsafe_names(self):
        for name in ["", "../secret", "/secret", "./secret", "x/../secret", "x//secret"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                release.safe(name)
        self.assertEqual(release.safe("src/core/json.c"), "src/core/json.c")

    def test_symlinks_and_escapes_are_refused(self):
        with tempfile.TemporaryDirectory(prefix="jb-package-policy-") as tmp:
            base = Path(tmp)
            inside, outside = base / "inside", base / "outside"
            inside.mkdir()
            outside.mkdir()
            (outside / "private").write_bytes(b"not a release input")
            (inside / "file").symlink_to(outside / "private")
            (inside / "dir").symlink_to(outside, target_is_directory=True)
            for path in [inside / "file", inside / "dir/private", outside / "private"]:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    release.read_file(path, inside)
            (inside / "public").write_bytes(b"public")
            self.assertEqual(release.read_file(inside / "public", inside), b"public")

    def test_bad_version_writes_nothing(self):
        with tempfile.TemporaryDirectory(prefix="jb-package-version-") as tmp:
            out = Path(tmp)
            for version in ["../private", "9.9.9"]:
                with self.subTest(version=version), self.assertRaises(ValueError):
                    release.package("source", out, version=version)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
