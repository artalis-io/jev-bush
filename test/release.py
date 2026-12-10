#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Build every archive twice, then build and run each from its extracted contents.

Usage: test/release.py [--cc CC] [--cxx CXX]

The source archive must pass `make check install-check` with no git checkout;
the embedding archive must build the CLI and library example with only a C
compiler; the runtime archive's CLI, headers, libraries and relocatable
pkg-config metadata must work where it is unpacked.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release  # noqa: E402


def built_twice(kind: str, folder: Path) -> Path:
    first = release.package(kind, folder / "a")
    second = release.package(kind, folder / "b")
    if first.read_bytes() != second.read_bytes():
        raise SystemExit(f"{kind} archive is not deterministic")
    checksum = (first.parent / (first.name + ".sha256")).read_text().split()[0]
    if checksum != hashlib.sha256(first.read_bytes()).hexdigest():
        raise SystemExit(f"{kind} archive checksum file is wrong")
    return first


def extract(archive: Path, destination: Path) -> Path:
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        roots = {m.name.split("/")[0] for m in members}
        if len(roots) != 1:
            raise SystemExit(f"{archive.name}: expected one top-level directory, found {roots}")
        for member in members:
            release.safe(member.name)
            if member.issym():
                if "/lib/" not in member.name or "/" in member.linkname:
                    raise SystemExit(f"{archive.name}: unexpected symlink {member.name}")
            elif not member.isfile():
                raise SystemExit(f"{archive.name}: unexpected member type {member.name}")
        tar.extractall(destination)
    root = destination / roots.pop()
    manifest = json.loads((root / "MANIFEST.json").read_text())
    for name, digest in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{archive.name}: {name} does not match MANIFEST.json")
    packaged = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and not p.is_symlink()}
    if packaged - set(manifest["files"]) - {"MANIFEST.json"}:
        raise SystemExit(f"{archive.name}: files missing from MANIFEST.json")
    for notice in release.NOTICES:
        if not (root / notice).is_file():
            raise SystemExit(f"{archive.name}: lacks {notice}")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    cc, cxx = shlex.split(args.cc), shlex.split(args.cxx)
    with tempfile.TemporaryDirectory(prefix="jb-release-") as tmp:
        folder = Path(tmp)

        root = extract(built_twice("source", folder), folder / "source")
        if (root / ".git").exists() or (root / "eval").exists():
            raise SystemExit("source archive contains excluded content")
        # Quiet on success; on failure show the end of stdout too, where the
        # failing target's own verdict (e.g. a soak gate) is printed.
        built = subprocess.run(["make", "-j4", "CC=" + args.cc, "CXX=" + args.cxx, "check",
                                "install-check"], cwd=root, stdout=subprocess.PIPE, text=True)
        if built.returncode:
            sys.stdout.write("".join(built.stdout.splitlines(keepends=True)[-60:]))
            raise SystemExit(f"make check install-check in the source archive exited {built.returncode}")

        root = extract(built_twice("embedding", folder), folder / "embedding")
        if list(root.rglob("*.py")) or (root / "src").exists():
            raise SystemExit("embedding archive contains generator or source-tree files")
        subprocess.run(cc + ["-O2", "-std=c11", "dist/jb.c", "-lm", "-o", "jb"], cwd=root, check=True)
        selftest = subprocess.check_output([str(root / "jb"), "--selftest"], text=True)
        if '"selftest":"ok"' not in selftest:
            raise SystemExit(f"embedded CLI self-test printed {selftest!r}")
        subprocess.run(cc + ["-O2", "-std=c11", "-DJB_NO_MAIN", "-Idist", "examples/library.c",
                             "dist/jb.c", "-lm", "-o", "library"], cwd=root, check=True)
        subprocess.run(cxx + ["-std=c++11", "-fsyntax-only", "-x", "c++", "dist/jb.h"], cwd=root,
                       check=True)

        root = extract(built_twice("runtime", folder), folder / "runtime")
        if list(root.rglob("*.py")) or list(root.rglob("*.c")):
            raise SystemExit("runtime archive contains sources or Python")
        selftest = subprocess.check_output([str(root / "bin/jb"), "--selftest"], text=True)
        if '"selftest":"ok"' not in selftest:
            raise SystemExit(f"packaged CLI self-test printed {selftest!r}")
        env = dict(os.environ, PKG_CONFIG_PATH=str(root / "lib/pkgconfig"))
        env.pop("PKG_CONFIG_SYSROOT_DIR", None)
        flags = shlex.split(subprocess.check_output(["pkg-config", "--cflags", "--libs", "jev-bush"],
                                                    env=env, text=True))
        consumer = folder / "runtime-consumer"
        subprocess.run(cc + ["-std=c11", str(ROOT / "test/installed_consumer.c")] + flags +
                       ["-Wl,-rpath," + str(root / "lib"), "-o", str(consumer)], check=True)
        run_env = dict(os.environ, DYLD_LIBRARY_PATH=str(root / "lib"))
        output = subprocess.check_output([str(consumer)], text=True, env=run_env)
        if "jev-bush " not in output:
            raise SystemExit(f"runtime consumer printed {output!r}")
        dependencies = json.loads((root / "DEPENDENCIES.json").read_text())
        if dependencies["python_required_at_runtime"] or dependencies["model_files_bundled"]:
            raise SystemExit("runtime dependency policy changed")
    print("deterministic source, embedding and runtime archives verified from extracted contents")


if __name__ == "__main__":
    main()
