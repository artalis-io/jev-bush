#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Create deterministic, allowlisted source, embedding and runtime archives.

Usage: tools/release.py {source,embedding,runtime} [--out DIR] [--build-root DIR]

Every archive holds LICENSE, NOTICE, THIRD_PARTY.md and a MANIFEST.json of
SHA-256 digests. Inputs come only from config/package.json (source), the
generated distribution (embedding) or built artifacts (runtime); symlinked
or escaping inputs are refused. No models, credentials or evaluation data
are ever packaged. Archives are byte-identical for identical inputs and
SOURCE_DATE_EPOCH.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import re
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("LICENSE", "NOTICE", "THIRD_PARTY.md")
FORBIDDEN_SUFFIXES = (".safetensors", ".gguf", ".bin", ".jsonl")


def safe(name: str) -> str:
    """A relative POSIX path with no traversal, as archives must contain."""
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"unsafe package path: {name!r}")
    return name


def read_file(path: Path, base: Path = ROOT) -> bytes:
    """Read a regular file under base, refusing symlinks anywhere on the way."""
    path, base = path.absolute(), base.absolute()
    try:
        relative = path.relative_to(base)
    except ValueError:
        raise ValueError(f"package input escapes its root: {path}") from None
    cursor = base
    for part in relative.parts:
        cursor = cursor / part
        if part == ".." or cursor.is_symlink():
            raise ValueError(f"symlinked package input: {path}")
    if not path.is_file():
        raise ValueError(f"package input is not a regular file: {path}")
    return path.read_bytes()


def platform_name() -> str:
    machine = platform.machine().lower().replace("amd64", "x86_64").replace("aarch64", "arm64")
    return platform.system().lower() + "-" + machine


def package(kind: str, output: Path, build_root: Path = ROOT, version: str = None) -> Path:
    expected = (ROOT / "VERSION").read_text().strip()
    version = expected if version is None else version
    if version != expected:
        raise ValueError("package version must match VERSION")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?", version):
        raise ValueError(f"invalid package version: {version!r}")
    policy = json.loads((ROOT / "config/package.json").read_text())
    entries, modes, links = {}, {}, {}

    def add(name: str, path: Path, executable: bool = False, base: Path = ROOT) -> None:
        safe(name)
        if name in entries or name in links:
            raise ValueError(f"duplicate package entry: {name}")
        if name.endswith(FORBIDDEN_SUFFIXES):
            raise ValueError(f"model or data file in package: {name}")
        entries[name] = read_file(path, base)
        modes[name] = 0o755 if executable else 0o644

    def text(name: str, data: str) -> None:
        entries[safe(name)] = data.encode()
        modes[name] = 0o644

    for name in NOTICES:
        add(name, ROOT / name)
    system = platform.system()
    if kind == "source":
        for name in policy["source_files"]:
            if name not in entries:
                add(name, ROOT / name, executable=os.access(ROOT / name, os.X_OK))
    elif kind == "embedding":
        for name in policy["embedding_files"]:
            add(name, ROOT / name)
        add("README.md", ROOT / "docs/embedding.md")
    elif kind == "runtime":
        if system == "Darwin":
            real, aliases = f"libjb.{version}.dylib", ["libjb.dylib"]
        elif system == "Linux":
            real, aliases = f"libjb.so.{version}", ["libjb.so", "libjb.so.0"]
        else:
            raise ValueError("runtime packages are built on Linux or macOS")
        add("bin/jb", build_root / "jb", True, build_root)
        add("lib/libjb.a", build_root / "libjb.a", base=build_root)
        add("lib/" + real, build_root / real, True, build_root)
        for alias in aliases:
            links["lib/" + alias] = real
        add("include/jb.h", ROOT / "include/jb.h")
        add("include/jb_infer.h", ROOT / "include/jb_infer.h")
        template = read_file(ROOT / "jev-bush.pc.in").decode()
        # Static linking needs what the build linked privately, e.g. -fopenmp.
        built = build_root / ".build/jev-bush.pc"
        private = "-lm"
        if built.is_file():
            match = re.search(r"^Libs\.private: (.*)$", read_file(built, build_root).decode(), re.M)
            private = match.group(1).strip() if match else private
        for old, new in {"@PREFIX@": "${pcfiledir}/../..", "@LIBDIR@": "${prefix}/lib",
                         "@INCLUDEDIR@": "${prefix}/include", "@VERSION@": version,
                         "@PRIVATE_LIBS@": private}.items():
            template = template.replace(old, new)
        text("lib/pkgconfig/jev-bush.pc", template)
        dependencies = {
            "system": ["C runtime", "libm"],
            "optional": ["OpenMP runtime when built with OMPFLAGS",
                         "CUDA driver and NVRTC when built with -DJB_CUDA (loaded at run time)"],
            "bundled_sdk_driver_libraries": False,
            "python_required_at_runtime": False,
            "model_files_bundled": False,
        }
        text("DEPENDENCIES.json", json.dumps(dependencies, indent=2, sort_keys=True) + "\n")
        add("README.md", ROOT / "docs/runtime-package.md")
    else:
        raise ValueError(f"unknown package kind: {kind!r}")

    manifest = {
        "format_version": 1,
        "kind": kind,
        "version": version,
        "platform": platform_name() if kind == "runtime" else None,
        "files": {n: hashlib.sha256(d).hexdigest() for n, d in sorted(entries.items())},
        "symlinks": dict(sorted(links.items())),
    }
    text("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    suffix = "-" + manifest["platform"] if kind == "runtime" else ""
    prefix = f"jev-bush-{kind}-{version}{suffix}"
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    if not 0 <= epoch <= 2**31 - 1:
        raise ValueError("SOURCE_DATE_EPOCH must be in 0..2147483647")
    output.mkdir(parents=True, exist_ok=True)
    path = output / (prefix + ".tar.gz")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name in sorted(set(entries) | set(links)):
                    info = tarfile.TarInfo(prefix + "/" + name)
                    info.mtime, info.uid, info.gid, info.uname, info.gname = epoch, 0, 0, "", ""
                    if name in links:
                        info.type, info.linkname, info.mode = tarfile.SYMTYPE, links[name], 0o777
                        archive.addfile(info)
                    else:
                        info.size, info.mode = len(entries[name]), modes[name]
                        archive.addfile(info, io.BytesIO(entries[name]))
    temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / (path.name + ".sha256")).write_text(f"{digest}  {path.name}\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["source", "embedding", "runtime"])
    parser.add_argument("--out", type=Path, default=ROOT / ".build/releases")
    parser.add_argument("--build-root", type=Path, default=ROOT)
    parser.add_argument("--version")
    args = parser.parse_args()
    try:
        path = package(args.kind, args.out, args.build_root, args.version)
    except (ValueError, OSError) as error:
        parser.exit(1, f"release: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
