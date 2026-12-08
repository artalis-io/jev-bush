#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Install into custom directories, consume through pkg-config, uninstall cleanly.

Usage: test/install_contract.py [MAKE_ARG...]   (e.g. CC=clang)
"""
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    extra = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="jb-install-") as tmp:
        stage = Path(tmp)
        prefix = Path("/opt/jb")
        dirs = {"PREFIX": prefix, "LIBDIR": prefix / "lib64", "INCLUDEDIR": prefix / "headers",
                "BINDIR": prefix / "tools", "PKGCONFIGDIR": prefix / "metadata"}
        make = ["make", "DESTDIR=" + tmp] + [f"{k}={v}" for k, v in dirs.items()] + extra
        subprocess.run(make + ["install"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

        def staged(key: str) -> Path:
            return stage / dirs[key].relative_to("/")

        env = dict(os.environ, PKG_CONFIG_PATH=str(staged("PKGCONFIGDIR")),
                   PKG_CONFIG_SYSROOT_DIR=tmp)
        version = subprocess.check_output(["pkg-config", "--modversion", "jev-bush"], env=env,
                                          text=True).strip()
        if version != (ROOT / "VERSION").read_text().strip():
            raise SystemExit(f"pkg-config reports {version}, VERSION differs")
        flags = shlex.split(subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "jev-bush"], env=env, text=True))
        consumer = stage / "consumer"
        cc = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run(cc + ["-std=c11", str(ROOT / "test/installed_consumer.c")] + flags +
                       ["-Wl,-rpath," + str(staged("LIBDIR")), "-o", str(consumer)], check=True)
        # macOS records the final install name; a staged library loads by path.
        run_env = dict(os.environ, DYLD_LIBRARY_PATH=str(staged("LIBDIR")))
        output = subprocess.check_output([str(consumer)], text=True, env=run_env)
        if f"jev-bush {version} ABI" not in output:
            raise SystemExit(f"installed consumer printed {output!r}")
        cli = subprocess.check_output([str(staged("BINDIR") / "jb"), "--selftest"], text=True)
        if '"selftest":"ok"' not in cli:
            raise SystemExit(f"installed CLI self-test printed {cli!r}")

        # Uninstall removes exactly what install placed and nothing else.
        unrelated = staged("LIBDIR") / "operator-owned.txt"
        unrelated.write_text("preserve")
        other = staged("LIBDIR") / "libjb.so.9.9.9"
        other.write_bytes(b"another installed version")
        subprocess.run(make + ["uninstall"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        remaining = sorted(p for p in stage.rglob("*") if p.is_file() or p.is_symlink())
        expected = sorted([unrelated, other, consumer])
        if remaining != expected:
            raise SystemExit("uninstall left or removed the wrong files:\n  " +
                             "\n  ".join(str(p.relative_to(stage)) for p in remaining))
        if unrelated.read_text() != "preserve":
            raise SystemExit("uninstall modified an operator file")
    print(f"custom-directory install, pkg-config consumer and CLI ({version}), "
          "non-destructive uninstall passed")


if __name__ == "__main__":
    main()
