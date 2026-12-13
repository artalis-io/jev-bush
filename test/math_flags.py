#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""A strict build refuses flags that would stop it being canonical (L3 and
the fast-math note of the 13 December 2026 audit): partial unsafe-math
flags, and GCC in GNU mode, which fuses multiply-adds. Each case runs only
where this compiler defines the macro the check relies on.

    test/math_flags.py CC
"""
import subprocess
import sys

CC = sys.argv[1].split()


def compiles(*flags):
    r = subprocess.run(CC + ['-fsyntax-only', *flags, 'dist/jb.c'], capture_output=True, text=True)
    return r.returncode == 0, r.stderr


def defines(macro, *flags):
    r = subprocess.run(CC + ['-dM', '-E', *flags, '-'], input='', capture_output=True, text=True)
    return r.returncode == 0 and any(line.split()[1:2] == [macro] and line.split()[2:3] != ['0']
                                     for line in r.stdout.splitlines())


def main():
    failures = []
    ok, err = compiles('-std=c11')
    if not ok:
        failures.append('-std=c11 must build: ' + err[-300:])
    ok, err = compiles('-std=c11', '-ffast-math')
    if not ok:
        failures.append('the fast tier must build: ' + err[-300:])
    checked = 0
    for flag, macro in [('-fno-signed-zeros', '__NO_SIGNED_ZEROS__'),
                        ('-freciprocal-math', '__RECIPROCAL_MATH__'),
                        ('-ffinite-math-only', '__FINITE_MATH_ONLY__')]:
        if defines(macro, flag):
            checked += 1
            if compiles('-std=c11', flag)[0]:
                failures.append(f'a strict build accepted {flag}')
    gcc = defines('__GNUC__') and not defines('__clang__')
    if gcc:
        checked += 1
        if compiles('-std=gnu11')[0]:
            failures.append('a strict GCC build accepted GNU mode')
        if not compiles('-std=gnu11', '-ffp-contract=off', '-DJB_FP_CONTRACT_OFF')[0]:
            failures.append('GNU mode with -ffp-contract=off and -DJB_FP_CONTRACT_OFF must build')
    if failures:
        print('\n'.join(failures))
        return 1
    print(f'{{"math_flags":"ok","checks":{checked}}}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
