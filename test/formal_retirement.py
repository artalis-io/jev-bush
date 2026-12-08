#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_retirement.py; shared-component candidate.
# Adapted: links the yyjson object the provider double needs.
"""Ownership guard regressions: source drift and compiling actual C mutants."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('retirement_proof', ROOT / 'tools/formal/retirement.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT / '.build/serving/yyjson.o'


def decisions(data):
    if data['retirement'] != [[s, int(s == 7), int(s == 7)] for s in range(8)]:
        raise ValueError('CleanupBeforeRelease: retirement must await done, not terminal')
    if data['lookup'] != [[s, int(s == 3)] for s in range(4)]:
        raise ValueError('StaleIsolation: old generation must not read a reused slot')


class Retirement(unittest.TestCase):
    def test_source_edit_requires_explicit_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/retirement'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL / 'source-map.json').read_text(encoding='utf-8'))
            (model / 'source-map.json').write_text(json.dumps(mapping), encoding='utf-8')
            for name in mapping['files']:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root / 'src/serving/core.c'
                path.write_bytes(path.read_bytes() + b'\n/* ordering changed */\n')
                with self.assertRaisesRegex(ValueError, 'Review retirement source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model / 'Bad.lean').write_text('example : False := by sorry\n', encoding='utf-8')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_actual_c_guards_and_named_mutations(self):
        source = (ROOT / 'src/serving/core.c').read_text(encoding='utf-8')
        driver = (ROOT / 'test/formal_retirement.c').read_text(encoding='utf-8')
        mutations = [
            ('correct', source, None),
            ('early', source.replace('if (!atomic_load_explicit(&j->done, memory_order_acquire))',
                                     'if (!atomic_load_explicit(&j->terminal, memory_order_acquire))'),
             'CleanupBeforeRelease'),
            ('stale', source.replace('j->used && j->generation == id.generation', 'j->used'),
             'StaleIsolation')]
        with tempfile.TemporaryDirectory(prefix='jb-retirement-mutation-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(source, text, 'Mutation no longer matches production code')
                core = folder / (name + '.c')
                core.write_text(text, encoding='utf-8')
                test = folder / ('driver-' + name + '.c')
                test.write_text(driver.replace('../src/serving/core.c', core.as_posix()), encoding='utf-8')
                binary = folder / name
                result = proof.run(CC + FLAGS + ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread',
                                        '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'vendor/yyjson'),
                                        '-I' + str(ROOT / 'test'), test, YYJSON, '-lm', '-o', binary])
                proof.require(result)  # compilation failure is never accepted as mutation detection
                result = proof.run([binary])
                proof.require(result)  # nor a crash
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError, failure):
                        decisions(data)
                else:
                    decisions(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--flags', default='')
    parser.add_argument('--yyjson', type=Path, default=YYJSON)
    args, rest = parser.parse_known_args()
    CC, FLAGS, YYJSON = shlex.split(args.cc), shlex.split(args.flags), args.yyjson.resolve()
    unittest.main(argv=[__file__] + rest)
