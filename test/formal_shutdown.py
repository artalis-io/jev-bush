#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_shutdown.py; shared-component candidate.
# Adapted: the fixture is test/formal_http_fixture.h; mutants link the OpenJev
# and yyjson objects the HTTP coordinator and provider double need.
"""Shutdown guard regressions: source drift and compiling actual C mutants."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('shutdown_proof', ROOT / 'tools/formal/shutdown.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC = ['cc']
FLAGS = []
YYJSON = ROOT / '.build/serving/yyjson.o'
OPENJEV = ROOT / '.build/serving/openjev.o'


def decisions(data):
    if data['core'] != [[s,int(s == 0),int(s == 0)] for s in range(16)]:
        raise ValueError('CoreLifetimeGuard: no free while bound, busy, retained or pending')
    if data['http'] != [[s,int(s == 0),int(s == 0)] for s in range(4)]:
        raise ValueError('HttpLifetimeGuard: no destroy while running or bound')
    if data['unbind'] != [[s,int(s == 0)] for s in range(4)]:
        raise ValueError('UnbindGuard: active or busy worker cannot unbind')
    if data['admission'] != [[s,int(s == 1)] for s in range(4)]:
        raise ValueError('AdmissionFreeze: draining must reject new admission')
    # The coordinator's drain (bits: 1 first stop, 2 second stop, 4 limit
    # reached, 8 unusable session). A stop closes admission but admitted work
    # still dispatches; only a second stop, the limit or an unusable session
    # cancels it.
    for key in ('drain_close', 'drain_dispatch', 'drain_cancel'):
        if data[key + '_domain'] != list(range(16)) or [r[0] for r in data[key]] != list(range(16)):
            raise ValueError('DrainCoverage')
    for state in range(16):
        stops = (state & 1) + (state >> 1 & 1)
        limit, unusable = bool(state & 4), bool(state & 8)
        if data['drain_close'][state][1] != int(stops >= 1 or unusable):
            raise ValueError('DrainClose: a stop or an unusable session closes admission')
        if data['drain_cancel'][state][1] != int(unusable or stops == 2 or (stops == 1 and limit)):
            raise ValueError('DrainCancel: cancel only at the limit, a second stop or a failure')
        if data['drain_dispatch'][state][1] != int(not unusable and stops < 2):
            raise ValueError('DrainDispatch: admitted work runs until the drain cancels it')


class Shutdown(unittest.TestCase):
    def test_source_edit_requires_explicit_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/shutdown'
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
                with self.assertRaisesRegex(ValueError, 'Review shutdown source/model mapping'):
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
        http = (ROOT / 'src/serving/http/server.c').read_text(encoding='utf-8')
        fixture = (ROOT / 'test/formal_http_fixture.h').read_text(encoding='utf-8')
        driver = (ROOT / 'test/formal_shutdown.c').read_text(encoding='utf-8')
        mutations = [
            ('correct', source, http, None),
            ('bound', source.replace('if (atomic_load(&s->bound) || atomic_load(&s->worker_busy) || s->retained ||',
                'if (atomic_load(&s->worker_busy) || s->retained ||'), http, 'CoreLifetimeGuard'),
            ('drain', source.replace(' && !atomic_load(&s->draining);', ' && !false;'), http, 'AdmissionFreeze'),
            ('running', source, http.replace('if (s->running)\n        return JB_SERVING_BUSY;',
                'if (false) return JB_SERVING_BUSY;'), 'HttpLifetimeGuard'),
            # The 0.5.0 rule: the first stop cancelled every admitted decision.
            ('cancel-on-stop', source, http.replace(
                '(s->unusable || stops > 1 || now - s->shutdown_at >= s->config.shutdown_ns)',
                '(s->unusable || stops > 0)'), 'DrainCancel'),
            ('closing-stops-dispatch', source, http.replace(
                'if (!s->cancelling) { /* admitted work still runs while closing */',
                'if (!s->closing) {'), 'DrainDispatch'),
            ('unusable-ignored', source, http.replace(
                'if (!s->unusable && jb_serving_failed(s->core)) {',
                'if (false && jb_serving_failed(s->core)) {'), 'DrainClose')]
        with tempfile.TemporaryDirectory(prefix='jb-shutdown-mutation-') as folder:
            folder = Path(folder)
            for name, text, http_text, failure in mutations:
                if failure:
                    self.assertTrue(source != text or http != http_text, 'Mutation no longer matches production code')
                core = folder / (name + '.c')
                core.write_text(text, encoding='utf-8')
                test = folder / ('driver-' + name + '.c')
                http_file = folder / ('http-' + name + '.c')
                http_file.write_text(http_text, encoding='utf-8')
                fixture_file = folder / ('fixture-' + name + '.h')
                fixture_file.write_text(fixture.replace('../src/serving/http/server.c', http_file.as_posix()), encoding='utf-8')
                test.write_text(driver.replace('../src/serving/core.c', core.as_posix()).replace('formal_http_fixture.h', fixture_file.as_posix()), encoding='utf-8')
                binary = folder / name
                result = proof.run(CC + FLAGS + ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread',
                                        '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'test'),
                                        '-I' + str(ROOT / 'vendor/yyjson'),
                                        '-I' + str(ROOT / 'src/serving/http'), test, OPENJEV, YYJSON,
                                        '-lm', '-o', binary])
                proof.require(result)  # compilation failure is never accepted as mutation detection
                result = proof.run([binary, '--export'])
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
    parser.add_argument('--openjev', type=Path, default=OPENJEV)
    args, rest = parser.parse_known_args()
    CC = shlex.split(args.cc)
    YYJSON = args.yyjson.resolve()
    OPENJEV = args.openjev.resolve()
    FLAGS = shlex.split(args.flags)
    unittest.main(argv=[__file__] + rest)
