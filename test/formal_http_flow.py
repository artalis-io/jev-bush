#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_http_flow.py; shared-component candidate.
# Adapted: the driver includes the shared two-client fixture
# (test/formal_http_fixture.h, which includes the real server.c) and the real
# core, and links the HTTP archive (openjev, yyjson); mutations of the collected-answer pump (slice
# drop/replay/spin, finish before the last slice, stall blind to answer bytes,
# collection before cleanup, headers before the result, an abort instead of
# the error status, a second failure after a deferred abort) are compiled and run.
"""HTTP flow guard regressions: source drift and compiling actual C mutants."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('http_flow_proof', ROOT / 'tools/formal/http_flow.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC = ['cc']
HTTP = ROOT / '.build/serving/libjb-serving-http.a'
FLAGS = []


def decisions(data):
    rows = data['rows']
    if any(row[1:4] != [1,0,0] for row in rows if row[0] in [2,3]):
        raise ValueError('LosslessBlocked: blocked slice must remain pending without finish/abort')
    if any(row[3] != 1 or row[2] != 0 for row in rows if row[0] >= 4):
        raise ValueError('FatalWriteAborts: failed/possibly partial write must abort, never replay')
    if any(row[4] != 1 for row in rows):
        raise ValueError('BoundedBlockedVisit: one pending slice cannot spin on BLOCKED')
    if rows[:2] != [[0,0,0,0,1],[1,0,1,0,1]]:
        raise ValueError('SuccessFinishesOnlyTerminal')
    for index, aborted, finished in data['stall']:
        answer, transport, progress = index & 1, index >> 1 & 1, index >> 2
        if aborted != int(bool(answer or transport) and not progress):
            raise ValueError('StallCoversAnswer: waiting answer or transport bytes without progress abort')
        if finished != 1 - answer:
            raise ValueError('StallCoversAnswer: a fully accepted answer is finished')
    collect = data['collect']
    if collect[:2] != [[0,0,0,0,0,0],[1,0,0,0,0,0]]:
        raise ValueError('CollectAfterCleanup: no head before a terminal result with cleanup')
    if collect[2:] != [[2,1,200,1,1,0],[3,1,503,0,1,0],[4,1,504,0,1,0]]:
        raise ValueError('FailureHasStatus: only a collected answer is a 200; failures keep status')
    if data['fail'] != [[0,1,1],[1,1,1]]:
        raise ValueError('FailOnce: one abort and the first cause per response')


class HttpFlow(unittest.TestCase):
    def test_source_edit_requires_explicit_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/http-flow'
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
                path = root / 'src/serving/http/server.c'
                path.write_bytes(path.read_bytes() + b'\n/* ordering changed */\n')
                with self.assertRaisesRegex(ValueError, 'Review HTTP flow source/model mapping'):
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
        source = (ROOT / 'src/serving/http/server.c').read_text(encoding='utf-8')
        driver = (ROOT / 'test/formal_http_flow.c').read_text(encoding='utf-8')
        fixture = (ROOT / 'test/formal_http_fixture.h').read_text(encoding='utf-8')
        # The old code: no once-only guard, so every stall re-aborts and re-cancels.
        once = ('    if (j->failed) {\n        if (!j->closed && !j->aborted) {\n'
                '            j->aborted = true;\n'
                '            (void)s->config.network->abort_response(s->transport, j->connection);\n'
                '        }\n        return;\n    }\n    j->failed = true;\n')
        blocked = 'if (status == JB_TRANSPORT_BLOCKED)\n                break;'
        early = ('        if (!j->begun) {\n            j->begun = true;\n'
                 '            (void)jb_http_begin(s, j->connection, 200, "application/json", NULL, NULL);\n'
                 '        }\n')
        mutations = [
            ('correct', source, None),
            ('drop', source.replace(blocked,
                'if (status == JB_TRANSPORT_BLOCKED) {\n                j->offset += bytes;\n                break;\n            }'),
                'LosslessBlocked'),
            ('replay', source.replace(blocked,
                'if (status == JB_TRANSPORT_BLOCKED || status == JB_TRANSPORT_ERROR)\n                break;'),
                'FatalWriteAborts'),
            ('spin', source.replace(blocked,
                'if (status == JB_TRANSPORT_BLOCKED)\n                continue;'), 'BoundedBlockedVisit'),
            ('finish-early', source.replace('if (!j->finishing && j->offset == j->answer.bytes)',
                'if (!j->finishing)'), 'LosslessBlocked'),
            ('stall-answer', source.replace(
                'bool waiting = pending || (j->collected && j->offset < j->answer.bytes);',
                'bool waiting = pending;'), 'StallCoversAnswer'),
            ('collect-cleanup', source.replace('if (!ready || !result.cleanup_complete)',
                'if (!ready)'), 'CollectAfterCleanup'),
            ('begin-early', source.replace('        if (!j->collected) {\n',
                early + '        if (!j->collected) {\n', 1), 'CollectAfterCleanup'),
            ('error-abort', source.replace('        if (j->begun) {\n            j->aborted = true;',
                '        if (true) {\n            j->aborted = true;', 1), 'FailureHasStatus'),
            ('reabort', source.replace(once, ''), 'FailOnce')]
        with tempfile.TemporaryDirectory(prefix='jb-http-flow-mutation-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(source, text, 'Mutation no longer matches production code')
                core = folder / (name + '.c')
                core.write_text(text, encoding='utf-8')
                header = folder / ('fixture-' + name + '.h')
                header.write_text(fixture.replace('../src/serving/http/server.c', core.as_posix()),
                                  encoding='utf-8')
                test = folder / ('driver-' + name + '.c')
                test.write_text(driver.replace('formal_http_fixture.h', header.as_posix())
                                .replace('../src/serving/core.c', (ROOT / 'src/serving/core.c').as_posix()),
                                encoding='utf-8')
                binary = folder / name
                result = proof.run(CC + FLAGS + ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread',
                                        '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'test'),
                                        '-I' + str(ROOT / 'src/serving/http'),
                                        '-I' + str(ROOT / 'vendor/yyjson'), test, HTTP,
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
                    proof.require(proof.run([binary]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--http', type=Path, default=HTTP)
    parser.add_argument('--flags', default='')
    args, rest = parser.parse_known_args()
    CC = shlex.split(args.cc)
    HTTP = args.http.resolve()
    FLAGS = shlex.split(args.flags)
    unittest.main(argv=[__file__] + rest)
