#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_handles.py; shared-component candidate.
# Adapted: an independent oracle over Jev Bush's provider guards and windows,
# and executed C mutations of src/infer/provider.c, one per model mutant, plus
# the proposed session_clear_cache fix.
"""Independent handles oracle and executed C mutations of the real provider."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('handles_proof', ROOT / 'tools/formal/handles.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS = ['cc'], []
OK, MODEL, OOM, INVALID, NOT_READY = 0, 3, 5, 33, 34


def decisions(data):
    for key, domain in proof.DOMAINS.items():
        if [r[:len(domain[0])] for r in data[key]] != domain:
            raise ValueError('HandlesCoverage')
    for n, status, kept in data['model_close']:
        if (status, kept) != ((INVALID, 1) if n else (OK, 0)):
            raise ValueError('SessionParent')
    if data['uncharge_race'] != [INVALID, OK, 1] or data['composition'][0] != INVALID:
        raise ValueError('SessionParent')
    for n, running, status, kept, sessions, released in data['session_close']:
        if (status, kept) != ((INVALID, 1) if n else (OK, 0)):
            raise ValueError('RequestParent')
    if data['composition'][1] != INVALID:
        raise ValueError('RequestParent')
    for n, running, status, kept, sessions, released in data['session_close']:
        if sessions != kept or released != 2 * (1 - kept):
            raise ValueError('ChildConservation')
    for state, fault, status, created, sessions, allocated in data['session_create']:
        expected = NOT_READY if state != 1 else OK if fault == 0 else OOM
        if status != expected or created != int(status == OK):
            raise ValueError('SessionCreate')
        if sessions != created or allocated != 2 * created:
            raise ValueError('ChildConservation')
    for fault, status, created, requests, allocated in data['request_create']:
        if (status, created) != ((OK, 1) if fault == 0 else (OOM, 0)):
            raise ValueError('RequestCreate')
        if requests != created or allocated != 2 * created:
            raise ValueError('ChildConservation')
    for state, status, kept, requests, released in data['request_close']:
        if requests != kept or released != 2 * (1 - kept):
            raise ValueError('ChildConservation')
    for state, status, kept, requests, released in data['request_close']:
        if (status, kept) != ((INVALID, 1) if state == 1 else (OK, 0)):
            raise ValueError('DecisionLive')
    if data['composition'][4] != INVALID:
        raise ValueError('DecisionLive')
    if data['composition'][8:] != [1, 0]:
        raise ValueError('ChildConservation')
    if data['composition'][2:4] != [INVALID, OK] or data['composition'][5:8] != [OK, OK, 1]:
        raise ValueError('OneRunPerSession')
    for state, fail, status, after in data['model_load']:
        expected = (INVALID, state) if state else (MODEL, 2) if fail else (OK, 1)
        if (status, after) != expected:
            raise ValueError('ModelLoadOnce')
    for running, status, dropped, after in data['clear_cache']:
        if (status, dropped, after) != ((INVALID, 0, 1) if running else (OK, 1, 0)):
            raise ValueError('ClearCheck')
    for poisoned, state in data['session_info']:
        if state != (2 if poisoned else 1):
            raise ValueError('SessionInfo')
    # Caller obligation, not a guard: after the terminal store request_close
    # succeeds while the run has yet to release the session's running flag.
    if data['epilogue_close'] != [OK, OK, 0]:
        raise ValueError('CallerObligation')
    # Finding: a run starting between clear_cache's check and its prefix drop
    # decides while the prefix is dropped (MC_Finding_ClearCache).
    if data['clear_race'] != [OK, OK, 1, 0]:
        raise ValueError('KnownClearCacheRace')


class Handles(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/handles'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL / 'source-map.json').read_text())
            (model / 'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root / 'src/infer/provider.c'
                path.write_bytes(path.read_bytes() + b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review handles source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model / 'Bad.lean').write_text('example : False := by sorry\n')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_compiled_mutations(self):
        source = (ROOT / 'src/infer/provider.c').read_text()
        driver = (ROOT / 'test/formal_handles.c').read_text()
        free_then_uncharge = ('    jb_session_free(session->session);\n'
                              '    jb_infer_free(&model->allocator, session);\n'
                              '    atomic_fetch_sub(&model->sessions, 1);\n')
        check_running = ('    if (atomic_load(&session->running))\n'
                         '        return jb_infer_fail(error, JB_INFER_INVALID_STATE, '
                         'JB_STAGE_VALIDATE,\n'
                         '                             "a request is running on this session");\n'
                         '    jb_infer_drop_prefix(session);\n'
                         '    return jb_infer_ok(error);\n')
        claim_running = ('    unsigned idle = 0;\n'
                         '    if (!atomic_compare_exchange_strong(&session->running, &idle, 1))\n'
                         '        return jb_infer_fail(error, JB_INFER_INVALID_STATE, '
                         'JB_STAGE_VALIDATE,\n'
                         '                             "a request is running on this session");\n'
                         '    jb_infer_drop_prefix(session);\n'
                         '    atomic_store(&session->running, 0);\n'
                         '    return jb_infer_ok(error);\n')
        mutations = [
            ('correct', source, None),
            ('parent', source.replace('if (atomic_load(&(*handle)->sessions))',
                                      'if (0 && atomic_load(&(*handle)->sessions))'),
             'SessionParent'),
            ('session', source.replace('if (atomic_load(&session->requests))',
                                       'if (0 && atomic_load(&session->requests))'),
             'RequestParent'),
            ('count', source.replace('    atomic_fetch_sub(&session->requests, 1);\n', ''),
             'ChildConservation'),
            ('running', source.replace('if (atomic_load(&request->state) == JB_REQUEST_RUNNING)',
                                       'if (0 && atomic_load(&request->state) == JB_REQUEST_RUNNING)'),
             'DecisionLive'),
            ('uncharge', source.replace(free_then_uncharge, (
                '    atomic_fetch_sub(&model->sessions, 1);\n'
                '    jb_session_free(session->session);\n'
                '    jb_infer_free(&model->allocator, session);\n')), 'SessionParent'),
            ('clear-claim', source.replace(check_running, claim_running), 'KnownClearCacheRace')]
        with tempfile.TemporaryDirectory(prefix='jb-handles-mutants-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(text, source, name)
                provider = folder / (name + '.c')
                provider.write_text(text)
                test = folder / ('driver-' + name + '.c')
                test.write_text(driver.replace('../src/infer/provider.c', str(provider)))
                binary = folder / name
                command = CC + FLAGS + ['-std=c11', '-O1', '-Wall', '-Wextra', '-pedantic', '-Werror']
                command += ['-I' + str(ROOT / p) for p in ['include', 'src', 'test']]
                result = proof.run(command + [test, '-lm', '-o', binary])
                proof.require(result)
                result = proof.run([binary, '--export'])
                proof.require(result)
                data = json.loads(result.stdout)
                with self.subTest(mutation=name):
                    if failure:
                        with self.assertRaisesRegex(ValueError, failure):
                            decisions(data)
                    else:
                        decisions(data)
                if name == 'clear-claim':
                    # The proposed fix: the racing run finds the session claimed.
                    self.assertEqual(data['clear_race'], [OK, INVALID, 0, 0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--flags', default='')
    args = parser.parse_args()
    CC, FLAGS = shlex.split(args.cc), shlex.split(args.flags)
    unittest.main(argv=['formal_handles'])
