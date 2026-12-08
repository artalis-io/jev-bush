#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_cancellation.py; shared-component candidate.
# Adapted: an independent oracle over the exported tables and forced races, and
# executed C mutations of src/infer/provider.c, one per model invariant
# (2026-12-08: terminal state published last; the old order is a mutant).
"""Independent cancellation oracle and executed C mutations of the real provider."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cancel_proof', ROOT / 'tools/formal/cancellation.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS = ['cc'], []
OK, REQUEST, INTERNAL, CANCELLED, INVALID = 0, 4, 6, 7, 33
# The run's epilogue in src/infer/provider.c: release, then publish.
TAIL = ('    atomic_store(&session->running, 0);\n'
        '    atomic_store(&request->state, status == JB_OK                ? JB_REQUEST_COMPLETED\n'
        '                                  : status == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED\n'
        '                                                                 : JB_REQUEST_FAILED);\n'
        '    return result;\n')


def decisions(data):
    if [r[:2] for r in data['cancel']] != proof.CANCEL_DOMAIN or \
            [r[:4] for r in data['run']] != proof.RUN_DOMAIN:
        raise ValueError('CancellationCoverage')
    for s, f, disposition, flag, state in data['cancel']:
        if (disposition == 3) != (s >= 2):
            raise ValueError('TooLateOnlyAfterTerminal')
        if s >= 2 and (flag, state) != (f, s):
            raise ValueError('TooLateOnlyAfterTerminal')
        if s < 2 and (disposition, flag, state) != (2 if f else 1, 1, s):
            raise ValueError('AtMostOneAccepted')
    if data['double_cancel'] != [2, 1, 1]:
        raise ValueError('AtMostOneAccepted')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if s != 0 and (status, state, called, running, flag) != (INVALID, s, 0, b, f):
            raise ValueError('RunOnce')
    if data['rerun'] != [OK, INVALID, 1, 2]:
        raise ValueError('RunOnce')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if s == 0 and b and (status, state, called, running) != (INVALID, 0, 0, 1):
            raise ValueError('OneRunPerSession')
    if data['busy'] != [INVALID, 0, OK, 1, OK]:
        raise ValueError('OneRunPerSession')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if s == 0 and not b and f and (status, state, called, emitted) != (CANCELLED, 3, 0, 0):
            raise ValueError('EarlyCancelNoDecision')
    if data['early_cancel'][:4] != [1, CANCELLED, 0, 3]:
        raise ValueError('EarlyCancelNoDecision')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if running != (0 if s == 0 and not b else b):
            raise ValueError('RunningReleased')
    if data['early_cancel'][4] or data['reuse'][4] or data['poison'][4]:
        raise ValueError('RunningReleased')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if s == 0 and state == 3 and flag != 1:
            raise ValueError('CancelledImpliesFlag')
    for s, f, b, o, status, state, called, running, failed, emitted, flag in data['run']:
        if s == 0 and not b and not f and (called, state, status) != (
                1, [2, 3, 4, 4][o], [OK, CANCELLED, REQUEST, INTERNAL][o]):
            raise ValueError('Classification')
        if failed != int(bool(called) and o == 3):
            raise ValueError('PoisonOnlyInternal')
        if state == 3 and failed:
            raise ValueError('CancelledReusable')
        if emitted != int(s == 0 and state == 2):
            raise ValueError('EmitOnce')
    if data['reuse'] != [1, CANCELLED, 1, OK, 0]:
        raise ValueError('CancelledReusable')
    if data['poison'] != [INTERNAL, 2, INTERNAL, 4, 0]:
        raise ValueError('PoisonOnlyInternal')
    # No seal: a cancel whose load saw a live state exchanges the flag after
    # the run completed. ACCEPTED, yet COMPLETED; the flag shows in the result.
    if data['late_accept'] != [1, 2, OK, 1, 1]:
        raise ValueError('AcceptedMayComplete')
    # The terminal state is published after the session's running flag is
    # released, so a caller that observes it may close the request.
    if data['terminal_last'] != [0, 0]:
        raise ValueError('TerminalLast')


class Cancellation(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/cancellation'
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
                path.write_bytes(path.read_bytes() + b'\n/* changed ordering needs review */\n')
                with self.assertRaisesRegex(ValueError, 'Review cancellation source/model mapping'):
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
        driver = (ROOT / 'test/formal_cancel.c').read_text()
        mutations = [
            ('correct', source, None),
            ('late', source.replace(
                'if (state != JB_REQUEST_PREPARED && state != JB_REQUEST_RUNNING) {',
                'if (state != JB_REQUEST_PREPARED) {'), 'TooLateOnlyAfterTerminal'),
            ('exchange', source.replace(
                'atomic_exchange(&request->cancel, 1) ? JB_CANCEL_ALREADY_REQUESTED',
                '(atomic_load(&request->cancel) ? 1u : (atomic_store(&request->cancel, 1), 0u))'
                ' ? JB_CANCEL_ALREADY_REQUESTED'), 'AtMostOneAccepted'),
            ('precheck', source.replace(
                'if (!atomic_load(&request->cancel))\n        status = jb_session_run_json',
                'if (1)\n        status = jb_session_run_json'), 'EarlyCancelNoDecision'),
            ('classify', source.replace(
                ': status == JB_ERROR_CANCELLED ? JB_REQUEST_CANCELLED\n'
                '                                                                 : JB_REQUEST_FAILED',
                ': JB_REQUEST_CANCELLED'), 'CancelledImpliesFlag'),
            ('release', source.replace(TAIL, TAIL.replace(
                '    atomic_store(&session->running, 0);\n', '')).replace(
                '        result = jb_infer_ok(error);\n',
                '        result = jb_infer_ok(error);\n'
                '        atomic_store(&session->running, 0);\n'), 'RunningReleased'),
            ('order', source.replace(TAIL, TAIL.replace(
                '    atomic_store(&session->running, 0);\n', '').replace(
                '    return result;\n', '    atomic_store(&session->running, 0);\n'
                '    return result;\n')), 'TerminalLast'),
            ('runonce', source.replace(
                '!atomic_compare_exchange_strong(&request->state, &expected, JB_REQUEST_RUNNING)',
                '!((void)expected, atomic_store(&request->state, JB_REQUEST_RUNNING), 1)'),
             'RunOnce'),
            ('exclusive', source.replace(
                '!atomic_compare_exchange_strong(&session->running, &idle, 1)) {',
                '!((void)idle, atomic_store(&session->running, 1), 1)) {'), 'OneRunPerSession')]
        with tempfile.TemporaryDirectory(prefix='jb-cancel-mutants-') as folder:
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--flags', default='')
    args = parser.parse_args()
    CC, FLAGS = shlex.split(args.cc), shlex.split(args.flags)
    unittest.main(argv=['formal_cancellation'])
