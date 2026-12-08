#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Jev Bush scope. Follows the conventions of the scopes ported from Inkleberry
# Finn (test/formal_ring.py): an independent oracle, source-edit review,
# placeholder rejection and executed C mutations of the real core.
"""Independent outcome-classification oracle and executed C mutations of core.c."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('classification_proof',
                                              ROOT / 'tools/formal/classification.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT/'.build/serving/yyjson.o'
INV, OOM, UNSUP, REQ, CAN, INT = range(6)
OK, BAD = 'ok', 'inconsistent'
NONE, PROVIDER, REJECTED = 0, 5, 7


def outcome(f, s, c, e, v, k, r):
    """One worker step, from docs/serving-lifecycle.md (Outcomes), not from core.c.

    Returns reason, healthy, step fault, usage valid and whether a next request
    is served. A provider stop is permanent and the first stop names the reason."""
    status = s if f else OK
    created = invalid = called = early = False
    usage = 0
    if f != 1:                                   # prepare succeeded: create
        if f == 2:                               # failed create; c: it returned a request anyway
            created = invalid = bool(c)
        else:                                    # successful create; c: it returned none
            created, invalid = not c, bool(c)
            if c:
                status = INV
        if created and not invalid:              # run
            called = True
            done = f != 3
            if v == 5:                           # request_result failed
                early = True
                if done:
                    status = BAD
            elif v in (1, 2) or e != int(done) or (done and v in (3, 4)):
                early = True                     # one result exactly, consistent record
                if done and v == 1:
                    status = BAD
            else:
                usage = int(done)
    if status == CAN and not early:              # nobody asked for that cancellation
        early = True
    retained = created and k in (1, 2)
    close_failed = created and k in (1, 3)
    rejected = (not called and not created and not invalid and status in (INV, OOM, UNSUP)) or \
        (not invalid and not close_failed and not retained and status == REQ and r == 1)
    late = close_failed or retained or (status not in (OK, CAN) and not rejected)
    reason = PROVIDER if early else REJECTED if rejected else PROVIDER if late else NONE
    healthy = int(not (early or late))
    return [reason, healthy, int(close_failed or retained), usage, healthy]


def decisions(data):
    if data['statuses'] != proof.STATUSES or [r[:7] for r in data['rows']] != proof.domain():
        raise ValueError('ClassificationCoverage')
    rows = data['rows']
    for f, s, c, e, v, k, r, reason, healthy, fault, usage, serving in rows:
        if reason == REJECTED and s == REQ and not r:
            raise ValueError('RejectedSessionReady')
        if reason == REJECTED and not ((f in (1, 2) and s in (INV, OOM, UNSUP) and
                                        (f == 1 or not c)) or
                                       (s == REQ and (f != 2 or not c) and
                                        (f != 3 or (not c and not k)))):
            raise ValueError('RejectedNarrow')
        if (healthy == 0) != (reason == PROVIDER) or serving != healthy:
            raise ValueError('ProviderStopsService')
        if (reason == NONE) != (f == 0 and c == 0 and e == 1 and v == 0 and k == 0):
            raise ValueError('ExactlyOneResult')
    for row in rows:
        if row[7:] != outcome(*row[:7]):
            raise ValueError('OutcomeTable')


class Classification(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/classification'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL/'source-map.json').read_text())
            (model/'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root/'src/serving/core.c'
                path.write_bytes(path.read_bytes()+b'\n/* classification changed */\n')
                with self.assertRaisesRegex(ValueError, 'Review classification source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model/'Bad.lean').write_text('example : False := by sorry\n')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_compiled_mutations(self):
        source = (ROOT/'src/serving/core.c').read_text()
        driver = (ROOT/'test/formal_classification.c').read_text()
        early = '!r.native_called && !request && !invalid_success &&'
        mutations = [('correct', source, None),
            ('reject-failed-session', source.replace(
                'rejected = !api->session_info(s->session, &v, NULL) && v.state == JB_HANDLE_READY;',
                'rejected = !api->session_info(s->session, &v, NULL) || true;'),
             'RejectedSessionReady'),
            ('reject-created-request', source.replace(early, '!r.native_called && !request &&'),
             'RejectedNarrow'),
            ('reject-after-run', source.replace(early, '!request && !invalid_success &&'),
             'RejectedNarrow'),
            ('accept-two-events', source.replace('j->sequence != (done ? 1u : 0u)',
                                                 'j->sequence < (done ? 1u : 0u)'),
             'ExactlyOneResult'),
            ('fault-keeps-serving', source.replace(
                'if (reason == JB_SERVING_REASON_PROVIDER || reason == JB_SERVING_REASON_NOTIFY)',
                'if (reason == JB_SERVING_REASON_NOTIFY)'), 'ProviderStopsService'),
            ('unexplained-cancel', source.replace(
                'if (r.native_status == JB_ERROR_CANCELLED && !atomic_load(&j->reason))',
                'if (false && r.native_status == JB_ERROR_CANCELLED && !atomic_load(&j->reason))'),
             'ExactlyOneResult'),
            ('unchecked-prefill', source.replace(
                '(done && (native.prefill_tokens > native.input_tokens || !native.result_bytes))',
                '(done && !native.result_bytes)'), 'ExactlyOneResult')]
        with tempfile.TemporaryDirectory(prefix='jb-classification-mutants-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(text, source, name)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c', str(core)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include', 'vendor/yyjson', 'test']]
                result = proof.run(command+[test, YYJSON, '-lm', '-o', binary])
                proof.require(result)  # compilation failure never counts as detection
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
    args = parser.parse_args()
    CC, FLAGS, YYJSON = shlex.split(args.cc), shlex.split(args.flags), args.yyjson.resolve()
    unittest.main(argv=['formal_classification'])
