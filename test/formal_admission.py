#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_admission.py; shared-component candidate.
# Adapted: links the yyjson object the provider double needs.
"""Independent admission oracle and executed serving-core C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('admission_proof', ROOT / 'tools/formal/admission.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT/'.build/serving/yyjson.o'


def decisions(data):
    if data['dispatch_domain'] != list(range(128)) or data['cancel_domain'] != list(range(8)):
        raise ValueError('AdmissionCoverage')
    if [r[0] for r in data['dispatch']] != list(range(128)) or [r[0] for r in data['cancel']] != list(range(8)):
        raise ValueError('AdmissionCoverage')
    for mask,code,queue,terminal in data['dispatch']:
        # Readiness is bound, healthy and not draining; a stopping active job
        # (bit 64) is BUSY like any other, never NOT_READY.
        wanted = 2 if not mask & 1 or not mask & 2 or mask & 4 else 3 if mask & (8|16) else 4 if mask & 32 else 1
        if code != wanted:
            raise ValueError('DispatchPolicy')
    for mask,code,queue,terminal in data['dispatch']:
        stopped = not mask & 2 or bool(mask & (4|32))
        if queue != int(not stopped and code != 1):
            raise ValueError('QueueBalance')
        if terminal != int(stopped):
            raise ValueError('TerminalPolicy')
    for mask,code,queue in data['cancel']:
        wanted = 2 if mask & 3 != 3 else 3 if mask & 4 else 1
        if code != wanted or queue != int(mask & 1 and not mask & (2|4)):
            raise ValueError('CancelPolicy')


class Admission(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/admission'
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
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review admission source/model mapping'):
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
        driver = (ROOT/'test/formal_admission.c').read_text()
        mutations = [
            ('correct',source,None),
            ('expiry',source.replace('now >= (j->phase == JB_SERVING_QUEUED ?',
                                      'now > (j->phase == JB_SERVING_QUEUED ?'),'DispatchPolicy'),
            ('queue',source.replace('    s->queued--;','    /* lost queue charge release */',1),'QueueBalance'),
            ('shutdown',source.replace(' && !atomic_load(&s->draining);', ' && !false;'),'DispatchPolicy'),
            ('stale',source.replace('j->used && j->generation == id.generation','j->used'),'CancelPolicy'),
            # The 0.4.0 rule: a stopping active job made the core unready, so
            # work arriving while a cancellation unwound was refused.
            ('stopping-unready',source.replace(
                '    return s && atomic_load(&s->bound) && atomic_load(&s->healthy) && !atomic_load(&s->draining);',
                '    if (!s || !atomic_load(&s->bound) || !atomic_load(&s->healthy) || atomic_load(&s->draining))\n'
                '        return 0;\n'
                '    unsigned active = atomic_load(&s->active);\n'
                '    return !active || !atomic_load(&s->jobs[active - 1].reason);'),'DispatchPolicy')]
        with tempfile.TemporaryDirectory(prefix='jb-admission-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(core)))
                binary = folder/name
                result = proof.run(CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread',
                    '-I'+str(ROOT/'include'),'-I'+str(ROOT/'vendor/yyjson'),'-I'+str(ROOT/'test'),test,
                    YYJSON,'-lm','-o',binary])
                proof.require(result)
                result = proof.run([binary,'--export'])
                proof.require(result)  # neither compile failure nor a crash proves the oracle
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure):
                        decisions(data)
                else:
                    decisions(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--yyjson',type=Path,default=YYJSON)
    args = parser.parse_args()
    CC, FLAGS, YYJSON = shlex.split(args.cc), shlex.split(args.flags), args.yyjson.resolve()
    unittest.main(argv=['formal_admission'])
