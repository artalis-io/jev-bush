#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_ring.py; shared-component candidate.
# Adapted: links the yyjson object the provider double needs; JSON result payloads.
"""Independent ring oracle and executed C mutations of the real core."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ring_proof', ROOT / 'tools/formal/ring.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT/'.build/serving/yyjson.o'


def decisions(data):
    domain = [[c,i,d,s] for c in (2,4,8) for i in range(c+2) for d in range(c+1) for s in range(2)]
    if data['domain'] != domain or [r[:4] for r in data['rows']] != domain:
        raise ValueError('RingCoverage')
    for c,i,d,s,accepted,status,consumed,intact,slot in data['rows']:
        w = 2*c+i if i<c else 2**64-2 if i==c else 2**64-1
        admit = w<2**64-1 and d<c
        avail = d>0 or admit
        if accepted != int(admit):
            raise ValueError('RingAdmission')
        if status != (8 if not avail else 9 if s else 0) or consumed != int(avail and not s):
            raise ValueError('RingConsumption')
        if intact != 1 or slot != (w%c if admit else c):
            raise ValueError('RingFIFO')

    if data['edges'] != 15 or data['seen'] != 15:
        raise ValueError('RingPublicationOrder')
    if data['order'] != 3:
        raise ValueError('RingCopyOrder')


class Ring(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/ring'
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
                with self.assertRaisesRegex(ValueError, 'Review ring source/model mapping'):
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
        driver = (ROOT/'test/formal_ring.c').read_text()
        mutations = [('correct',source,None),
            ('publish-order',source.replace('atomic_store_explicit(&j->written, written + 1, memory_order_release)',
                'atomic_store_explicit(&j->written, written + 1, memory_order_relaxed)'), 'RingPublicationOrder'),
            ('reclaim-order',source.replace('atomic_load_explicit(&j->read, memory_order_acquire)',
                'atomic_load_explicit(&j->read, memory_order_relaxed)'), 'RingPublicationOrder'),
            ('consumer-order',source.replace('atomic_load_explicit(&j->written, memory_order_acquire)',
                'atomic_load_explicit(&j->written, memory_order_relaxed)'), 'RingPublicationOrder'),
            ('consumer-release',source.replace('atomic_store_explicit(&j->read, read + 1, memory_order_release)',
                'atomic_store_explicit(&j->read, read + 1, memory_order_relaxed)'), 'RingPublicationOrder'),
            ('early-publish',source.replace('    memcpy(chunk + 1, e->json.data, bytes);',
                '    atomic_store_explicit(&j->written, written + 1, memory_order_release);\n    memcpy(chunk + 1, e->json.data, bytes);').replace(
                '    atomic_store_explicit(&j->written, written + 1, memory_order_release);\n    jb_serving_wake(s);',
                '    jb_serving_wake(s);'), 'RingCopyOrder'),
            ('early-reclaim',source.replace('    memcpy(buffer, chunk + 1, chunk->bytes);',
                '    atomic_store_explicit(&j->read, read + 1, memory_order_release);\n    memcpy(buffer, chunk + 1, chunk->bytes);').replace(
                '    atomic_store_explicit(&j->read, read + 1, memory_order_release);\n    return JB_SERVING_OK;',
                '    return JB_SERVING_OK;'), 'RingCopyOrder'),
            ('full',source.replace('written - read >= s->config.ring_slots','written - read > s->config.ring_slots'),'RingAdmission'),
            ('overflow',source.replace('written == UINT64_MAX || ',''),'RingAdmission')]
        with tempfile.TemporaryDirectory(prefix='jb-ring-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(core)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include','vendor/yyjson','test']]
                result = proof.run(command+[test,YYJSON,'-lm','-o',binary])
                proof.require(result)
                result = proof.run([binary,'--export'])
                proof.require(result)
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
    unittest.main(argv=['formal_ring'])
