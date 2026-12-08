#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 test/formal_deadlines.py; shared-component candidate.
# Adapted: links the yyjson object the provider double needs; the race oracle
# covers the kept result (late success, accepted after completion, failed late,
# emit deadline) and its mutations; the jb-serve duration binding is checked.
"""Independent deadlines oracle and executed provider-facade C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('deadlines_proof', ROOT / 'tools/formal/deadlines.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT/'.build/serving/yyjson.o'


def decisions(data):
    if [r[0] for r in data['schedules']]!=list(range(64)) or [r[0] for r in data['races']]!=list(range(7)) or [r[0] for r in data['arithmetic']]!=list(range(147)):
        raise ValueError('DeadlineCoverage')
    for r in data['schedules']:
        k,reason,called,cancelled,clean,live,retained,released,stale,untouched,runs=r
        stage=k%4;cause=2 if k//4%2==0 else 1;fail=k//8%2;detached=k//16%2
        expected=cause if stage<2 else 3 if fail else 0
        if (reason,called,cancelled)!=(expected,int(stage!=0),int(stage==1)):
            raise ValueError('DeadlineSettlement')
        if (clean,live,retained,released,runs)!=(1-fail,1,int(not(detached and not fail)),1,int(stage!=0)):
            raise ValueError('DeadlineOwnership')
        if (stale,untouched)!=(1,1): raise ValueError('DeadlineReuse')
    for k,late,reason,cancelled,clean,kept in data['races']:
        if (cancelled,clean)!=(0,1):
            raise ValueError('DeadlineRace')
        if late!=int(k in (0,1,4,5)) or reason!=(0 if k<2 else 2 if k%2==0 else 1):
            raise ValueError('DeadlineRace')
        if kept!=int(k not in (4,5)):
            raise ValueError('DeadlineKept')
    m=2**64-1
    for k,accepted,queue in data['arithmetic']:
        now=[0,1,1000,m-101,m-100,m-1,m][k//21]
        wait=[1,100,m][k//7%3]
        deadline=[0,1,1000,now,max(0,now-1),min(m,now+1),m][k%7]
        expected=now>0 and deadline>now and now+wait<=m
        if (accepted,queue)!=(int(expected),min(now+wait,deadline) if expected else 0):
            raise ValueError('DeadlineArithmetic')

    if [r[0] for r in data['transport']] != list(range(35)):
        raise ValueError('TransportDeadlineCoverage')
    for k,n,w,ok,cutoff in data['transport']:
        if n != [0,1,1000,m-22,m-21,m-1,m][k//5] or w != [0,1,20,2**31-1,2**32-1][k%5]:
            raise ValueError('TransportDeadlineCoverage')
        expected = w>0 and n+w+1<=m
        if (ok,cutoff)!=(int(expected),n+w+1 if expected else 0):
            raise ValueError('TransportDeadlineArithmetic')


def durations(values):
    margin,scale,cap,limit=values
    if scale!=10**6 or margin<2000 or cap+margin>limit or limit!=2**31-1:
        raise ValueError('TransportMargin')


class Deadlines(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/deadlines'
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
                with self.assertRaisesRegex(ValueError, 'Review deadlines source/model mapping'):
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

    def test_serve_durations(self):
        durations(proof.durations())
        serve=(ROOT/'apps/serve/serve.c').read_text()
        old='options.deadline_ms + 2000;'
        self.assertIn(old,serve)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ['apps/serve/serve.c','apps/serve/serve_options.c','src/serving/transports/keel/transport.c']:
                path=root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot=proof.ROOT
            try:
                proof.ROOT=root
                (root/'apps/serve/serve.c').write_text(serve.replace(old,'options.deadline_ms + 0;'))
                with self.assertRaisesRegex(ValueError,'TransportMargin'):
                    durations(proof.durations())
                (root/'apps/serve/serve.c').write_text(serve.replace(old,'options.deadline_ms;'))
                with self.assertRaisesRegex(ValueError,'Missing deadline duration binding'):
                    proof.durations()
            finally:
                proof.ROOT=oldroot

    def test_compiled_mutations(self):
        source=(ROOT/'src/serving/core.c').read_text()
        driver=(ROOT/'test/formal_deadlines.c').read_text()
        changes=[('correct',source,None)]
        for name,old,new,failure in [
            ('strict','e->deadline_ns <= now','e->deadline_ns < now','DeadlineArithmetic'),
            ('overflow','s->config.queue_wait_ns > UINT64_MAX - now','false','DeadlineArithmetic'),
            ('cap','if (j->queue_deadline > e->deadline_ns)','if (false)','DeadlineArithmetic'),
            ('first-cause','atomic_compare_exchange_strong(&j->reason, &expected, reason);','atomic_store(&j->reason, reason); (void)expected;','DeadlineSettlement'),
            ('late-success','if (j->late_reason && r.native_status == JB_OK && atomic_load(&s->healthy))','if (false && j->late_reason && r.native_status == JB_OK && atomic_load(&s->healthy))','DeadlineSettlement'),
            ('failed-cause','j->late_reason && r.native_status == JB_OK &&','j->late_reason &&','DeadlineRace'),
            ('late-accepted','status == JB_OK && native == JB_CANCEL_TOO_LATE && !prior','status == JB_OK && !prior','DeadlineRace'),
            ('emit-deadline','    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)\n        jb_serving_stop(j, JB_SERVING_REASON_DEADLINE);\n    if (e->json.bytes','    if (e->json.bytes','DeadlineRace'),
            ('drop-stopped','    if (e->json.bytes > s->config.event_bytes) {','    if (atomic_load(&j->reason))\n        return JB_CALLBACK_CONTINUE;\n    if (e->json.bytes > s->config.event_bytes) {','DeadlineKept'),
            ('stale','j->used && j->generation == id.generation','j->used','DeadlineReuse')]:
            self.assertIn(old,source,name)
            changes.append((name,source.replace(old,new,1),failure))
        with tempfile.TemporaryDirectory(prefix='jb-deadline-mutants-') as folder:
            folder=Path(folder)
            for name,text,failure in changes:
                core=folder/(name+'.c');core.write_text(text)
                test=folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(core)).replace('../src/serving/transports/keel/deadline.h',str(ROOT/'src/serving/transports/keel/deadline.h')))
                binary=folder/name
                command=CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command+=['-I'+str(ROOT/p) for p in ['include','vendor/yyjson','test']]
                proof.require(proof.run(command+[test,YYJSON,'-lm','-o',binary]))
                result=proof.run([binary,'--export']);proof.require(result)
                data=json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError,failure): decisions(data)
                else: decisions(data)

    def test_transport_cutoff_mutants(self):
        header=(ROOT/'src/serving/transports/keel/deadline.h').read_text()
        driver=(ROOT/'test/formal_deadlines.c').read_text()
        with tempfile.TemporaryDirectory(prefix='jb-transport-cutoff-') as folder:
            folder=Path(folder)
            for name,text in [('floor',header.replace('(uint64_t)timeout_ms + 1','(uint64_t)timeout_ms + 0')),
                              ('overflow',header.replace('now_ms > UINT64_MAX - extra','false'))]:
                self.assertNotEqual(text,header)
                path=folder/(name+'.h');path.write_text(text)
                test=folder/(name+'.c')
                test.write_text(driver.replace('../src/serving/core.c',str(ROOT/'src/serving/core.c')).replace('../src/serving/transports/keel/deadline.h',str(path)))
                binary=folder/name
                command=CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
                command+=['-I'+str(ROOT/p) for p in ['include','vendor/yyjson','test']]
                proof.require(proof.run(command+[test,YYJSON,'-lm','-o',binary]))
                result=proof.run([binary,'--export']);proof.require(result)
                with self.assertRaisesRegex(ValueError,'TransportDeadlineArithmetic'):
                    decisions(json.loads(result.stdout))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--yyjson',type=Path,default=YYJSON)
    args=parser.parse_args()
    CC,FLAGS,YYJSON=shlex.split(args.cc),shlex.split(args.flags),args.yyjson.resolve()
    unittest.main(argv=['formal_deadlines'])
