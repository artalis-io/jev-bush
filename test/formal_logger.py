#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 test/formal_logger.py; shared-component candidate.
"""Independent diagnostics queue oracle and executed canonical-C mutations."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('logger_proof', ROOT/'tools/formal/logger.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS = ['cc'], []
HTTP, SERVING = ROOT/'.build/serving/libjb-serving-http.a', ROOT/'.build/serving/libjb-serving.a'


def decisions(data):
    domain = [[w,d,s] for w in (0,1,63,2**32-2,2**32-1)
              for d in range(65) for s in range(2)]
    if data['domain'] != domain or [r[:3] for r in data['rows']] != domain:
        raise ValueError('LoggerCoverage')
    for w,d,s,accepted,after,slot,count,fifo in data['rows']:
        admit = d < 64 and not s
        if accepted != int(admit):
            raise ValueError('LoggerAdmission')
        if after != (w+int(admit)) % 2**32 or slot != (w%64 if admit else 64):
            raise ValueError('LoggerCounterSlot')
        if count != d+int(admit) or fifo != 1:
            raise ValueError('LoggerFIFO')
    if data['uint_max'] != 2**32-1:
        raise ValueError('LoggerCounterWidth')
    if data['seen'] != 15 or data['edges'] != 15:
        raise ValueError('LoggerPublicationEdges')
    if data['order'] != 3:
        raise ValueError('LoggerCopyOrder')


class Logger(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root/'formal/logger'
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
                path = root/'apps/serve/serve_log.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review logger source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_placeholders_and_missing_coverage_rejected(self):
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
        with self.assertRaisesRegex(ValueError, 'LoggerCoverage'):
            decisions({'domain': [], 'rows': []})

    def test_compiled_mutations(self):
        source = (ROOT/'apps/serve/serve_log.c').read_text()
        driver = (ROOT/'test/formal_logger.c').read_text()
        mutations = [('correct', source, None)]
        for name, old, new in [
            ('publish-order', 'atomic_store_explicit(&log->written, written + 1, memory_order_release)',
             'atomic_store_explicit(&log->written, written + 1, memory_order_relaxed)'),
            ('reclaim-load', 'atomic_load_explicit(&log->read, memory_order_acquire)',
             'atomic_load_explicit(&log->read, memory_order_relaxed)'),
            ('consume-load', 'atomic_load_explicit(&log->written, memory_order_acquire)',
             'atomic_load_explicit(&log->written, memory_order_relaxed)'),
            ('reclaim-store', 'atomic_store_explicit(&log->read, read + 1, memory_order_release)',
             'atomic_store_explicit(&log->read, read + 1, memory_order_relaxed)')]:
            mutations.append((name, source.replace(old,new), 'LoggerPublicationEdges'))
        store = 'atomic_store_explicit(&log->written, written + 1, memory_order_release);'
        copy = 'log->records[written % JB_SERVE_LOG_RECORDS] = *record;'
        early = source.replace('    '+store+'\n','').replace(copy,store+'\n    '+copy)
        mutations.append(('early-publish',early,'LoggerCopyOrder'))
        begin = source.index('        jb_http_observation record =')
        end = source.index('        char line[2048];',begin)
        early = source[:begin]+'''        atomic_store_explicit(&log->read, read + 1, memory_order_release);
        jb_http_observation record = log->records[read % JB_SERVE_LOG_RECORDS];
'''+source[end:]
        mutations.append(('early-reclaim',early,'LoggerFIFO'))
        mutations.append(('full',source.replace('(unsigned)(written - read) == JB_SERVE_LOG_RECORDS',
                         '(unsigned)(written - read) > JB_SERVE_LOG_RECORDS'),'LoggerAdmission'))
        mutations.append(('wide-distance',source.replace('(unsigned)(written - read)',
                         '((uint64_t)written - (uint64_t)read)'),'LoggerAdmission'))
        with tempfile.TemporaryDirectory(prefix='jb-logger-mutants-') as folder:
            folder = Path(folder)
            for name,text,failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                core = folder/(name+'.c')
                core.write_text(text.replace('#include "serve_log.h"',
                    '#include "'+str(ROOT/'apps/serve/serve_log.h')+'"'))
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../apps/serve/serve_log.c',str(core)).replace(
                    '../apps/serve/serve_log.h',str(ROOT/'apps/serve/serve_log.h')))
                binary = folder/name
                command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread',
                                   '-I'+str(ROOT/'include')]
                result = proof.run(command+[test,HTTP,SERVING,'-lm','-o',binary])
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
    parser.add_argument('--http',type=Path,default=HTTP)
    parser.add_argument('--serving',type=Path,default=SERVING)
    args = parser.parse_args()
    CC, FLAGS = shlex.split(args.cc), shlex.split(args.flags)
    HTTP, SERVING = args.http.resolve(), args.serving.resolve()
    unittest.main(argv=['formal_logger'])
