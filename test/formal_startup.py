#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 test/formal_startup.py; shared-component candidate.
# Adapted: five provider stages (failure domain 0..8, stop domain 0..6); the
# module-disposition test becomes a direct-link CLI test (rejected table,
# failed boot, SIGTERM teardown ownership) over the real main and Keel.
"""Independent startup oracle and executed composition-root C mutations."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('startup_proof', ROOT / 'tools/formal/startup.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, SERVING, BUILD = ['cc'], [], ROOT/'.build/serving', ROOT/'.build/formal'
# main's serving.event_bytes is refused by the core's limit; see test/formal_startup.c.
SEAM = {'JB_FORMAL_STARTUP_EVENT_BYTES': '65536'}


def decisions(data):
    if [(r[0],r[1]) for r in data['rows']] != [(f,s) for f in range(9) for s in range(7)]:
        raise ValueError('StartupCoverage')
    for failure, stop, calls, ready, closes, error in data['rows']:
        if calls != (2**failure-1 if 1 <= failure <= 5 else 31):
            raise ValueError('StageChain')
        if ready != int(stop == 0 and failure in (0,7,8)):
            raise ValueError('ReadinessGate')
        wanted = 0 if 1 <= failure <= 5 or failure == 6 and stop == 0 else 1 if failure == 7 else 12
        if closes != wanted:
            raise ValueError('CloseOrdering')
        if error != int(failure != 0 and not (failure == 6 and stop != 0)):
            raise ValueError('FailureDisposition')


def cli(binary, folder, extra):
    """Run the real main; after it reports its port, deliver SIGTERM."""
    env = {k:v for k,v in os.environ.items() if not k.startswith('JB_')}
    env.update(extra)
    process = subprocess.Popen([str(binary),'--cli',str(folder),'0'], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=env)
    timer = threading.Timer(60, process.kill)  # a hang is never a disposition
    timer.start()
    try:
        port = process.stdout.readline().startswith('{"port":')
        if port:
            process.send_signal(signal.SIGTERM)
        _, err = process.communicate()
    finally:
        timer.cancel()
    if process.returncode < 0:
        raise RuntimeError('CLI killed or crashed: '+str(process.returncode)+'\n'+err)
    return process.returncode, port, err


def cli_cases(binary, folder):
    cases = {'rejected_api': {'JB_FORMAL_STARTUP_PROVIDER':'rejected'},
             'failed_load': {'JB_FORMAL_STARTUP_FAILURE':'4'},
             'clean': SEAM,
             'session_close': dict(SEAM, JB_FORMAL_STARTUP_FAILURE='7'),
             'model_close': dict(SEAM, JB_FORMAL_STARTUP_FAILURE='8')}
    return {name: cli(binary, folder, extra) for name, extra in cases.items()}


def cli_decisions(results):
    if results['rejected_api'][:2] != (1, False):
        raise ValueError('ProviderEntry')
    code, port, err = results['failed_load']
    if (code, port) != (1, False) or 'Provider startup failed' not in err:
        raise ValueError('BootFailure')
    if results['clean'][:2] != (0, True):
        raise ValueError('CleanTeardown')
    for name in ('session_close','model_close'):
        if results[name][:2] != (1, True):
            raise ValueError('TeardownOwnership')


def build(folder, name, source):
    """Compile the driver around a (possibly mutated) serve.c."""
    app = folder/(name+'.c')
    app.write_text(source, encoding='utf-8')
    driver = (ROOT/'test/formal_startup.c').read_text(encoding='utf-8')
    test = folder/('driver-'+name+'.c')
    test.write_text(driver.replace('../apps/serve/serve.c', app.as_posix()), encoding='utf-8')
    binary = folder/name
    command = CC+FLAGS+['-std=c11','-O1','-Wall','-Wextra','-Werror','-pthread']
    command += ['-I'+str(ROOT/p) for p in ['include','test','vendor/yyjson','apps/serve','src/serving/http']]
    command += [test, ROOT/'apps/serve/serve_options.c', ROOT/'apps/serve/serve_log.c',
                ROOT/'apps/serve/serve_device.c']
    command += [SERVING/x for x in ('openjev.o','yyjson.o','libjb-transport-keel.a','libkeel.a')]
    libraries = ['-ldl'] if sys.platform.startswith('linux') else []  # serve_device.c's dlopen
    result = proof.run(command+libraries+['-lm','-o',binary])
    proof.require(result)  # compilation failure is never accepted as mutation detection
    return binary


class Startup(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/startup'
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
                path = root/'apps/serve/serve.c'
                path.write_bytes(path.read_bytes()+b'\n/* changed boundary */\n')
                with self.assertRaisesRegex(ValueError, 'Review startup source/model mapping'):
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

    def test_stop_after_handoff(self):
        result = proof.run([BUILD/'startup','--late-stop'])
        proof.require(result)
        failure, stop, calls, ready, closes, error = json.loads(result.stdout)
        self.assertEqual((failure,stop,calls,closes,error),(0,7,63,12,0))
        self.assertIn(ready,(0,1))  # may already have unbound when controller observes it

    def test_real_cli_dispositions(self):
        with tempfile.TemporaryDirectory(prefix='jb-startup-cli-') as folder:
            results = cli_cases(BUILD/'startup', folder)
            for name in ('rejected_api','failed_load'):
                self.assertNotIn('"port"', results[name][2])
            cli_decisions(results)

    # The real main over Keel reaches listening (the 1 MiB event buffer it asks
    # for once failed core creation; found by this scope).
    def test_unmodified_main_reaches_listening(self):
        with tempfile.TemporaryDirectory(prefix='jb-startup-cli-') as folder:
            self.assertEqual(cli(BUILD/'startup', folder, {})[:2], (0, True))

    def test_compiled_mutations(self):
        source = (ROOT/'apps/serve/serve.c').read_text()
        mutations = [
            ('correct', source, None),
            ('lost_stage_error', source.replace('if (!status)\n        status = a->session_create',
                                                'if (true)\n        status = a->session_create'), 'StageChain'),
            ('skip_bind', source.replace('if (!status && !stop)\n        status =',
                                         'if (false && !status && !stop)\n        status ='), 'ReadinessGate'),
            # Binding after a stop: readiness is racy (the worker unbinds at once),
            # the failed bind after a stop is not (row 6, s>0).
            ('ignore_stop', source.replace('bool stop = h->stop;', 'bool stop = false;'),
             'ReadinessGate|CloseOrdering'),
            ('close_after_error', source.replace('if (!status && model && a->model_close(&model, &error))',
                                                 'if (model && a->model_close(&model, &error))'), 'CloseOrdering')]
        with tempfile.TemporaryDirectory(prefix='jb-startup-mutants-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(text,source)
                binary = build(folder, name, text)
                result = proof.run([binary,'--export'])
                proof.require(result)  # compilation, hang, or crash never count as rejection
                data = json.loads(result.stdout)
                if name == 'close_after_error':
                    self.assertTrue(all(r[4] == 12 for r in data['rows'] if r[0] == 7))
                if failure:
                    with self.assertRaisesRegex(ValueError,failure):
                        decisions(data)
                else:
                    decisions(data)

    def test_compiled_cli_mutation(self):
        source = (ROOT/'apps/serve/serve.c').read_text()
        text = source.replace('if (host.status || jb_http_destroy(&host.http) != JB_SERVING_OK) {',
                              'if (jb_http_destroy(&host.http) != JB_SERVING_OK) {')
        self.assertNotEqual(text, source)
        with tempfile.TemporaryDirectory(prefix='jb-startup-cli-mutant-') as folder:
            folder = Path(folder)
            binary = build(folder, 'release_after_failure', text)
            with self.assertRaisesRegex(ValueError, 'TeardownOwnership'):
                cli_decisions(cli_cases(binary, folder))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc',default='cc')
    parser.add_argument('--flags',default='')
    parser.add_argument('--serving',type=Path,default=SERVING)
    parser.add_argument('--build',type=Path,default=BUILD)
    args = parser.parse_args()
    CC, FLAGS = shlex.split(args.cc), shlex.split(args.flags)
    SERVING, BUILD = args.serving.resolve(), args.build.resolve()
    unittest.main(argv=['formal_startup'])
