#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""The idle-GPU guard (tools/gpu_guard.py) against a fake nvidia-smi on PATH:
the preflight's refusals, the run-time re-check that allows only the tool's
own processes, the command line, and qualify_http --device cuda over the CPU
fake host (refused before any server starts; ended when a foreign process
appears). No GPU.

    test/gpu_guard.py [FAKE_HOST]"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import gpu_guard  # noqa: E402

HOST = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
UUID = 'GPU-0123abcd-4567-89ab-cdef-0123456789ab'
OTHER = 'GPU-ffffffff-4567-89ab-cdef-0123456789ab'

# The fake answers from JB_FAKE_SMI (a JSON file): the card row and the
# compute-apps lines, as nvidia-smi prints them with noheader,nounits. From
# its `after`-th compute-apps query on, it adds the `later` lines.
FAKE = '''#!/usr/bin/env python3
import json, os, sys
path = os.environ['JB_FAKE_SMI']
state = json.load(open(path))
if state.get('fail'):
    sys.exit(9)
if any(a.startswith('--query-compute-apps') for a in sys.argv):
    state['calls'] = state.get('calls', 0) + 1
    json.dump(state, open(path, 'w'))
    later = state['later'] if state.get('after') and state['calls'] >= state['after'] else []
    print('\\n'.join(state['apps'] + later))
else:
    print(state['gpu'])
'''


def gpu_row(uuid=UUID, used='3', util='0'):
    return f'{uuid}, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {used}, 97887, {util}, 620.70.10'


class Guard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        tool = root / 'nvidia-smi'
        tool.write_text(FAKE)
        tool.chmod(0o755)
        self.state = root / 'state.json'
        self.saved = {k: os.environ.get(k) for k in ('PATH', 'JB_FAKE_SMI')}
        os.environ['PATH'] = f'{root}{os.pathsep}{os.environ.get("PATH", "")}'
        os.environ['JB_FAKE_SMI'] = str(self.state)
        self.card()

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def card(self, gpu=None, apps=(), fail=False, after=0, later=()):
        self.state.write_text(json.dumps(dict(gpu=gpu or gpu_row(), apps=list(apps), fail=fail,
                                              after=after, later=list(later))))

    def qualify(self, *extra):
        report = Path(self.tmp.name) / f'q{len(list(Path(self.tmp.name).glob("q*.json")))}.json'
        r = subprocess.run([sys.executable, str(ROOT / 'tools/qualify_http.py'), '--dry-run',
                            '--server', str(HOST), '--device', 'cuda', '--gpu', UUID,
                            '--report', str(report), *extra],
                           capture_output=True, text=True, env=os.environ, timeout=600)
        return r, json.loads(report.read_text())

    def test_qualify_http_on_an_idle_card(self):
        if not HOST:
            self.skipTest('pass the fake host')
        r, report = self.qualify()
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertTrue(report['passed'])
        self.assertEqual(report['device'], 'cuda')
        self.assertEqual(report['gpu']['preflight']['uuid'], UUID)
        self.assertGreater(report['gpu']['rechecks'], 10)

    def test_qualify_http_refuses_a_busy_card(self):
        if not HOST:
            self.skipTest('pass the fake host')
        self.card(apps=[f'{UUID}, 4242, vllm, 89000'])
        r, report = self.qualify()
        self.assertEqual(r.returncode, 1)
        self.assertFalse(report['passed'])
        self.assertEqual(report['server_loads'], 0)
        self.assertEqual(report['failed'], ['gpu_preflight'])
        self.assertIn('compute process', report['actions'][-1]['error'])

    def tool(self, script, *extra):
        report = Path(self.tmp.name) / f'{script}.json'
        r = subprocess.run([sys.executable, str(ROOT / 'tools' / script), '--dry-run',
                            '--server', str(HOST), '--device', 'cuda', '--gpu', UUID,
                            '--report', str(report), *extra],
                           capture_output=True, text=True, env=os.environ, timeout=600)
        return r, json.loads(report.read_text())

    def test_soak_and_sweep_on_an_idle_card(self):
        if not HOST:
            self.skipTest('pass the fake host')
        r, soak = self.tool('soak_serving.py', '--hours', '0.0025')
        self.assertEqual(r.returncode, 0, json.dumps(dict(
            gates=soak.get('gates'), failure=soak.get('failure'),
            failures=soak.get('failures', [])[:5]))[:3000])
        self.assertEqual((soak['device'], soak['gpu']['preflight']['uuid']), ('cuda', UUID))
        self.assertTrue(all('gpu_memory_mib' in x for x in soak['samples']))
        r, sweep = self.tool('benchmark_serving.py', '--sweep')
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertEqual(len(sweep['gpu']['preflights']), len(sweep['shapes']))
        self.assertEqual(sweep['gpu']['rechecks'], len(sweep['points']))

    def test_soak_and_sweep_refuse_a_busy_card(self):
        if not HOST:
            self.skipTest('pass the fake host')
        self.card(apps=[f'{UUID}, 4242, vllm, 89000'])
        for script, extra in [('soak_serving.py', ['--hours', '0.0025']),
                              ('benchmark_serving.py', ['--sweep'])]:
            with self.subTest(script=script):
                r, report = self.tool(script, *extra)
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse(report['passed'])
                self.assertIn('compute process', report['failure'])
                self.assertFalse(report.get('points') or report.get('samples'))

    def test_qualify_http_ends_when_a_foreign_process_appears(self):
        if not HOST:
            self.skipTest('pass the fake host')
        self.card(after=4, later=[f'{UUID}, 4242, vllm, 89000'])
        r, report = self.qualify()
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(report['passed'])
        self.assertIn('foreign compute process', report['failure'])

    def test_idle_card_passes(self):
        s = gpu_guard.preflight(UUID)
        self.assertEqual((s['uuid'], s['memory_used_mib'], s['utilization_percent'], s['processes'],
                          s['driver']), (UUID, 3, 0, [], '620.70.10'))

    def test_preflight_refusals(self):
        vllm = f'{UUID}, 4242, /usr/bin/python3, 89000'
        for gpu, apps, fail, reason in [
                (gpu_row(), [vllm], False, 'compute process'),
                (gpu_row(util='7'), [], False, '7% busy'),
                (gpu_row(used='900'), [], False, '900 MiB'),
                (gpu_row(used='[N/A]'), [], False, 'not measurable'),
                (gpu_row(uuid=OTHER), [], False, 'identity'),
                (gpu_row(), [f'{UUID}, x, y, 1'], False, 'not observable'),
                (gpu_row(), [], True, 'nvidia-smi failed')]:
            with self.subTest(reason=reason):
                self.card(gpu, apps, fail)
                with self.assertRaisesRegex(gpu_guard.Refused, reason):
                    gpu_guard.preflight(UUID)
        self.card(gpu_row(used='900'))
        self.assertEqual(gpu_guard.preflight(UUID, max_memory_mib=1024)['memory_used_mib'], 900)

    def test_other_cards_do_not_count(self):
        """vLLM on the other card leaves the approved one idle."""
        self.card(apps=[f'{OTHER}, 4242, /usr/bin/python3, 89000'])
        self.assertEqual(gpu_guard.preflight(UUID)['processes'], [])

    def test_recheck_allows_only_owned_processes(self):
        self.card(gpu_row(used='20000', util='95'), [f'{UUID}, 100, jb-serve, 19000'])
        self.assertEqual(len(gpu_guard.recheck(UUID, {100})['processes']), 1)
        self.card(gpu_row(used='40000', util='95'),
                  [f'{UUID}, 100, jb-serve, 19000', f'{UUID}, 4242, vllm, 20000'])
        with self.assertRaisesRegex(gpu_guard.Refused, r'foreign compute process.*vllm \(4242\)'):
            gpu_guard.recheck(UUID, {100})

    def test_uuid_is_required(self):
        for uuid in ('0', 'GPU-0123', UUID.upper(), ''):
            with self.subTest(uuid=uuid), self.assertRaisesRegex(gpu_guard.Refused, 'UUID'):
                gpu_guard.preflight(uuid)

    def test_command_line(self):
        r = subprocess.run([sys.executable, str(ROOT / 'tools/gpu_guard.py'), '--gpu', UUID],
                           capture_output=True, text=True, env=os.environ)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)['passed'])
        self.card(gpu_row(util='50'))
        r = subprocess.run([sys.executable, str(ROOT / 'tools/gpu_guard.py'), '--gpu', UUID],
                           capture_output=True, text=True, env=os.environ)
        self.assertEqual(r.returncode, 1)
        self.assertIn('50% busy', json.loads(r.stdout)['refused'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
