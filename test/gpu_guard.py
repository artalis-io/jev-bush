#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""The idle-GPU guard (tools/gpu_guard.py) against a fake nvidia-smi on PATH:
the preflight's refusals, the run-time re-check that allows only the tool's
own processes, the kernel log's Xid errors (a fake journalctl), the command
line, and qualify_http, the soak and the sweep with --device cuda over the CPU
fake host (refused before any server starts; ended when a foreign process
appears; the soak's GPU gates). Also the fast-math agreement measures of
qualify_http and tools/compare_answers.py. No GPU.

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
# its `after`-th compute-apps query on, it adds the `later` lines. As the real
# one does, it also lists the servers the calling tool started (its parent's
# serving-http-host children) on the card, so the tools must own them before
# they re-check.
FAKE = '''#!/usr/bin/env python3
import json, os, subprocess, sys
path = os.environ['JB_FAKE_SMI']
state = json.load(open(path))
if state.get('fail'):
    sys.exit(9)
if any(a.startswith('--query-compute-apps') for a in sys.argv):
    state['calls'] = state.get('calls', 0) + 1
    json.dump(state, open(path, 'w'))
    later = state['later'] if state.get('after') and state['calls'] >= state['after'] else []
    own = []
    for line in subprocess.run(['ps', '-A', '-o', 'pid=,ppid=,comm='], capture_output=True,
                               text=True).stdout.splitlines():
        pid, ppid, comm = (line.split(None, 2) + ['', '', ''])[:3]
        if ppid == str(os.getppid()) and os.path.basename(comm).startswith('serving-http-h'):
            own.append(f'{state["uuid"]}, {pid}, serving-http-host, 1200')
    if own:
        state['own_seen'] = state.get('own_seen', 0) + 1
        json.dump(state, open(path, 'w'))
    print('\\n'.join(state['apps'] + later + own))
elif any(a == '--query-gpu=pci.bus_id' for a in sys.argv):
    print(state.get('bus', '00000000:C1:00.0'))
elif isinstance(state['gpu'], list):  # successive readings; the last one stays
    print(state['gpu'][0])
    if len(state['gpu']) > 1:
        state['gpu'].pop(0)
        json.dump(state, open(path, 'w'))
else:
    print(state['gpu'])
'''

# journalctl -k: prints JB_FAKE_KERNEL's lines and records its arguments; exits
# 1 when the file holds FAIL.
JOURNAL = '''#!/usr/bin/env python3
import os, sys
path = os.environ['JB_FAKE_KERNEL']
open(path + '.args', 'w').write(' '.join(sys.argv[1:]))
text = open(path).read() if os.path.exists(path) else ''
if text.strip() == 'FAIL':
    sys.exit(1)
sys.stdout.write(text)
'''
XID = '2026-12-11T01:02:03+0100 rtx kernel: NVRM: Xid (PCI:0000:c1:00): 79, pid=1, GPU has fallen off the bus.'


def gpu_row(uuid=UUID, used='3', util='0'):
    return f'{uuid}, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {used}, 97887, {util}, 620.70.10'


class Guard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        tool = root / 'nvidia-smi'
        tool.write_text(FAKE)
        tool.chmod(0o755)
        journal = root / 'journalctl'
        journal.write_text(JOURNAL)
        journal.chmod(0o755)
        self.state = root / 'state.json'
        self.kernel = root / 'kernel.log'
        self.saved = {k: os.environ.get(k) for k in ('PATH', 'JB_FAKE_SMI', 'JB_FAKE_KERNEL')}
        os.environ['PATH'] = f'{root}{os.pathsep}{os.environ.get("PATH", "")}'
        os.environ['JB_FAKE_SMI'] = str(self.state)
        os.environ['JB_FAKE_KERNEL'] = str(self.kernel)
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
                                              after=after, later=list(later), uuid=UUID)))

    def own_seen(self):
        """How many compute-apps answers listed the tool's own servers."""
        return json.loads(self.state.read_text()).get('own_seen', 0)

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
        self.assertGreater(self.own_seen(), 0, 'the fake never listed the server')

    def test_qualify_http_fast(self):
        """The fast server names its math mode; the agreement action needs a model."""
        if not HOST:
            self.skipTest('pass the fake host')
        r, report = self.qualify('--cuda-math', 'fast')
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertEqual(report['math'], 'fast')
        self.assertIn('fast_agreement', [s['name'] for s in report['skipped']])
        r = subprocess.run([sys.executable, str(ROOT / 'tools/qualify_http.py'), '--dry-run',
                            '--server', str(HOST), '--cuda-math', 'fast'],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('--cuda-math fast needs --device cuda', r.stderr)

    def test_xid_events(self):
        self.assertEqual(gpu_guard.xid_events(UUID, 1796940000), [])
        self.assertEqual(self.kernel.with_suffix('.log.args').read_text(),
                         '-k --no-pager -o short-iso --since @1796940000')
        other = XID.replace('c1:00', '01:00')
        self.kernel.write_text('\n'.join(['kernel: unrelated', other, XID, '']))
        self.assertEqual(gpu_guard.xid_events(UUID, 0), [XID])
        self.kernel.write_text('FAIL')
        with self.assertRaisesRegex(gpu_guard.Refused, 'kernel log is not observable'):
            gpu_guard.xid_events(UUID, 0)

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
        # The GPU gates are computed and recorded, not gating in a dry run.
        self.assertEqual((soak['gates']['gpu_memory_flat'], soak['gates']['no_gpu_xid']),
                         (None, None))
        self.assertIn('gpu_memory_passed', soak['resources'])
        self.assertEqual(soak['gpu']['xid'], [])
        self.assertTrue(self.kernel.with_suffix('.log.args').read_text().startswith(
            f'-k --no-pager -o short-iso --since @{int(soak["gpu"]["since"])}'))
        self.assertGreater(self.own_seen(), 0, 'the fake never listed the soak server')
        self.card()
        r, sweep = self.tool('benchmark_serving.py', '--sweep')
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertEqual(len(sweep['gpu']['preflights']), len(sweep['shapes']))
        self.assertEqual(sweep['gpu']['rechecks'], len(sweep['points']))
        self.assertGreater(self.own_seen(), 0, 'the fake never listed the sweep servers')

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

    def test_preflight_waits_for_the_reading_to_settle(self):
        """Just after the tool's own servers exit, utilization can still read 1%."""
        self.card([gpu_row(util='1'), gpu_row(util='1', used='900'), gpu_row()])
        with self.assertRaisesRegex(gpu_guard.Refused, '1% busy'):
            gpu_guard.preflight(UUID)
        self.assertEqual(gpu_guard.preflight(UUID, settle_seconds=10)['utilization_percent'], 0)
        self.card([gpu_row(util='1')])
        with self.assertRaisesRegex(gpu_guard.Refused, '1% busy'):
            gpu_guard.preflight(UUID, settle_seconds=1.5)
        self.card(gpu_row(util='1'), [f'{UUID}, 4242, vllm, 89000'])
        with self.assertRaisesRegex(gpu_guard.Refused, 'compute process'):
            gpu_guard.preflight(UUID, settle_seconds=60)  # at once, not after a minute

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


class FastAgreement(unittest.TestCase):
    """qualify_http's Agreement and tools/compare_answers.py's bounds."""

    @staticmethod
    def answer(choice, p, noul=0.7):
        return dict(answers={
            'a': dict(type='choice', choice=choice, probabilities=p, confidence=0.5),
            'b': dict(type='noul', noul=noul)}, usage=dict(input_tokens=9, output_tokens=0))

    def test_agreement(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        import qualify_http as qh
        strict = self.answer('x', {'x': 0.8, 'y': 0.2})
        a = qh.Agreement(0.75, 0.15)
        a.add('r1', strict, self.answer('x', {'x': 0.7, 'y': 0.3}, noul=0.65))
        a.add('r2', strict, self.answer('y', {'x': 0.4, 'y': 0.6}))
        r = a.result()
        self.assertEqual((r['decisions'], r['label_agreement']), (4, 0.75))
        self.assertAlmostEqual(r['max_abs_probability_difference'], 0.4)
        self.assertEqual(r['largest_difference_at'], 'r2 a')
        self.assertAlmostEqual(r['mean_total_variation'], (0.1 + 0.05 + 0.4 + 0) / 4)
        self.assertTrue(r['passed'])
        for got, reason in [
                (self.answer('x', {'x': 0.8, 'z': 0.2}), 'candidates differ'),
                (self.answer('x', {'x': 0.9, 'y': 0.3}), 'not a probability'),
                (dict(strict, usage=dict(input_tokens=8, output_tokens=0)), 'token usage'),
                (dict(strict, answers={'a': strict['answers']['a']}), 'decision keys')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                qh.Agreement(0.8, 0.15).add('r', strict, got)
        with self.assertRaisesRegex(ValueError, 'No decision'):
            qh.Agreement(0.8, 0.15).result()
        self.assertEqual(qh.device_labels({'jb_serving_device{kind="cuda",uuid="%s",math="fast"}'
                                           % UUID: 1.0}),
                         dict(kind='cuda', uuid=UUID, math='fast'))

    def test_compare_answers_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = lambda ps: '\n'.join(json.dumps(dict(id=str(i), answers={'a': dict(
                type='choice', choice=max(p, key=p.get), probabilities=p)})) for i, p in enumerate(ps))
            ref, fast = Path(tmp) / 'strict.jsonl', Path(tmp) / 'fast.jsonl'
            ref.write_text(rows([{'x': 0.8, 'y': 0.2}] * 4))
            fast.write_text(rows([{'x': 0.7, 'y': 0.3}] * 3 + [{'x': 0.4, 'y': 0.6}]))

            def compare(*bounds):
                return subprocess.run([sys.executable, str(ROOT / 'tools/compare_answers.py'),
                                       str(ref), str(fast), *bounds], capture_output=True, text=True)
            self.assertEqual(compare().returncode, 1)  # not identical
            r = compare('--min-label-agreement', '0.75', '--max-mean-total-variation', '0.2')
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertTrue(json.loads(r.stdout)['passed'])
            r = compare('--min-label-agreement', '0.8', '--max-mean-total-variation', '0.2')
            self.assertEqual(r.returncode, 1)
            self.assertEqual(compare('--min-label-agreement', '0.8').returncode, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
