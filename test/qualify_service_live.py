#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""tools/qualify_service_live.py's parts that need no host: CPU lists, systemd
durations, the restart verdict from a polled unit trace, and the receipt. The
checks themselves run on a Linux host with a user systemd manager
(docs/serving-qualification.md). No model, no systemd."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import qualify_service_live as live  # noqa: E402

TIMING = dict(WatchdogUSec=30.0, RestartUSec=5.0, TimeoutStopUSec=75.0)


def entry(t, sub, result='success', pid='100', restarts='0', code='exited', status='0'):
    return dict(t=t, MainPID=pid, NRestarts=restarts, ActiveState='active', SubState=sub,
                Result=result, ExecMainCode=code, ExecMainStatus=status)


class Helpers(unittest.TestCase):
    def test_cpus_and_durations(self):
        self.assertEqual(live.cpus('0-3,8'), {0, 1, 2, 3, 8})
        self.assertEqual(live.duration('1min 15s'), 75)
        self.assertEqual(live.duration('30s'), 30)
        self.assertAlmostEqual(live.duration('500ms'), .5)

    def trace(self, delay, result='exit-code', status='1', restarts='1', pid='200'):
        return [entry(0, 'running'),
                entry(1, 'auto-restart', result, '0', '0', '1', status),  # CLD_EXITED
                entry(1 + delay, 'start-pre', result, '0', restarts),
                entry(2 + delay, 'running', 'success', pid, restarts)]

    def test_restart_facts(self):
        before = dict(NRestarts='0', MainPID='100')
        facts = live.restart_facts(self.trace(5.1), before, '999999999', TIMING)
        self.assertTrue(facts['restarted'], facts)
        self.assertEqual(facts['old_exit'], dict(code='exited', status='1', result='exit-code'))
        self.assertAlmostEqual(facts['restart_delay_seconds'], 5.1)
        for trace, why in [(self.trace(2), 'restarted before RestartSec'),
                           (self.trace(5.1, restarts='0'), 'NRestarts did not move'),
                           (self.trace(5.1, pid='999999999'), 'the same process')]:
            with self.subTest(why=why):
                self.assertFalse(live.restart_facts(trace, before, '999999999', TIMING)
                                 ['restarted'])

    def test_markdown(self):
        report = dict(date='2026-12-12', passed=False, failure='RuntimeError: x',
                      model=dict(directory='/m'), proxy=None, cleanup_removed=True, results={
                          'unusable': dict(passed=True, poison_status=503, restart_sec=5.0,
                                           old_exit=dict(code='exited', status='1'),
                                           restart_delay_seconds=5.2, nrestarts=(0, 1),
                                           decision_after=200)})
        text = live.markdown(report)
        self.assertIn('**Result: FAILED** — RuntimeError: x.', text)
        self.assertIn('| Unusable-session exit | pass | poison HTTP 503;', text)


if __name__ == '__main__':
    unittest.main(verbosity=2)
