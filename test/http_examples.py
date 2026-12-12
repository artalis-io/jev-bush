#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Run examples/http against the CPU provider double, so they cannot drift from
the API: curl.sh (skipped without curl), client.py including its retry of a 529
and its refusal to retry 4xx, and openai_decisions.py (its skip path without
the `openai` package). Set JB_EXAMPLES_OPENAI_PYTHON to an interpreter that has
`openai` to run the SDK path too. No model.

    test/http_examples.py .build/serving/serving-http-host
"""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples/http'
PROGRAM = str(Path(sys.argv.pop(1)).resolve())
KEY = 'example-key-0123456789'


class Host:
    """The fake host on a kernel-assigned loopback port (it prints the port)."""

    def __init__(self, **environment):
        env = {k: v for k, v in os.environ.items() if not k.startswith('JB_HTTP_TEST_')}
        env.update(JB_HTTP_TEST_KEY=KEY, **environment)
        self.process = subprocess.Popen([PROGRAM], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env=env)
        if not select.select([self.process.stdout], [], [], 10)[0]:
            self.process.kill()
            raise RuntimeError('No listen event')
        self.port = int(self.process.stdout.readline())
        self.url = f'http://127.0.0.1:{self.port}'

    def post(self, path, value):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        c.request('POST', path, json.dumps(value),
                  {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
        r = c.getresponse()
        result = r.status, r.read()
        c.close()
        return result

    def metrics(self):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        c.request('GET', '/metrics', headers={'Authorization': 'Bearer ' + KEY})
        body = c.getresponse().read().decode()
        c.close()
        return {line.rsplit(' ', 1)[0]: float(line.rsplit(' ', 1)[1])
                for line in body.splitlines() if line and not line.startswith('#')}

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            self.process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise AssertionError('fake host did not stop')
        assert self.process.returncode == 0


class Examples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix='jb-http-examples-')
        cls.key_file = Path(cls.scratch.name) / 'api.key'
        descriptor = os.open(cls.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w') as f:
            f.write(KEY + '\n')
        cls.wrong_key = Path(cls.scratch.name) / 'wrong.key'
        cls.wrong_key.write_text('not-the-key\n')

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.hosts = []

    def tearDown(self):
        for host in self.hosts:
            host.stop()

    def host(self, **environment):
        host = Host(**environment)
        self.hosts.append(host)
        return host

    def run_example(self, *command, timeout=60, python=sys.executable):
        if str(command[0]).endswith('.py'):
            command = (python, '-B', *command)
        env = {k: v for k, v in os.environ.items() if k not in ('JB_BASE_URL', 'JB_API_KEY_FILE')}
        return subprocess.run([str(c) for c in command], capture_output=True, text=True,
                              timeout=timeout, env=env)

    def client(self, host, request, *options, key=None, **kwargs):
        return self.run_example(EXAMPLES / 'client.py', '--base-url', host.url, '--key-file',
                                key or self.key_file, *options, request, **kwargs)

    def test_requests_follow_the_library_example(self):
        library = json.loads((ROOT / 'examples/request.json').read_text())
        systemone = json.loads((EXAMPLES / 'systemone.json').read_text())
        self.assertEqual(systemone, dict(library, model='jev-latest'))
        decisions = json.loads((EXAMPLES / 'decisions.json').read_text())
        self.assertEqual(decisions['input'], library['state'])
        self.assertEqual([q['name'] for q in decisions['questions']], list(library['questions']))

    def test_curl(self):
        if not shutil.which('curl'):
            self.skipTest('curl not installed')
        host = self.host()
        r = self.run_example(EXAMPLES / 'curl.sh', host.url, self.key_file)
        self.assertEqual(r.returncode, 0, r.stderr)
        bodies = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
        self.assertEqual(bodies[0], {'status': 'ready'})
        self.assertEqual(sorted(bodies[1]['answers']), ['is_billing', 'route', 'urgency'])
        self.assertEqual([a['name'] for a in bodies[2]['answers']],
                         ['is_billing', 'route', 'urgency'])
        r = self.run_example(EXAMPLES / 'curl.sh', host.url, self.wrong_key)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('authentication_error', r.stdout)
        r = self.run_example(EXAMPLES / 'curl.sh', host.url)
        self.assertEqual(r.returncode, 2)

    def test_client_routes(self):
        host = self.host()
        for route, request in [('systemone', 'systemone.json'), ('decisions', 'decisions.json')]:
            with self.subTest(route=route):
                r = self.client(host, EXAMPLES / request, '--route', route)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn('answered after 1 attempt(s)', r.stderr)
                self.assertEqual(json.loads(r.stdout)['model'], 'diffusiongemma-26b')

    def test_client_retries_overload(self):
        """A full server answers 529 with Retry-After: 1; the client waits and succeeds."""
        host = self.host(JB_HTTP_TEST_RETAINED='1', JB_HTTP_TEST_QUEUED='1')
        slow = dict(json.loads((EXAMPLES / 'systemone.json').read_text()), state='__slow__')
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            running = pool.submit(host.post, '/v1/systemone', slow)
            time.sleep(.15)  # the slow decision holds the only retained slot for 0.4 s
            started = time.monotonic()
            r = self.client(host, EXAMPLES / 'systemone.json', '--budget', '30')
            elapsed = time.monotonic() - started
            self.assertEqual(running.result()[0], 200)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('attempt 1: 529', r.stderr)
        # Usually 2 attempts; a slow runner can still hold the slot at the first
        # retry, so any count above one is fine as long as each 529 waited.
        found = re.search(r'answered after (\d+) attempt\(s\)', r.stderr)
        self.assertIsNotNone(found, r.stderr)
        attempts = int(found.group(1))
        self.assertGreaterEqual(attempts, 2, r.stderr)
        self.assertGreaterEqual(elapsed, attempts - 1.0, 'Retry-After: 1 was not honoured')
        m = host.metrics()
        self.assertEqual(m['jb_http_errors_total{status="529"}'], attempts - 1)
        self.assertEqual(m['jb_serving_jobs_total{outcome="ok"}'], 2)

    def test_client_does_not_retry_client_errors(self):
        host = self.host()
        invalid = Path(self.scratch.name) / 'invalid.json'
        invalid.write_text(json.dumps({'model': 'jev-latest', 'questions': {}}))
        for request, key, status in [(invalid, None, '422'),
                                     (EXAMPLES / 'systemone.json', self.wrong_key, '401')]:
            with self.subTest(status=status):
                before = host.metrics()['jb_http_decision_requests_total']
                r = self.client(host, request, key=key)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(f'failed: HTTP {status} after 1 attempt(s)', r.stderr)
                self.assertEqual(host.metrics()['jb_http_decision_requests_total'], before + 1)

    def test_client_retries_503_then_gives_up_within_its_budget(self):
        """A draining server answers 503 with Retry-After: 2; once it is gone,
        connections are refused. The client retries both until its budget."""
        host = self.host()
        slow = dict(json.loads((EXAMPLES / 'systemone.json').read_text()), state='__slow_unwind__')
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            running = pool.submit(host.post, '/v1/systemone', slow)
            deadline = time.monotonic() + 5
            while host.metrics().get('jb_serving_active_jobs') != 1:
                self.assertLess(time.monotonic(), deadline, 'slow decision never ran')
                time.sleep(.01)
            host.process.send_signal(signal.SIGTERM)  # drains for up to 3 s
            started = time.monotonic()
            r = self.client(host, EXAMPLES / 'systemone.json', '--budget', '6')
            elapsed = time.monotonic() - started
            self.assertEqual(running.result()[0], 503)  # cancelled at the drain limit
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn('attempt 1: 503; retrying in 2.00 s', r.stderr)
        self.assertIn('connection failed', r.stderr)
        # Whether the last refused connection or the budget ends the run is
        # timing: a slow host can have too little budget left for one more try.
        self.assertRegex(r.stderr, r'failed: (connection failed|time budget exhausted) '
                                   r'after \d+ attempt\(s\)')
        self.assertLess(elapsed, 6 + 2)

    def test_openai_sdk(self):
        host = self.host()
        python = os.environ.get('JB_EXAMPLES_OPENAI_PYTHON', sys.executable)
        r = self.run_example(EXAMPLES / 'openai_decisions.py', '--base-url', host.url,
                             '--key-file', self.key_file, python=python)
        self.assertEqual(r.returncode, 0, r.stderr)
        if r.stdout.strip() == 'skipped: openai not installed':
            self.assertNotIn('JB_EXAMPLES_OPENAI_PYTHON', os.environ, 'that Python lacks openai')
            return
        self.assertEqual([a['name'] for a in json.loads(r.stdout)['answers']],
                         ['is_billing', 'route', 'urgency'])
        r = self.run_example(EXAMPLES / 'openai_decisions.py', '--base-url', host.url,
                             '--key-file', self.wrong_key, '--max-retries', '0', python=python)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn('AuthenticationError', r.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
