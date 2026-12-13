#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Adapted from inkleberry 23eecb5 test/serving_http.py (host lifecycle and helpers).
"""OpenJev compatibility over real HTTP/1.1 sockets: the Keel adapter, the
lifecycle core and the CPU provider double. Every recorded OpenJev case in
test/fixtures/openjev/fixtures.json is replayed and compared; documented
divergences are listed in DIVERGENT and tested on their own below. No model."""
import concurrent.futures
import http.client
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = str(Path(sys.argv.pop(1)).resolve())
FIXTURES = json.loads((ROOT / 'test/fixtures/openjev/fixtures.json').read_text())
EXAMPLE = next(c for c in FIXTURES['cases'] if c['name'] == 'systemone_example')['request']['json']

# Cases whose OpenJev behaviour depends on its own engine or web stack. Each is
# covered by a dedicated test with the same status, error type and headers.
DIVERGENT = {
    'systemone_overloaded': 'queue saturation (test_overload)',
    'decisions_overloaded': 'queue saturation (test_overload)',
    'systemone_unavailable': 'a failed engine (test_engine_failure)',
    'systemone_body_too_large': 'the transport enforces the body limit (test_body_limit)',
    'not_found': 'the transport answers unrouted paths (test_unrouted)',
}
IDENTITY = {'x-request-id', 'x-typesafe-request-id', 'server-timing', 'retry-after'}


def same(a, b, path='$'):
    """Structural JSON equality; floats to 1e-12 relative."""
    if isinstance(a, bool) or isinstance(b, bool):
        assert a is b, f'{path}: {a!r} != {b!r}'
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15), f'{path}: {a!r} != {b!r}'
    elif isinstance(a, dict) and isinstance(b, dict):
        assert list(a) == list(b) or set(a) == set(b), f'{path}: keys {sorted(a)} != {sorted(b)}'
        for k in a:
            same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f'{path}: length {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{i}]')
    else:
        assert a == b, f'{path}: {a!r} != {b!r}'


def event_backend(metrics):
    """The Keel event backend a host reports in jb_serving_build_info."""
    for key in metrics:
        if key.startswith('jb_serving_build_info{'):
            return key.split('event_backend="', 1)[1].split('"', 1)[0]
    raise AssertionError('no jb_serving_build_info metric')


class Host:
    def __init__(self, **environment):
        env = {k: v for k, v in os.environ.items() if not k.startswith('JB_HTTP_TEST_')}
        env.update(environment)
        self.process = subprocess.Popen([PROGRAM], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env=env)
        if not select.select([self.process.stdout], [], [], 10)[0]:
            raise RuntimeError('No listen event')
        line = self.process.stdout.readline()
        if not line.strip().isdigit():
            raise RuntimeError('Bad listen line: ' + line)
        self.port = int(line)

    def request(self, method='GET', path='/health', body=None, headers=None, timeout=10):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        connection.request(method, path, body, dict(headers or {}))
        response = connection.getresponse()
        result = response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        connection.close()
        return result

    def post(self, path, value, headers=None, content_type='application/json'):
        body = json.dumps(value).encode() if not isinstance(value, (bytes, str)) else value
        merged = {'Content-Type': content_type} if content_type else {}
        merged.update(headers or {})
        status, headers, data = self.request('POST', path, body, merged)
        return status, headers, json.loads(data) if data else None

    def metrics(self, headers=None):
        status, _, body = self.request(path='/metrics', headers=headers)
        assert status == 200, body
        return {line.rsplit(' ', 1)[0]: float(line.rsplit(' ', 1)[1])
                for line in body.decode().splitlines() if line and not line.startswith('#')}

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            out, err = self.process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            out, err = self.process.communicate()
            raise AssertionError('HTTP shutdown did not finish: ' + err[-2000:])
        assert self.process.returncode == 0, err[-4000:]
        lines = [json.loads(line) for line in out.splitlines() if line.startswith('{')]
        return lines[-1]


def environment(settings):
    env = {}
    if 'api_key' in settings:
        env['JB_HTTP_TEST_KEY'] = settings['api_key']
    if 'max_questions' in settings:
        env['JB_HTTP_TEST_MAX_QUESTIONS'] = str(settings['max_questions'])
    unknown = set(settings) - {'api_key', 'max_questions', 'max_body_bytes'}
    assert not unknown, unknown
    return env


class Fixtures(unittest.TestCase):
    """Every recorded OpenJev exchange, compared response by response."""

    def compare(self, case, status, headers, data):
        expected = case['response']
        self.assertEqual(status, expected['status'], data)
        self.assertTrue(headers.get('content-type', '').startswith('application/json'))
        names = set(expected['header_names']) & IDENTITY
        self.assertEqual(set(headers) & IDENTITY, names)
        if 'retry-after' in expected['headers']:
            self.assertEqual(headers['retry-after'], expected['headers']['retry-after'])
        if 'x-request-id' in headers:
            self.assertEqual(headers['x-request-id'], headers['x-typesafe-request-id'])
        body = json.loads(data)
        want = expected['json']
        detail = want.get('detail') if isinstance(want, dict) else None
        if isinstance(detail, list):
            # FastAPI's list: the same errors at the same places with the same
            # messages. A JSON syntax error's position and text are the parser's.
            self.assertIsInstance(body.get('detail'), list, body)
            self.assertEqual(len(body['detail']), len(detail), body)
            for got, err in zip(body['detail'], detail):
                self.assertEqual(got['type'], err['type'], body)
                if err['type'] == 'json_invalid':
                    self.assertEqual(got['loc'][0], 'body')
                    continue
                self.assertEqual(got['loc'], err['loc'], body)
                self.assertEqual(got['msg'], err['msg'], body)
                same(got.get('input'), err.get('input'))
                if 'ctx' in err:
                    same(got.get('ctx'), err['ctx'])
            return
        if case['request']['path'] == '/v1/models' and status == 200:
            # The listing is OpenJev's; each model's description is the server's own.
            for got, model in zip(body['models'], want['models']):
                model['description'] = got['description'] if model['name'] != 'openjev-latest' \
                    else model['description']
        same(body, want)

    def test_recorded_cases(self):
        groups = {}
        for case in FIXTURES['cases']:
            if case['name'] in DIVERGENT:
                continue
            key = json.dumps(case.get('settings', {}), sort_keys=True)
            groups.setdefault(key, []).append(case)
        replayed = 0
        for key, cases in groups.items():
            host = Host(**environment(json.loads(key)))
            try:
                for case in cases:
                    with self.subTest(case=case['name']):
                        request = case['request']
                        body = None
                        if 'json' in request:
                            body = json.dumps(request['json']).encode()
                        elif 'raw' in request:
                            body = request['raw'].encode()
                        status, headers, data = host.request(request['method'], request['path'],
                                                             body, request.get('headers'))
                        self.compare(case, status, headers, data)
                        replayed += 1
            finally:
                summary = host.stop()
            self.assertEqual(summary['admitted'], summary['finished'])
        self.assertEqual(replayed, len(FIXTURES['cases']) - len(DIVERGENT))


class Behaviour(unittest.TestCase):
    def setUp(self):
        self.hosts = []

    def tearDown(self):
        for host in self.hosts:
            if host.process.poll() is None:
                host.stop()

    def host(self, **environment):
        host = Host(**environment)
        self.hosts.append(host)
        return host

    def systemone(self, state=EXAMPLE['state'], **options):
        return dict(EXAMPLE, state=state, **options)

    def test_overload(self):
        host = self.host(JB_HTTP_TEST_RETAINED='2', JB_HTTP_TEST_QUEUED='1')
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            slow = [pool.submit(host.post, '/v1/systemone', self.systemone('__slow__'))
                    for _ in range(2)]
            time.sleep(.15)
            for path, body in [('/v1/systemone', self.systemone()),
                               ('/v1/decisions', {'model': 'jev-latest', 'input': 'x',
                                                  'questions': [{'type': 'predicate'}]})]:
                status, headers, data = host.post(path, body)
                self.assertEqual(status, 529, data)
                self.assertEqual(headers['retry-after'], '1')
                if path == '/v1/systemone':
                    self.assertEqual(data['detail']['error_type'], 'overloaded_error')
                else:
                    self.assertEqual((data['error']['type'], data['error']['code']),
                                     ('server_error', 'overloaded_error'))
            self.assertEqual([f.result()[0] for f in slow], [200, 200])
        summary = host.stop()
        self.assertEqual(summary['completed'], 2)

    def exited(self, host):
        """The host left its loop by itself: an unusable session (jb-serve exits 1)."""
        host.process.wait(timeout=10)
        summary = host.stop()
        self.assertTrue(summary['unusable'], summary)
        self.assertNotEqual(summary['run'], 0)
        self.assertEqual(summary['admitted'], summary['finished'])
        return summary

    def test_engine_failure_exits(self):
        """The failing request gets 503; then the server exits on its own, so a
        supervisor replaces it, instead of staying up unready."""
        host = self.host()
        status, headers, data = host.post('/v1/systemone', self.systemone('__poison__'))
        self.assertEqual(status, 503, data)
        self.assertEqual(headers['retry-after'], '2')
        self.assertEqual(data['detail']['error_type'], 'api_error')
        summary = self.exited(host)
        self.assertEqual((summary['runs'], summary['poisoned']), (1, True))
        self.assertEqual(summary['outcomes'], {'backend_failure': 1})

    def wait_until(self, condition, what, timeout=5):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, what)
            time.sleep(.01)

    def health(self, host, path):
        status, _, body = host.request(path=path)
        return status, json.loads(body)

    def test_sigterm_lets_admitted_decisions_finish(self):
        """SIGTERM closes admission; the running and the queued decision finish
        with 200, and both health routes say draining meanwhile."""
        # A drain limit and deadline well past the two 0.4 s decisions, so a
        # slow runner cannot turn this into a test of the limit (which
        # test_drain_limit_cancels covers); the client waits up to 10 s.
        host = self.host(JB_HTTP_TEST_SHUTDOWN_MS='9000', JB_HTTP_TEST_DEADLINE_MS='9000')
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            slow = [pool.submit(host.post, '/v1/systemone', self.systemone('__slow__'))
                    for _ in range(2)]
            self.wait_until(lambda: host.metrics()['jb_serving_retained_jobs'] == 2, 'admission')
            started = time.monotonic()
            host.process.send_signal(signal.SIGTERM)
            self.wait_until(lambda: host.request(path='/health/ready')[0] == 503, 'drain')
            self.assertEqual(self.health(host, '/health/ready'), (503, {'status': 'draining'}))
            self.assertEqual(self.health(host, '/health'), (503, {'status': 'draining'}))
            self.assertEqual(self.health(host, '/health/live'), (200, {'status': 'live'}))
            self.assertEqual(host.metrics()['jb_serving_ready'], 0)
            status, headers, data = host.post('/v1/systemone', self.systemone())
            self.assertEqual((status, headers['retry-after']), (503, '2'), data)
            self.assertEqual(data['detail']['message'],
                             'inference backend unavailable: server draining')
            answers = [f.result() for f in slow]
            elapsed = time.monotonic() - started
        summary = host.stop()
        self.assertEqual([a[0] for a in answers], [200, 200],
                         [(a[0], a[2]) for a in answers if a[0] != 200] +
                         [summary, f'{elapsed:.2f} s after SIGTERM'])
        self.assertEqual((summary['completed'], summary['run'], summary['unusable']), (2, 0, False))

    def test_second_signal_cancels(self):
        """A second SIGTERM cancels what the first let run (503), and the
        server still exits 0."""
        host = self.host()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            running = pool.submit(host.post, '/v1/systemone', self.systemone('__slow_unwind__'))
            self.wait_until(lambda: host.metrics()['jb_serving_active_jobs'] == 1, 'dispatch')
            host.process.send_signal(signal.SIGTERM)
            self.wait_until(lambda: host.request(path='/health')[0] == 503, 'drain')
            self.assertFalse(running.done())  # the first signal does not cancel
            host.process.send_signal(signal.SIGTERM)
            status, headers, data = running.result()
        self.assertEqual((status, headers['retry-after']), (503, '2'), data)
        summary = host.stop()
        self.assertEqual((summary['completed'], summary['run'], summary['finished']), (0, 0, 1))
        self.assertEqual(summary['outcomes'], {'shutdown': 1})

    def test_drain_limit_cancels(self):
        """What is still running when the drain limit (3 s here) expires is
        cancelled with 503; the process exits 0 once it has retired."""
        host = self.host()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            running = pool.submit(host.post, '/v1/systemone', self.systemone('__slow_unwind__'))
            self.wait_until(lambda: host.metrics()['jb_serving_active_jobs'] == 1, 'dispatch')
            started = time.monotonic()
            host.process.send_signal(signal.SIGTERM)
            status, _, data = running.result()
            elapsed = time.monotonic() - started
        self.assertEqual(status, 503, data)
        self.assertGreaterEqual(elapsed, 3.0)
        self.assertLess(elapsed, 4.9)  # before the decision's own 5 s
        summary = host.stop()
        self.assertEqual((summary['run'], summary['outcomes']), (0, {'shutdown': 1}))

    def test_request_errors_from_the_library(self):
        host = self.host()
        status, _, data = host.post('/v1/systemone', self.systemone('__reject__'))
        self.assertEqual((status, data), (400, {'detail': 'prompt exceeds DiffusionGemma context'}))
        status, _, data = host.post('/v1/decisions', {'model': 'jev-latest', 'input': '__reject__',
                                                      'questions': [{'type': 'predicate'}]})
        self.assertEqual(status, 400)
        self.assertEqual(data['error'], {'message': 'prompt exceeds DiffusionGemma context',
                                         'type': 'invalid_request_error', 'param': None,
                                         'code': None})
        self.assertEqual(host.post('/v1/systemone', self.systemone())[0], 200)
        self.assertFalse(host.stop()['poisoned'])

    def test_unsupported_options(self):
        host = self.host()
        for options, message in [(dict(think=5), 'think is not supported by this model'),
                                 (dict(steps=2), 'only one-step DiffusionGemma reads are supported'),
                                 (dict(images=['data:image/png;base64,AAAA']),
                                  'images are not supported by this model')]:
            with self.subTest(options=options):
                status, _, data = host.post('/v1/systemone', self.systemone(**options))
                self.assertEqual((status, data), (400, {'detail': message}))
        status, _, data = host.post('/v1/decisions', {
            'model': 'jev-latest', 'questions': [{'type': 'predicate'}],
            'input': [{'role': 'user', 'content': [{'type': 'input_image',
                                                     'image_url': 'data:image/png;base64,AAAA'}]}]})
        self.assertEqual((status, data['error']['message']),
                         (400, 'images are not supported by this model'))
        for options in (dict(think=0), dict(steps=1), dict(images=[]), dict(priority=-5),
                        dict(sequential=True), dict(samples=2)):
            with self.subTest(options=options):
                self.assertEqual(host.post('/v1/systemone', self.systemone(**options))[0], 200)

    def test_deadline(self):
        host = self.host(JB_HTTP_TEST_DEADLINE_MS='150')
        status, _, data = host.post('/v1/systemone', self.systemone('__slow__'))
        self.assertEqual(status, 504, data)
        self.assertEqual(data['detail']['error_type'], 'api_error')

    def test_result_limit(self):
        host = self.host(JB_HTTP_TEST_EVENT_BYTES='2048')
        status, _, data = host.post('/v1/systemone', self.systemone('__huge__'))
        self.assertEqual(status, 400, data)
        self.assertIn('response limit', data['detail'])
        self.assertEqual(host.post('/v1/systemone', self.systemone())[0], 200)
        self.assertEqual(host.metrics()['jb_http_result_limits_total'], 1)

    def test_content_types(self):
        host = self.host()
        status, _, data = host.post('/v1/systemone', self.systemone(), content_type='text/plain')
        self.assertEqual(status, 422)
        self.assertEqual(data['detail'][0]['type'], 'model_attributes_type')
        for content_type in (None, 'application/json; charset=utf-8', 'Application/JSON',
                             'application/vnd.api+json'):
            with self.subTest(content_type=content_type):
                self.assertEqual(host.post('/v1/systemone', self.systemone(),
                                           content_type=content_type)[0], 200)
        status, _, data = host.post('/v1/decisions', {'model': 'jev-latest', 'input': 'x',
                                                      'questions': [{'type': 'predicate'}]},
                                    content_type='application/x-www-form-urlencoded')
        self.assertEqual(status, 200, data)

    def test_echoed_text_is_cut_between_characters(self):
        """M2 (audit 2026-12-13): user text echoed in an error is cut by code
        points and the raw body is shown as valid UTF-8, so the client gets
        its 400 or 422, never 503 'request memory'."""
        host = self.host()
        long = 'a' * 199 + 'é'
        question = {'name': 'q', 'type': 'predicate', 'instructions': 'x'}
        cases = [
            ('/v1/systemone', self.systemone(model=long), 'application/json', 400, long),
            ('/v1/decisions', {'model': long, 'input': 'x', 'questions': [question]},
             'application/json', 400, long),
            ('/v1/decisions', {'model': 'jev-latest', 'input': 'x', 'questions': [
                dict(question, type='a' * 47 + 'é')]}, 'application/json', 400, 'a' * 47 + 'é'),
            ('/v1/decisions', {'model': 'jev-latest', 'questions': [question], 'input': [
                {'role': 'a' * 99 + 'é', 'content': 'x'}]}, 'application/json', 400,
             'a' * 99 + 'é'),
            ('/v1/decisions', {'model': 'jev-latest', 'input': 'x', 'questions': [
                dict(question, name=long), dict(question, name=long)]}, 'application/json', 400,
             long),
            ('/v1/systemone', b'\xff\xfe not text', 'text/plain', 422, '\ufffd\ufffd not text'),
            ('/v1/systemone', ('a' * 499 + 'é' + 'tail').encode(), 'text/plain', 422,
             'a' * 499 + 'é'),
        ]
        for path, body, content_type, status, shown in cases:
            with self.subTest(path=path, body=str(body)[:40]):
                body = json.dumps(body, ensure_ascii=False).encode() if isinstance(body, dict) \
                    else body
                got, headers, data = host.request('POST', path, body,
                                                  {'Content-Type': content_type})
                self.assertEqual(got, status, data)
                self.assertNotIn('retry-after', headers)
                self.assertIn(shown, data.decode())

    def test_long_headers_reach_the_coordinator(self):
        """L11 (audit 2026-12-13): a long Authorization or Content-Type on a
        request with a body got the transport's bare 415."""
        key = 'k' * 24
        host = self.host(JB_HTTP_TEST_KEY=key)
        body = json.dumps(self.systemone()).encode()
        status, headers, data = host.request('POST', '/v1/systemone', body, {
            'Content-Type': 'application/json', 'Authorization': 'Bearer ' + 'x' * 600})
        self.assertEqual(status, 401, data)
        self.assertEqual(json.loads(data)['detail']['error_type'], 'authentication_error')
        self.assertIn('x-request-id', headers)
        status, _, data = host.request('POST', '/v1/systemone', body, {
            'Content-Type': 'application/json; x=' + 'y' * 200, 'Authorization': 'Bearer ' + key})
        self.assertEqual(status, 200, data)

    def test_decisions_join_inputs_as_openjev(self):
        """openjev/decisions.py joins input texts with "\\n\\n".join, so a leading
        empty text still gets a separator (audit 2026-12-13). The double
        rejects a state of exactly __reject__, which shows the join."""
        host = self.host()
        question = [{'type': 'predicate', 'instructions': 'x'}]

        def decide(*texts):
            body = {'model': 'jev-latest', 'questions': question,
                    'input': [{'role': 'user', 'content': t} for t in texts]}
            return host.post('/v1/decisions', body)[0]

        self.assertEqual(decide('__reject__'), 400)
        self.assertEqual(decide('', '__reject__'), 200)  # "\n\n__reject__"
        self.assertEqual(decide('__reject__', ''), 200)  # "__reject__\n\n"

    def test_ambiguous_bodies(self):
        host = self.host()
        duplicate = b'{"model":"jev-latest","state":"a","state":"b","questions":{"q":{"type":"noul"}}}'
        status, _, data = host.post('/v1/systemone', duplicate)
        self.assertEqual((status, data['detail'][0]['type']), (422, 'json_invalid'))
        nested = b'{"model":"jev-latest","state":' + b'[' * 100 + b']' * 100 + b',"questions":{"q":{"type":"noul"}}}'
        self.assertEqual(host.post('/v1/systemone', nested)[0], 422)
        status, _, data = host.post('/v1/decisions', duplicate)
        self.assertEqual(status, 400)
        # Duplicate detection is n log n: wide bodies answer promptly.
        wide = self.systemone({f'k{i}': i for i in range(15000)})
        started = time.monotonic()
        self.assertEqual(host.post('/v1/systemone', wide)[0], 200)
        many = {'model': 'jev-latest', 'input': 'x',
                'questions': [{'type': 'predicate', 'name': f'q{i}'} for i in range(4000)]
                + [{'type': 'predicate', 'name': 'q7'}]}
        status, _, data = host.post('/v1/decisions', many)
        self.assertEqual((status, data['error']['param']), (400, 'questions.4000.name'))
        self.assertLess(time.monotonic() - started, 2)
        # Unnamed questions between named ones are not repeats (a sentinel once
        # collided with a question index; found by tools/qualify_http.py).
        for order in ([('billing', 'predicate'), (None, 'score'), ('route', 'choice')],
                      [(None, 'predicate'), ('a', 'predicate'), (None, 'predicate'), ('b', 'predicate')]):
            questions = []
            for name, kind in order:
                q = {'type': kind}
                if kind == 'choice':
                    q['choices'] = [{'value': 'x'}, {'value': 'y'}]
                if kind == 'score':
                    q['levels'] = [{'label': 'lo'}, {'label': 'hi'}]
                if name:
                    q['name'] = name
                questions.append(q)
            status, _, data = host.post('/v1/decisions', {'model': 'jev-latest', 'input': 'x',
                                                          'questions': questions})
            self.assertEqual(status, 200, data)

    def test_identity_health_and_metrics(self):
        host = self.host(JB_HTTP_TEST_KEY='secret')
        ids = set()
        for path in ('/health', '/health/live', '/health/ready'):
            status, headers, _ = host.request(path=path)
            self.assertEqual(status, 200)
            ids.add(headers['x-request-id'])
        self.assertEqual(len(ids), 3)
        self.assertEqual(host.request(path='/metrics')[0], 403)
        self.assertEqual(host.request(path='/metrics', headers={'Authorization': 'Bearer no'})[0], 401)
        auth = {'Authorization': 'Bearer  secret '}
        status, headers, data = host.post('/v1/systemone', self.systemone(), auth)
        self.assertEqual(status, 200, data)
        timing = headers['server-timing']
        self.assertRegex(timing, r'^model;dur=\d+\.\d, server;dur=\d+\.\d, total;dur=\d+\.\d$')
        # Jobs are accounted at retirement, which follows the response.
        deadline = time.monotonic() + 3
        while True:
            metrics = host.metrics(auth)
            if metrics['jb_serving_jobs_retired_total'] == 1 or time.monotonic() > deadline:
                break
            time.sleep(.01)
        self.assertEqual(metrics['jb_serving_ready'], 1)
        self.assertEqual(metrics['jb_serving_jobs_total{outcome="ok"}'], 1)
        self.assertEqual(metrics['jb_serving_input_tokens_total'], 42)
        self.assertEqual(metrics['jb_serving_device{kind="cpu",uuid="",math="unknown"}'], 1)
        self.assertEqual(metrics['jb_http_errors_total{status="403"}'], 1)
        # The kernel tier and the Keel event backend (audit 2026-12-13, AX3).
        self.assertIn(event_backend(metrics), ('epoll', 'kqueue', 'poll', 'pollcomp', 'iouring'))
        self.assertEqual(metrics['jb_serving_build_info{kernels="provider-double",event_backend="'
                                 + event_backend(metrics) + '"}'], 1)

    def test_device_metric(self):
        """jb-serve names its device and math mode; jb_http_create refuses
        anything else."""
        uuid = 'GPU-0123abcd-4567-89ab-cdef-0123456789ab'
        host = self.host(JB_HTTP_TEST_DEVICE='cuda', JB_HTTP_TEST_DEVICE_UUID=uuid,
                         JB_HTTP_TEST_MATH='strict')
        self.assertEqual(host.metrics()[f'jb_serving_device{{kind="cuda",uuid="{uuid}",'
                                        'math="strict"}'], 1)
        for values in [dict(JB_HTTP_TEST_DEVICE='gpu'), dict(JB_HTTP_TEST_MATH='exact'),
                       dict(JB_HTTP_TEST_DEVICE_UUID='GPU "1"')]:
            with self.subTest(values=values):
                env = {k: v for k, v in os.environ.items() if not k.startswith('JB_HTTP_TEST_')}
                r = subprocess.run([PROGRAM], env=dict(env, **values), capture_output=True,
                                   timeout=30)
                self.assertNotEqual(r.returncode, 0)
                self.assertEqual(r.stdout, b'')

    def test_disconnect_cancels(self):
        """A client that closes while its decision runs cancels it promptly
        where Keel detects hangups (KL_EVENT_CAP_HANGUP: epoll, kqueue,
        io_uring, and poll or pollcomp on Linux). Elsewhere Keel peeks once a
        second, best effort, so the decision may finish first; it still
        retires, and the server answers the next request (audit AX2)."""
        host = self.host()
        backend = event_backend(host.metrics())
        prompt = backend in ('epoll', 'kqueue', 'iouring') or (
            backend in ('poll', 'pollcomp') and sys.platform.startswith('linux'))
        connection = socket.create_connection(('127.0.0.1', host.port))
        body = json.dumps(self.systemone('__slow__')).encode()
        connection.sendall(b'POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
                           b'Content-Length: %d\r\n\r\n' % len(body) + body)
        time.sleep(.1)
        connection.close()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            metrics = host.metrics()
            if metrics['jb_serving_jobs_retired_total'] == 1:
                break
            time.sleep(.02)
        self.assertEqual(metrics['jb_serving_jobs_retired_total'], 1)
        if prompt:
            self.assertEqual(metrics['jb_serving_jobs_total{outcome="cancelled"}'], 1)
        else:
            self.assertEqual(metrics['jb_serving_jobs_total{outcome="cancelled"}'] +
                             metrics['jb_serving_jobs_total{outcome="ok"}'], 1)
        self.assertEqual(host.post('/v1/systemone', self.systemone())[0], 200)

    def disconnect_while_running(self, host, state):
        """Start a decision, wait until it runs, then drop the client. The
        double takes 300 ms to unwind the cancellation (one layer)."""
        connection = socket.create_connection(('127.0.0.1', host.port))
        body = json.dumps(self.systemone(state)).encode()
        connection.sendall(b'POST /v1/systemone HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
                           b'Content-Length: %d\r\n\r\n' % len(body) + body)
        deadline = time.monotonic() + 5
        while host.metrics()['jb_serving_active_jobs'] != 1:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        connection.close()
        time.sleep(.05)  # the loop sees the disconnect and cancels; the run is still unwinding

    def test_admitted_while_cancellation_unwinds(self):
        host = self.host()
        self.disconnect_while_running(host, '__slow_unwind__')
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            queued = pool.submit(host.post, '/v1/systemone', self.systemone())
            for _ in range(10):  # readiness holds while the cancelled run unwinds
                status, _, body = host.request(path='/health/ready')
                self.assertEqual((status, json.loads(body)), (200, {'status': 'ready'}))
                time.sleep(.01)
            self.assertEqual(host.metrics()['jb_serving_ready'], 1)
            status, _, data = queued.result()
        self.assertEqual(status, 200, data)
        deadline = time.monotonic() + 3
        while (metrics := host.metrics())['jb_serving_jobs_retired_total'] != 2:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        self.assertEqual(metrics['jb_serving_jobs_total{outcome="cancelled"}'], 1)
        self.assertEqual(metrics['jb_serving_jobs_admitted_total'], 2)
        self.assertEqual(host.request(path='/health/ready')[0], 200)
        summary = host.stop()
        self.assertEqual((summary['runs'], summary['completed'], summary['poisoned']), (2, 1, False))

    def test_cancellation_that_breaks_the_session_fails_queued_work(self):
        host = self.host()
        self.disconnect_while_running(host, '__unwind_fail__')
        status, headers, data = host.post('/v1/systemone', self.systemone())
        # Admitted behind the cancellation, then failed when it left the
        # session unusable: the engine-failure 503, not "worker not ready".
        self.assertEqual((status, headers['retry-after']), (503, '2'), data)
        self.assertEqual(data['detail'], {'error_type': 'api_error',
                                          'message': 'inference backend unavailable'})
        summary = self.exited(host)  # then the server leaves for a restart
        self.assertEqual((summary['runs'], summary['poisoned'], summary['admitted']), (1, True, 2))
        self.assertEqual(summary['outcomes'], {'cancelled': 1, 'backend_failure': 1})

    def test_body_limit(self):
        host = self.host()
        status, _, _ = host.request('POST', '/v1/systemone', b'{' + b' ' * (300 * 1024) + b'}',
                                    {'Content-Type': 'application/json'})
        self.assertEqual(status, 413)

    def test_unrouted(self):
        host = self.host()
        self.assertEqual(host.request(path='/nope')[0], 404)
        self.assertEqual(host.request('POST', '/v1/chat/completions', b'{}',
                                      {'Content-Type': 'application/json'})[0], 404)

    def test_concurrent_requests_complete_in_order(self):
        host = self.host(JB_HTTP_TEST_RETAINED='16', JB_HTTP_TEST_QUEUED='16')
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda i: host.post('/v1/systemone', self.systemone(f'n{i}')),
                                    range(24)))
        self.assertTrue(all(status == 200 for status, _, _ in results))
        summary = host.stop()
        self.assertEqual((summary['completed'], summary['runs']), (24, 24))


if __name__ == '__main__':
    unittest.main()
