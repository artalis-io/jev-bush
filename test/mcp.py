#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""jb-mcp over real pipes and sockets: the MCP protocol subset, configuration,
both decision routes against the CPU provider double (serving-http-host), and
retries, cancellation, deadlines and refusals against a scripted HTTP fake.
No model. With the official MCP Python SDK importable (or JB_MCP_SDK_PYTHON
naming an interpreter that has it), discovery and a call also run through
the SDK's stdio client.

    test/mcp.py ./jb-mcp .build/serving/serving-http-host
"""
import http.client
import http.server
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = str(Path(sys.argv.pop(1)).resolve())
HOST_PROGRAM = str(Path(sys.argv.pop(1)).resolve())
KEY = 'mcp-test-key-0123456789'
VERSION = (ROOT / 'VERSION').read_text().strip()
DECISIONS = json.loads((ROOT / 'examples/http/decisions.json').read_text())
SYSTEMONE = json.loads((ROOT / 'examples/http/systemone.json').read_text())
del DECISIONS['model'], SYSTEMONE['model'], SYSTEMONE['id']


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Host:
    """The provider double behind the real HTTP coordinator and Keel."""

    def __init__(self, **environment):
        env = {k: v for k, v in os.environ.items() if not k.startswith('JB_HTTP_TEST_')}
        env.update(JB_HTTP_TEST_KEY=KEY, **environment)
        self.process = subprocess.Popen([HOST_PROGRAM], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, env=env)
        if not select.select([self.process.stdout], [], [], 10)[0]:
            self.process.kill()
            raise RuntimeError('No listen event')
        self.port = int(self.process.stdout.readline())

    def request(self, method, path, value=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        c.request(method, path, None if value is None else json.dumps(value),
                  {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
        r = c.getresponse()
        result = r.status, r.read()
        c.close()
        return result

    def metrics(self):
        body = self.request('GET', '/metrics')[1].decode()
        return {line.rsplit(' ', 1)[0]: float(line.rsplit(' ', 1)[1])
                for line in body.splitlines() if line and not line.startswith('#')}

    def wait_metric(self, name, value, seconds=5):
        deadline = time.monotonic() + seconds
        while self.metrics().get(name, 0) != value:
            if time.monotonic() > deadline:
                raise AssertionError(f'{name} never reached {value}: {self.metrics().get(name)}')
            time.sleep(.02)

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            self.process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise AssertionError('fake host did not stop')


class Scripted(http.server.ThreadingHTTPServer):
    """An HTTP fake answering each POST from a script of (status, headers,
    body, delay) and recording what it was sent. input 'slow' waits 0.5 s."""
    daemon_threads = True

    def __init__(self, script):
        self.script, self.seen, self.lock = list(script), [], threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(handler):
                body = handler.rfile.read(int(handler.headers.get('Content-Length', 0)))
                with self.lock:
                    self.seen.append({'path': handler.path, 'headers': dict(handler.headers),
                                      'body': json.loads(body)})
                    step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
                status, headers, reply = step
                if json.loads(body).get('input') == 'slow':
                    time.sleep(.5)
                data = reply if isinstance(reply, bytes) else \
                    json.dumps(reply, ensure_ascii=False).encode()
                handler.send_response(status)
                for k, v in headers.items():
                    handler.send_header(k, v)
                handler.send_header('Content-Length', str(len(data)))
                handler.send_header('Content-Type', 'application/json')
                handler.end_headers()
                handler.wfile.write(data)

        super().__init__(('127.0.0.1', 0), Handler)
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self):
        self.shutdown()
        self.server_close()


OK = (200, {'X-Request-ID': 'req-1'},
      {'model': 'diffusiongemma-26b', 'answers': [{'type': 'predicate', 'probability': .5}],
       'usage': {'input_tokens': 7, 'output_tokens': 0}})


class Mcp:
    """jb-mcp as a client sees it: JSON-RPC lines over its stdin and stdout."""

    def __init__(self, scratch, config, env=None):
        self.config = Path(scratch) / f'mcp-{time.monotonic_ns()}.json'
        self.config.write_text(json.dumps(config))
        environment = {**os.environ, 'JB_TEST_KEY': KEY, **(env or {})}
        self.process = subprocess.Popen([PROGRAM, '--config', str(self.config)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, env=environment)
        self.next_id = 100
        self.buffer = b''

    def send(self, value):
        self.send_raw(json.dumps(value).encode() + b'\n')

    def send_raw(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def receive(self, timeout=10):
        deadline = time.monotonic() + timeout
        while b'\n' not in self.buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.process.stdout], [], [], left)[0]:
                raise AssertionError('no message from jb-mcp')
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise AssertionError('jb-mcp closed stdout')
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        return json.loads(line)

    def quiet(self, seconds=.3):
        """Nothing arrives for a while."""
        if b'\n' in self.buffer:
            return False
        return not select.select([self.process.stdout], [], [], seconds)[0]

    def request(self, method, params=None, **kw):
        self.next_id += 1
        message = {'jsonrpc': '2.0', 'id': self.next_id, 'method': method}
        if params is not None:
            message['params'] = params
        self.send(message)
        reply = self.receive(**kw)
        assert reply.get('id') == self.next_id, reply
        return reply

    def initialize(self, version='2025-11-25'):
        r = self.request('initialize', {'protocolVersion': version, 'capabilities': {},
                                        'clientInfo': {'name': 'test', 'version': '1'}})
        self.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        return r

    def call(self, name, arguments, **kw):
        r = self.request('tools/call', {'name': name, 'arguments': arguments}, **kw)
        result = r['result']
        assert json.loads(result['content'][0]['text']) == result['structuredContent']
        return result

    def close(self):
        if self.process.stdout.closed:
            return b''
        if self.process.poll() is None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise AssertionError('jb-mcp did not stop after stdin closed')
        rest = self.process.stdout.read()
        self.stderr = self.process.stderr.read().decode()
        self.process.stdout.close()
        self.process.stderr.close()
        return rest


def config(port, **overrides):
    value = {'default_model': 'local',
             'models': {'local': {'endpoint': 'core', 'upstream_model': 'jev-latest',
                                  'description': 'test'}},
             'endpoints': {'core': {'base_url': f'http://127.0.0.1:{port}',
                                    'api_key_env': 'JB_TEST_KEY'}}}
    value.update(overrides)
    return value


class Base(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix='jb-mcp-')
        self.clients, self.servers = [], []

    def tearDown(self):
        try:
            for client in self.clients:
                rest = client.close()
                self.assertEqual(rest, b'', 'unexpected output after the last message')
                self.assertEqual(client.process.returncode, 0, client.stderr)
                self.assertNotIn(KEY, client.stderr)
                # stderr is a start line and a stop line, nothing from requests.
                self.assertLessEqual(len(client.stderr.splitlines()), 2, client.stderr)
                self.assertNotIn('charged twice', client.stderr)
        finally:
            for client in self.clients:
                if client.process.poll() is None:
                    client.process.kill()
                    client.process.wait()
            for server in self.servers:
                server.stop()
            self.scratch.cleanup()

    def mcp(self, value, env=None, initialize=True):
        client = Mcp(self.scratch.name, value, env)
        self.clients.append(client)
        if initialize:
            client.initialize()
        return client

    def host(self, **environment):
        host = Host(**environment)
        self.servers.append(host)
        return host

    def scripted(self, *script):
        server = Scripted(script)
        self.servers.append(server)
        return server

    def assertToolError(self, result, code):
        self.assertTrue(result['isError'], result)
        self.assertEqual(result['structuredContent']['code'], code, result)
        return result['structuredContent']['message']


class Protocol(Base):
    def test_initialize_negotiates_the_protocol_version(self):
        client = self.mcp(config(free_port()), initialize=False)
        r = client.initialize('2025-06-18')['result']
        self.assertEqual(r['protocolVersion'], '2025-06-18')
        self.assertEqual(r['serverInfo'], {'name': 'jb-mcp', 'title': 'Jev Bush', 'version': VERSION})
        self.assertEqual(r['capabilities'], {'tools': {'listChanged': False}})
        r = client.request('initialize', {'protocolVersion': '1999-01-01'})['result']
        self.assertEqual(r['protocolVersion'], '2025-11-25')

    def test_requests_before_initialize(self):
        client = self.mcp(config(free_port()), initialize=False)
        self.assertEqual(client.request('ping'), {'jsonrpc': '2.0', 'id': client.next_id,
                                                  'result': {}})
        self.assertEqual(client.request('tools/list')['error']['code'], -32002)

    def test_malformed_messages(self):
        client = self.mcp(config(free_port()))
        client.send_raw(b'{"jsonrpc": "2.0", "id": 1, \n')
        self.assertEqual(client.receive(), {'jsonrpc': '2.0', 'id': None,
                                            'error': {'code': -32700, 'message': 'Parse error'}})
        client.send([{'jsonrpc': '2.0', 'id': 2, 'method': 'ping'}])
        self.assertEqual(client.receive()['error']['code'], -32600)
        client.send({'id': 3, 'method': 'ping'})
        self.assertEqual(client.receive(), {'jsonrpc': '2.0', 'id': 3, 'error': {
            'code': -32600, 'message': 'Invalid Request'}})
        client.send({'jsonrpc': '2.0', 'id': None, 'method': 'ping'})
        self.assertEqual(client.receive()['error']['code'], -32600)
        client.send({'jsonrpc': '2.0', 'id': 4, 'method': 'resources/list'})
        self.assertEqual(client.receive()['error']['code'], -32601)
        client.send({'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call',
                     'params': {'name': 'rm_rf', 'arguments': {}}})
        self.assertEqual(client.receive()['error']['code'], -32602)
        client.send_raw(b'{"jsonrpc":"2.0","id":6,"id":7,"method":"ping"}\n')
        self.assertEqual(client.receive()['error']['code'], -32700)
        # Notifications, responses and blank lines get no reply.
        client.send({'jsonrpc': '2.0', 'method': 'notifications/roots/list_changed'})
        client.send({'jsonrpc': '2.0', 'id': 'x', 'result': {}})
        client.send_raw(b'\n  \r\n')
        self.assertTrue(client.quiet())
        client.send_raw(b'{"jsonrpc":"2.0","id":"str\\u00e9","method":"ping"}\r\n')
        self.assertEqual(client.receive(), {'jsonrpc': '2.0', 'id': 'stré', 'result': {}})

    def test_an_oversized_message_is_refused_once(self):
        client = self.mcp(config(free_port(), max_request_bytes=1024))
        limit = 1024 * 2 + 65536
        client.send_raw(b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":"' +
                        b'a' * (limit + 100000) + b'"}}\n')
        self.assertEqual(client.receive()['error'], {'code': -32600, 'message': 'Message too large'})
        self.assertTrue(client.quiet())
        self.assertEqual(client.request('ping')['result'], {})

    def test_tools(self):
        client = self.mcp(config(free_port(), max_questions=7, max_samples=4, max_timeout_ms=9000))
        tools = {t['name']: t for t in client.request('tools/list')['result']['tools']}
        self.assertEqual(list(tools), ['decide_with_jev_bush', 'system_one_with_jev_bush',
                                       'list_jev_bush_models'])
        decide = tools['decide_with_jev_bush']['inputSchema']
        self.assertEqual(decide['required'], ['input', 'questions'])
        self.assertEqual(decide['properties']['questions']['maxItems'], 7)
        self.assertEqual(decide['properties']['samples']['maximum'], 4)
        self.assertEqual(decide['properties']['timeout_ms']['maximum'], 9000)
        self.assertEqual(tools['system_one_with_jev_bush']['inputSchema']['properties']
                         ['questions']['maxProperties'], 7)
        for tool in tools.values():
            self.assertTrue(tool['annotations']['readOnlyHint'])
            self.assertFalse(tool['annotations']['destructiveHint'])
        result = client.call('list_jev_bush_models', {})
        self.assertEqual(result['structuredContent'], {
            'default_model': 'local', 'models': [{'model': 'local', 'description': 'test'}]})
        self.assertToolError(client.call('list_jev_bush_models', {'x': 1}), 'invalid_arguments')


class Arguments(Base):
    def test_invalid_arguments_are_refused_before_dispatch(self):
        server = self.scripted(OK)
        client = self.mcp(config(server.port, max_questions=2, max_samples=2,
                                 max_timeout_ms=5000, max_request_bytes=2000))
        question = DECISIONS['questions'][0]
        for arguments, code in [
                ({'questions': [question]}, 'invalid_arguments'),
                ({'input': 1, 'questions': [question]}, 'invalid_arguments'),
                ({'input': 'x', 'questions': []}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question] * 3}, 'invalid_arguments'),
                ({'input': 'x', 'questions': ['q']}, 'invalid_arguments'),
                ({'input': 'x', 'questions': {'a': question}}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'url': 'http://evil'}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'samples': 3}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'samples': 1.5}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'timeout_ms': 5001}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'model': 7}, 'invalid_arguments'),
                ({'input': 'x' * 2000, 'questions': [question]}, 'invalid_arguments'),
                ({'input': 'x', 'questions': [question], 'model': 'other'}, 'unknown_model')]:
            with self.subTest(arguments=str(arguments)[:80]):
                self.assertToolError(client.call('decide_with_jev_bush', arguments), code)
        self.assertToolError(client.call('decide_with_jev_bush', None), 'invalid_arguments')
        self.assertToolError(client.call('system_one_with_jev_bush',
                                         {'state': 'x', 'questions': [question]}),
                             'invalid_arguments')
        self.assertEqual(server.seen, [])


class FakeHost(Base):
    def test_both_routes_answer_as_the_server_does(self):
        host = self.host()
        client = self.mcp(config(host.port))
        for tool, path, arguments in [
                ('decide_with_jev_bush', '/v1/decisions', DECISIONS),
                ('system_one_with_jev_bush', '/v1/systemone', SYSTEMONE)]:
            with self.subTest(tool=tool):
                result = client.call(tool, arguments)
                self.assertFalse(result['isError'], result)
                got = result['structuredContent']
                status, body = host.request('POST', path, dict(arguments, model='jev-latest'))
                self.assertEqual(status, 200)
                direct = json.loads(body)
                self.assertEqual(got['answers'], direct['answers'])
                self.assertEqual(got['usage'], direct['usage'])
                self.assertEqual(got['model'], 'local')
                self.assertEqual(got['served_model'], 'diffusiongemma-26b')
                self.assertEqual(got['attempts'], 1)
                self.assertRegex(got['request_id'], r'^\S+$')

    def test_server_refusals_pass_through(self):
        host = self.host()
        client = self.mcp(config(host.port))
        message = self.assertToolError(client.call('decide_with_jev_bush', {
            'input': 'x', 'questions': [{'type': 'nope', 'instructions': 'y'}]}), 'rejected')
        self.assertIn("'predicate', 'choice', 'score'", message)
        message = self.assertToolError(client.call('system_one_with_jev_bush', {
            'state': 'charged twice', 'questions': {'q': {'type': 'choice', 'instructions': 'y'}}}),
            'rejected')
        self.assertIn('Field required: questions.q.choice.criteria', message)
        self.assertNotIn('charged twice', message)

    def test_a_wrong_key_is_unauthorized(self):
        host = self.host()
        client = self.mcp(config(host.port), env={'JB_TEST_KEY': 'not-the-key-at-all'})
        self.assertToolError(client.call('decide_with_jev_bush', DECISIONS), 'unauthorized')

    def test_a_full_server_is_retried(self):
        host = self.host(JB_HTTP_TEST_RETAINED='1', JB_HTTP_TEST_QUEUED='1')
        client = self.mcp(config(host.port))
        slow = dict(SYSTEMONE, model='jev-latest', state='__slow__')
        holder = threading.Thread(target=host.request, args=('POST', '/v1/systemone', slow))
        holder.start()
        host.wait_metric('jb_serving_active_jobs', 1)
        result = client.call('decide_with_jev_bush', DECISIONS, timeout=30)
        holder.join()
        self.assertFalse(result['isError'], result)
        attempts = result['structuredContent']['attempts']
        self.assertGreaterEqual(attempts, 2)
        self.assertEqual(host.metrics()['jb_http_errors_total{status="529"}'], attempts - 1)

    def test_cancellation_closes_the_connection(self):
        host = self.host()
        client = self.mcp(config(host.port))
        client.send({'jsonrpc': '2.0', 'id': 'slow', 'method': 'tools/call', 'params': {
            'name': 'decide_with_jev_bush', 'arguments': dict(DECISIONS, input='__slow_unwind__')}})
        host.wait_metric('jb_serving_active_jobs', 1)
        client.send({'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                     'params': {'requestId': 'slow', 'reason': 'test'}})
        host.wait_metric('jb_serving_jobs_total{outcome="cancelled"}', 1)
        self.assertTrue(client.quiet(.5), 'a cancelled request was answered')
        self.assertFalse(client.call('decide_with_jev_bush', DECISIONS)['isError'])

    def test_the_deadline_cancels_the_decision(self):
        host = self.host()
        client = self.mcp(config(host.port))
        started = time.monotonic()
        result = client.call('decide_with_jev_bush',
                             dict(DECISIONS, input='__slow_unwind__', timeout_ms=300))
        self.assertLess(time.monotonic() - started, 2)
        self.assertToolError(result, 'timeout')
        host.wait_metric('jb_serving_jobs_total{outcome="cancelled"}', 1)

    def test_closing_stdin_cancels_calls_in_flight(self):
        host = self.host()
        client = self.mcp(config(host.port))
        client.send({'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call', 'params': {
            'name': 'decide_with_jev_bush', 'arguments': dict(DECISIONS, input='__slow_unwind__')}})
        host.wait_metric('jb_serving_active_jobs', 1)
        started = time.monotonic()
        self.assertEqual(client.close(), b'')
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(client.process.returncode, 0)
        host.wait_metric('jb_serving_jobs_total{outcome="cancelled"}', 1)

    def test_a_draining_server_is_retried_then_given_up(self):
        host = self.host()
        client = self.mcp(config(host.port))
        holder = threading.Thread(target=host.request, args=(
            'POST', '/v1/systemone', dict(SYSTEMONE, model='jev-latest', state='__slow_unwind__')))
        holder.start()
        host.wait_metric('jb_serving_active_jobs', 1)
        host.process.send_signal(signal.SIGTERM)
        result = client.call('decide_with_jev_bush', dict(DECISIONS, timeout_ms=6000), timeout=15)
        holder.join()
        message = self.assertToolError(result, 'unavailable')
        self.assertRegex(message, r'after [2-9] attempts')  # also if the deadline passes mid-wait


class Scripts(Base):
    def test_request_shape_and_credentials(self):
        server = self.scripted(OK)
        client = self.mcp(config(server.port, models={'local': {
            'endpoint': 'core', 'upstream_model': 'openjev-latest'}}))
        result = client.call('decide_with_jev_bush', dict(DECISIONS, samples=1))
        self.assertFalse(result['isError'])
        self.assertEqual(result['structuredContent']['request_id'], 'req-1')
        seen = server.seen[0]
        self.assertEqual(seen['path'], '/v1/decisions')
        self.assertEqual(seen['headers']['Authorization'], 'Bearer ' + KEY)
        self.assertEqual(seen['headers']['Content-Type'], 'application/json')
        self.assertEqual(seen['body'], dict(DECISIONS, model='openjev-latest', samples=1))
        anonymous = self.mcp(config(server.port, endpoints={'core': {
            'base_url': f'http://127.0.0.1:{server.port}/', 'allow_anonymous': True}}))
        anonymous.call('system_one_with_jev_bush', SYSTEMONE)
        self.assertEqual(server.seen[1]['path'], '/v1/systemone')
        self.assertNotIn('Authorization', server.seen[1]['headers'])

    def test_retry_after_is_honoured(self):
        server = self.scripted((503, {'Retry-After': '1'}, {'detail': 'draining'}), OK)
        client = self.mcp(config(server.port))
        started = time.monotonic()
        result = client.call('decide_with_jev_bush', DECISIONS)
        self.assertFalse(result['isError'], result)
        self.assertGreaterEqual(time.monotonic() - started, 1)
        self.assertEqual(result['structuredContent']['attempts'], 2)

    def test_no_retry_when_the_deadline_cannot_cover_it(self):
        server = self.scripted((529, {'Retry-After': '5'}, {'detail': 'full'}))
        client = self.mcp(config(server.port))
        result = client.call('decide_with_jev_bush', dict(DECISIONS, timeout_ms=2000))
        self.assertIn('after 1 attempt;', self.assertToolError(result, 'busy'))
        self.assertEqual(len(server.seen), 1)

    def test_responses_that_are_not_retried(self):
        for step, code in [((504, {}, {'detail': 'late'}), 'timeout'),
                           ((307, {'Location': 'http://127.0.0.1:1/'}, b''), 'protocol'),
                           ((500, {}, {'detail': 'boom'}), 'protocol'),
                           ((200, {}, b'not json'), 'protocol'),
                           ((200, {}, {'answers': {}}), 'protocol'),
                           ((413, {}, {'detail': 'big'}), 'rejected'),
                           ((403, {}, {'detail': 'no'}), 'unauthorized')]:
            with self.subTest(status=step[0], body=step[2]):
                server = self.scripted(step)
                client = self.mcp(config(server.port))
                self.assertToolError(client.call('decide_with_jev_bush', DECISIONS), code)
                self.assertEqual(len(server.seen), 1)

    def test_a_refused_connection_is_retried_within_the_deadline(self):
        client = self.mcp(config(free_port()))
        started = time.monotonic()
        result = client.call('decide_with_jev_bush', dict(DECISIONS, timeout_ms=1500))
        self.assertLess(time.monotonic() - started, 2.5)
        message = self.assertToolError(result, 'unavailable')
        self.assertIn('cannot reach jb-serve', message)

    def test_no_fallback_between_routes(self):
        server = self.scripted(OK)
        client = self.mcp(config(server.port, models={
            'up': {'endpoint': 'a', 'upstream_model': 'jev-latest'},
            'down': {'endpoint': 'b', 'upstream_model': 'jev-preview'}}, default_model='up',
            endpoints={'a': {'base_url': f'http://127.0.0.1:{server.port}', 'allow_anonymous': True},
                       'b': {'base_url': f'http://[::1]:{free_port()}', 'allow_anonymous': True}}))
        self.assertToolError(client.call('decide_with_jev_bush',
                                         dict(DECISIONS, model='down', timeout_ms=800)),
                             'unavailable')
        self.assertEqual(server.seen, [])
        self.assertFalse(client.call('decide_with_jev_bush', DECISIONS)['isError'])
        self.assertEqual(server.seen[0]['body']['model'], 'jev-latest')

    def test_answers_arrive_as_they_finish(self):
        server = self.scripted(OK)
        client = self.mcp(config(server.port))
        for id_, text in [(1, 'slow'), (2, 'fast')]:
            client.send({'jsonrpc': '2.0', 'id': id_, 'method': 'tools/call', 'params': {
                'name': 'decide_with_jev_bush', 'arguments': dict(DECISIONS, input=text)}})
        self.assertEqual([client.receive()['id'], client.receive()['id']], [2, 1])

    def test_a_request_id_in_use_is_refused(self):
        server = self.scripted(OK)
        client = self.mcp(config(server.port))
        call = {'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call', 'params': {
            'name': 'decide_with_jev_bush', 'arguments': dict(DECISIONS, input='slow')}}
        client.send(call)
        client.send(call)
        self.assertEqual(client.receive(), {'jsonrpc': '2.0', 'id': 7, 'error': {
            'code': -32600, 'message': 'Request id already in use'}})
        self.assertFalse(client.receive()['result']['isError'])
        self.assertEqual(len(server.seen), 1)

    def test_long_server_messages_stay_utf8(self):
        """L12 (audit 2026-12-13): a long rejection is cut between characters."""
        for body in [{'error': {'message': 'x' * 1001, 'param': 'é' * 100}},
                     {'detail': [{'msg': 'x' * 1002, 'loc': ['body', 'é' * 30]}]},
                     {'detail': [{'msg': 'bad', 'loc': ['ab' + 'é' * 25] * 20}]}]:
            with self.subTest(body=str(body)[:50]):
                server = self.scripted((422, {}, body))
                client = self.mcp(config(server.port))
                message = self.assertToolError(client.call('decide_with_jev_bush', DECISIONS),
                                               'rejected')
                message.encode('utf-8')  # receive() already decoded the line strictly

    def test_limits_on_calls_in_flight(self):
        server = self.scripted(OK)
        for limits in [{'max_inflight': 1}, {'endpoints': {'core': {
                'base_url': f'http://127.0.0.1:{server.port}', 'allow_anonymous': True,
                'concurrency': 1}}}]:
            with self.subTest(limits=limits):
                client = self.mcp(config(server.port, **limits))
                client.send({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {
                    'name': 'decide_with_jev_bush', 'arguments': dict(DECISIONS, input='slow')}})
                time.sleep(.1)
                busy = client.call('decide_with_jev_bush', DECISIONS)
                self.assertToolError(busy, 'busy')
                self.assertEqual(client.receive()['id'], 1)
                self.assertFalse(client.call('decide_with_jev_bush', DECISIONS)['isError'])


class Configuration(Base):
    def check(self, value, env=None):
        path = Path(self.scratch.name) / 'check.json'
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        r = subprocess.run([PROGRAM, '--check-config', '--config', str(path)], capture_output=True,
                           text=True, env={**os.environ, 'JB_TEST_KEY': KEY, **(env or {})},
                           timeout=10)
        self.assertNotIn(KEY, r.stdout + r.stderr)
        return r

    def test_valid(self):
        r = self.check(config(8080))
        self.assertEqual((r.returncode, json.loads(r.stdout)), (0, {'check': 'ok', 'models': 1,
                                                                    'endpoints': 1}))
        self.assertEqual(self.check(config(8080, endpoints={'core': {
            'base_url': 'http://[::1]:8080', 'allow_anonymous': True}})).returncode, 0)

    def test_refused(self):
        def endpoint(**e):
            return config(8080, endpoints={'core': e})
        for value in [
                endpoint(base_url='http://10.0.0.1:8080', api_key_env='JB_TEST_KEY'),
                endpoint(base_url='https://127.0.0.1:8080', api_key_env='JB_TEST_KEY'),
                endpoint(base_url='http://localhost:8080', api_key_env='JB_TEST_KEY'),
                endpoint(base_url='http://127.0.0.1', api_key_env='JB_TEST_KEY'),
                endpoint(base_url='http://127.0.0.1:8080/v1', api_key_env='JB_TEST_KEY'),
                endpoint(base_url='http://user@127.0.0.1:8080', api_key_env='JB_TEST_KEY'),
                # M3 (audit 2026-12-13): a zone made the loopback check pass while Keel
                # resolved the text as a host name.
                endpoint(base_url='http://[::1%evil.example.com]:8080', allow_anonymous=True),
                endpoint(base_url='http://[::1%lo0]:8080', allow_anonymous=True),
                endpoint(base_url='http://[::1%]:8080', allow_anonymous=True),
                endpoint(base_url='http://[::ffff:127.0.0.1]:8080', allow_anonymous=True),
                endpoint(base_url='http://127.0.0.1:8080', api_key_env='UNSET_JB_TEST_KEY'),
                endpoint(base_url='http://127.0.0.1:8080'),
                endpoint(base_url='http://127.0.0.1:8080', api_key_env='JB_TEST_KEY',
                         allow_anonymous=True),
                endpoint(base_url='http://127.0.0.1:8080', allow_anonymous=True, headers={}),
                config(8080, default_model='other'),
                config(8080, models={'local': {'endpoint': 'nowhere', 'upstream_model': 'x'}}),
                config(8080, models={'bad name': {'endpoint': 'core', 'upstream_model': 'x'}}),
                config(8080, max_inflight=0),
                config(8080, max_request_bytes=2 << 20),
                dict(config(8080), proxy='http://127.0.0.1:3128'),
                '{"default_model": "local", "default_model": "local"}',
                '[]']:
            with self.subTest(value=str(value)[:100]):
                r = self.check(value)
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertRegex(r.stderr, r'^jb-mcp: .*check\.json: .+\n$')
        r = self.check(dict(config(8080), **{'bad\x1b[2Jkey': 1}))
        self.assertEqual(r.returncode, 2)
        self.assertIn('bad?[2Jkey', r.stderr)
        r = self.check(config(8080), env={'JB_TEST_KEY': 'has space'})
        self.assertEqual(r.returncode, 2)
        self.assertNotIn('has space', r.stderr)

    def test_usage_and_version(self):
        r = subprocess.run([PROGRAM, '--version'], capture_output=True, text=True, timeout=10)
        self.assertEqual((r.returncode, r.stdout), (0, f'Jev Bush MCP {VERSION}\n'))
        self.assertEqual(subprocess.run([PROGRAM], capture_output=True, timeout=10).returncode, 2)
        r = subprocess.run([PROGRAM, '--config', '/nonexistent/mcp.json'], capture_output=True,
                           text=True, timeout=10)
        self.assertEqual(r.returncode, 2)


SDK_CLIENT = r'''
import asyncio, json, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main(program, config, decisions):
    server = StdioServerParameters(command=program, args=['--config', config],
                                   env={'JB_TEST_KEY': sys.argv[4]})
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            result = await session.call_tool('decide_with_jev_bush', json.loads(decisions))
            print(json.dumps({'tools': tools, 'error': result.isError,
                              'answers': result.structuredContent['answers']}))

asyncio.run(main(*sys.argv[1:4]))
'''


class Sdk(Base):
    def test_official_client(self):
        python = os.environ.get('JB_MCP_SDK_PYTHON', sys.executable)
        probe = subprocess.run([python, '-c', 'import mcp'], capture_output=True)
        if probe.returncode:
            self.assertNotIn('JB_MCP_SDK_PYTHON', os.environ, 'that Python lacks the mcp package')
            self.skipTest('the MCP Python SDK is not installed')
        host = self.host()
        path = Path(self.scratch.name) / 'sdk.json'
        path.write_text(json.dumps(config(host.port)))
        r = subprocess.run([python, '-c', SDK_CLIENT, PROGRAM, str(path), json.dumps(DECISIONS), KEY],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out['tools'], ['decide_with_jev_bush', 'list_jev_bush_models',
                                        'system_one_with_jev_bush'])
        self.assertFalse(out['error'])
        self.assertEqual([a['name'] for a in out['answers']], ['is_billing', 'route', 'urgency'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
