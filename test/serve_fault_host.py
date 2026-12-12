#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""The fault host (test/serve_fault_host.c: jb-serve's main over the provider
double) behaves as jb-serve in service mode, without systemd: --check-config,
READY/STATUS and watchdog pings on a NOTIFY_SOCKET, a decision, and exit 1
after a request leaves the session unusable, and a SIGTERM drain when a CUDA
driver (test/fake_cuda.c) has started a thread of its own.
tools/qualify_service_live.py installs it under the real unit on a Linux host.
No model, no GPU.

    test/serve_fault_host.py FAULT_HOST FAKE_CUDA_DIRECTORY"""
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import signal
import unittest

HOST = Path(sys.argv.pop(1)).resolve()
FAKE = Path(sys.argv.pop(1)).resolve()
LIBRARY_PATH = 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / 'examples/request.json').read_text())


class FaultHost(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        model = root / 'model'
        model.mkdir()
        (model / 'tokenizer.json').write_text('{}')
        (model / 'model-00001-of-00001.safetensors').write_bytes(b'\0' * 64)
        self.key = 'fault-host-key'
        keyfile = root / 'key'
        keyfile.write_text(self.key + '\n')
        keyfile.chmod(0o600)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(('JB_', 'NOTIFY_SOCKET', 'WATCHDOG_', 'CREDENTIALS_',
                                         'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'DYLD_'))}
        self.env.update(JB_SERVE_MODEL=str(model), JB_API_KEY_FILE=str(keyfile),
                        JB_TOKENIZER_SHA256=hashlib.sha256(b'{}').hexdigest(),
                        JB_WEIGHTS_SHA256='1' * 64, JB_SERVE_PORT=str(self.port))
        self.notify = root / 'notify'

    def tearDown(self):
        self.tmp.cleanup()

    def test_check_config(self):
        r = subprocess.run([str(HOST), '--check-config'], env=self.env, capture_output=True,
                           text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        checked = json.loads(r.stdout)
        self.assertEqual((checked['status'], checked['port']), ('valid', self.port))

    def post(self, state):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        try:
            c.request('POST', '/v1/systemone', json.dumps(dict(EXAMPLE, model='jev-latest', state=state)),
                      {'Authorization': 'Bearer ' + self.key,
                       'Content-Type': 'application/json'})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def test_poison_exits_1_after_notifying(self):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        listener.bind(str(self.notify))
        listener.settimeout(10)
        env = dict(self.env, NOTIFY_SOCKET=str(self.notify), WATCHDOG_USEC='400000',
                   WATCHDOG_PID='')
        process = subprocess.Popen([str(HOST), '--serve'], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            messages = []
            deadline = time.monotonic() + 10
            while not any('READY=1' in m for m in messages):
                self.assertLess(time.monotonic(), deadline, messages)
                messages.append(listener.recv(4096).decode())
            self.assertIn(f'STATUS=Serving 127.0.0.1:{self.port}', '\n'.join(messages))
            # Pings at half the interval while ready.
            pings = 0
            deadline = time.monotonic() + 3
            while pings < 3 and time.monotonic() < deadline:
                pings += 'WATCHDOG=1' in listener.recv(4096).decode()
            self.assertGreaterEqual(pings, 3, 'no watchdog pings while ready')
            status, body = self.post(EXAMPLE['state'])
            self.assertEqual(status, 200, body)
            status, body = self.post('__poison__')
            self.assertEqual(status, 503, body)
            _, stderr = process.communicate(timeout=30)
            code = process.returncode
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            listener.close()
        self.assertEqual(code, 1, stderr)
        self.assertIn('Provider session unusable; exiting so the process is restarted', stderr)

    def test_sigterm_drains_after_the_cuda_driver_started_a_thread(self):
        """The CUDA driver starts threads in cuInit, during jb-serve's device
        check. They must already have SIGTERM blocked, or the kernel can hand
        them the signal and its default action kills the process (exit -15)
        instead of draining it. Found on core's GPU by qualify_http."""
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        listener.bind(str(self.notify))
        listener.settimeout(10)
        env = dict(self.env, NOTIFY_SOCKET=str(self.notify), JB_FAULT_HOST_CUDA='1',
                   JB_SERVE_DEVICE='cuda',
                   CUDA_VISIBLE_DEVICES='GPU-0123abcd-4567-89ab-cdef-0123456789ab',
                   JB_FAKE_CUDA_UUID='0123abcd456789abcdef0123456789ab',
                   JB_FAKE_CUDA_FREE_MIB='30000', JB_FAKE_NVRTC='13.0',
                   JB_FAKE_CUDA_DRIVER='13000', JB_FAKE_CUDA_THREAD='1',
                   **{LIBRARY_PATH: str(FAKE)})
        process = subprocess.Popen([str(HOST), '--serve'], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            messages = []
            deadline = time.monotonic() + 10
            while not any('READY=1' in m for m in messages):
                self.assertIsNone(process.poll(), 'jb-serve exited before READY')
                self.assertLess(time.monotonic(), deadline, messages)
                messages.append(listener.recv(4096).decode())
            status, body = self.post(EXAMPLE['state'])
            self.assertEqual(status, 200, body)
            process.send_signal(signal.SIGTERM)
            _, stderr = process.communicate(timeout=30)
            code = process.returncode
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            listener.close()
        self.assertIn('"kind":"cuda"', stderr)
        self.assertIn('"passed":true', stderr, 'the device check did not run')
        self.assertEqual(code, 0, stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
