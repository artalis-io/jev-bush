#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Adapted from inkleberry 23eecb5 test/service_package.py (configuration part).
"""Packaged-service configuration, credential and notification boundaries; no model."""
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = Path(sys.argv.pop(1)).resolve()


class Options(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = self.root / 'external-model'
        self.model.mkdir()
        (self.model / 'tokenizer.json').write_text('{}')
        self.key = self.root / 'secret'
        self.key.write_text('fixture-secret\n')
        self.key.chmod(0o600)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(('JB_', 'WATCHDOG_', 'NOTIFY_SOCKET', 'CREDENTIALS_DIRECTORY',
                                         'CUDA_VISIBLE_DEVICES'))}
        self.env.update(JB_SERVE_MODEL=str(self.model),
                        JB_TOKENIZER_SHA256=hashlib.sha256(b'{}').hexdigest(),
                        JB_WEIGHTS_SHA256='1' * 64 + ',' + '2' * 64,
                        JB_API_KEY_FILE=str(self.key))

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, **values):
        env = dict(self.env, **values)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run([str(OPTIONS)], env=env, capture_output=True, text=True)

    def test_defaults(self):
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ['valid', '8080', '16', '30000', '2', '0', '256',
                                                 'diffusiongemma-26b', 'cpu', '0', '2048', '-'])

    def test_shipped_environment_example_is_accepted(self):
        values = {}
        for line in (ROOT / 'deploy/service.env.example').read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            name, value = line.split('=', 1)
            values[name] = value
        # Replace only deployment-specific placeholders with external fixtures.
        for name in ('JB_SERVE_MODEL', 'JB_TOKENIZER_SHA256', 'JB_WEIGHTS_SHA256'):
            self.assertIn(name, values)
            values[name] = self.env[name]
        result = self.check(**values)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_configuration_is_refused(self):
        for values in [dict(JB_SERVE_UNKNOWN='1'),
                       dict(JB_SERVE_PORT='0'), dict(JB_SERVE_PORT='65536'), dict(JB_SERVE_PORT='8o'),
                       dict(JB_SERVE_QUEUED='17'), dict(JB_SERVE_QUEUE_MS='120001'),
                       dict(JB_SERVE_MAX_QUESTIONS='1025'), dict(JB_SERVE_PREFIX_CACHE='yes'),
                       dict(JB_SERVE_MODEL_NAME='bad name'), dict(JB_SERVE_BUILD_ID='bad/id'),
                       dict(JB_SERVE_MODEL='relative'), dict(JB_SERVE_MODEL=str(self.root / 'missing')),
                       dict(JB_TOKENIZER_SHA256=None), dict(JB_TOKENIZER_SHA256='A' * 64),
                       dict(JB_WEIGHTS_SHA256=None), dict(JB_WEIGHTS_SHA256='1' * 64 + ','),
                       dict(JB_WEIGHTS_SHA256='1' * 63),
                       dict(JB_API_KEY='inline-secret'), dict(JB_API_KEY_FILE=None),
                       dict(JB_API_KEY_FILE='relative')]:
            with self.subTest(values=values):
                result = self.check(**values)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertNotIn('fixture-secret', result.stderr + result.stdout)

    def test_watchdog(self):
        """systemd's WATCHDOG_USEC is 64-bit; 32 bits refused watchdogs over
        about 71 minutes (audit 2026-12-13)."""
        for value, code in [('30000000', 0), ('5000000000', 0), ('0', 2), ('', 2), ('3e7', 2),
                            ('18446744073709551615', 2)]:
            with self.subTest(value=value):
                self.assertEqual(self.check(WATCHDOG_USEC=value).returncode, code)

    def test_key_file_must_be_private(self):
        self.key.chmod(0o644)
        self.assertEqual(self.check().returncode, 2)

    def test_credentials_directory(self):
        (self.root / 'api-key').write_text('fixture-secret')
        (self.root / 'api-key').chmod(0o600)
        result = self.check(JB_API_KEY_FILE=None, CREDENTIALS_DIRECTORY=str(self.root))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_prefix_cache_and_notification(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
            path = str(self.root / 'notify')
            listener.bind(path)
            result = self.check(JB_SERVE_PREFIX_CACHE='1', NOTIFY_SOCKET=path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(listener.recv(64), b'READY=1')
        self.assertEqual(self.check(NOTIFY_SOCKET='relative').returncode, 3)


    def test_device(self):
        """JB_SERVE_DEVICE=cuda fails closed: a CUDA build, one GPU UUID and the
        build's math mode (this test program is built strict, like jb-serve)."""
        gpu = 'GPU-0123abcd-4567-89ab-cdef-0123456789ab'
        cuda = dict(JB_SERVE_DEVICE='cuda', JB_TEST_ACCELERATOR='1', CUDA_VISIBLE_DEVICES=gpu)
        result = self.check(**cuda)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split()[8:], ['cuda', '0', '2048', gpu])
        result = self.check(**cuda, JB_SERVE_CUDA_MATH='strict', JB_SERVE_GPU_MARGIN_MIB='4096')
        self.assertEqual(result.stdout.split()[8:], ['cuda', '0', '4096', gpu], result.stderr)
        self.assertEqual(self.check(JB_SERVE_DEVICE='cpu').returncode, 0)
        for values, field in [
                (dict(cuda, JB_TEST_ACCELERATOR='0'), 'this build has no CUDA'),
                (dict(cuda, CUDA_VISIBLE_DEVICES=None), 'CUDA_VISIBLE_DEVICES'),
                (dict(cuda, CUDA_VISIBLE_DEVICES='0'), 'CUDA_VISIBLE_DEVICES'),
                (dict(cuda, CUDA_VISIBLE_DEVICES=gpu + ',' + gpu), 'CUDA_VISIBLE_DEVICES'),
                (dict(cuda, CUDA_VISIBLE_DEVICES=gpu.upper().replace('GPU-', 'GPU-', 1)),
                 'CUDA_VISIBLE_DEVICES'),
                (dict(cuda, JB_SERVE_CUDA_MATH='fast'), 'this build is strict'),
                (dict(cuda, JB_SERVE_CUDA_MATH='exact'), 'JB_SERVE_CUDA_MATH'),
                (dict(JB_SERVE_CUDA_MATH='strict'), 'JB_SERVE_CUDA_MATH'),
                (dict(JB_SERVE_GPU_MARGIN_MIB='1024'), 'JB_SERVE_GPU_MARGIN_MIB'),
                (dict(cuda, JB_SERVE_GPU_MARGIN_MIB='0'), 'JB_SERVE_GPU_MARGIN_MIB'),
                (dict(JB_SERVE_DEVICE='gpu'), 'JB_SERVE_DEVICE')]:
            with self.subTest(values=values):
                result = self.check(**values)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(field, result.stderr)


if __name__ == '__main__':
    unittest.main()
