#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""JB_SERVE_DEVICE=cuda fails closed, without a GPU (docs/design/cuda-serving.md).

jb-serve's startup device check runs against a fake CUDA driver and NVRTC
(test/fake_cuda.c) found on the library search path: the device UUID, one
visible device, NVRTC not newer than the driver, free memory for the
checkpoint plus the margin, and the primary context released. Then jb-serve
itself: a CPU build refuses JB_SERVE_DEVICE=cuda at --check-config. No model.

    test/serve_device.py SERVE_DEVICE_TEST FAKE_CUDA_DIRECTORY JB_SERVE
"""
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DRIVER = Path(sys.argv.pop(1)).resolve()
FAKE = Path(sys.argv.pop(1)).resolve()
SERVE = Path(sys.argv.pop(1)).resolve()
LIBRARY_PATH = 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
HEX = '0123abcd456789abcdef0123456789ab'
UUID = 'GPU-0123abcd-4567-89ab-cdef-0123456789ab'
MIB = 1 << 20


class DeviceCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name) / 'model'
        self.model.mkdir()
        for name, size in [('model-00001-of-00002.safetensors', 3 * MIB),
                           ('model-00002-of-00002.safetensors', 1 * MIB)]:
            with open(self.model / name, 'wb') as f:
                f.truncate(size)
        (self.model / 'tokenizer.json').write_text('{}')

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, uuid=UUID, margin=2048, fake=True, **values):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('JB_FAKE_', 'LD_LIBRARY_PATH', 'DYLD_'))}
        env.update(JB_FAKE_CUDA_UUID=HEX, JB_FAKE_CUDA_FREE_MIB='30000', JB_FAKE_NVRTC='13.0',
                   JB_FAKE_CUDA_DRIVER='13000')
        if fake:
            env[LIBRARY_PATH] = str(FAKE)
        env.update({k: v for k, v in values.items() if v is not None})
        for k in [k for k, v in values.items() if v is None]:
            env.pop(k, None)
        r = subprocess.run([str(DRIVER), uuid, str(self.model), str(margin)], env=env,
                           capture_output=True, text=True, timeout=30)
        verdict = json.loads(r.stdout)
        self.assertEqual(r.returncode, 0 if verdict['passed'] else 1, r.stderr)
        return verdict

    def test_passes_on_the_configured_idle_device(self):
        v = self.check()
        self.assertTrue(v['passed'], v)
        self.assertEqual((v['uuid'], v['driver'], v['nvrtc'], v['compute'], v['free_mib']),
                         (UUID, 13000, 13000, '12.0', 30000))
        self.assertEqual(v['checkpoint_bytes'], 4 * MIB)
        self.assertEqual(v['balanced'], 1, 'the primary context was not released')

    def test_refusals(self):
        for values, margin, reason in [
                (dict(JB_FAKE_CUDA_UUID='f' * 32), 2048, 'not the configured GPU'),
                (dict(JB_FAKE_CUDA_DEVICES='2'), 2048, 'exactly one device'),
                (dict(JB_FAKE_CUDA_DEVICES='0'), 2048, 'exactly one device'),
                # The documented trap: NVRTC 13.2 kernels on a CUDA 13.0 driver.
                (dict(JB_FAKE_NVRTC='13.2'), 2048, 'NVRTC is newer'),
                (dict(JB_FAKE_NVRTC=None), 2048, 'NVRTC is not loadable'),
                (dict(JB_FAKE_CUDA_FREE_MIB='2051'), 2048, 'lacks free memory'),
                (dict(JB_FAKE_CUDA_FREE_MIB='3'), 0, 'lacks free memory'),
                (dict(JB_FAKE_CUDA_FAIL='cuInit'), 2048, 'did not initialize'),
                (dict(JB_FAKE_CUDA_FAIL='cuDevicePrimaryCtxRetain'), 2048, 'no usable context'),
                (dict(JB_FAKE_CUDA_FAIL='cuMemGetInfo_v2'), 2048, 'memory cannot be read')]:
            with self.subTest(values=values, margin=margin):
                v = self.check(margin=margin, **values)
                self.assertFalse(v['passed'], v)
                self.assertIn(reason, v['why'])
                self.assertIn(v['balanced'], (1, -1), 'a refusal leaked the primary context')
        # Exactly enough: 4 MiB of checkpoint plus 2048 MiB of margin.
        self.assertTrue(self.check(JB_FAKE_CUDA_FREE_MIB='2052')['passed'])

    def test_checkpoint_size_must_be_known(self):
        for f in self.model.glob('*.safetensors'):
            f.unlink()
        v = self.check()
        self.assertFalse(v['passed'])
        self.assertIn('checkpoint size is unknown', v['why'])

    def test_no_driver(self):
        if ctypes.util.find_library('cuda'):
            self.skipTest('a real CUDA driver is installed')
        v = self.check(fake=False)
        self.assertFalse(v['passed'])
        self.assertIn('libcuda.so.1', v['why'])


class Serve(unittest.TestCase):
    """jb-serve's own refusals. A CPU build refuses JB_SERVE_DEVICE=cuda (exit 2);
    a CUDA build accepts it and then refuses a device that is not the configured
    one (exit 1). The fake driver is always first on the library path, so no
    real driver is ever reached."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        model = root / 'model'
        model.mkdir()
        (model / 'tokenizer.json').write_text('{}')
        with open(model / 'model-00001-of-00001.safetensors', 'wb') as f:
            f.truncate(MIB)
        key = root / 'key'
        key.write_text('fixture-secret\n')
        key.chmod(0o600)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(('JB_', 'CUDA_VISIBLE_DEVICES', 'NOTIFY_SOCKET',
                                         'WATCHDOG_', 'CREDENTIALS_DIRECTORY', 'LD_LIBRARY_PATH',
                                         'DYLD_'))}
        self.env.update(JB_SERVE_MODEL=str(model), JB_API_KEY_FILE=str(key),
                        JB_TOKENIZER_SHA256=hashlib.sha256(b'{}').hexdigest(),
                        JB_WEIGHTS_SHA256='1' * 64, JB_FAKE_CUDA_UUID='f' * 32,
                        JB_FAKE_CUDA_FREE_MIB='30000', JB_FAKE_NVRTC='13.0',
                        JB_FAKE_CUDA_DRIVER='13000', **{LIBRARY_PATH: str(FAKE)})

    def tearDown(self):
        self.tmp.cleanup()

    def serve(self, *args, **values):
        return subprocess.run([str(SERVE), *args], env=dict(self.env, **values),
                              capture_output=True, text=True, timeout=30)

    def test_check_config_names_the_device(self):
        r = self.serve('--check-config')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((json.loads(r.stdout)['device'], json.loads(r.stdout)['gpu']),
                         ('cpu', ''))

    def test_cuda_fails_closed(self):
        """Service mode, and development mode when JB_SERVE_DEVICE is set."""
        cuda = dict(JB_SERVE_DEVICE='cuda', CUDA_VISIBLE_DEVICES=UUID)
        probe = self.serve('--check-config', **cuda)
        built = probe.returncode == 0
        if built:
            self.assertEqual(json.loads(probe.stdout)['gpu'], UUID)
        model = self.env['JB_SERVE_MODEL']
        for mode in (['--check-config'], ['--serve'], [model, '0']):
            with self.subTest(mode=mode, cuda_build=built):
                r = self.serve(*mode, **cuda)
                if not built:
                    self.assertEqual(r.returncode, 2, r.stdout)
                    self.assertIn('this build has no CUDA', r.stderr)
                elif mode != ['--check-config']:
                    # The fake device's UUID is not the configured one.
                    self.assertEqual(r.returncode, 1, r.stdout)
                    self.assertIn('not the configured GPU', r.stderr)
                    self.assertIn('"passed":false', r.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
