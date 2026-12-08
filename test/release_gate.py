#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""tools/release_gate.py: tag verification, release selection, token policy, plan mode.

Uses throwaway GnuPG keys in temporary homes, a temporary git repository and a
stub `gh` on disk; never contacts GitHub. Skips when gpg or git is missing.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import release_gate as rg  # noqa: E402

GPG = shutil.which('gpg')
GIT = shutil.which('git')
DATASET = b'{"row":1}\n'

RELEASES = [
    {'tag_name': 'v1.0.0', 'draft': False, 'prerelease': True, 'assets': ['other.tar.gz']},
    {'tag_name': 'v1.1.0', 'draft': False, 'prerelease': False, 'assets': []},
    {'tag_name': 'v1.2.0', 'draft': False, 'prerelease': False, 'assets': []},
    {'tag_name': 'v1.3.0', 'draft': False, 'prerelease': False, 'assets': []},
    {'tag_name': 'v0.9.0', 'draft': False, 'prerelease': False,
     'assets': ['model-release-v0.9.0.json']},
    {'tag_name': 'v2.0.0', 'draft': True, 'prerelease': False, 'assets': []},
    {'tag_name': 'nightly', 'draft': False, 'prerelease': True, 'assets': []},
]

GH_STUB = """#!/bin/sh
# Stub gh: logs its arguments (and whether a token arrived), answers canned JSON.
printf '%s|token=%s\\n' "$*" "${GH_TOKEN:+set}" >> '@LOG@'
case "$1" in
api) cat '@RELEASES@' ;;
release) exit 0 ;;
*) exit 9 ;;
esac
"""

MARKER_STUB = """#!/bin/sh
echo "$0 $*" >> '@MARKER@'
echo "stub compiler 1.0"
"""


def gpg(home, *args, **kw):
    return subprocess.run([GPG, '--batch', '--homedir', str(home), *args], check=True,
                          capture_output=True, **kw)


def fingerprint(home, uid):
    out = gpg(home, '--with-colons', '--fingerprint', uid, text=True).stdout
    return [line.split(':')[9] for line in out.splitlines() if line.startswith('fpr')][0]


@unittest.skipUnless(GPG and GIT, 'gpg and git are required')
class ReleaseGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='jb-rg-'))
        cls.sign = cls.tmp / 'sign'
        cls.sign.mkdir(mode=0o700)
        for uid in ('Maintainer <maintainer@example.invalid>', 'Other <other@example.invalid>'):
            gpg(cls.sign, '--passphrase', '', '--pinentry-mode', 'loopback', '--quick-gen-key',
                uid, 'default', 'default', 'never')
        cls.maintainer = fingerprint(cls.sign, 'maintainer@example.invalid')
        cls.other = fingerprint(cls.sign, 'other@example.invalid')
        cls.maintainer_asc = cls.tmp / 'maintainer.asc'
        cls.maintainer_asc.write_bytes(gpg(cls.sign, '--armor', '--export', cls.maintainer).stdout)
        cls.other_asc = cls.tmp / 'other.asc'
        cls.other_asc.write_bytes(gpg(cls.sign, '--armor', '--export', cls.other).stdout)
        cls.both_asc = cls.tmp / 'both.asc'
        cls.both_asc.write_bytes(cls.maintainer_asc.read_bytes() + cls.other_asc.read_bytes())

        cls.dataset_sha = hashlib.sha256(DATASET).hexdigest()
        repo = cls.repo = cls.tmp / 'repo'
        (repo / 'benchmarks').mkdir(parents=True)
        (repo / 'eval').mkdir()
        files = {'tokenizer.json': '0' * 64, 'model-00001-of-00001.safetensors': '1' * 64}
        (repo / 'benchmarks/golden-fixture.json').write_text(json.dumps(
            {'model': {'id': 'test/model', 'files': files}}))
        (repo / 'eval/fetch_openjev.py').write_text(
            f'REVISION = "{"a" * 40}"\nSHA256 = "{cls.dataset_sha}"\n')
        cls.git('init', '--quiet', '-b', 'main')
        cls.git('add', '.')
        cls.git('commit', '--quiet', '-m', 'initial')
        cls.git('tag', '-s', '-u', cls.maintainer, '-m', 'good', 'v1.0.0')
        cls.git('tag', '-s', '-u', cls.other, '-m', 'foreign', 'v1.1.0')
        cls.git('tag', '-a', '-m', 'unsigned', 'v1.2.0')
        cls.git('tag', 'v1.3.0')
        cls.git('tag', '-s', '-u', cls.maintainer, '-m', 'renamed', 'v1.4.0')
        oid = cls.git('rev-parse', 'refs/tags/v1.4.0').stdout.strip()
        cls.git('update-ref', 'refs/tags/v1.5.0', oid)
        blob = cls.git('rev-parse', 'HEAD:eval/fetch_openjev.py').stdout.strip()
        cls.git('tag', '-s', '-u', cls.maintainer, '-m', 'blob', 'v1.6.0', blob)

        cls.verify = cls.tmp / 'verify'
        rg.prepare_keyring(cls.verify, cls.maintainer_asc, [cls.maintainer])

    @classmethod
    def git(cls, *args):
        env = {'PATH': os.environ['PATH'], 'HOME': str(cls.tmp), 'GNUPGHOME': str(cls.sign),
               'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull}
        return subprocess.run([GIT, '-c', 'user.name=Test', '-c', 'user.email=t@example.invalid',
                               '-c', f'gpg.program={GPG}', '-c', 'tag.gpgSign=false', *args],
                              cwd=cls.repo, env=env, check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        if shutil.which('gpgconf'):  # only key generation started an agent
            subprocess.run(['gpgconf', '--homedir', str(cls.sign), '--kill', 'all'],
                           capture_output=True)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def verify_tag(self, tag, home=None, allowed=None):
        return rg.verify_tag(self.repo / '.git', tag, home or self.verify,
                             allowed or [self.maintainer], GIT, GPG)

    # ------------------------------------------------------------ signatures

    def test_only_the_maintainer_signed_tag_is_accepted(self):
        good = self.verify_tag('v1.0.0')
        self.assertTrue(good['accepted'], good)
        self.assertEqual(good['fingerprint'], self.maintainer)
        self.assertEqual(good['commit'], self.git('rev-parse', 'HEAD').stdout.strip())
        expected = {'v1.1.0': 'NO_PUBKEY', 'v1.2.0': 'unsigned', 'v1.3.0': 'lightweight',
                    'v1.5.0': 'named', 'v1.6.0': 'not a commit', 'v9.9.9': 'not found'}
        for tag, reason in expected.items():
            with self.subTest(tag=tag):
                v = self.verify_tag(tag)
                self.assertFalse(v['accepted'], v)
                self.assertIn(reason, v['reason'])

    def test_a_good_signature_by_a_key_not_allowed_is_refused(self):
        home = self.tmp / 'verify-other'
        rg.prepare_keyring(home, self.other_asc, [self.other])
        v = self.verify_tag('v1.1.0', home=home, allowed=[self.maintainer])
        self.assertFalse(v['accepted'], v)
        self.assertIn('not allowed', v['reason'])

    def test_keyring_must_hold_only_allowed_keys(self):
        with self.assertRaises(rg.ConfigError):
            rg.prepare_keyring(self.tmp / 'verify-both', self.both_asc, [self.maintainer])
        with self.assertRaises(rg.ConfigError):
            rg.prepare_keyring(self.tmp / 'verify-wrong', self.other_asc, [self.maintainer])

    # ------------------------------------------------------------ releases

    def stub_gh(self, name):
        d = self.tmp / name
        d.mkdir()
        gh = d / 'gh'
        canned = d / 'releases.jsonl'
        canned.write_text(''.join(json.dumps(r) + '\n' for r in RELEASES))
        logf = d / 'gh.log'
        logf.touch()
        gh.write_text(GH_STUB.replace('@LOG@', str(logf)).replace('@RELEASES@', str(canned)))
        gh.chmod(0o755)
        return gh, logf

    def test_release_selection(self):
        names = [r['tag_name'] for r in rg.select_candidates(RELEASES)]
        self.assertEqual(names, ['v1.0.0', 'v1.1.0', 'v1.2.0', 'v1.3.0'])
        self.assertEqual([r['tag_name'] for r in rg.select_candidates(
            [{'tag_name': 'v1.10.0', 'assets': []}, {'tag_name': 'v1.9.0', 'assets': []},
             {'tag_name': 'v1;rm -rf', 'assets': []}])], ['v1.9.0', 'v1.10.0'])

    def test_listing_through_gh_passes_the_token_only_by_environment(self):
        gh, logf = self.stub_gh('gh-list')
        got = rg.list_releases({'gh': str(gh), 'repo': 'o/r'}, 'secret-token-value')
        self.assertEqual([r['tag_name'] for r in got], [r['tag_name'] for r in RELEASES])
        text = logf.read_text()
        self.assertIn('token=set', text)
        self.assertNotIn('secret-token-value', text)

    def test_upload_never_clobbers_and_sends_the_receipt_last(self):
        gh, logf = self.stub_gh('gh-upload')
        files = [Path(f'/x/model-release-v1.0.0.{e}') for e in ('json', 'md')] + [
            Path('/x/http-qualification-v1.0.0.json'), Path('/x/http-qualification-v1.0.0.md')]
        rg.upload({'gh': str(gh), 'repo': 'o/r'}, 'tok', 'v1.0.0', files,
                  {'http-qualification-v1.0.0.md'})
        calls = logf.read_text().splitlines()
        self.assertEqual(len(calls), 3)
        self.assertTrue(all('--clobber' not in c for c in calls))
        self.assertIn('model-release-v1.0.0.json', calls[-1])

    # ------------------------------------------------------------ token

    def test_token_file_permissions(self):
        token = self.tmp / 'token'
        token.write_text('github_pat_example\n')
        token.chmod(0o644)
        with self.assertRaisesRegex(rg.ConfigError, '0600'):
            rg.read_token(token)
        token.chmod(0o600)
        self.assertEqual(rg.read_token(token), 'github_pat_example')
        link = self.tmp / 'token-link'
        link.symlink_to(token)
        with self.assertRaises(rg.ConfigError):
            rg.read_token(link)
        with self.assertRaises(rg.ConfigError):
            rg.read_token(self.tmp / 'missing-token')

    # ------------------------------------------------------------ whole ticks

    def config(self, name, gh, **extra):
        work = self.tmp / name
        bindir = self.tmp / f'{name}-bin'
        bindir.mkdir()
        marker = bindir / 'built'
        for tool in ('make', 'cc'):
            (bindir / tool).write_text(MARKER_STUB.replace('@MARKER@', str(marker)))
            (bindir / tool).chmod(0o755)
        token = self.tmp / f'{name}-token'
        token.write_text('github_pat_example\n')
        token.chmod(0o600)
        model = self.tmp / f'{name}-model'
        model.mkdir()
        dataset = self.tmp / f'{name}-dataset.jsonl'
        dataset.write_bytes(DATASET)
        cfg = {'repo': 'o/r', 'remote': str(self.repo), 'workdir': str(work),
               'model': str(model), 'dataset': str(dataset), 'threads': 2,
               'allowed_fingerprints': [self.maintainer],
               'maintainer_key': str(self.maintainer_asc), 'token_file': str(token),
               'gh': str(gh), 'git': GIT, 'gpg': GPG, 'make': str(bindir / 'make'),
               'cc': str(bindir / 'cc'), 'host_label': 'test',
               'load': {'max_loadavg_1m': 1e9, 'max_busy_processes': 10 ** 6,
                        'max_gpu_compute_apps': 10 ** 6, 'sample_seconds': 0.05}, **extra}
        path = self.tmp / f'{name}.json'
        path.write_text(json.dumps(cfg))
        return path, work, marker

    def test_plan_verifies_but_does_not_build_or_upload(self):
        gh, logf = self.stub_gh('gh-plan')
        path, work, marker = self.config('plan', gh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rg.main(['--plan', '--config', str(path)])
        text = out.getvalue()
        self.assertEqual(code, rg.EXIT_OK, text)
        self.assertIn('v1.0.0: ACCEPTED', text)
        for tag in ('v1.1.0', 'v1.2.0', 'v1.3.0'):
            self.assertIn(f'{tag}: REFUSED', text)
        self.assertIn('nothing built, nothing uploaded', text)
        self.assertFalse(marker.exists(), 'plan mode ran a build tool')
        self.assertFalse((work / 'runs').exists())
        self.assertNotIn('upload', logf.read_text())

    def test_failed_inputs_upload_a_failed_receipt(self):
        gh, logf = self.stub_gh('gh-once')
        path, work, marker = self.config('once', gh)
        code = rg.main(['--once', '--config', str(path)])
        self.assertEqual(code, rg.EXIT_GATE_FAILED)
        receipts = list((work / 'runs').glob('v1.0.0-*/receipts/model-release-v1.0.0.json'))
        self.assertEqual(len(receipts), 1)
        receipt = json.loads(receipts[0].read_text())
        self.assertFalse(receipt['passed'])
        self.assertEqual(receipt['failed_step'], 'inputs')
        self.assertIn('missing', receipt['steps'][-1]['result'])
        uploads = [c for c in logf.read_text().splitlines() if c.startswith('release upload')]
        self.assertEqual(len(uploads), 2)
        self.assertIn('model-release-v1.0.0.json', uploads[-1])
        built = marker.read_text() if marker.exists() else ''
        self.assertNotIn('/make', built, 'a failed input check ran the build')
        state = json.loads((work / 'state/v1.0.0.json').read_text())
        self.assertTrue(state['uploaded'])

    def test_lock_held_defers(self):
        gh, _ = self.stub_gh('gh-lock')
        path, work, _ = self.config('lock', gh)
        work.mkdir()
        with rg.exclusive_lock(work) as held:
            self.assertTrue(held)
            self.assertEqual(rg.main(['--once', '--config', str(path)]), rg.EXIT_DEFERRED)


if __name__ == '__main__':
    unittest.main()
