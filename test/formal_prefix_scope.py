#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Jev Bush scope. Follows the conventions of the scopes ported from Inkleberry
# Finn (test/formal_ring.py): an independent oracle, source-edit review,
# placeholder rejection and executed C mutations of the real core.
"""Independent prefix-scope oracle and executed C mutations of core.c."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prefix_scope_proof',
                                              ROOT / 'tools/formal/prefix_scope.py')
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)
CC, FLAGS, YYJSON = ['cc'], [], ROOT/'.build/serving/yyjson.o'
NONE, CANCEL, DEADLINE, PROVIDER, REJECTED = 0, 1, 2, 5, 7


def step(pc, own, cf, st, cr):
    """docs/serving-lifecycle.md (Prefix cache, Deadlines), not core.c.

    own: 0 none, 1 the requester, 2 another, 3 a prefix of the requester.
    Returns clears, creates, runs, owner after (0 none, 1 requester, 2 another),
    reason, healthy, foreign entry at run."""
    kept = [0, 1, 2, 2][own]
    if st == 1:                              # cancelled before the step: untouched
        return [0, 0, 0, kept, CANCEL, 1, 0]
    change = bool(pc) and own != 1           # length and bytes must both match
    if change and cf:                        # failed clear: provider fault
        return [1, 0, 0, 0, PROVIDER, 0, 0]
    owner = 1 if change else kept
    if cr:                                   # request error, session ready
        return [int(change), 1, 0, owner, REJECTED, 1, 0]
    if (st == 2 and change) or st == 3:      # deadline re-checked after publication
        return [int(change), 1, 0, owner, DEADLINE, 1, 0]
    return [int(change), 1, 1, owner, NONE, 1, 0]


def bind(pc, fail, prior):
    ok = not (pc and fail)
    return [int(ok), pc, int(ok or not prior), int(bool(pc) and not fail)]


def decisions(data):
    if [r[:5] for r in data['step']] != proof.step_domain() or \
            [r[:3] for r in data['bind']] != proof.bind_domain():
        raise ValueError('PrefixCoverage')
    for b in data['bind']:
        if b[4] != b[0] or b[3:] != bind(*b[:3]):
            raise ValueError('BindClear')
    for r in data['step']:
        if r[11]:
            raise ValueError('NoForeignPrefix')
        if r[5] and r[2] and (r[9] != PROVIDER or r[10] or r[6]):
            raise ValueError('FailedClearFault')
        if r[8] == 1 and not (r[5] and not r[2]) and r[1] != 1:
            raise ValueError('OwnerAfterClear')
        if r[5:] != step(*r[:5]):
            raise ValueError('PrefixTable')


class PrefixScope(unittest.TestCase):
    def test_source_edit_requires_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'formal/prefix-scope'
            model.mkdir(parents=True)
            mapping = json.loads((proof.MODEL/'source-map.json').read_text())
            (model/'source-map.json').write_text(json.dumps(mapping))
            for name in mapping['files']:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            oldroot, oldmodel = proof.ROOT, proof.MODEL
            try:
                proof.ROOT, proof.MODEL = root, model
                proof.source_check()
                path = root/'src/serving/core.c'
                path.write_bytes(path.read_bytes()+b'\n/* prefix policy changed */\n')
                with self.assertRaisesRegex(ValueError, 'Review prefix-scope source/model mapping'):
                    proof.source_check()
            finally:
                proof.ROOT, proof.MODEL = oldroot, oldmodel

    def test_lean_placeholders_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model/'Bad.lean').write_text('example : False := by sorry\n')
            old = proof.MODEL
            try:
                proof.MODEL = model
                with self.assertRaisesRegex(ValueError, 'Unreviewed Lean assumption'):
                    proof.source_check()
            finally:
                proof.MODEL = old

    def test_compiled_mutations(self):
        source = (ROOT/'src/serving/core.c').read_text()
        driver = (ROOT/'test/formal_prefix_scope.c').read_text()
        guard = '!r.native_status && s->config.prefix_cache &&'
        clear = ('        r.native_status = api->session_clear_cache(s->session, &r.error);\n'
                 '        s->cache_principal_bytes = 0;\n')
        record = ('        memcpy(s->cache_principal, j->principal, (size_t)j->envelope.principal.bytes);\n'
                  '        s->cache_principal_bytes = (size_t)j->envelope.principal.bytes;\n')
        mutations = [('correct', source, None),
            ('skip-clear-on-change', source.replace(guard, guard+' false &&'), 'NoForeignPrefix'),
            ('length-only-owner', source.replace(
                'memcmp(s->cache_principal, j->principal, s->cache_principal_bytes))) {',
                '0)) {'), 'NoForeignPrefix'),
            ('record-before-clear', source.replace(clear, clear+record), 'OwnerAfterClear'),
            ('stale-owner-after-failed-clear', source.replace(
                clear, '        r.native_status = api->session_clear_cache(s->session, &r.error);\n'),
             'PrefixTable'),
            ('failed-clear-rejects', source.replace(
                '            invalid_success = true; /* never a request rejection */',
                '            (void)0; /* mutant */'), 'FailedClearFault'),
            ('skip-bind-clear', source.replace(
                'if (s->config.prefix_cache && api->session_clear_cache(session, NULL))',
                'if (false && s->config.prefix_cache && api->session_clear_cache(session, NULL))'),
             'BindClear')]
        with tempfile.TemporaryDirectory(prefix='jb-prefix-scope-mutants-') as folder:
            folder = Path(folder)
            for name, text, failure in mutations:
                if failure:
                    self.assertNotEqual(text, source, name)
                core = folder/(name+'.c')
                core.write_text(text)
                test = folder/('driver-'+name+'.c')
                test.write_text(driver.replace('../src/serving/core.c', str(core)))
                binary = folder/name
                command = CC+FLAGS+['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread']
                command += ['-I'+str(ROOT/p) for p in ['include', 'vendor/yyjson', 'test']]
                result = proof.run(command+[test, YYJSON, '-lm', '-o', binary])
                proof.require(result)  # compilation failure never counts as detection
                result = proof.run([binary, '--export'])
                proof.require(result)  # nor a crash
                data = json.loads(result.stdout)
                if failure:
                    with self.assertRaisesRegex(ValueError, failure):
                        decisions(data)
                else:
                    decisions(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--flags', default='')
    parser.add_argument('--yyjson', type=Path, default=YYJSON)
    args = parser.parse_args()
    CC, FLAGS, YYJSON = shlex.split(args.cc), shlex.split(args.flags), args.yyjson.resolve()
    unittest.main(argv=['formal_prefix_scope'])
