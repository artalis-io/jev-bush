#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 tools/formal/handles.py; shared-component candidate.
# Adapted: Jev Bush's provider guards (session/request counts, request state,
# running flag, model state) replace Inkleberry's busy flags, failing native
# close and preparation; a generated TLA+ guard module; ordered trace triggers
# per check from checks.json; tool pins from formal/tools.json.
"""Check provider handle guards and ownership against the real C, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/handles'
DOMAINS = {
    'model_close': [[n] for n in range(3)],
    'model_load': [[s, f] for s in range(3) for f in range(2)],
    'session_create': [[s, f] for s in range(3) for f in range(3)],
    'session_close': [[n, b] for n in range(3) for b in range(2)],
    'clear_cache': [[b] for b in range(2)],
    'session_info': [[p] for p in range(2)],
    'request_create': [[f] for f in range(3)],
    'request_close': [[s] for s in range(5)],
}
WINDOWS = ('composition', 'uncharge_race', 'epilogue_close', 'clear_race')


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=180, **kwargs)


def require(result):
    if result.returncode:
        print((result.stdout + result.stderr)[-30000:])
        result.check_returncode()


def camel(key):
    return re.sub(r'_(.)', lambda m: m[1].upper(), key)


def export(driver):
    result = run([driver, '--export'])
    require(result)
    data = json.loads(result.stdout)
    for key, domain in DOMAINS.items():
        if [r[:len(domain[0])] for r in data[key]] != domain:
            raise ValueError('Missing handles full domain: ' + key)
        if any(x < 0 for r in data[key] for x in r):
            raise ValueError('Negative handles table entry: ' + key)
    return data


def case(name, args, pairs):
    arms = ' /\\ '.join(a + ' = {}' for a in args)
    lines = ['[] ' + arms.format(*key) + ' -> ' + str(value) for key, value in pairs]
    lines[0] = lines[0][3:]
    return name + '(' + ', '.join(args) + ') == CASE ' + '\n    '.join(lines) + '\n'


def generated(driver):
    data = export(driver)
    tla = '----------------------- MODULE HandlesData -----------------------\n'
    tla += '\\* Generated from the real C provider by tools/formal/handles.py; do not edit.\n'
    tla += 'EXTENDS Naturals\n'
    tla += case('ModelCloseAllowed', ['n'], [(r[:1], int(r[1] == 0)) for r in data['model_close']])
    tla += case('LoadState', ['s', 'f'], [(r[:2], r[3]) for r in data['model_load']])
    tla += case('SessionCreateAllowed', ['s'],
                [(r[:1], r[3]) for r in data['session_create'] if r[1] == 0])
    tla += case('SessionCloseAllowed', ['n'],
                [(r[:1], int(r[2] == 0)) for r in data['session_close'] if r[1] == 0])
    tla += case('RequestCloseAllowed', ['s'],
                [(r[:1], int(r[1] == 0)) for r in data['request_close']])
    tla += case('ClearAllowed', ['b'], [(r[:1], int(r[1] == 0)) for r in data['clear_cache']])
    tla += '==================================================================\n'
    lean = '-- Generated from the real C provider by tools/formal/handles.py; do not edit.\n'
    lean += 'import Std\nnamespace JevBushHandles\n'
    for key, domain in DOMAINS.items():
        lean += 'def ' + camel(key) + 'Domain : List (List Nat) := ' + str(domain) + '\n'
        lean += 'def ' + camel(key) + ' : List (List Nat) := ' + str(data[key]) + '\n'
    for key in WINDOWS:
        lean += 'def ' + camel(key) + ' : List Nat := ' + str(data[key]) + '\n'
    lean += 'end JevBushHandles\n'
    return {'HandlesData.tla': tla, 'HandlesData.lean': lean}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review handles source/model mapping: ' + file)


def proofs(args):
    # Reuse the repository's existing tool pin, not a second version inventory.
    pins = json.loads((ROOT / 'formal/tools.json').read_text(encoding='utf-8'))
    jar = Path(os.environ['JB_TLA_JAR']).resolve()
    lean = os.environ['JB_LEAN']
    java = os.environ.get('JB_JAVA', 'java')
    if hashlib.sha256(jar.read_bytes()).hexdigest() != pins['tlc']['sha256']:
        raise ValueError('Wrong TLC artifact checksum')
    version = run([lean, '--version'])
    require(version)
    if not version.stdout.startswith('Lean (version ' + pins['lean']['version'] + ','):
        raise ValueError('Wrong Lean toolchain')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'lean_version': version.stdout.strip(),
              'tlc_sha256': pins['tlc']['sha256'],
              'driver_sha256': hashlib.sha256(args.driver.resolve().read_bytes()).hexdigest(),
              'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_mapping': json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8')),
              'inputs': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in MODEL.iterdir() if p.is_file()}, 'checks': []}

    def recorded(name, command, **kwargs):
        result = run(command, **kwargs)
        (output / (name + '.log')).write_text(result.stdout + result.stderr,
                                             encoding='utf-8', newline='\n')
        return result

    require(recorded('lean-data', [lean, '-o', output / 'HandlesData.olean',
                                   MODEL / 'HandlesData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'Handles.lean'], env=env)
    require(result)
    theorems = len(re.findall(r'^theorem ', (MODEL / 'Handles.lean').read_text(encoding='utf-8'),
                              re.M))
    if result.stdout.count('does not depend on any axioms') != theorems:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': theorems, 'axioms': []})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'HandlesData.lean').read_text(encoding='utf-8')
    mutated = text.replace('def modelClose : List (List Nat) := [[0, 0, 0], ',
                           'def modelClose : List (List Nat) := [', 1)
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'HandlesData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'HandlesData.olean',
                                         folder / 'HandlesData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'Handles.lean'],
                      env=dict(env, LEAN_PATH=str(folder)))
    if not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout:
        raise ValueError('Lean missing-row proof did not fail as intended')
    report['checks'].append({'name': 'Lean missing row', 'rejected': True})
    for check in json.loads((MODEL / 'checks.json').read_text(encoding='utf-8')):
        name = check['name']
        start = time.monotonic()
        result = recorded(name, [java, '-Xmx1g', '-XX:+UseParallelGC', '-cp', jar, 'tlc2.TLC',
                                '-workers', '1', '-seed', '20261202', '-fp', '0', '-metadir',
                                output / name, '-config', MODEL / (name + '.cfg'),
                                MODEL / 'Handles.tla'])
        log = result.stdout + result.stderr
        if check['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + check['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        events = re.findall(r'event = "([^"]+)"', log)
        cursor = 0
        for trigger in check.get('events', []):
            try:
                cursor = events.index(trigger, cursor) + 1
            except ValueError as error:
                raise ValueError('Handles trace missed ordered trigger: ' + name) from error
        match = re.search(r'([\d,]+) states generated, ([\d,]+) distinct states found', log)
        report['checks'].append({'name': name, 'expected': check['expect'],
                                 'seconds': time.monotonic() - start,
                                 'distinct_states': int(match[2].replace(',', '')) if match else None})
    report['passed'] = True
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, required=True)
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--proofs', action='store_true')
    parser.add_argument('--output', default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-handles'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated handles decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Handles C guards and source mapping match')


if __name__ == '__main__':
    main()
