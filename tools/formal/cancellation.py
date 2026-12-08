#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 tools/formal/cancellation.py; shared-component candidate.
# Adapted: binds Jev Bush's provider (cancel-flag exchange and request-state CAS,
# no seal); exports request_cancel and request_run tables plus forced races;
# ordered trace triggers per check; the terminal state published after the
# session release; tool pins from formal/tools.json.
"""Check provider cancellation against the real C, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/cancellation'
CANCEL_DOMAIN = [[s, f] for s in range(5) for f in range(2)]
RUN_DOMAIN = [[s, f, b, o] for s in range(5) for f in range(2) for b in range(2) for o in range(4)]
RACES = ('late_accept', 'double_cancel', 'early_cancel', 'rerun', 'busy', 'reuse', 'poison',
         'terminal_last')


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=180, **kwargs)


def require(result):
    if result.returncode:
        print((result.stdout + result.stderr)[-30000:])
        result.check_returncode()


def export(driver):
    result = run([driver, '--export'])
    require(result)
    data = json.loads(result.stdout)
    if [r[:2] for r in data['cancel']] != CANCEL_DOMAIN:
        raise ValueError('Missing cancellation full domain: cancel')
    if [r[:4] for r in data['run']] != RUN_DOMAIN:
        raise ValueError('Missing cancellation full domain: run')
    if data['live'] or data['models'] or data['sessions']:
        raise ValueError('Driver leaked provider or library objects')
    return data


def case(name, args, pairs):
    arms = ' /\\ '.join(a + ' = {}' for a in args)
    lines = ['[] ' + arms.format(*key) + ' -> ' + str(value) for key, value in pairs]
    lines[0] = lines[0][3:]
    return name + '(' + ', '.join(args) + ') == CASE ' + '\n    '.join(lines) + '\n'


def generated(driver):
    data = export(driver)
    rows = {tuple(r[:4]): r for r in data['run']}
    tla = '------------------------ MODULE CancelData ------------------------\n'
    tla += '\\* Generated from the real C provider by tools/formal/cancellation.py; do not edit.\n'
    tla += 'EXTENDS Naturals\n'
    tla += case('Disposition', ['s', 'f'], [(r[:2], r[2]) for r in data['cancel']])
    tla += case('FlagAfter', ['s', 'f'], [(r[:2], r[3]) for r in data['cancel']])
    # Each atomic decision of request_run, read off the rows where only that
    # input varies.
    tla += case('Claims', ['s'], [((s,), int(rows[(s, 0, 0, 0)][4] != 33)) for s in range(5)])
    tla += case('Acquires', ['b'], [((b,), int(rows[(0, 0, b, 0)][4] != 33)) for b in range(2)])
    tla += case('Decides', ['f'], [((f,), rows[(0, f, 0, 0)][6]) for f in range(2)])
    tla += case('Classify', ['o'], [((o,), rows[(0, 0, 0, o)][5]) for o in range(4)])
    tla += case('Poisons', ['o'], [((o,), rows[(0, 0, 0, o)][8]) for o in range(4)])
    tla += '==================================================================\n'
    lean = '-- Generated from the real C provider by tools/formal/cancellation.py; do not edit.\n'
    lean += 'import Std\nnamespace JevBushCancellation\n'
    lean += 'def cancelDomain : List (List Nat) := ' + str(CANCEL_DOMAIN) + '\n'
    lean += 'def cancelRows : List (List Nat) := ' + str(data['cancel']) + '\n'
    lean += 'def runDomain : List (List Nat) := ' + str(RUN_DOMAIN) + '\n'
    lean += 'def runRows : List (List Nat) := ' + str(data['run']) + '\n'
    for key in RACES:
        lean += 'def ' + re.sub(r'_(.)', lambda m: m[1].upper(), key) + ' : List Nat := '
        lean += str(data[key]) + '\n'
    lean += 'end JevBushCancellation\n'
    return {'CancelData.tla': tla, 'CancelData.lean': lean}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review cancellation source/model mapping: ' + file)


def proofs(args):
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

    require(recorded('lean-data', [lean, '-o', output / 'CancelData.olean',
                                   MODEL / 'CancelData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'Cancellation.lean'], env=env)
    require(result)
    theorems = len(re.findall(r'^theorem ', (MODEL / 'Cancellation.lean').read_text(encoding='utf-8'),
                              re.M))
    if result.stdout.count('does not depend on any axioms') != theorems:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': theorems, 'axioms': []})
    # Delete one exported row: the coverage proof, not parsing, must fail.
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'CancelData.lean').read_text(encoding='utf-8')
    mutated = text.replace('[[0, 0, 1, 1, 0], ', '[', 1)
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'CancelData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'CancelData.olean',
                                         folder / 'CancelData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'Cancellation.lean'],
                      env=dict(env, LEAN_PATH=str(folder)))
    lines = (MODEL / 'Cancellation.lean').read_text(encoding='utf-8').splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('theorem fullCoverage'))
    coverage = next(i for i in range(start, len(lines)) if 'by decide' in lines[i]) + 1
    if (not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout
            or 'Cancellation.lean:' + str(coverage) + ':' not in result.stdout):
        raise ValueError('Lean missing-row proof did not fail as intended')
    report['checks'].append({'name': 'Lean missing row', 'rejected': True})
    for check in json.loads((MODEL / 'checks.json').read_text(encoding='utf-8')):
        name = check['name']
        start = time.monotonic()
        result = recorded(name, [java, '-Xmx1g', '-XX:+UseParallelGC', '-cp', jar, 'tlc2.TLC',
                                '-workers', '1', '-seed', '20261202', '-fp', '0', '-metadir',
                                output / name, '-config', MODEL / (name + '.cfg'),
                                MODEL / 'Cancellation.tla'])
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
                raise ValueError('Cancellation trace missed ordered trigger: ' + name) from error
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
    parser.add_argument('--output',
                        default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-cancellation'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated cancellation decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Cancellation C decisions and source mapping match')


if __name__ == '__main__':
    main()
