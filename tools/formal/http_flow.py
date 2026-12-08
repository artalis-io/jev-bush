#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 tools/formal/http_flow.py; shared-component candidate.
# Adapted: tool pins from formal/tools.json and JB_* variables; the export adds
# the stall table (StallDecision for TLA) and the collection table; ordered
# counterexample triggers and property (liveness) dispositions come from
# checks.json as in the ring scope.
"""Check HTTP flow against real pump decisions, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/http-flow'


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=180, **kwargs)


def require(result):
    if result.returncode:
        print((result.stdout + result.stderr)[-30000:])
        result.check_returncode()


def generated(driver):
    result = run([driver, '--export'])
    require(result)
    data = json.loads(result.stdout)
    if data['domain'] != list(range(14)) or [r[0] for r in data['rows']] != list(range(14)):
        raise ValueError('Missing HTTP write input or full domain')
    if data['statuses'] != [0,1,2,3,4,5,99]:
        raise ValueError('Transport status domain changed; review defaults and model')
    if [r[0] for r in data['stall']] != list(range(8)) or [r[0] for r in data['collect']] != list(range(5)) \
            or [r[0] for r in data['fail']] != list(range(2)):
        raise ValueError('Missing stall, collection or failure domain')
    lean = 'import Std\nnamespace JevBushHttpFlow\n'
    lean += 'def domain : List Nat := ' + str(data['domain']) + '\n'
    lean += 'def statuses : List Nat := ' + str(data['statuses']) + '\n'
    lean += 'def rows : List (Nat × Nat × Nat × Nat × Nat) := ['
    lean += ', '.join('(' + ', '.join(map(str, row)) + ')' for row in data['rows']) + ']\n'
    lean += 'def stall : List (List Nat) := ' + str(data['stall']) + '\n'
    lean += 'def collect : List (List Nat) := ' + str(data['collect']) + '\n'
    lean += 'def fail : List (List Nat) := ' + str(data['fail']) + '\n'
    lean += 'end JevBushHttpFlow\n'
    tla = '----------------------- MODULE FlowData -----------------------\nEXTENDS Naturals\n'
    for name, column in [('KeepDecision',1),('FinishDecision',2),('AbortDecision',3)]:
        tla += name + '(s) == CASE ' + '\n [] '.join(
            's = ' + str(row[0]) + ' -> ' + str(row[column]) for row in data['rows']) + '\n'
    tla += 'StallDecision(s) == CASE ' + '\n [] '.join(
        's = ' + str(row[0]) + ' -> ' + str(row[1]) for row in data['stall']) + '\n'
    tla += '==================================================================\n'
    return {'FlowData.lean': lean, 'FlowData.tla': tla}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review HTTP flow source/model mapping: ' + file)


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

    require(recorded('lean-data', [lean, '-o', output / 'FlowData.olean', MODEL / 'FlowData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'HttpFlow.lean'], env=env)
    require(result)
    if result.stdout.count('does not depend on any axioms') != 9 or 'depends on axioms' in result.stdout:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': 9, 'axioms': []})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'FlowData.lean').read_text(encoding='utf-8')
    mutated = text.replace('(8, 1, 0, 1, 1), ', '')
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'FlowData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'FlowData.olean',
                                         folder / 'FlowData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'HttpFlow.lean'],
                      env=dict(env, LEAN_PATH=str(folder)))
    if not result.returncode or "tactic 'decide' proved that the proposition" not in result.stdout:
        raise ValueError('Lean missing-row proof did not fail as intended')
    report['checks'].append({'name': 'Lean missing row', 'rejected': True})
    for case in json.loads((MODEL / 'checks.json').read_text(encoding='utf-8')):
        name = case['name']
        start = time.monotonic()
        result = recorded(name, [java, '-Xmx1g', '-XX:+UseParallelGC', '-cp', jar, 'tlc2.TLC',
                                '-workers', '1', '-seed', '20261202', '-fp', '0', '-metadir',
                                output / name, '-config', MODEL / (name + '.cfg'),
                                MODEL / 'HttpFlow.tla'])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif case.get('property'):
            if result.returncode != 13 or 'Temporal properties were violated' not in log:
                raise ValueError('Wrong liveness disposition: ' + name + '\n' + log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + case['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        events = re.findall(r'event = "([^"]+)"', log)
        cursor = 0
        for trigger in case.get('events', []):
            try:
                cursor = events.index(trigger, cursor)+1
            except ValueError as error:
                raise ValueError('HTTP counterexample missed the ordered trigger: '+name) from error
        match = re.search(r'([\d,]+) states generated, ([\d,]+) distinct states found', log)
        report['checks'].append({'name': name, 'expected': case['expect'],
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
    parser.add_argument('--output', default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-http-flow'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated HTTP flow decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('HTTP pump decisions and source mapping match')


if __name__ == '__main__':
    main()
