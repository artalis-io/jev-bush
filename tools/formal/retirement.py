#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 1354ea0 tools/formal/retirement.py; shared-component candidate.
"""Check one serving ownership lifecycle against C decisions, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/retirement'


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          encoding='utf-8', timeout=180, **kwargs)


def require(result):
    if result.returncode:
        print((result.stdout + result.stderr)[-30000:])
        result.check_returncode()


def generated(driver):
    result = run([driver])
    require(result)
    data = json.loads(result.stdout)
    # Full domains are independent of observed exports, not inferred from them.
    if [r[0] for r in data['retirement']] != list(range(8)):
        raise ValueError('Missing retirement guard input')
    if [r[0] for r in data['lookup']] != list(range(4)):
        raise ValueError('Missing lookup guard input')
    if data['retirement_domain'] != list(range(8)) or data['lookup_domain'] != list(range(4)):
        raise ValueError('Exported full guard domains changed')
    lean = 'import Std\nnamespace JevBushRetirement\n'
    lean += 'def retirementDomain : List Nat := ' + str(data['retirement_domain']) + '\n'
    lean += 'def lookupDomain : List Nat := ' + str(data['lookup_domain']) + '\n'
    for key, typ in [('retirement', 'Nat × Nat × Nat'), ('lookup', 'Nat × Nat')]:
        lean += 'def ' + key + ' : List (' + typ + ') := ['
        lean += ', '.join('(' + ', '.join(map(str, row)) + ')' for row in data[key]) + ']\n'
    lean += 'end JevBushRetirement\n'
    tla = '----------------------- MODULE RetireData -----------------------\nEXTENDS Naturals\n'
    for key, name in [('retirement', 'ReleaseDecision'), ('lookup', 'LookupDecision')]:
        tla += name + '(s) == CASE ' + '\n [] '.join(
            's = ' + str(row[0]) + ' -> ' + str(row[1]) for row in data[key]) + '\n'
    tla += '==================================================================\n'
    return {'RetireData.lean': lean, 'RetireData.tla': tla}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review retirement source/model mapping: ' + file)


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

    require(recorded('lean-data', [lean, '-o', output / 'RetireData.olean', MODEL / 'RetireData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'Retirement.lean'], env=env)
    require(result)
    if result.stdout.count('does not depend on any axioms') != 6:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': 6, 'axioms': []})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'RetireData.lean').read_text(encoding='utf-8')
    mutated = text.replace('(7, 1, 1)', '')  # last row: remove its leading comma too
    mutated = mutated.replace(', ]', ']')
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'RetireData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'RetireData.olean',
                                         folder / 'RetireData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'Retirement.lean'],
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
                                MODEL / 'Retirement.tla'])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + case['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        if name == 'MC_Buggy_Early':
            if not (0 <= log.find('event = "CloseFailure"') < log.find('event = "Poll"')):
                raise ValueError('Early-release counterexample did not cross failed cleanup')
        if name == 'MC_Buggy_Stale':
            events = re.findall(r'event = "([^"]+)"', log)
            admissions = [i for i, e in enumerate(events) if e == 'Admit']
            if len(admissions) < 2 or not (events.index('Poll') < admissions[-1] < events.index('StaleEffect')):
                raise ValueError('Stale counterexample did not cross retirement and reuse')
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
    parser.add_argument('--output', default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-retirement'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated retirement decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Serving retirement/lookup C decision exports and source mapping match')


if __name__ == '__main__':
    main()
