#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/formal/logger.py; shared-component candidate.
"""Check logger guards and teardown ownership against C, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/logger'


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
    domain = [[w,d,s] for w in (0,1,63,2**32-2,2**32-1)
              for d in range(65) for s in range(2)]
    if data['domain'] != domain or [r[:3] for r in data['rows']] != domain:
        raise ValueError('Missing logger full domain')
    lean = 'import Std\nnamespace JevBushLogger\n'
    lean += 'def domain : List (List Nat) := '+str(data['domain'])+'\n'
    lean += 'def rows : List (List Nat) := '+str(data['rows'])+'\n'
    for key in ('edges','order','seen','uint_max'):
        lean += 'def '+('uintMax' if key == 'uint_max' else key)+' : Nat := '+str(data[key])+'\n'
    lean += 'end JevBushLogger\n'
    return {'LoggerData.lean':lean}


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review logger source/model mapping: ' + file)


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

    require(recorded('lean-data', [lean, '-o', output / 'LoggerData.olean', MODEL / 'LoggerData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, MODEL / 'Logger.lean'], env=env)
    require(result)
    dependencies = re.findall(r"(?:does not depend on any axioms|depends on axioms: \[[^\]]*\])", result.stdout)
    if len(dependencies) != 11 or any(d.startswith('depends') and
            d not in ('depends on axioms: [propext]', 'depends on axioms: [propext, Quot.sound]')
            for d in dependencies):
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': 11, 'dependencies': dependencies})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'LoggerData.lean').read_text(encoding='utf-8')
    mutated = text.replace('[0, 0, 0, 1, 1, 0, 1, 1], ', '', 1)
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'LoggerData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '-o', folder / 'LoggerData.olean',
                                         folder / 'LoggerData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, MODEL / 'Logger.lean'],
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
                                MODEL / 'Logger.tla'])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif case['expect'] == 'Progress':
            if result.returncode != 13 or 'Temporal properties were violated' not in log:
                raise ValueError('Wrong liveness mutation disposition: '+name+'\n'+log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + case['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        events = re.findall(r'event = "([^"]+)"', log)
        cursor = 0
        for trigger in case.get('events', []):
            try:
                cursor = events.index(trigger, cursor)+1
            except ValueError as error:
                raise ValueError('Logger trace missed ordered trigger: '+name) from error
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
    parser.add_argument('--output', default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-logger-proof'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated logger decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Logger C guards and source mapping match')


if __name__ == '__main__':
    main()
