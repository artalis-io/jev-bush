#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/formal/deadlines.py; shared-component candidate.
# Adapted: tool pins from formal/tools.json and JB_* variables; seven race rows
# with a kept-result column; the jb-serve durations (transport margin, ms scale,
# option cap, transport limit) are read from the sources into the Lean data.
"""Check deadline settlement, cleanup and arithmetic against C, TLC and Lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'formal/deadlines'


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
    if [r[0] for r in data['schedules']] != list(range(64)) or [r[0] for r in data['races']] != list(range(7)) or [r[0] for r in data['arithmetic']] != list(range(147)):
        raise ValueError('Missing deadlines full domain')
    if [r[0] for r in data['transport']] != list(range(35)):
        raise ValueError('Missing transport deadline domain')
    lean = 'import Std\nnamespace JevBushDeadlines\n'
    for key in ['schedules','races','arithmetic','transport']:
        lean += 'def '+key+' : List (List Nat) := '+str(data[key])+'\n'
    lean += 'def durations : List Nat := '+str(durations())+'\n'
    lean += 'end JevBushDeadlines\n'
    return {'DeadlinesData.lean':lean}


def durations():
    """[transport margin ms, ns per ms, deadline option cap ms, transport timeout limit]."""
    found = []
    for file, pattern in [
            ('apps/serve/serve.c', r'config\.transport\.request_timeout_ms = options\.deadline_ms \+ (\d+);'),
            ('apps/serve/serve.c', r'config\.deadline_ns = \(uint64_t\)options\.deadline_ms \* (\d+);'),
            ('apps/serve/serve_options.c', r'"JB_SERVE_DEADLINE_MS", &o->deadline_ms, (\d+)\)'),
            ('src/serving/transports/keel/transport.c', r'c->request_timeout_ms > (INT_MAX) \|\|')]:
        matches = re.findall(pattern, (ROOT / file).read_text(encoding='utf-8'))
        if len(matches) != 1:
            raise ValueError('Missing deadline duration binding: ' + file)
        found.append(2**31 - 1 if matches[0] == 'INT_MAX' else int(matches[0]))
    return found


def source_check():
    for path in MODEL.glob('*.lean'):
        if re.search(r'\b(?:sorry|admit)\b|^\s*axiom\b', path.read_text(encoding='utf-8'), re.M):
            raise ValueError('Unreviewed Lean assumption: ' + path.name)
    mapping = json.loads((MODEL / 'source-map.json').read_text(encoding='utf-8'))
    for file, wanted in mapping['files'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != wanted:
            raise ValueError('Review deadlines source/model mapping: ' + file)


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
              'lean_thread_stack_kib': 2048,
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

    require(recorded('lean-data', [lean, '--tstack=2048', '-o', output / 'DeadlinesData.olean', MODEL / 'DeadlinesData.lean']))
    env = dict(os.environ, LEAN_PATH=str(output))
    result = recorded('lean', [lean, '--tstack=2048', MODEL / 'Deadlines.lean'], env=env)
    require(result)
    if result.stdout.count('does not depend on any axioms') != 8 or result.stdout.count('depends on axioms: [propext, Quot.sound]') != 4:
        raise ValueError('Unexpected proof dependencies')
    report['checks'].append({'name': 'Lean', 'theorems': 12, 'finite_table_axioms': [],
                             'general_arithmetic_axioms': ['propext','Quot.sound']})
    folder = output / 'missing-row'
    folder.mkdir()
    text = (MODEL / 'DeadlinesData.lean').read_text(encoding='utf-8')
    mutated = text.replace('[0, 2, 0, 0, 1, 1, 1, 1, 1, 1, 0], ', '', 1)
    if mutated == text:
        raise ValueError('Missing-row mutation failed')
    (folder / 'DeadlinesData.lean').write_text(mutated, encoding='utf-8', newline='\n')
    require(recorded('lean-mutant-data', [lean, '--tstack=2048', '-o', folder / 'DeadlinesData.olean',
                                         folder / 'DeadlinesData.lean'], cwd=folder))
    result = recorded('lean-mutant', [lean, '--tstack=2048', MODEL / 'Deadlines.lean'],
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
                                MODEL / 'Deadlines.tla'])
        log = result.stdout + result.stderr
        if case['expect'] == 'ok':
            if result.returncode or 'Model checking completed. No error has been found.' not in log:
                raise ValueError('TLC incomplete: ' + name + '\n' + log[-20000:])
        elif result.returncode != 12 or 'Invariant ' + case['expect'] + ' is violated' not in log:
            raise ValueError('Wrong mutation/witness disposition: ' + name + '\n' + log[-20000:])
        events = re.findall(r'event = "([^"]+)"', log)
        cursor = 0
        for trigger in case.get('events', []):
            try:
                cursor = events.index(trigger, cursor)+1
            except ValueError as error:
                raise ValueError('Deadlines trace missed ordered trigger: '+name) from error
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
    parser.add_argument('--output', default=os.environ.get('JB_FORMAL_OUTPUT', '.build/formal-deadlines'))
    args = parser.parse_args()
    source_check()
    for name, text in generated(args.driver.resolve()).items():
        path = MODEL / name
        if args.generate:
            path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8') != text:
            raise ValueError('Generated deadlines decision drift: ' + name)
    if args.proofs:
        proofs(args)
    else:
        print('Deadlines C guards and source mapping match')


if __name__ == '__main__':
    main()
