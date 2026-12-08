#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/qualify_service.py; shared-component candidate.
# Adapted: jev-bush@ template and JB_SERVE_* environment; staged `make
# install-serving` trees instead of a GPU release; CPU worker with explicit
# OpenMP placement; System One decision probe; no GPU guard, prefix-cache
# budget or broken-provider drill.
"""Throwaway Linux user-systemd qualification of the jev-bush@ service.

A documented manual procedure the maintainer runs (docs/serving-qualification.md).
It installs a new instance jev-bush@qual-<random> from a staged install
(`make install-serving DESTDIR=...`, built here unless --stage is given) into
~/.local/share/jev-bush/<instance>/releases/{a,b}, writes the instance's
environment file and 0600 key, checks the configuration with --check-config,
activates release a through deploy/activate.sh, checks READY/STATUS, health
and one decision, SIGKILLs the main PID to check Restart=on-failure, activates
release b, rolls back to a, stops cleanly and removes everything it created.

It refuses to run unless --yes-i-own-this-host is given, on anything but Linux
with a user systemd manager, and if any path or unit of its instance already
exists. It never touches another instance, the shared template or a port it
did not choose. An independent systemd timer stops the instance if this
controller dies."""
import argparse
import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualify_http import (ROOT, build_identity, canonical, model_identity,  # noqa: E402
                          without_model)

TEMPLATE = 'jev-bush@.service'


def command(*args, check=True, timeout=360, **kwargs):
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=timeout,
                          **kwargs)


def ctl(*args, **kwargs):
    return command('systemctl', '--user', *args, **kwargs)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(release):
    """Write SHA256SUMS over every file; return the trusted digest of SHA256SUMS."""
    lines = []
    for path in sorted(p for p in release.rglob('*') if p.is_file()):
        name = path.relative_to(release).as_posix()
        if name != 'SHA256SUMS':
            lines.append(f'{sha256(path)}  {name}\n')
    (release / 'SHA256SUMS').write_text(''.join(lines))
    return sha256(release / 'SHA256SUMS')


def stage(args, scratch):
    """A staged install: bin/jb-serve and share/jev-bush/ under one root."""
    if args.stage:
        return args.stage.resolve(strict=True), dict(source='--stage', path=str(args.stage))
    destdir = scratch / 'stage'
    command('make', '-C', str(ROOT), 'install-serving', f'DESTDIR={destdir}', 'PREFIX=/release',
            timeout=1800)
    return destdir / 'release', dict(source='make install-serving',
                                     command=f'make install-serving DESTDIR={destdir} '
                                             'PREFIX=/release')


def release_from(root, destination, label, adjustments):
    shutil.copytree(root, destination, symlinks=False)
    (destination / 'RELEASE').write_text(label + '\n')  # distinct sums for a and b
    for required in ('bin/jb-serve', 'share/jev-bush/activate.sh',
                     'share/jev-bush/' + TEMPLATE):
        if not (destination / required).is_file():
            raise RuntimeError('Staged release lacks ' + required)
    return seal(destination)


def http_request(port, key, path, body=None, timeout=60):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        headers = {'Authorization': 'Bearer ' + key} if key else {}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        c.request('POST' if body is not None else 'GET', path, body, headers)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--yes-i-own-this-host', action='store_true', dest='confirmed',
                   help='required: this host and its user systemd manager are yours to test on')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--threads', type=int, required=True, help='OMP_NUM_THREADS for the service')
    p.add_argument('--omp-places', default='cores')
    p.add_argument('--omp-proc-bind', default='close')
    p.add_argument('--stage', type=Path,
                   help='staged install root holding bin/jb-serve and share/jev-bush/ '
                        '(default: make install-serving into a scratch directory)')
    p.add_argument('--tokenizer-sha256')
    p.add_argument('--weights-sha256')
    p.add_argument('--report', type=Path)
    p.add_argument('--ready-timeout', type=int, default=900)
    a = p.parse_args()
    if not a.confirmed:
        p.error('Refusing: pass --yes-i-own-this-host to install and remove a throwaway '
                'user service on this host')
    if sys.platform != 'linux':
        p.error('Linux with a user systemd manager is required')
    if os.geteuid() == 0:
        p.error('Run as the unprivileged service owner, not root')
    for tool in ('systemctl', 'systemd-run', 'flock', 'sha256sum', 'realpath', 'curl', 'sh'):
        if not shutil.which(tool):
            p.error('Missing prerequisite: ' + tool)
    if ctl('show-environment', check=False).returncode:
        p.error('No user systemd manager (systemctl --user) in this session')
    model = a.model.resolve(strict=True)
    stamp = datetime.date.today().isoformat()
    a.report = (a.report or ROOT / '.build/qualification' /
                f'service-qualification-{stamp}.json').resolve()
    if a.report.exists():
        p.error(f'{a.report} exists; choose another --report')

    name = 'qual-' + secrets.token_hex(5)
    unit = f'jev-bush@{name}.service'
    timer = f'jev-bush-cleanup-{name}'
    config_home = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
    base = Path.home() / '.local/share/jev-bush' / name
    env = config_home / 'jev-bush' / (name + '.env')
    keyfile = config_home / 'jev-bush' / (name + '.key')
    fragment = config_home / 'systemd/user' / unit  # instance-specific; the template is untouched
    if any(x.exists() or x.is_symlink() for x in (base, env, keyfile, fragment)):
        p.error('Instance paths already exist; refusing to touch them')
    if ctl('show', unit, '-p', 'LoadState', '--value', check=False).stdout.strip() not in \
            ('not-found', ''):
        p.error(unit + ' is already known to systemd; refusing')

    identity = model_identity(model, a.tokenizer_sha256, a.weights_sha256)
    key = secrets.token_urlsafe(32)
    events, adjustments = [], set()
    report = dict(format_version=1, tool='tools/qualify_service.py', date=stamp, instance=name,
                  unit=unit, model=identity, events=events, passed=False,
                  placement={'OMP_NUM_THREADS': str(a.threads), 'OMP_PLACES': a.omp_places,
                             'OMP_PROC_BIND': a.omp_proc_bind},
                  build=build_identity(ROOT / 'jb-serve', None)
                  if (ROOT / 'jb-serve').exists() else None,
                  reboot_executed=False)
    created = dict(base=False, env=False, key=False, fragment=False, timer=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    report['port'] = port
    expected = {}
    example = json.loads((ROOT / 'examples/request.json').read_text())
    probe_body = json.dumps(dict(model='jev-latest', **example), separators=(',', ':')).encode()

    def state():
        text = ctl('show', unit, '-p', 'MainPID', '-p', 'NRestarts', '-p', 'ActiveState',
                   '-p', 'StatusText', '-p', 'MemoryCurrent', '-p', 'CPUUsageNSec',
                   check=False).stdout
        return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)

    def probe():
        status, body = http_request(port, key, '/v1/systemone', probe_body, timeout=900)
        if status != 200:
            raise RuntimeError('Decision probe answered HTTP %d' % status)
        answer = canonical(without_model(json.loads(body)))
        expected.setdefault('answer', answer)
        if answer != expected['answer']:
            raise RuntimeError('Decision probe changed across restart/activation')
        report['probe_sha256'] = hashlib.sha256(answer.encode()).hexdigest()

    def ready(release, previous_pid=None):
        started = time.monotonic()
        unready = False
        while time.monotonic() - started < a.ready_timeout:
            v = state()
            try:
                up = http_request(port, '', '/health/ready', timeout=5)[0] == 200
            except OSError:
                up = False
            unready |= not up
            if up and v.get('ActiveState') == 'active' and v.get('MainPID', '0') != '0' and \
                    v['MainPID'] != previous_pid:
                exe = Path('/proc') / v['MainPID'] / 'exe'
                if exe.resolve() != (release / 'bin/jb-serve').resolve():
                    raise RuntimeError('Running executable is not the selected release')
                if v.get('StatusText') != f'Serving 127.0.0.1:{port}':
                    raise RuntimeError('Unexpected STATUS: ' + v.get('StatusText', ''))
                status, body = http_request(port, '', '/health')
                if status != 200 or json.loads(body) != {'status': 'ok'}:
                    raise RuntimeError('/health is not ok')
                return dict(v, http_unready_observed=unready,
                            seconds=round(time.monotonic() - started, 3),
                            release=release.name)
            time.sleep(.5)
        raise RuntimeError('Readiness timed out')

    def activate(release, sums):
        ctl('reset-failed', unit, check=False)  # the qualification's own starts are expected
        result = command('sh', str(release / 'share/jev-bush/activate.sh'), name,
                         str(release), sums, check=False, timeout=a.ready_timeout + 120)
        if result.returncode:
            raise RuntimeError('activate.sh failed: ' + result.stderr[-2000:])

    try:
        with tempfile.TemporaryDirectory(prefix='jb-qualify-service-') as scratch:
            root, report['stage'] = stage(a, Path(scratch))
            (base / 'releases').mkdir(parents=True)
            created['base'] = True
            sums = {label: release_from(root, base / 'releases' / label, label, adjustments)
                    for label in ('a', 'b')}
        first, second = base / 'releases/a', base / 'releases/b'
        report['releases'] = {label: dict(sums_sha256=value,
                                          jb_serve_sha256=sha256(base / 'releases' / label /
                                                                 'bin/jb-serve'))
                              for label, value in sums.items()}
        env.parent.mkdir(parents=True, exist_ok=True)
        values = dict(JB_SERVE_MODEL=str(model), JB_TOKENIZER_SHA256=identity['tokenizer_sha256'],
                      JB_WEIGHTS_SHA256=','.join(identity['weights_sha256']),
                      JB_SERVE_PORT=str(port), JB_SERVE_BUILD_ID='qualification', **report['placement'])
        if any(ch in v for v in values.values() for ch in '\n\r"\\%$'):
            raise RuntimeError('Unsupported EnvironmentFile value; use a simple path')
        descriptor = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created['env'] = True
        with os.fdopen(descriptor, 'w') as f:
            f.write(''.join(f'{k}="{v}"\n' for k, v in values.items()))
        descriptor = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created['key'] = True
        with os.fdopen(descriptor, 'w') as f:
            f.write(key + '\n')
        fragment.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(first / 'share/jev-bush' / TEMPLATE, fragment)
        created['fragment'] = True
        ctl('daemon-reload')
        command('systemd-run', '--user', '--quiet', '--collect', '--on-active=60min',
                '--unit=' + timer, shutil.which('systemctl'), '--user', 'stop', unit)
        created['timer'] = True

        check = command('systemd-run', '--user', '--quiet', '--wait', '--pipe', '--collect',
                        f'--property=EnvironmentFile={env}',
                        f'--property=LoadCredential=api-key:{keyfile}',
                        str(first / 'bin/jb-serve'), '--check-config', timeout=120)
        checked = json.loads(check.stdout.strip().splitlines()[-1])
        if checked.get('status') != 'valid' or checked.get('port') != port:
            raise RuntimeError('--check-config did not validate the instance')
        events.append(dict(step='check-config', result=checked))

        activate(first, sums['a'])
        v = ready(first)
        probe()
        events.append(dict(step='initial', **v))

        old = v['MainPID']
        os.kill(int(old), signal.SIGKILL)  # the worker this run started
        v = ready(first, old)
        if int(v['NRestarts']) < 1:
            raise RuntimeError('The crash was not restarted by Restart=on-failure')
        probe()
        events.append(dict(step='crash-restart', **v))

        activate(second, sums['b'])
        v = ready(second)
        probe()
        events.append(dict(step='activate-second', **v))

        activate(first, sums['a'])
        v = ready(first)
        probe()
        if (base / 'current').resolve() != first.resolve():
            raise RuntimeError('Rollback did not select release a')
        events.append(dict(step='rollback', **v))

        ctl('stop', unit, timeout=120)
        if state().get('MainPID', '0') != '0':
            raise RuntimeError('A clean stop left the worker running')
        events.append(dict(step='clean-stop'))
        report['passed'] = True
    except Exception as error:
        report['failure'] = f'{type(error).__name__}: {error}'[:2000]
    finally:
        # Only this run's instance; never another unit or the shared template.
        if created['fragment']:
            ctl('stop', unit, check=False, timeout=120)
        stopped = state().get('MainPID', '0') == '0'
        report['cleanup_worker_stopped'] = stopped
        if stopped:
            if created['timer']:
                ctl('stop', timer + '.timer', timer + '.service', check=False, timeout=30)
            for path, flag in ((fragment, 'fragment'), (env, 'env'), (keyfile, 'key')):
                if created[flag]:
                    path.unlink(missing_ok=True)
            ctl('daemon-reload', check=False)
            ctl('reset-failed', unit, check=False)
            if created['base']:
                shutil.rmtree(base, ignore_errors=True)
            report['cleanup_removed'] = not any(x.exists() for x in (base, env, keyfile, fragment))
        else:
            # Leave the independent timer to stop it and the files for inspection.
            report['cleanup_removed'] = False
        report['passed'] = report['passed'] and stopped and report['cleanup_removed']
        report['layout_adjustments'] = sorted(adjustments)
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + '\n')
        a.report.with_suffix('.md').write_text(markdown(report))
    print(json.dumps(dict(passed=report['passed'], report=str(a.report))))
    raise SystemExit(0 if report['passed'] else 1)


def markdown(report):
    lines = [f'# Service qualification — {report["date"]}', '',
             f'Throwaway instance `{report["unit"]}` on port {report.get("port")}. '
             f'**Result: {"passed" if report["passed"] else "FAILED"}**'
             + (f' — {report["failure"]}' if report.get('failure') else '') + '.', '',
             '| Step | Release | MainPID | NRestarts | Unready seen | Seconds |',
             '| --- | --- | --- | --- | --- | --- |']
    for e in report['events']:
        lines.append(f'| {e["step"]} | {e.get("release", "")} | {e.get("MainPID", "")} | '
                     f'{e.get("NRestarts", "")} | {e.get("http_unready_observed", "")} | '
                     f'{e.get("seconds", "")} |')
    lines += ['', f'Cleanup: worker stopped {report.get("cleanup_worker_stopped")}, files '
              f'removed {report.get("cleanup_removed")}. Decision probe sha256 '
              f'`{report.get("probe_sha256", "")}` was identical after every restart and '
              'activation.']
    if report.get('layout_adjustments'):
        lines += ['', 'Layout adjustments made to the staged release:', '']
        lines += [f'- {x}' for x in report['layout_adjustments']]
    lines += ['', 'Not exercised: host reboot, lingering/boot start, the hardening drop-in, '
              'watchdog expiry, a failing release start.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
