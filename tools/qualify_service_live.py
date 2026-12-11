#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Live checks of the jev-bush@ user service (docs/design/cuda-serving.md §4).

A documented manual procedure, like tools/qualify_service.py, whose helpers it
uses: throwaway instances live-<random>-{a,b,u} installed from a staged
`make install-serving` tree, activated through deploy/activate.sh under the
shipped unit template, each on a loopback port the kernel picked, and all
removed at the end. Four checks:

  unusable  The `u` instance runs the fault host (test/serve_fault_host.c:
            jb-serve's own main over the provider double) as its jb-serve. A
            "__poison__" request gets 503, the process exits 1 by itself
            (Result=exit-code), and Restart=on-failure starts it again no
            sooner than RestartSec; a decision then succeeds.
  affinity  Units `a` and `b` run the model with a CPUAffinity= drop-in each
            (--cpus-a, --cpus-b, disjoint) and OMP_NUM_THREADS equal to their
            set's size. Every thread's affinity is its unit's set, and while
            both serve decisions every sampled thread last ran inside it.
  proxy     HAProxy (the pinned image, a throwaway container on the host
            network, the operations guide's backend) in front of `a` and `b`.
            While --clients clients send decisions through it, each unit in
            turn is set to drain, waited idle, restarted, waited ready and set
            ready again. No client may see a 503 or a transport error; every
            200 must equal the first answer.
  watchdog  Unit `a` is SIGSTOPped. systemd must time it out after WatchdogSec
            (Result=watchdog), end it, restart it no sooner than RestartSec,
            and the new process must serve the same answer.

Times are read from the unit's state (SubState, Result, NRestarts, MainPID)
polled every 0.1 s on the monotonic clock, so the receipt does not depend on
the user journal; the journal's lines are attached when readable.

It refuses to run unless --yes-i-own-this-host is given, on anything but Linux
with a user systemd manager and docker (for the proxy check), and if any path
or unit of its instances exists. It never touches another instance, the
shared template or a port it did not choose. Independent systemd timers stop
the instances if this controller dies."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualify_http import ROOT, build_identity, canonical, model_identity, without_model  # noqa: E402
from qualify_service import TEMPLATE, command, ctl, http_request, release_from, stage  # noqa: E402

HAPROXY = 'haproxy@sha256:1333a4043a1ede2a5573958dc4cd640248c14f67d046b4db25b7d089ab0dc30f'
HAPROXY_VERSION = '3.2.28'
CHECKS = ('unusable', 'affinity', 'proxy', 'watchdog')
EXIT_CODES = {'1': 'exited', '2': 'killed', '3': 'dumped'}  # systemd shows CLD_* as numbers
PROPERTIES = ('MainPID', 'NRestarts', 'ActiveState', 'SubState', 'Result', 'ExecMainCode',
              'ExecMainStatus', 'StatusText')


def cpus(text):
    """A CPU list (0-15,32) as a set."""
    result = set()
    for part in text.split(','):
        low, _, high = part.partition('-')
        result.update(range(int(low), int(high or low) + 1))
    return result


def duration(text):
    """systemd's rendering of a time span (1min 15s, 500ms, 30s) in seconds."""
    total = 0.0
    for value, unit in re.findall(r'([0-9.]+)\s*(min|ms|us|s|h)', text):
        total += float(value) * dict(h=3600, min=60, s=1, ms=1e-3, us=1e-6)[unit]
    return total


def body(state=None):
    example = json.loads((ROOT / 'examples/request.json').read_text())
    if state:
        example['state'] = state
    return json.dumps(dict(model='jev-latest', **example), separators=(',', ':')).encode()


class Instance:
    """One throwaway jev-bush@ instance: release, environment, key, the
    template as its own unit file, an optional drop-in and a cleanup timer."""

    def __init__(self, name, key, environment, release_root, fault_host=None, affinity=None):
        self.name, self.key = name, key
        self.unit = f'jev-bush@{name}.service'
        self.timer = f'jev-bush-cleanup-{name}'
        config = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
        self.base = Path.home() / '.local/share/jev-bush' / name
        self.env = config / 'jev-bush' / (name + '.env')
        self.keyfile = config / 'jev-bush' / (name + '.key')
        self.fragment = config / 'systemd/user' / self.unit
        self.dropin = config / 'systemd/user' / (self.unit + '.d')
        self.environment, self.release_root = environment, release_root
        self.fault_host, self.affinity = fault_host, affinity
        self.created = False
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.environment['JB_SERVE_PORT'] = str(self.port)

    def paths(self):
        return (self.base, self.env, self.keyfile, self.fragment, self.dropin)

    def free(self):
        known = ctl('show', self.unit, '-p', 'LoadState', '--value', check=False).stdout.strip()
        return not any(p.exists() or p.is_symlink() for p in self.paths()) and \
            known in ('not-found', '')

    def install(self):
        if not self.free():
            raise RuntimeError(f'{self.unit} or its paths exist; refusing to touch them')
        self.created = True
        (self.base / 'releases').mkdir(parents=True)
        release = self.base / 'releases/a'
        self.sums = release_from(self.release_root, release, self.name, set())
        if self.fault_host:
            # The fault host stands in for jb-serve under the same unit.
            shutil.copyfile(self.fault_host, release / 'bin/jb-serve')
            (release / 'bin/jb-serve').chmod(0o755)
            from qualify_service import seal
            self.sums = seal(release)
        self.release = release
        if any(ch in v for v in self.environment.values() for ch in '\n\r"\\%$'):
            raise RuntimeError('Unsupported EnvironmentFile value; use a simple path')
        self.env.parent.mkdir(parents=True, exist_ok=True)
        for path, text in ((self.env, ''.join(f'{k}="{v}"\n'
                                              for k, v in self.environment.items())),
                           (self.keyfile, self.key + '\n')):
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'w') as f:
                f.write(text)
        self.fragment.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release / 'share/jev-bush' / TEMPLATE, self.fragment)
        if self.affinity:
            self.dropin.mkdir()
            (self.dropin / 'override.conf').write_text(
                '[Service]\nCPUAffinity=' + ' '.join(str(c) for c in sorted(self.affinity)) + '\n')
        ctl('daemon-reload')
        command('systemd-run', '--user', '--quiet', '--collect', '--on-active=180min',
                '--unit=' + self.timer, shutil.which('systemctl'), '--user', 'stop', self.unit)

    def activate(self, timeout):
        result = command('sh', str(self.release / 'share/jev-bush/activate.sh'), self.name,
                         str(self.release), self.sums, check=False, timeout=timeout + 120)
        if result.returncode:
            raise RuntimeError(f'activate.sh {self.name} failed: ' + result.stderr[-2000:])

    def state(self):
        text = ctl('show', self.unit, *[f'-p{p}' for p in PROPERTIES], check=False).stdout
        return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)

    def timing(self):
        text = ctl('show', self.unit, '-pWatchdogUSec', '-pRestartUSec', '-pTimeoutStopUSec',
                   check=False).stdout
        values = dict(line.split('=', 1) for line in text.splitlines() if '=' in line)
        return {k: duration(v) for k, v in values.items()}

    def ready(self, timeout, previous_pid=None):
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            v = self.state()
            try:
                up = http_request(self.port, '', '/health/ready', timeout=5)[0] == 200
            except OSError:
                up = False
            if up and v.get('ActiveState') == 'active' and v.get('MainPID', '0') != '0' and \
                    v['MainPID'] != previous_pid:
                if Path(f'/proc/{v["MainPID"]}/exe').resolve() != \
                        (self.release / 'bin/jb-serve').resolve():
                    raise RuntimeError('Running executable is not the selected release')
                return dict(v, seconds=round(time.monotonic() - started, 3))
            time.sleep(.25)
        raise RuntimeError(f'{self.name}: readiness timed out')

    def decide(self, payload, timeout=900):
        status, data = http_request(self.port, self.key, '/v1/systemone', payload, timeout=timeout)
        return status, data

    def journal(self, since):
        r = command('journalctl', '--user', '-u', self.unit, '--no-pager', '-o', 'short-monotonic',
                    '--since', f'@{int(since)}', check=False, timeout=60)
        return r.stdout.splitlines()[-60:] if not r.returncode else None

    def remove(self):
        if not self.created:
            return True
        ctl('stop', self.unit, check=False, timeout=120)
        stopped = self.state().get('MainPID', '0') == '0'
        if stopped:
            ctl('stop', self.timer + '.timer', self.timer + '.service', check=False, timeout=30)
            for path in (self.fragment, self.env, self.keyfile):
                path.unlink(missing_ok=True)
            shutil.rmtree(self.dropin, ignore_errors=True)
            ctl('daemon-reload', check=False)
            ctl('reset-failed', self.unit, check=False)
            shutil.rmtree(self.base, ignore_errors=True)
        return stopped and not any(p.exists() for p in self.paths())


def watch(instance, until, seconds, step=.1):
    """Poll the unit's state; record each new SubState, Result and MainPID
    with the monotonic time. Stops when until(trace) is true."""
    trace, last = [], None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        v = instance.state()
        key = (v.get('SubState'), v.get('Result'), v.get('MainPID'), v.get('NRestarts'))
        if key != last:
            trace.append(dict(t=time.monotonic(), **{k: v.get(k) for k in PROPERTIES
                                                     if k != 'StatusText'}))
            last = key
            if until(trace):
                return trace
        time.sleep(step)
    raise RuntimeError(f'{instance.name}: the expected restart did not happen within '
                       f'{seconds:.0f} s: {json.dumps(trace)[-1500:]}')


def first(trace, predicate):
    return next((e['t'] for e in trace if predicate(e)), None)


def restart_facts(trace, before, previous_pid, timing):
    """The restart: old process gone, NRestarts up by one, RestartSec honoured."""
    restarted = first(trace, lambda e: e['SubState'] == 'auto-restart')
    starting = first(trace, lambda e: e['t'] > (restarted or 0) and
                     e['SubState'] in ('start-pre', 'start', 'running'))
    final = trace[-1]
    facts = dict(
        auto_restart_at=restarted, start_at=starting,
        restart_delay_seconds=(starting - restarted) if restarted and starting else None,
        restart_sec=timing['RestartUSec'],
        nrestarts=(int(before['NRestarts']), int(final['NRestarts'])),
        main_pid=(previous_pid, final['MainPID']),
        old_process_gone=not Path(f'/proc/{previous_pid}').exists(),
        results=sorted({e['Result'] for e in trace}))
    exited = [e for e in trace if e['SubState'] == 'auto-restart']
    if exited:
        code = exited[0]['ExecMainCode']
        facts['old_exit'] = dict(code=EXIT_CODES.get(code, code), status=exited[0]['ExecMainStatus'],
                                 result=exited[0]['Result'])
    facts['restarted'] = (facts['restart_delay_seconds'] is not None and
                          facts['restart_delay_seconds'] >= timing['RestartUSec'] - 0.25 and
                          facts['nrestarts'][1] == facts['nrestarts'][0] + 1 and
                          final['MainPID'] not in ('0', previous_pid) and
                          facts['old_process_gone'])
    return facts


def check_unusable(u, ready_timeout):
    u.activate(ready_timeout)
    before = u.ready(ready_timeout)
    status, _ = u.decide(body())
    if status != 200:
        raise RuntimeError(f'fault host: a decision answered HTTP {status}')
    timing = u.timing()
    pid = before['MainPID']
    sent = time.monotonic()
    status, data = u.decide(body('__poison__'), timeout=60)
    trace = watch(u, lambda t: t[-1]['SubState'] == 'running' and t[-1]['MainPID'] != pid, 120)
    after = u.ready(ready_timeout, pid)
    again, _ = u.decide(body())
    facts = restart_facts(trace, before, pid, timing)
    facts.update(poison_status=status, poison_body=data[:300].decode(errors='replace'),
                 decision_after=again, ready_after=after, trace=trace, sent_at=sent)
    old = facts.get('old_exit', {})
    facts['passed'] = (status == 503 and facts['restarted'] and again == 200 and
                       old.get('code') == 'exited' and old.get('status') == '1' and
                       old.get('result') == 'exit-code')
    return facts


def threads_of(pid):
    tasks = Path(f'/proc/{pid}/task')
    return sorted(int(t.name) for t in tasks.iterdir()) if tasks.exists() else []


def last_cpu(pid, tid):
    """The CPU a thread last ran on: field 39 of /proc/PID/task/TID/stat."""
    try:
        text = Path(f'/proc/{pid}/task/{tid}/stat').read_text()
    except OSError:
        return None
    return int(text[text.rindex(')') + 2:].split()[36])


class Load:
    """Closed-loop clients posting the example decision; every outcome kept."""

    def __init__(self, ports, key, clients, expected):
        self.ports, self.key, self.expected = ports, key, expected
        self.stop = threading.Event()
        self.outcomes, self.lock = [], threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(clients)
        self.futures = [self.pool.submit(self.client, i) for i in range(clients)]

    def client(self, index):
        payload = body()
        port = self.ports[index % len(self.ports)]
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                status, data = http_request(port, self.key, '/v1/systemone', payload, timeout=300)
                answer = canonical(without_model(json.loads(data))) if status == 200 else None
                outcome = dict(status=status, same=answer == self.expected if answer else None,
                               detail=None if status == 200 else data[:200].decode(errors='replace'))
            except (OSError, ValueError) as error:
                outcome = dict(status=None, error=f'{type(error).__name__}: {error}'[:200])
            outcome.update(t=started, seconds=round(time.monotonic() - started, 3), port=port)
            with self.lock:
                self.outcomes.append(outcome)
            if outcome.get('status') in (503, 529):
                time.sleep(1)

    def finish(self):
        self.stop.set()
        for f in self.futures:
            f.result(timeout=900)
        self.pool.shutdown()
        statuses = {}
        for o in self.outcomes:
            k = str(o.get('status') or 'error')
            statuses[k] = statuses.get(k, 0) + 1
        return dict(requests=len(self.outcomes), statuses=statuses,
                    different_answers=sum(o.get('same') is False for o in self.outcomes),
                    failures=[o for o in self.outcomes if o.get('status') != 200][:20])


def check_affinity(a, b, key, expected, seconds):
    result = {}
    for unit in (a, b):
        pid = int(unit.state()['MainPID'])
        tids = threads_of(pid)
        masks = [set(os.sched_getaffinity(tid)) for tid in tids]
        # OMP_PROC_BIND=close pins each OpenMP thread to one place while the
        # model loads, so the main thread's own mask is one CPU by then. The
        # claim: systemd applied the set, no thread's mask leaves it, and
        # together the threads cover it. Without the drop-in, OMP_PLACES=cores
        # would start both units' teams at CPU 0.
        configured = ctl('show', unit.unit, '-p', 'CPUAffinity', '--value').stdout.strip()
        result[unit.name] = dict(set=sorted(unit.affinity), threads=len(tids),
                                 configured=sorted(cpus(configured.replace(' ', ',')))
                                 if configured else [],
                                 masks_inside=all(m <= unit.affinity for m in masks),
                                 masks_cover=set().union(*masks) == unit.affinity,
                                 single_cpu_threads=sum(len(m) == 1 for m in masks),
                                 outside=[], samples=0, cpus_seen=set())
    load = Load([a.port, b.port], key, 4, expected)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for unit in (a, b):
            pid = int(unit.state()['MainPID'])
            r = result[unit.name]
            for tid in threads_of(pid):
                cpu = last_cpu(pid, tid)
                if cpu is None:
                    continue
                r['samples'] += 1
                r['cpus_seen'].add(cpu)
                if cpu not in unit.affinity and len(r['outside']) < 20:
                    r['outside'].append(dict(tid=tid, cpu=cpu))
        time.sleep(.2)
    result['load'] = load.finish()
    passed = result['load']['statuses'].get('200', 0) > 0 and \
        set(result['load']['statuses']) == {'200'} and not result['load']['different_answers']
    for unit in (a, b):
        r = result[unit.name]
        r['cpus_seen'] = sorted(r['cpus_seen'])
        passed &= (r['configured'] == r['set'] and r['masks_inside'] and r['masks_cover'] and
                   not r['outside'] and r['samples'] > 0 and r['threads'] >= len(unit.affinity))
    result['passed'] = passed
    return result


class Proxy:
    """HAProxy in a throwaway container, loopback only, with an admin socket."""

    def __init__(self, scratch, a, b):
        self.dir = scratch / 'haproxy'
        (self.dir / 'sock').mkdir(parents=True)
        self.name = 'jb-live-' + secrets.token_hex(4)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        # The operations guide's backend (docs/serving-operations.md#proxy).
        (self.dir / 'haproxy.cfg').write_text(f'''global
    stats socket /sock/admin.sock mode 600 level admin

defaults
    mode http
    timeout connect 5s
    timeout client 130s
    timeout server 125s
    timeout queue 120s

frontend decisions
    bind 127.0.0.1:{self.port}
    default_backend jev_bush

backend jev_bush
    balance leastconn
    option httpchk GET /health/ready
    http-check expect status 200
    default-server check inter 2s fall 2 rise 2 maxconn 3
    server {a.name} 127.0.0.1:{a.port}
    server {b.name} 127.0.0.1:{b.port}
''')
        self.started = False

    def start(self):
        command('docker', 'run', '-d', '--rm', '--name', self.name, '--network', 'host',
                '--user', f'{os.getuid()}:{os.getgid()}', '--read-only',
                '-v', f'{self.dir / "haproxy.cfg"}:/usr/local/etc/haproxy/haproxy.cfg:ro',
                '-v', f'{self.dir / "sock"}:/sock', HAPROXY, timeout=300)
        self.started = True
        deadline = time.monotonic() + 60
        while not (self.dir / 'sock/admin.sock').exists():
            if time.monotonic() > deadline:
                raise RuntimeError('HAProxy did not start: ' + self.logs())
            time.sleep(.2)

    def admin(self, line):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10)
            s.connect(str(self.dir / 'sock/admin.sock'))
            s.sendall(line.encode() + b'\n')
            chunks = []
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        return b''.join(chunks).decode()

    def servers(self):
        text = self.admin('show stat').lstrip('# ')
        rows = [line.split(',') for line in text.splitlines() if line]
        head = rows[0]
        return {r[1]: dict(zip(head, r)) for r in rows[1:] if r[0] == 'jev_bush' and
                r[1] not in ('FRONTEND', 'BACKEND')}

    def wait(self, server, predicate, seconds, what):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            s = self.servers()[server]
            if predicate(s):
                return s
            time.sleep(.25)
        raise RuntimeError(f'HAProxy: {server} did not become {what}: {self.servers()[server]}')

    def logs(self):
        r = command('docker', 'logs', self.name, check=False, timeout=30)
        return (r.stdout + r.stderr)[-1500:]

    def stop(self):
        if self.started:
            command('docker', 'rm', '-f', self.name, check=False, timeout=60)
        return command('docker', 'ps', '-q', '-f', f'name={self.name}', check=False,
                       timeout=30).stdout.strip() == ''


def check_proxy(proxy, units, key, expected, clients, ready_timeout):
    for unit in units:
        proxy.wait(unit.name, lambda s: s['status'] == 'UP', 30, 'UP')
    load = Load([proxy.port], key, clients, expected)
    steps = []
    try:
        time.sleep(10)  # traffic on both before the first drain
        for unit in units:
            step = dict(server=unit.name, started=time.monotonic())
            proxy.admin(f'set server jev_bush/{unit.name} state drain')
            proxy.wait(unit.name, lambda s: s['scur'] == '0' and s['qcur'] == '0', 600, 'idle')
            unit.idle(600)  # the instance retains no job either
            pid = unit.state()['MainPID']
            step['drained_seconds'] = round(time.monotonic() - step['started'], 3)
            ctl('restart', unit.unit, timeout=ready_timeout + 120)
            step['ready'] = unit.ready(ready_timeout, pid)
            proxy.admin(f'set server jev_bush/{unit.name} state ready')
            proxy.wait(unit.name, lambda s: s['status'] == 'UP', 60, 'UP')
            step['seconds'] = round(time.monotonic() - step['started'], 3)
            steps.append(step)
            time.sleep(10)  # serve on both again before the next
    finally:
        outcome = load.finish()
    served = {name: int(s['stot']) for name, s in proxy.servers().items()}
    errors = {k: v for k, v in outcome['statuses'].items() if k != '200'}
    return dict(clients=clients, steps=steps, load=outcome, served_by=served,
                passed=not errors and not outcome['different_answers'] and
                len(steps) == len(units) and all(v > 0 for v in served.values()))


def check_watchdog(a, ready_timeout, expected):
    # The proxy check's restart counts toward StartLimitBurst; start afresh.
    ctl('reset-failed', a.unit, check=False)
    before = a.ready(ready_timeout)
    timing = a.timing()
    pid = before['MainPID']
    stopped = time.monotonic()
    os.kill(int(pid), signal.SIGSTOP)  # this run's own worker
    limit = timing['WatchdogUSec'] + timing['TimeoutStopUSec'] + timing['RestartUSec'] + 60
    trace = watch(a, lambda t: t[-1]['SubState'] in ('start-pre', 'start', 'running') and
                  t[-1]['MainPID'] not in ('0', pid), limit + ready_timeout)
    after = a.ready(ready_timeout, pid)
    status, data = a.decide(body())
    same = status == 200 and canonical(without_model(json.loads(data))) == expected
    timeout_at = first(trace, lambda e: e['Result'] == 'watchdog' or
                       e['SubState'] in ('stop-watchdog', 'stop-sigterm', 'stop-sigabrt'))
    killed_at = first(trace, lambda e: e['SubState'] in ('stop-sigkill', 'final-sigkill'))
    facts = restart_facts(trace, before, pid, timing)
    facts.update(sigstop_at=stopped, watchdog_sec=timing['WatchdogUSec'],
                 timeout_stop_sec=timing['TimeoutStopUSec'],
                 timeout_after_seconds=timeout_at and round(timeout_at - stopped, 3),
                 sigkill_after_seconds=killed_at and round(killed_at - stopped, 3),
                 same_answer_after=same, ready_after=after, trace=trace)
    # jb-serve pings every WatchdogSec/2, so the stop falls up to half the
    # interval after the last ping: the timeout comes WatchdogSec/2 to
    # WatchdogSec after it.
    facts['window_seconds'] = (timing['WatchdogUSec'] / 2 - 1, timing['WatchdogUSec'] + 2)
    facts['passed'] = (facts['restarted'] and 'watchdog' in facts['results'] and same and
                       timeout_at is not None and
                       facts['window_seconds'][0] <= timeout_at - stopped <=
                       facts['window_seconds'][1])
    return facts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--yes-i-own-this-host', action='store_true', dest='confirmed',
                   help='required: this host and its user systemd manager are yours to test on')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cpus-a', default='0-15', help='CPUAffinity= of unit a')
    p.add_argument('--cpus-b', default='16-31', help='CPUAffinity= of unit b')
    p.add_argument('--fault-host', type=Path, default=ROOT / '.build/serving/serve-fault-host')
    p.add_argument('--stage', type=Path, help='staged install root (default: make install-serving)')
    p.add_argument('--checks', default=','.join(CHECKS), help='comma-separated subset of '
                   + ', '.join(CHECKS))
    p.add_argument('--clients', type=int, default=4, help='proxy check clients')
    p.add_argument('--affinity-seconds', type=int, default=60)
    p.add_argument('--tokenizer-sha256')
    p.add_argument('--weights-sha256')
    p.add_argument('--report', type=Path)
    p.add_argument('--ready-timeout', type=int, default=900)
    a = p.parse_args()
    if not a.confirmed:
        p.error('Refusing: pass --yes-i-own-this-host to install and remove throwaway user '
                'services on this host')
    if sys.platform != 'linux':
        p.error('Linux with a user systemd manager is required')
    if os.geteuid() == 0:
        p.error('Run as the unprivileged service owner, not root')
    checks = a.checks.split(',')
    if not checks or any(c not in CHECKS for c in checks):
        p.error('Unknown check in --checks')
    set_a, set_b = cpus(a.cpus_a), cpus(a.cpus_b)
    if set_a & set_b or not set_a <= os.sched_getaffinity(0) or \
            not set_b <= os.sched_getaffinity(0):
        p.error('--cpus-a and --cpus-b must be disjoint sets this process may use')
    tools = ['systemctl', 'systemd-run', 'flock', 'sha256sum', 'realpath', 'curl', 'sh']
    if 'proxy' in checks:
        tools.append('docker')
    for tool in tools:
        if not shutil.which(tool):
            p.error('Missing prerequisite: ' + tool)
    if ctl('show-environment', check=False).returncode:
        p.error('No user systemd manager (systemctl --user) in this session')
    if 'unusable' in checks and not a.fault_host.is_file():
        p.error(f'{a.fault_host} is missing: make .build/serving/serve-fault-host')
    model = a.model.resolve(strict=True)
    stamp = datetime.date.today().isoformat()
    a.report = (a.report or ROOT / '.build/qualification' /
                f'service-live-{stamp}.json').resolve()
    if a.report.exists():
        p.error(f'{a.report} exists; choose another --report')

    identity = model_identity(model, a.tokenizer_sha256, a.weights_sha256)
    key = secrets.token_urlsafe(32)
    prefix = 'live-' + secrets.token_hex(4)
    report = dict(format_version=1, tool='tools/qualify_service_live.py', date=stamp,
                  checks=checks, model=identity, passed=False, results={},
                  build=build_identity(ROOT / 'jb-serve', None)
                  if (ROOT / 'jb-serve').exists() else None,
                  host=dict(cpus=os.cpu_count(), kernel=os.uname().release),
                  proxy=dict(image=HAPROXY, version=HAPROXY_VERSION) if 'proxy' in checks else None,
                  started=datetime.datetime.now(datetime.timezone.utc).isoformat())
    instances, proxy = [], None
    wall = time.time()

    def model_environment(threads):
        return dict(JB_SERVE_MODEL=str(model), JB_TOKENIZER_SHA256=identity['tokenizer_sha256'],
                    JB_WEIGHTS_SHA256=','.join(identity['weights_sha256']),
                    JB_SERVE_BUILD_ID='live-qualification', OMP_NUM_THREADS=str(threads),
                    OMP_PLACES='cores', OMP_PROC_BIND='close')

    try:
        with tempfile.TemporaryDirectory(prefix='jb-qualify-live-') as scratch:
            scratch = Path(scratch)
            root, report['stage'] = stage(a, scratch)
            if 'unusable' in checks:
                fixture = scratch / 'fault-model'
                fixture.mkdir()
                (fixture / 'tokenizer.json').write_text('{}')
                (fixture / 'model-00001-of-00001.safetensors').write_bytes(b'\0' * 64)
                u = Instance(prefix + '-u', key, dict(
                    JB_SERVE_MODEL=str(fixture),
                    JB_TOKENIZER_SHA256=hashlib.sha256(b'{}').hexdigest(),
                    JB_WEIGHTS_SHA256='1' * 64, JB_SERVE_BUILD_ID='live-fault-host'),
                    root, fault_host=a.fault_host.resolve())
                instances.append(u)
                u.install()
                report['fault_host_sha256'] = hashlib.sha256(
                    a.fault_host.read_bytes()).hexdigest()
                report['results']['unusable'] = check_unusable(u, a.ready_timeout)
                print(json.dumps(dict(check='unusable',
                                      passed=report['results']['unusable']['passed'])), flush=True)
                report['results']['unusable']['journal'] = u.journal(wall)
                report['cleanup_u'] = u.remove()
            model_checks = [c for c in checks if c != 'unusable']
            if model_checks:
                ua = Instance(prefix + '-a', key, model_environment(len(set_a)), root,
                              affinity=set_a)
                ub = Instance(prefix + '-b', key, model_environment(len(set_b)), root,
                              affinity=set_b) if {'affinity', 'proxy'} & set(model_checks) else None
                units = [x for x in (ua, ub) if x]
                instances += units
                for unit in units:
                    unit.install()
                    unit.activate(a.ready_timeout)
                    unit.ready(a.ready_timeout)
                    unit.idle = lambda seconds, port=unit.port: idle(port, key, seconds)
                status, data = ua.decide(body())
                if status != 200:
                    raise RuntimeError(f'unit a answered HTTP {status}')
                expected = canonical(without_model(json.loads(data)))
                for unit in units:
                    # A decision ran, so the OpenMP team exists: a build without
                    # OpenMP would make every later check meaningless.
                    unit.decide(body())
                    threads = len(threads_of(int(unit.state()['MainPID'])))
                    if threads < len(unit.affinity):
                        raise RuntimeError(
                            f'{unit.name} runs {threads} threads for OMP_NUM_THREADS='
                            f'{len(unit.affinity)}: build jb-serve with OpenMP '
                            '(make OMPFLAGS=-fopenmp)')
                report['answer_sha256'] = hashlib.sha256(expected.encode()).hexdigest()
                if 'affinity' in checks:
                    report['results']['affinity'] = check_affinity(
                        ua, ub, key, expected, a.affinity_seconds)
                    print(json.dumps(dict(check='affinity',
                                          passed=report['results']['affinity']['passed'])),
                          flush=True)
                if 'proxy' in checks:
                    proxy = Proxy(scratch, ua, ub)
                    proxy.start()
                    report['results']['proxy'] = check_proxy(proxy, [ua, ub], key, expected,
                                                              a.clients, a.ready_timeout)
                    print(json.dumps(dict(check='proxy',
                                          passed=report['results']['proxy']['passed'])),
                          flush=True)
                    report['cleanup_proxy'] = proxy.stop()
                if 'watchdog' in checks:
                    report['results']['watchdog'] = check_watchdog(ua, a.ready_timeout, expected)
                    print(json.dumps(dict(check='watchdog',
                                          passed=report['results']['watchdog']['passed'])),
                          flush=True)
                    report['results']['watchdog']['journal'] = ua.journal(wall)
        report['passed'] = all(report['results'].get(c, {}).get('passed') for c in checks)
    except Exception as error:
        report['failure'] = f'{type(error).__name__}: {error}'[:2000]
    finally:
        if proxy:
            report['cleanup_proxy'] = proxy.stop()
        report['cleanup_removed'] = all([x.remove() for x in instances])
        report['passed'] = bool(report['passed'] and report['cleanup_removed'] and
                                report.get('cleanup_proxy', True))
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2, default=sorted) + '\n')
        a.report.with_suffix('.md').write_text(markdown(report))
    print(json.dumps(dict(passed=report['passed'], report=str(a.report))))
    raise SystemExit(0 if report['passed'] else 1)


def idle(port, key, seconds):
    """Wait until the instance retains no job (jb_serving_retained_jobs 0)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status, data = http_request(port, key, '/metrics', timeout=10)
        if status == 200 and re.search(rb'^jb_serving_retained_jobs 0$', data, re.M):
            return True
        time.sleep(.25)
    raise RuntimeError(f'port {port}: jobs still retained after {seconds} s')


def markdown(report):
    r = report['results']
    lines = [f'# Live service checks — {report["date"]}', '',
             f'**Result: {"passed" if report["passed"] else "FAILED"}**'
             + (f' — {report["failure"]}' if report.get('failure') else '') + '.', '',
             '| Check | Result | Evidence |', '| --- | --- | --- |']

    def verdict(name):
        return 'not run' if name not in r else 'pass' if r[name].get('passed') else 'FAIL'
    if 'unusable' in r:
        u = r['unusable']
        lines.append(f'| Unusable-session exit | {verdict("unusable")} | poison HTTP '
                     f'{u["poison_status"]}; old process {u.get("old_exit")}; restart after '
                     f'{u["restart_delay_seconds"]} s (RestartSec {u["restart_sec"]}); NRestarts '
                     f'{u["nrestarts"]}; decision after HTTP {u["decision_after"]} |')
    if 'affinity' in r:
        f = r['affinity']
        units = [k for k in f if k not in ('load', 'passed')]
        lines.append(f'| CPUAffinity= drop-ins | {verdict("affinity")} | ' + '; '.join(
            f'{k}: set {f[k]["set"][0]}–{f[k]["set"][-1]}, systemd '
            f'{"applied it" if f[k]["configured"] == f[k]["set"] else f[k]["configured"]}, '
            f'{f[k]["threads"]} threads ({f[k]["single_cpu_threads"]} pinned to one CPU), masks '
            f'{"inside" if f[k]["masks_inside"] else "OUTSIDE"} and '
            f'{"covering" if f[k]["masks_cover"] else "not covering"} the set, '
            f'{f[k]["samples"]} samples, last-run CPUs outside: {len(f[k]["outside"])}'
            for k in units) + f'; load {json.dumps(f["load"]["statuses"])} |')
    if 'proxy' in r:
        x = r['proxy']
        lines.append(f'| Rolling restart behind HAProxy | {verdict("proxy")} | {x["clients"]} '
                     f'clients, {x["load"]["requests"]} requests, statuses '
                     f'{json.dumps(x["load"]["statuses"])}, served by {json.dumps(x["served_by"])}; '
                     + ', '.join(f'{s["server"]} drained in {s["drained_seconds"]} s, back in '
                                 f'{s["seconds"]} s' for s in x['steps']) + ' |')
    if 'watchdog' in r:
        w = r['watchdog']
        lines.append(f'| Watchdog expiry | {verdict("watchdog")} | SIGSTOP; timed out after '
                     f'{w["timeout_after_seconds"]} s (WatchdogSec {w["watchdog_sec"]}, expected '
                     f'{w["window_seconds"][0]:g}–{w["window_seconds"][1]:g} s); old process '
                     f'{w.get("old_exit")}; SIGKILL '
                     f'{"after " + str(w["sigkill_after_seconds"]) + " s" if w["sigkill_after_seconds"] else "not needed"}; '
                     f'results {w["results"]}; restart after {w["restart_delay_seconds"]} s; '
                     f'same answer after: {w["same_answer_after"]} |')
    proxy = report.get('proxy')
    lines += ['', f'Model `{report["model"]["directory"]}`' if report.get('model') else '',
              f'Proxy: {proxy["image"]} (HAProxy {proxy["version"]})' if proxy else '',
              f'Cleanup: instances removed {report.get("cleanup_removed")}'
              + (f', proxy removed {report.get("cleanup_proxy")}' if proxy else '') + '.', '',
              'Throwaway user units from the shipped template, activated by deploy/activate.sh; '
              'unit state polled every 0.1 s. The fault host is jb-serve\'s main over the '
              'provider double, not the production binary.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
