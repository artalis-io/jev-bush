#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Sustained-load soak of one owned jb-serve (docs/design/cpu-serving-qualification.md §1).

The tool starts its own jb-serve in a process group it owns (tools/process_tree.py),
with a new random key, and never talks to any other endpoint. With a model it
first records `jb MODEL decide` reference answers for 24 requests (1 small: the
example request; 15 medium: 8-16 mixed questions; 8 large: about 1,800 prompt
tokens with samples=4), then drives the server for --hours (default 8) with
--clients closed-loop clients sending a seeded mix of those requests. Every
200 answer to a reference request must equal its reference byte for byte after
OpenJev's rendering (qualify_http.as_systemone, compact JSON, key order kept);
any mismatch is a failure recorded with the tool's sequence number and the
server's X-Request-Id.

Disturbances, injected by the clients from their seeded streams:
  * disconnect (--disconnect-rate, 2%): the client resets the connection
    straight after sending, before any response byte;
  * cancellation (--cancel-rate, 2%): the client sends a large request, waits a
    random 10-70% of the recent large-request latency so the job is queued or
    running, then resets;
  * rejection (--reject-rate, 0.5%): an over-context request that must get 400
    with the library's message, or 529 with Retry-After: 1 if it arrives while
    the server is full (context length is checked after admission);
  * saturation burst (every --burst-seconds, 10 min): --burst-size (default
    retained + queued) large requests sent at once. Every response must be 200
    (equal to its reference) or 529 with Retry-After: 1, and at least one 529
    must occur. Disconnects and cancellations pause while a burst runs.
    A load client that gets 529 waits the Retry-After second before its next
    request.
A disconnect or cancellation whose response had already started arriving is
not reset: it is read and checked like any other answer ("late").
A disturbance kind with a non-zero rate not seen by a quarter of the run is
injected once by the next client, even while a burst runs, since a burst can
outlast a short run (a forced cancellation resets after 10-30% of the
large-request latency, and is retried if it still came late or met a full
server); the receipt lists these as disturbances_forced, so short runs
exercise every kind.

Every --sample-seconds (1 min) the tool scrapes /metrics and /health/ready and
samples the server's RSS, PSS (Linux /proc/PID/smaps_rollup; unavailable on
macOS, RSS from ps there), open descriptors (/proc/PID/fd, else lsof) and
thread count. The report file is rewritten atomically after each sample, so an
interrupted soak still leaves evidence; an existing final receipt is never
overwritten, and a stale checkpoint is moved aside, not deleted.

At the end the clients stop, the server must go idle, and the accounting is
reconciled from the deltas since the first scrape:
  * admitted = retired = the sum of outcomes; nothing queued, active or retained;
  * rejected outcomes and 400s equal the client's 400s; the client's 200s are at
    most the ok outcomes, and the surplus ok plus cancelled outcomes are at most
    the client's resets (a reset may land before admission, while the job runs,
    or after it finished); 529s lie between the client's 529s and that plus the
    resets; decision requests lie between sent minus resets and sent;
  * no deadline, backpressure, shutdown, provider or notification outcome, and
    no 401/403/415/422/503/504;
  * every /health/ready probe answered 200 and jb_serving_ready was 1.
Resource acceptance: least-squares slopes of RSS and descriptor count over the
samples after the first hour (runs under 2 h, and dry runs: after the first
20%) must be under 1 MiB/h and 1 fd/h. With --device cuda, the card's memory
in use (nvidia-smi, at every sample) must be flat the same way, under 16 MiB/h,
and the kernel log (journalctl -k) must show no NVIDIA Xid error for the card
from the preflight to the end; a log that cannot be read fails the gate. Then the clients start again and SIGTERM
is sent under load: every request in flight at that moment must get a complete
200 (equal to its reference) or 503, the server must exit 0 within its shutdown
grace plus --shutdown-slack seconds (process teardown), and no other process may
remain in the tool's process group. Throughput (200 decisions/s) and
p50/p95/p99 latency of the clients' answers are reported per --window-seconds
(10 min) and overall; burst latencies are reported separately.

Model runs use jb-serve's service mode (--serve) so the limits the burst must
oversubscribe are explicit: JB_SERVE_RETAINED/QUEUED (default 16/8, the jb-serve
defaults), PER_PRINCIPAL = RETAINED (all clients share one key, so the global
limit is the one exercised), QUEUE_MS = DEADLINE_MS (default 10 min, so a
queued large request is never expired by the soak itself; the dry run sets the
CPU fake's queue wait the same way) and SHUTDOWN_MS (default 30 s); the key is
a 0600 file. Before a model run the tool checks for
competing load (1-minute load average above --max-load, any other process using
more than one core, any GPU compute process from nvidia-smi) and refuses unless
--allow-shared; what it saw is recorded either way.

A decision that arrives while a cancelled one unwinds is admitted and queued
(docs/serving-lifecycle.md, Readiness). A 503 "worker not ready" or an unready
probe in that window is a failure; the receipt counts them under
cancel_unready (jb-serve 0.4.0 and earlier refused such decisions).

--dry-run drives the CPU provider double (.build/serving/serving-http-host,
retained 8, queued 4, fixed 3 s shutdown grace) for minutes or seconds (e.g.
--hours 0.003). The references are then the fake's own first sequential
answers (it is not the model, so no CLI equality is claimed); large requests
use the fake's 400 ms `__slow__` state and the over-context request its
`__reject__` state. Every interval scales with the run: samples every
max(0.5 s, run/30), windows of run/10, bursts every run/3, trends after 20%.
The resource-slope bounds are computed and reported but do not gate a dry run:
a series of seconds cannot resolve a per-hour bound.

Receipts: JSON (complete, raw samples attached) and Markdown, default
.build/qualification/serving-soak[-dry-run]-DATE.json; copy them into
docs/validation/ by hand (docs/serving-qualification.md)."""
import argparse
import ctypes
import datetime
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify_http as qh  # noqa: E402

ROOT = qh.ROOT
MIB = 1 << 20
RSS_BOUND_MIB_PER_HOUR = 1.0
FD_BOUND_PER_HOUR = 1.0
GPU_BOUND_MIB_PER_HOUR = 16.0  # nvidia-smi reports whole MiB for the card
DEFAULT_MIX = '0.5,0.35,0.15'  # small, medium, large
REJECT_TEXT = 'exceeds DiffusionGemma context'
FORBIDDEN_OUTCOMES = ('deadline', 'backpressure', 'shutdown', 'provider', 'notification')
FORBIDDEN_ERRORS = (401, 403, 415, 422, 503, 504)
UNREADY_TEXT = b'worker not ready'


# ---------------------------------------------------------------- requests

def medium_body(rng, seed, index):
    """8-16 questions: one of each type first, the rest drawn from the templates."""
    count = rng.randint(8, 16)
    templates = [next(q for q in qh.QUESTIONS if q[0] == kind) for kind in ('noul', 'choice', 'score')]
    templates += [rng.choice(qh.QUESTIONS) for _ in range(count - 3)]
    questions = {f'{name}_{i}': qh.question(kind, text, criteria)
                 for i, (kind, name, text, criteria) in enumerate(templates)}
    return dict(model='jev-latest', id=f'soak-{seed}-medium-{index}',
                state=' '.join(rng.sample(qh.SENTENCES, rng.randint(1, 3))), questions=questions)


def large_body(rng, seed, index, dry_run):
    """About 1,800 prompt tokens (qualify_http.heavy's state, reordered) with samples=4."""
    sentences = qh.SENTENCES * 10
    rng.shuffle(sentences)
    chosen = rng.sample(qh.QUESTIONS, rng.randint(2, len(qh.QUESTIONS)))
    return dict(model='jev-latest', id=f'soak-{seed}-large-{index}',
                state='__slow__' if dry_run else ' '.join(sentences), samples=4,
                questions={name: qh.question(kind, text, criteria)
                           for kind, name, text, criteria in chosen})


def soak_requests(seed, dry_run):
    """The 24 reference requests: [(name, size, bytes)]."""
    rng = random.Random(seed)
    example = json.loads((ROOT / 'examples/request.json').read_text())
    pool = [('small-0', 'small', qh.encode(dict(model='jev-latest', **example)))]
    pool += [(f'medium-{i}', 'medium', qh.encode(medium_body(rng, seed, i))) for i in range(15)]
    pool += [(f'large-{i}', 'large', qh.encode(large_body(rng, seed, i, dry_run)))
             for i in range(8)]
    return pool


# ---------------------------------------------------------------- host

def run_text(command, timeout=30):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout
    except (OSError, subprocess.SubprocessError) as error:
        return -1, str(error)


def proc_resources(pid):
    """RSS, PSS, descriptors and threads of PID, with where each came from."""
    out = dict(rss_bytes=None, pss_bytes=None, fds=None, threads=None)
    proc = Path('/proc') / str(pid)
    if proc.is_dir():
        try:
            for line in (proc / 'status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    out['rss_bytes'] = int(line.split()[1]) * 1024
                elif line.startswith('Threads:'):
                    out['threads'] = int(line.split()[1])
            rollup = {}
            for line in (proc / 'smaps_rollup').read_text().splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 3 and parts[2] == 'kB':
                    rollup[parts[0].rstrip(':')] = int(parts[1]) * 1024
            out['pss_bytes'] = rollup.get('Pss')
            out['smaps'] = {k: rollup[k] for k in ('Rss', 'Pss', 'Shared_Clean', 'Shared_Dirty',
                                                   'Private_Clean', 'Private_Dirty', 'Anonymous')
                            if k in rollup}
            out['fds'] = len(os.listdir(proc / 'fd'))
            out['source'] = '/proc'
            return out
        except (OSError, ValueError):
            pass
    code, text = run_text(['ps', '-o', 'rss=', '-p', str(pid)])
    if code == 0 and text.strip():
        out['rss_bytes'] = int(text.split()[0]) * 1024
    code, text = run_text(['ps', '-M', '-p', str(pid)])
    if code == 0 and text.strip():
        out['threads'] = max(0, len(text.strip().splitlines()) - 1)
    code, text = run_text(['lsof', '-n', '-P', '-p', str(pid), '-F', 'f'])
    if code in (0, 1) and text:
        out['fds'] = sum(1 for line in text.splitlines()
                         if line.startswith('f') and line[1:].isdigit())
    out['source'] = 'ps (RSS, threads), lsof (descriptors); PSS unavailable'
    return out


def group_members():
    """Other live processes in this controller's process group: (pid, command)."""
    group, me, parent = os.getpgrp(), os.getpid(), os.getppid()
    found = []
    if Path('/proc/self/stat').exists():
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / 'stat').read_text()
            except OSError:
                continue
            fields = stat[stat.rfind(')') + 2:].split()
            pid = int(entry.name)
            if fields[0] != 'Z' and int(fields[2]) == group and pid not in (me, parent):
                found.append((pid, stat[stat.find('(') + 1:stat.rfind(')')]))
        return found
    code, text = run_text(['ps', '-A', '-o', 'pid=,ppid=,pgid=,stat=,comm='])
    for line in text.splitlines():
        parts = line.split(None, 4)
        # A command name with a newline continues on a line of its own.
        if len(parts) < 5 or not all(p.isdigit() for p in parts[:3]):
            continue
        pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        if pgid != group or pid in (me, parent) or parts[3].startswith('Z'):
            continue
        if ppid == me and os.path.basename(parts[4]) == 'ps':
            continue  # the listing itself
        found.append((pid, parts[4]))
    return found


def cpu_hogs(group):
    """Processes outside GROUP using more than one core right now."""
    hogs = []
    if Path('/proc/self/stat').exists():
        ticks = os.sysconf('SC_CLK_TCK')

        def snapshot():
            seen = {}
            for entry in Path('/proc').iterdir():
                if entry.name.isdigit():
                    try:
                        stat = (entry / 'stat').read_text()
                    except OSError:
                        continue
                    fields = stat[stat.rfind(')') + 2:].split()
                    seen[int(entry.name)] = (int(fields[2]), int(fields[11]) + int(fields[12]),
                                             stat[stat.find('(') + 1:stat.rfind(')')])
            return seen
        first, started = snapshot(), time.monotonic()
        time.sleep(1)
        second, elapsed = snapshot(), time.monotonic() - started
        for pid, (pgid, used, name) in second.items():
            if pgid == group or pid not in first:
                continue
            cores = (used - first[pid][1]) / ticks / elapsed
            if cores > 1:
                hogs.append(dict(pid=pid, command=name, cores=round(cores, 2)))
        return hogs, 'per-process CPU time over 1 s from /proc/PID/stat'
    code, text = run_text(['ps', '-A', '-o', 'pid=,pgid=,%cpu=,comm='])
    for line in text.splitlines():
        parts = line.split(None, 3)
        try:  # a command name with a newline continues on a line of its own
            pid, pgid, cpu = int(parts[0]), int(parts[1]), float(parts[2])
        except (IndexError, ValueError):
            continue
        if len(parts) == 4 and pgid != group and cpu > 100:
            hogs.append(dict(pid=pid, command=parts[3], cores=cpu / 100))
    return hogs, 'ps %cpu (decaying average)'


def competing_load(max_load, gpu_uuid=None):
    """What else is running: load average, >1-core processes, GPU compute processes.
    With a reserved card (--device cuda), GPU work is recorded but the idle-GPU
    guard (tools/gpu_guard.py) decides, so work on other cards does not count."""
    load = os.getloadavg()
    hogs, method = cpu_hogs(os.getpgrp())
    gpu = None
    if shutil.which('nvidia-smi'):
        code, text = run_text(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                               '--format=csv,noheader'])
        gpu = [line.strip() for line in text.splitlines() if line.strip()] if code == 0 \
            else ['nvidia-smi failed: ' + text.strip()[:200]]
    reasons = []
    if load[0] > max_load:
        reasons.append(f'1-minute load average {load[0]:.2f} > {max_load}')
    if hogs:
        reasons.append(f'{len(hogs)} other process(es) using more than one core')
    if gpu and not gpu_uuid:
        reasons.append(f'{len(gpu)} GPU compute process(es)')
    hogs.sort(key=lambda h: -h['cores'])
    return dict(load_average=[round(v, 2) for v in load], max_load=max_load,
                processes_over_one_core=hogs[:20], cpu_method=method,
                gpu_compute_processes=gpu if gpu is not None else 'nvidia-smi not present',
                competing=bool(reasons), reasons=reasons)


def check_host(args, parser):
    """Refuse a model run under competing load unless --allow-shared; return what was seen.
    Dry runs only record it."""
    if args.dry_run:
        return None
    seen = competing_load(args.max_load, getattr(args, 'gpu', None))
    if seen['competing']:
        if not args.allow_shared:
            parser.error('Competing load: ' + '; '.join(seen['reasons']) +
                         ' (pass --allow-shared to run anyway; it is recorded)')
        seen['allowed_shared'] = True
    return seen


def slope(points):
    """Least-squares slope of [(x, y)]; None with fewer than three points."""
    if len(points) < 3:
        return None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else None


def write_atomic(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    os.replace(temporary, path)


# ---------------------------------------------------------------- server

def start_server(args, key, work):
    env = qh.clean_environment(args)
    env.update(qh.device_environment(args))
    limits = dict(retained=args.retained, queued=args.queued, per_principal=args.retained)
    if args.dry_run:
        env.update(JB_HTTP_TEST_KEY=key, JB_HTTP_TEST_RETAINED=str(args.retained),
                   JB_HTTP_TEST_QUEUED=str(args.queued),
                   JB_HTTP_TEST_DEADLINE_MS=str(args.deadline_ms),
                   JB_HTTP_TEST_QUEUE_MS=str(args.deadline_ms))
        # QUEUE_MS = DEADLINE_MS as for the model: a queue expiry behind a burst
        # on a slow host is not what the soak tests.
        limits.update(deadline_ms=args.deadline_ms, queue_ms=args.deadline_ms, shutdown_ms=3000,
                      connections=32)
        return qh.Server([str(args.server)], env, work / 'server.stderr.log', True), \
            [str(args.server)], limits
    keyfile = work / 'soak.key'
    descriptor = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as f:
        f.write(key + '\n')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    limits.update(deadline_ms=args.deadline_ms, queue_ms=args.deadline_ms,
                  shutdown_ms=args.shutdown_ms, connections=args.connections)
    env.update(JB_SERVE_MODEL=str(args.model), JB_API_KEY_FILE=str(keyfile),
               JB_TOKENIZER_SHA256=args.identity['tokenizer_sha256'],
               JB_WEIGHTS_SHA256=','.join(args.identity['weights_sha256']),
               JB_SERVE_PORT=str(port), JB_SERVE_RETAINED=str(args.retained),
               JB_SERVE_QUEUED=str(args.queued), JB_SERVE_PER_PRINCIPAL=str(args.retained),
               JB_SERVE_QUEUE_MS=str(args.deadline_ms), JB_SERVE_DEADLINE_MS=str(args.deadline_ms),
               JB_SERVE_SHUTDOWN_MS=str(args.shutdown_ms),
               JB_SERVE_CONNECTIONS=str(args.connections))
    command = [str(args.server), '--serve']
    server = qh.Server(command, env, work / 'server.stderr.log', False)
    if server.port != port:
        server.kill()
        raise ValueError('Service-mode server reported an unexpected port')
    return server, command, limits


# ---------------------------------------------------------------- soak

def metric_view(m):
    """The scrape fields a sample keeps."""
    keep = ('jb_serving_ready', 'jb_serving_active_jobs', 'jb_serving_queued_jobs',
            'jb_serving_retained_jobs', 'jb_http_retained_responses',
            'jb_serving_jobs_admitted_total', 'jb_serving_jobs_retired_total',
            'jb_http_decision_requests_total', 'jb_http_observation_dropped_total')
    view = {k.replace('jb_', '', 1): m.get(k) for k in keep}
    view['outcomes'] = {k.split('"')[1]: v for k, v in m.items()
                        if k.startswith('jb_serving_jobs_total{')}
    view['errors'] = {k.split('"')[1]: v for k, v in m.items()
                      if k.startswith('jb_http_errors_total{')}
    return view


class Soak:
    def __init__(self, args, key, port, pool, expected, report, rejected):
        self.args, self.key, self.port = args, key, port
        self.pool, self.expected, self.report = pool, expected, report
        self.rejected = rejected
        self.by_size = {size: [(n, b) for n, s, b in pool if s == size]
                        for size in ('small', 'medium', 'large')}
        self.mix = list(zip(('small', 'medium', 'large'), args.mix))
        self.lock = threading.Lock()
        self.gate = threading.Lock()
        self.closing = False
        self.burst_active = threading.Event()
        self.sequence = 0
        self.in_flight = 0
        self.phase = 'main'
        self.start = time.monotonic()
        self.answers = []  # (end seconds, latency, size, source) for main-phase 200s
        self.status = {'main': {}, 'shutdown': {}}
        self.kinds = {}
        self.failures = []
        self.failure_count = 0
        self.large_latency = args.cancel_estimate
        self.sent = 0
        self.resets = 0
        self.bursts = []
        self.unready_503 = 0
        self.owed = []  # disturbances not yet seen by a quarter of the run: injected once each
        self.forced = []
        self.forcing = set()

    # ------------------------------------------------ bookkeeping
    def fail(self, what, **detail):
        with self.lock:
            self.failure_count += 1
            if len(self.failures) < 500:
                self.failures.append({'what': what, 't': round(time.monotonic() - self.start, 3),
                                      'phase': self.phase, **detail})

    def count(self, kind, status=None):
        with self.lock:
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
            if status is not None:
                table = self.status[self.phase]
                table[str(status)] = table.get(str(status), 0) + 1

    # ------------------------------------------------ HTTP
    def send(self, body):
        """Connect and send through the gate; None once SIGTERM is decided."""
        with self.gate:
            if self.closing:
                return None, None
            with self.lock:
                self.sequence += 1
                sequence = self.sequence
                self.sent += 1
                self.in_flight += 1
            c = http.client.HTTPConnection('127.0.0.1', self.port,
                                           timeout=self.args.request_timeout)
            try:
                c.request('POST', '/v1/systemone', body,
                          {'Authorization': 'Bearer ' + self.key,
                           'Content-Type': 'application/json'})
            except BaseException:
                c.close()
                self.done()
                raise
            return c, sequence

    def done(self):
        with self.lock:
            self.in_flight -= 1

    def receive(self, c):
        try:
            r = c.getresponse()
            data = r.read()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, data
        finally:
            c.close()
            self.done()

    def check(self, name, sequence, status, headers, data, context):
        """Status-specific checks of one complete response; True if it was a 200."""
        rid = headers.get('x-request-id')
        if status == 200:
            got = qh.canonical(qh.without_model(json.loads(data)))
            if got != self.expected[name]:
                self.fail('answer differs from reference', request=name, sequence=sequence,
                          request_id=rid, context=context, got=got[:300],
                          expected=self.expected[name][:300])
            return True
        if status == 503 and self.phase == 'shutdown':
            return False  # cancelled by the drain: a complete answer, as the spec allows
        if status == 503 and UNREADY_TEXT in data:
            # A healthy server admits work while a cancellation unwinds (see the
            # module docstring); this was the 0.4.0 refusal.
            with self.lock:
                self.unready_503 += 1
            self.fail('503 worker not ready (arrived while a cancellation retired)',
                      request=name, sequence=sequence, request_id=rid, context=context)
            return False
        if status == 529:
            if headers.get('retry-after') != '1':
                self.fail('529 without Retry-After: 1', request=name, sequence=sequence,
                          request_id=rid, retry_after=headers.get('retry-after'))
            return False
        self.fail('unexpected HTTP status', status=status, request=name, sequence=sequence,
                  request_id=rid, context=context, body=data[:200].decode(errors='replace'))
        return False

    def exchange(self, name, size, body, source='client'):
        started = time.monotonic()
        c, sequence = self.send(body)
        if c is None:
            return None
        status, headers, data = self.receive(c)
        ended = time.monotonic()
        self.count(source, status)
        if self.check(name, sequence, status, headers, data, source) and self.phase == 'main':
            with self.lock:
                self.answers.append((ended - self.start, ended - started, size, source))
                if size == 'large' and source == 'client':
                    self.large_latency = .8 * self.large_latency + .2 * (ended - started)
        return status

    def abort(self, kind, name, size, body, delay):
        """Reset after DELAY unless the response already started (then read it)."""
        c, sequence = self.send(body)
        if c is None:
            return
        readable = select.select([c.sock], [], [], delay)[0]
        if readable:
            status, headers, data = self.receive(c)
            self.count(kind + '_late', status)
            self.check(name, sequence, status, headers, data, kind + '_late')
            return
        qh.reset(c)
        self.done()
        with self.lock:
            self.resets += 1
        self.count(kind)

    def reject(self):
        c, sequence = self.send(self.rejected)
        if c is None:
            return
        status, headers, data = self.receive(c)
        if status == 529:
            # Context length is checked by the library after admission, so a
            # full server answers 529 first. A request chosen just before a
            # burst can arrive during it; that is the documented order.
            self.count('reject_overloaded', status)
            if headers.get('retry-after') != '1':
                self.fail('529 without Retry-After: 1', request='over-context',
                          sequence=sequence, request_id=headers.get('x-request-id'),
                          retry_after=headers.get('retry-after'))
            time.sleep(1.0)
            return
        self.count('reject', status)
        detail = ''
        try:
            detail = str(json.loads(data).get('detail'))
        except ValueError:
            pass
        if status != 400 or REJECT_TEXT not in detail:
            self.fail('over-context request not refused with 400', status=status,
                      sequence=sequence, request_id=headers.get('x-request-id'),
                      body=data[:200].decode(errors='replace'))

    # ------------------------------------------------ load
    def choose(self, rng):
        r, total = rng.random(), 0.0
        for size, weight in self.mix:
            total += weight
            if r < total:
                break
        name, body = rng.choice(self.by_size[size])
        return name, size, body

    def client(self, index, stop, disturb):
        rng = random.Random(self.args.seed * 1009 + index + (7919 if not disturb else 0))
        a = self.args
        while not stop.is_set() and not self.closing:
            r = rng.random()
            name, size, body = self.choose(rng)
            try:
                quiet = not disturb or self.burst_active.is_set()
                kind = None
                if self.owed and disturb:
                    with self.lock:
                        kind = self.owed.pop() if self.owed else None
                        if kind:
                            self.forced.append(kind)
                            self.forcing.add(kind)
                    if kind:
                        quiet = False  # owed: not held back by a burst
                        r = dict(disconnect=0, cancel=a.disconnect_rate,
                                 reject=a.disconnect_rate + a.cancel_rate)[kind] + 1e-12
                if r < a.disconnect_rate:
                    if not quiet:
                        self.abort('disconnect', name, size, body, 0)
                        continue
                elif r < a.disconnect_rate + a.cancel_rate:
                    if not quiet:
                        name, body = rng.choice(self.by_size['large'])
                        # Forced: early in the request, so it is reset while queued or running.
                        delay = rng.uniform(.1, .3 if kind else .7) * self.large_latency
                        self.abort('cancel', name, 'large', body, delay)
                        continue
                elif r < a.disconnect_rate + a.cancel_rate + a.reject_rate:
                    if disturb:
                        self.reject()
                        continue
                if self.exchange(name, size, body) == 529:
                    stop.wait(1.0)  # honour Retry-After: 1, as clients should
            except (OSError, http.client.HTTPException, ValueError) as error:
                self.count('error')
                self.fail('request error', request=name,
                          error=f'{type(error).__name__}: {error}'[:300])
            finally:
                if kind:
                    with self.lock:
                        self.forcing.discard(kind)
            if a.think_seconds:
                time.sleep(a.think_seconds)

    def burst(self, index):
        self.burst_active.set()
        started = time.monotonic()
        large = self.by_size['large']
        jobs = [large[i % len(large)] for i in range(self.args.burst_size)]
        barrier = threading.Barrier(len(jobs))
        results = []

        def one(job):
            name, body = job
            try:
                barrier.wait(30)
                status = self.exchange(name, 'large', body, source='burst')
            except (OSError, http.client.HTTPException, ValueError,
                    threading.BrokenBarrierError) as error:
                self.fail('burst request error', burst=index,
                          error=f'{type(error).__name__}: {error}'[:300])
                status = None
            with self.lock:
                results.append(status)
        threads = [threading.Thread(target=one, args=(j,), daemon=True) for j in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.burst_active.clear()
        record = dict(index=index, t=round(started - self.start, 3), size=len(jobs),
                      ok=results.count(200), overloaded=results.count(529),
                      other=len([s for s in results if s not in (200, 529)]),
                      seconds=round(time.monotonic() - started, 3))
        if not record['overloaded']:
            self.fail('burst did not oversubscribe the limits (no 529)', burst=index)
        with self.lock:
            self.bursts.append(record)

    def run_clients(self, stop, disturb):
        threads = [threading.Thread(target=self.client, args=(i, stop, disturb), daemon=True)
                   for i in range(self.args.clients)]
        for t in threads:
            t.start()
        return threads


def sample(soak, client, server, samples, ready_failures):
    t = round(time.monotonic() - soak.start, 3)
    entry = dict(t=t)
    try:
        status, _, _, _ = client.read('/health/ready', key='')
        entry['ready_probe'] = status
        m = client.snapshot()
        entry['metrics'] = metric_view(m)
        if status != 200 or m.get('jb_serving_ready') != 1:
            ready_failures.append(dict(t=t, probe=status, metric=m.get('jb_serving_ready')))
    except (OSError, http.client.HTTPException, ValueError) as error:
        entry['error'] = f'{type(error).__name__}: {error}'[:300]
        ready_failures.append(dict(t=t, error=entry['error']))
    resources = proc_resources(server.process.pid)
    entry.update({k: resources[k] for k in ('rss_bytes', 'pss_bytes', 'fds', 'threads')})
    if soak.args.device == 'cuda':
        # A foreign process on the card ends the soak (gpu_guard.Refused).
        gpu = qh.gpu_guard.recheck(soak.args.gpu, {server.process.pid})
        entry['gpu_memory_mib'] = gpu['memory_used_mib']
    if 'smaps' in resources:
        entry['smaps'] = resources['smaps']
    samples.append(entry)
    return entry, resources.get('source')


def reconcile(base, final, client_status, resets, sent):
    """Server deltas since BASE against the client's main-phase counts."""
    d = lambda key: final.get(key, 0) - base.get(key, 0)  # noqa: E731
    out = lambda name: d(f'jb_serving_jobs_total{{outcome="{name}"}}')  # noqa: E731
    err = lambda status: d(f'jb_http_errors_total{{status="{status}"}}')  # noqa: E731
    got = lambda status: client_status.get(str(status), 0)  # noqa: E731
    outcomes = sum(v for k, v in final.items() if k.startswith('jb_serving_jobs_total{'))
    checks = []

    def check(name, holds, **values):
        checks.append(dict(check=name, passed=bool(holds), **values))
    admitted, retired = final['jb_serving_jobs_admitted_total'], final['jb_serving_jobs_retired_total']
    check('admitted = retired = sum of outcomes', admitted == retired == outcomes,
          admitted=admitted, retired=retired, outcomes=outcomes)
    idle = {k: final.get(k) for k in ('jb_serving_retained_jobs', 'jb_serving_active_jobs',
                                      'jb_serving_queued_jobs', 'jb_http_retained_responses')}
    check('no job queued, active or retained', not any(idle.values()), **idle)
    check('ready', final.get('jb_serving_ready') == 1, ready=final.get('jb_serving_ready'))
    check('rejected outcomes = client 400s', out('rejected') == got(400),
          server=out('rejected'), client=got(400))
    check('HTTP 400 errors = client 400s', err(400) == got(400), server=err(400), client=got(400))
    surplus = out('ok') - got(200)
    check('client 200s <= ok outcomes; surplus ok + cancelled <= resets',
          surplus >= 0 and surplus + out('cancelled') <= resets,
          ok_outcomes=out('ok'), client_200=got(200), cancelled=out('cancelled'), resets=resets)
    check('client 529s <= HTTP 529 errors <= client 529s + resets',
          got(529) <= err(529) <= got(529) + resets, server=err(529), client=got(529),
          resets=resets)
    decisions = d('jb_http_decision_requests_total')
    check('sent - resets <= decision requests <= sent', sent - resets <= decisions <= sent,
          server=decisions, sent=sent, resets=resets)
    bad_outcomes = {n: out(n) for n in FORBIDDEN_OUTCOMES if out(n)}
    check('no deadline/backpressure/shutdown/provider/notification outcome', not bad_outcomes,
          **bad_outcomes)
    bad_errors = {str(s): err(s) for s in FORBIDDEN_ERRORS if err(s) or got(s)}
    check('no ' + '/'.join(map(str, FORBIDDEN_ERRORS)), not bad_errors, **bad_errors)
    return checks


def windows(answers, length, duration):
    result = []
    count = max(1, math.ceil(duration / length - 1e-9))
    for i in range(count):
        lo, hi = i * length, min((i + 1) * length, duration)
        lat = [a[1] for a in answers if lo <= a[0] < hi and a[3] == 'client']
        s = qh.summary(lat)
        result.append(dict(start=round(lo, 3), end=round(hi, 3), decisions=len(lat),
                           throughput_per_second=len(lat) / (hi - lo) if hi > lo else None,
                           **{k: s.get(k) for k in ('p50', 'p95', 'p99')}))
    return result


def trend(samples, after, key, scale):
    points = [(s['t'] / 3600, s[key] / scale) for s in samples
              if s['t'] >= after and s.get(key) is not None]
    return slope(points), len(points)


def run_soak(args, work, checkpoint):
    dry = args.dry_run
    key = secrets.token_hex(32)
    pool = soak_requests(args.seed, dry)
    refused = qh.rejected(dry)
    duration = args.hours * 3600
    report = dict(
        format_version=1, tool='tools/soak_serving.py', final=False, status='starting',
        date=datetime.date.today().isoformat(), mode='dry-run' if dry else 'model',
        scope=('Soak self-test against the CPU provider double: tool, disturbances, accounting '
               'and shutdown only; no model, no CLI equality, resource bounds not gating'
               if dry else 'Model-backed soak of one jb-serve: answers, accounting, resources, '
               'shutdown'),
        seed=args.seed, hours=args.hours, duration_seconds=duration,
        meets_spec_duration=(not dry and args.hours >= 8), clients=args.clients,
        mix=dict(zip(('small', 'medium', 'large'), args.mix)),
        disturbances=dict(disconnect_rate=args.disconnect_rate, cancel_rate=args.cancel_rate,
                          reject_rate=args.reject_rate, burst_seconds=args.burst_seconds,
                          burst_size=args.burst_size),
        intervals=dict(sample_seconds=args.sample_seconds, window_seconds=args.window_seconds,
                       trend_after_seconds=args.trend_after_seconds),
        bounds=dict(rss_mib_per_hour=RSS_BOUND_MIB_PER_HOUR, fds_per_hour=FD_BOUND_PER_HOUR,
                    gating=not dry),
        thread_placement=args.placement, host_load=args.host_load, build=args.build,
        model=args.identity,
        requests={name: dict(size=size, sha256=hashlib.sha256(body).hexdigest())
                  for name, size, body in pool},
        rejected_request_sha256=hashlib.sha256(refused).hexdigest(), passed=False)
    checkpoint(report)
    expected, cli = {}, {}
    if not dry:
        campaign = qh.Campaign(args, work)
        (work / 'requests').mkdir()
        for name, _, body in pool:
            ref = campaign.reference(name, body)
            if not ref['ok']:
                raise ValueError(f'jb decide failed on {name}: {ref["stderr"]}')
            expected[name] = qh.canonical(qh.as_systemone(ref['result']))
            cli[name] = ref['seconds']
            print(json.dumps(dict(reference=name, seconds=round(ref['seconds'], 3))), flush=True)
        report['references'] = dict(source='jb decide', cli_seconds=qh.summary(list(cli.values())))
    if args.device == 'cuda':
        # The card must be idle before the server loads (tools/gpu_guard.py).
        report['gpu'] = dict(uuid=args.gpu, preflight=qh.gpu_guard.preflight(args.gpu),
                             since=time.time())  # the Xid window starts here
    report['device'] = args.device
    server, command, limits = start_server(args, key, work)
    report.update(command=command, limits=limits, startup_seconds=server.startup_seconds,
                  status='running')
    client = qh.Client(server.port, key, args.request_timeout)
    samples, ready_failures = [], []
    report.update(samples=samples, ready_failures=ready_failures)
    soak = None
    try:
        if dry:
            for name, _, body in pool:
                response, _, _ = client.decide('/v1/systemone', body)
                expected[name] = qh.canonical(qh.without_model(response))
            report['references'] = dict(source='the fake host\'s first sequential answers')
        base = client.idle(args.request_timeout)  # retirement trails the last response
        report['metrics_before'] = base
        soak = Soak(args, key, server.port, pool, expected, report, refused)
        report['resource_source'] = sample(soak, client, server, samples, ready_failures)[1]
        stop = threading.Event()
        clients = soak.run_clients(stop, True)
        end = soak.start + duration
        next_sample = soak.start + args.sample_seconds
        next_burst = soak.start + args.burst_seconds
        bursts = []
        forced_from = soak.start + duration / 4
        rates = (('disconnect', args.disconnect_rate), ('cancel', args.cancel_rate),
                 ('reject', args.reject_rate))

        def progress():
            with soak.lock:
                report.update(elapsed_seconds=round(time.monotonic() - soak.start, 3),
                              client_status=dict(soak.status), kinds=dict(soak.kinds),
                              failures=list(soak.failures), failure_count=soak.failure_count,
                              bursts=list(soak.bursts), decisions=len(soak.answers))
            checkpoint(report)
        while True:
            now = time.monotonic()
            if now >= end:
                break
            if now >= next_sample:
                entry, _ = sample(soak, client, server, samples, ready_failures)
                next_sample += args.sample_seconds
                if now >= forced_from:
                    # A disturbance not seen by a quarter of the run (or whose forced attempt
                    # came too late) is injected once by the next client; the receipt lists these.
                    with soak.lock:
                        soak.owed = [k for k, rate in rates if rate > 0 and not soak.kinds.get(k)
                                     and k not in soak.forcing]
                progress()
                print(json.dumps(dict(t=entry['t'], rss_mib=round((entry['rss_bytes'] or 0) / MIB, 1),
                                      fds=entry['fds'], decisions=len(soak.answers),
                                      failures=soak.failure_count)), flush=True)
            if now >= next_burst:
                if not any(t.is_alive() for t in bursts):
                    t = threading.Thread(target=soak.burst, args=(len(bursts),), daemon=True)
                    t.start()
                    bursts.append(t)
                next_burst += args.burst_seconds
            time.sleep(max(0.0, min(0.25, next_sample - now, next_burst - now, end - now)))
        stop.set()
        for t in clients + bursts:
            t.join(args.request_timeout + 60)
            if t.is_alive():
                soak.fail('client did not finish its last request')
        sample(soak, client, server, samples, ready_failures)
        final = client.idle(args.request_timeout)
        report['metrics_after'] = final
        report['reconciliation'] = reconcile(base, final, soak.status['main'], soak.resets,
                                             soak.sent)
        main_status = dict(soak.status['main'])

        # SIGTERM under load: start the clients again, then close the gate and signal.
        soak.phase = 'shutdown'
        stop2 = threading.Event()
        clients = soak.run_clients(stop2, False)
        deadline = time.monotonic() + 60
        while soak.in_flight < args.clients and time.monotonic() < deadline:
            time.sleep(.01)
        # Close the gate only while a request is in flight: holding it stops new
        # sends, but fast requests can all finish between the wait above and
        # here, and SIGTERM with nothing in flight would not test the drain.
        while True:
            with soak.gate:
                if soak.in_flight >= 1 or time.monotonic() >= deadline:
                    soak.closing = True
                    in_flight = soak.in_flight
                    break
            time.sleep(.001)
        grace = limits['shutdown_ms'] / 1000
        detail = dict(in_flight=in_flight, grace_seconds=grace, slack_seconds=args.shutdown_slack)
        try:
            code, seconds = server.stop(grace + args.shutdown_slack)
            detail.update(exit_code=code, seconds=round(seconds, 3))
        except ValueError as error:
            detail.update(exit_code=None, error=str(error))
        stop2.set()
        for t in clients:
            t.join(60)
        detail['responses'] = dict(soak.status['shutdown'])
        detail['leftover_processes'] = [dict(pid=p, command=c) for p, c in group_members()]
        ok_status = set(detail['responses']) <= {'200', '503'}
        errors_after = [f for f in soak.failures if f['phase'] == 'shutdown']
        detail['passed'] = (detail.get('exit_code') == 0 and in_flight >= 1 and ok_status and
                            not errors_after and not detail['leftover_processes'])
        report['shutdown'] = detail
    finally:
        if server.process.poll() is None:
            server.kill()

    # Statistics and the verdict.
    with soak.lock:
        answers = list(soak.answers)
    client_lat = [a[1] for a in answers if a[3] == 'client']
    burst_lat = [a[1] for a in answers if a[3] == 'burst']
    report.update(
        elapsed_seconds=round(time.monotonic() - soak.start, 3), client_status=main_status,
        shutdown_status=dict(soak.status['shutdown']), kinds=dict(soak.kinds),
        failures=list(soak.failures), failure_count=soak.failure_count,
        bursts=list(soak.bursts), decisions=len(answers),
        overall=dict(decisions=len(client_lat), throughput_per_second=len(client_lat) / duration,
                     latency_seconds=qh.summary(client_lat),
                     by_size={size: qh.summary([a[1] for a in answers
                                                if a[2] == size and a[3] == 'client'])
                              for size in ('small', 'medium', 'large')},
                     burst_latency_seconds=qh.summary(burst_lat)),
        windows=windows(answers, args.window_seconds, duration))
    rss, rss_n = trend(samples, args.trend_after_seconds, 'rss_bytes', MIB)
    fds, fds_n = trend(samples, args.trend_after_seconds, 'fds', 1)
    resources = dict(
        after_seconds=args.trend_after_seconds, samples_used=min(rss_n, fds_n),
        rss_slope_mib_per_hour=rss, fds_slope_per_hour=fds,
        rss_passed=rss is not None and rss < RSS_BOUND_MIB_PER_HOUR,
        fds_passed=fds is not None and fds < FD_BOUND_PER_HOUR, gating=not dry,
        summary={k: qh.summary([s[k] for s in samples if s.get(k) is not None])
                 for k in ('rss_bytes', 'pss_bytes', 'fds', 'threads')})
    if args.device == 'cuda':
        gpu_slope, gpu_n = trend(samples, args.trend_after_seconds, 'gpu_memory_mib', 1)
        resources.update(
            gpu_memory_slope_mib_per_hour=gpu_slope, gpu_samples_used=gpu_n,
            gpu_memory_passed=gpu_slope is not None and abs(gpu_slope) < GPU_BOUND_MIB_PER_HOUR)
        resources['summary']['gpu_memory_mib'] = qh.summary(
            [s['gpu_memory_mib'] for s in samples if s.get('gpu_memory_mib') is not None])
        try:
            report['gpu']['xid'] = qh.gpu_guard.xid_events(args.gpu, report['gpu']['since'])
        except qh.gpu_guard.Refused as error:
            report['gpu'].update(xid=None, xid_error=str(error))
    report['resources'] = resources
    exercised = {k: soak.kinds.get(k, 0) for k in ('disconnect', 'cancel', 'reject')}
    missing = [k for k, rate in (('disconnect', args.disconnect_rate),
                                 ('cancel', args.cancel_rate), ('reject', args.reject_rate))
               if rate > 0 and not exercised[k]]
    unready_probes = [f for f in ready_failures if f.get('probe') == 503 or f.get('metric') == 0]
    report['cancel_unready'] = dict(refused_503=soak.unready_503,
                                    unready_samples=len(unready_probes))
    gates = dict(
        answers_and_statuses=soak.failure_count == 0,
        accounting=all(c['passed'] for c in report['reconciliation']),
        ready_throughout=not ready_failures,
        bursts=bool(soak.bursts) and all(b['overloaded'] for b in soak.bursts),
        disturbances_exercised=not missing,
        shutdown=report['shutdown']['passed'],
        resource_trend=(resources['rss_passed'] and resources['fds_passed']) if not dry else None)
    if args.device == 'cuda':
        gates['gpu_memory_flat'] = resources['gpu_memory_passed'] if not dry else None
        gates['no_gpu_xid'] = report['gpu']['xid'] == [] if not dry else None
    report['disturbances_missing'] = missing
    report['disturbances_forced'] = list(soak.forced)
    if not dry and (qh.digest(args.server) != args.build['server']['sha256'] or
                    qh.digest(args.jb) != args.build['jb']['sha256'] or
                    qh.model_identity(args.model) != args.identity):
        gates['artifacts_unchanged'] = False
    report['gates'] = gates
    report['passed'] = all(v for v in gates.values() if v is not None)
    report['status'] = 'complete'
    return report


# ---------------------------------------------------------------- receipts

def fmt(value, digits=4):
    return '' if value is None else f'{value:.{digits}f}'


def markdown(report):
    if 'gates' not in report:
        return '\n'.join([f'# Serving soak ({report.get("mode")}) — {report.get("date", "")}', '',
                          f'**Result: FAILED** — {report.get("failure", report.get("status"))}.',
                          '', 'See the JSON receipt for the checkpointed evidence.', ''])
    gates = report['gates']
    lines = [f'# Serving soak ({report["mode"]}) — {report["date"]}', '', report['scope'] + '.', '',
             f'**Result: {"passed" if report["passed"] else "FAILED"}.** '
             f'{report["hours"]} h ({report["duration_seconds"]:.0f} s)'
             + ('' if report['meets_spec_duration'] or report['mode'] == 'dry-run'
                else ' — shorter than the 8-hour acceptance run')
             + f'; seed {report["seed"]}; {report["clients"]} closed-loop clients; '
             f'mix {json.dumps(report["mix"])}; limits {json.dumps(report["limits"])}.', '',
             '| Gate | Result |', '| --- | --- |']
    for name, value in gates.items():
        lines.append(f'| {name} | {"not gating (dry run)" if value is None else "pass" if value else "FAIL"} |')
    o = report['overall']
    lat = o['latency_seconds']
    lines += ['', '## Throughput and latency', '',
              f'Overall: {o["decisions"]} client decisions, {o["throughput_per_second"]:.3f}/s; '
              f'p50 {fmt(lat.get("p50"))} s, p95 {fmt(lat.get("p95"))} s, p99 {fmt(lat.get("p99"))} s. '
              f'Burst answers: {o["burst_latency_seconds"].get("count", 0)}.', '',
              '| Window (s) | Decisions | Per second | p50 s | p95 s | p99 s |',
              '| --- | --- | --- | --- | --- | --- |']
    for w in report['windows']:
        lines.append(f'| {w["start"]:g}–{w["end"]:g} | {w["decisions"]} | '
                     f'{fmt(w["throughput_per_second"], 3)} | {fmt(w["p50"])} | {fmt(w["p95"])} | '
                     f'{fmt(w["p99"])} |')
    lines += ['', '## Outcomes', '',
              f'- Client statuses (main phase): `{json.dumps(report["client_status"], sort_keys=True)}`',
              f'- Request kinds: `{json.dumps(report["kinds"], sort_keys=True)}`',
              f'- Bursts: {len(report["bursts"])}; '
              + ', '.join(f'#{b["index"]} {b["ok"]}×200 {b["overloaded"]}×529'
                          for b in report['bursts'][:12])
              + (' …' if len(report['bursts']) > 12 else ''),
              f'- Failures: {report["failure_count"]}'
              + (' (first: ' + json.dumps(report['failures'][0])[:300] + ')'
                 if report['failures'] else ''),
              f'- Readiness failures: {len(report["ready_failures"])}',
              f'- 503 "worker not ready" while a cancellation retired: '
              f'{report["cancel_unready"]["refused_503"]} answers, '
              f'{report["cancel_unready"]["unready_samples"]} unready samples',
              f'- Forced disturbances (not seen by a quarter of the run): '
              f'{report["disturbances_forced"] or "none"}', '',
              '| Reconciliation | Result | Values |', '| --- | --- | --- |']
    for c in report['reconciliation']:
        values = {k: v for k, v in c.items() if k not in ('check', 'passed')}
        lines.append(f'| {c["check"]} | {"pass" if c["passed"] else "FAIL"} | '
                     f'`{json.dumps(values)}` |')
    r = report['resources']
    s = r['summary']

    def span(key, scale=1, unit=''):
        v = s.get(key, {})
        return (f'{v["minimum"] / scale:.1f}–{v["maximum"] / scale:.1f}{unit}'
                if v.get('count') else 'unavailable')
    lines += ['', '## Resources', '',
              f'{len(report["samples"])} samples ({report.get("resource_source")}). '
              f'RSS {span("rss_bytes", MIB, " MiB")}, PSS {span("pss_bytes", MIB, " MiB")}, '
              f'descriptors {span("fds")}, threads {span("threads")}.', '',
              f'Trend over {r["samples_used"]} samples after {r["after_seconds"]:.0f} s: RSS '
              f'{fmt(r["rss_slope_mib_per_hour"], 3)} MiB/h (bound {RSS_BOUND_MIB_PER_HOUR}, '
              f'{"pass" if r["rss_passed"] else "FAIL"}), descriptors '
              f'{fmt(r["fds_slope_per_hour"], 3)}/h (bound {FD_BOUND_PER_HOUR}, '
              f'{"pass" if r["fds_passed"] else "FAIL"})'
              + ('; not gating in a dry run.' if not r['gating'] else '.')]
    if report.get('device') == 'cuda' and 'gpu_memory_passed' in r:
        g = report['gpu']
        lines += ['', f'GPU `{g["uuid"]}`: memory in use {span("gpu_memory_mib", 1, " MiB")}, '
                  f'trend {fmt(r["gpu_memory_slope_mib_per_hour"], 3)} MiB/h (bound '
                  f'{GPU_BOUND_MIB_PER_HOUR}, {"pass" if r["gpu_memory_passed"] else "FAIL"}); '
                  'kernel-log Xid errors for the card: '
                  + (f'{len(g["xid"])}' if g.get('xid') is not None
                     else f'not observable ({g.get("xid_error")})')
                  + ('; not gating in a dry run.' if not r['gating'] else '.')]
    sd = report['shutdown']
    lines += ['', '## Shutdown under load', '',
              f'SIGTERM with {sd["in_flight"]} request(s) in flight: responses '
              f'`{json.dumps(sd["responses"], sort_keys=True)}`, exit {sd.get("exit_code")} after '
              f'{sd.get("seconds")} s (grace {sd["grace_seconds"]} s + {sd["slack_seconds"]} s '
              f'teardown slack), leftover processes {len(sd["leftover_processes"])}.']
    build, model, hl = report['build'], report['model'], report['host_load']
    p = build['platform']
    lines += ['', '## Identity and host', '',
              f'- Source `{build["git_revision"]}`' + (' (modified working tree)'
                                                       if build['git_dirty'] else '')
              + (f' ({build["provenance"]})' if build.get('provenance') else '')
              + f'; version {build["version"]}; {build["compiler"]}',
              f'- Server `{build["server"]["version"]}`, sha256 `{build["server"]["sha256"]}`',
              f'- Host {p["system"]} {p["release"]} {p["machine"]}, {p["cpu"]}, {p["cpus"]} logical CPUs',
              f'- Thread placement `{json.dumps(report["thread_placement"])}`',
              f'- Competing load before the run: load average {hl["load_average"]}, '
              f'{len(hl["processes_over_one_core"])} other process(es) over one core, GPU '
              f'{hl["gpu_compute_processes"] if isinstance(hl["gpu_compute_processes"], str) else len(hl["gpu_compute_processes"])}'
              + (' — **run with --allow-shared**' if hl.get('allowed_shared') else '')]
    if model:
        lines.append(f'- Model `{model["directory"]}`'
                     + (f' (pinned `{model["golden_fixture_checkpoint"]}`)'
                        if model.get('golden_fixture_checkpoint') else ' (not the pinned checkpoint)')
                     + f'; tokenizer `{model["tokenizer_sha256"]}`')
        lines.append(f'- References: `jb decide`, {report["references"]["cli_seconds"]["count"]} '
                     'requests')
    else:
        lines.append('- Model: none (CPU provider double); references are its first answers')
    lines += ['', 'Latency is client wall clock over loopback HTTP, including queueing behind '
              'other clients and bursts. The raw samples are in the JSON receipt.', '']
    return '\n'.join(lines)


def write_final(report, path):
    report['final'] = True
    write_atomic(path, json.dumps(report, indent=2) + '\n')
    write_atomic(path.with_suffix('.md'), markdown(report))


# ---------------------------------------------------------------- entry

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, help='checkpoint directory (required unless --dry-run)')
    p.add_argument('--server', type=Path, help='jb-serve (default ./jb-serve; dry run: the fake host)')
    p.add_argument('--jb', type=Path, default=ROOT / 'jb', help='jb CLI for the references')
    p.add_argument('--threads', type=int, help='OMP_NUM_THREADS for jb-serve and jb')
    p.add_argument('--omp-places', default='cores')
    p.add_argument('--omp-proc-bind', default='close')
    p.add_argument('--hours', type=float, default=8.0)
    p.add_argument('--clients', type=int, default=4, help='closed-loop clients')
    p.add_argument('--seed', type=int, default=6006)
    p.add_argument('--report', type=Path, help='JSON receipt path; Markdown is written beside it')
    p.add_argument('--mix', default=DEFAULT_MIX, help='small,medium,large weights')
    p.add_argument('--disconnect-rate', type=float, default=0.02)
    p.add_argument('--cancel-rate', type=float, default=0.02)
    p.add_argument('--reject-rate', type=float, default=0.005)
    p.add_argument('--burst-seconds', type=float, help='seconds between bursts (600; dry: run/2)')
    p.add_argument('--burst-size', type=int, help='requests per burst (retained + queued)')
    p.add_argument('--sample-seconds', type=float, help='60; dry: max(0.5, run/30)')
    p.add_argument('--window-seconds', type=float, help='600; dry: run/10')
    p.add_argument('--trend-after-seconds', type=float,
                   help='3600 for runs of 2 h or more, else 20%% of the run')
    p.add_argument('--cancel-estimate', type=float,
                   help='initial large-request latency for cancel timing (5 s; dry 0.4 s)')
    p.add_argument('--think-seconds', type=float, default=0.0, help='pause between requests')
    p.add_argument('--retained', type=int, help='JB_SERVE_RETAINED (16; dry 8)')
    p.add_argument('--queued', type=int, help='JB_SERVE_QUEUED (8; dry 4)')
    p.add_argument('--connections', type=int, default=64, help='JB_SERVE_CONNECTIONS')
    p.add_argument('--deadline-ms', type=int, help='JB_SERVE_DEADLINE_MS = QUEUE_MS (600000; dry 20000)')
    p.add_argument('--shutdown-ms', type=int, default=30000, help='JB_SERVE_SHUTDOWN_MS (model)')
    p.add_argument('--shutdown-slack', type=float, default=5.0,
                   help='seconds allowed after the grace for process teardown')
    p.add_argument('--request-timeout', type=int, default=900)
    p.add_argument('--max-load', type=float, default=2.0, help='1-minute load average limit')
    p.add_argument('--allow-shared', action='store_true', help='run despite competing load')
    p.add_argument('--tokenizer-sha256')
    p.add_argument('--weights-sha256', help='comma-separated, shard order')
    p.add_argument('--dry-run', action='store_true', help='CPU provider double; no model')
    qh.add_device_arguments(p)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    qh.check_device_arguments(p, args)
    dry = args.dry_run
    try:
        args.mix = [float(v) for v in args.mix.split(',')]
    except ValueError:
        p.error('--mix is three comma-separated weights')
    if len(args.mix) != 3 or min(args.mix) < 0 or not math.isclose(sum(args.mix), 1, abs_tol=1e-6):
        p.error('--mix needs three non-negative weights that sum to 1')
    if sys.platform == 'win32':
        p.error('POSIX only, as jb-serve is')
    duration = args.hours * 3600
    args.retained = args.retained or (8 if dry else 16)
    args.queued = args.queued or (4 if dry else 8)
    args.deadline_ms = args.deadline_ms or (20000 if dry else 600000)
    args.burst_size = args.burst_size or args.retained + args.queued
    # Dry runs: one burst at half time, so a slow host still has burst-free time
    # after the first quarter to force any disturbance not yet seen.
    args.burst_seconds = args.burst_seconds or (duration / 2 if dry else 600)
    args.sample_seconds = args.sample_seconds or (max(.5, duration / 30) if dry else 60)
    args.window_seconds = args.window_seconds or (duration / 10 if dry else 600)
    if args.trend_after_seconds is None:
        args.trend_after_seconds = 3600 if not dry and duration >= 7200 else duration * .2
    args.cancel_estimate = args.cancel_estimate or (.4 if dry else 5.0)
    rates = (args.disconnect_rate, args.cancel_rate, args.reject_rate)
    if not 0 < duration <= 7 * 86400 or not 1 <= args.clients <= 64 or \
            not 0 <= args.seed <= 0xffffffff or min(rates) < 0 or sum(rates) >= .5 or \
            not 1 <= args.queued <= args.retained <= 1024 or \
            not args.retained < args.burst_size <= 256 or \
            not 0 < args.sample_seconds <= duration or not 0 < args.window_seconds or \
            not 0 < args.burst_seconds or not 0 <= args.trend_after_seconds < duration or \
            not 1000 <= args.shutdown_ms <= 60000 or not 1 <= args.deadline_ms <= 3600000 or \
            args.burst_size + args.clients + 4 > (32 if dry else args.connections):
        p.error('Invalid soak bounds (check hours, clients, rates, limits, burst size, intervals)')
    if dry:
        args.server = args.server or qh.FAKE
        if not args.server.exists():
            p.error(f'{args.server} is missing: make .build/serving/serving-http-host')
    else:
        if not args.model:
            p.error('--model is required (or --dry-run)')
        if not args.threads:
            p.error('--threads is required: thread placement is part of the receipt')
        args.server = args.server or ROOT / 'jb-serve'
        args.model = args.model.resolve(strict=True)
        args.jb = args.jb.resolve(strict=True)
    args.server = args.server.resolve(strict=True)
    stamp = datetime.date.today().isoformat()
    default = ROOT / '.build/qualification' / f'serving-soak{"-dry-run" if dry else ""}-{stamp}.json'
    args.report = (args.report or default).resolve()
    if args.report.suffix != '.json':
        p.error('--report must end in .json')
    return p, args


def prepare_report_path(parser, path):
    """Refuse a final receipt; move a stale checkpoint aside so its evidence is kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return None
    try:
        final = json.loads(path.read_text()).get('final', True)
    except (OSError, ValueError):
        final = True
    if final:
        parser.error(f'{path} is a final receipt; choose another --report')
    aside = path.with_name(f'{path.stem}.stale-{int(path.stat().st_mtime)}.json')
    os.replace(path, aside)
    return aside


def main():
    parser, args = parse()
    if not args.child:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from process_tree import run
        check_host(args, parser)  # refuse before anything starts or is written
        aside = prepare_report_path(parser, args.report)
        if aside:
            print(json.dumps(dict(stale_checkpoint_moved_to=str(aside))), flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--child', *sys.argv[1:]]
        try:
            result = run(command, timeout=int(args.hours * 3600) + 6 * 3600)
            code = result.returncode
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as error:
            code = 130 if isinstance(error, KeyboardInterrupt) else 124
        # An interrupted controller leaves its last checkpoint: finalize it as failed.
        report = None
        if args.report.exists():
            try:
                report = json.loads(args.report.read_text())
            except ValueError:
                report = None
        if report is None or not report.get('final'):
            report = dict(report or {}, mode='dry-run' if args.dry_run else 'model',
                          status='interrupted', passed=False,
                          failure=f'controller exited {code} before the final receipt')
            write_final(report, args.report)
        raise SystemExit(code)
    args.placement = {'OMP_PROC_BIND': args.omp_proc_bind, 'OMP_PLACES': args.omp_places}
    if args.threads:
        args.placement['OMP_NUM_THREADS'] = str(args.threads)
    args.host_load = competing_load(args.max_load, args.gpu)  # recorded; the parent already refused
    args.host_load['allowed_shared'] = args.host_load['competing'] and args.allow_shared
    args.identity = None if args.dry_run else qh.model_identity(
        args.model, args.tokenizer_sha256, args.weights_sha256)
    args.build = qh.build_identity(args.server, None if args.dry_run else args.jb)

    def checkpoint(report):
        write_atomic(args.report, json.dumps(report, indent=2) + '\n')
    with tempfile.TemporaryDirectory(prefix='jb-soak-') as scratch:
        try:
            report = run_soak(args, Path(scratch), checkpoint)
        except Exception as error:
            report = dict(json.loads(args.report.read_text()) if args.report.exists() else {},
                          passed=False, status='failed',
                          failure=f'{type(error).__name__}: {error}'[:2000],
                          mode='dry-run' if args.dry_run else 'model', seed=args.seed)
            write_final(report, args.report)
            raise
    write_final(report, args.report)
    verdict = dict(passed=report['passed'], gates=report['gates'],
                   decisions=report['decisions'], failures=report['failure_count'],
                   report=str(args.report))
    if not report['passed']:
        # The receipt may live in a temporary tree (test/release.py): say why here.
        verdict.update(first_failures=report['failures'][:5],
                       failed_checks=[c for c in report['reconciliation'] if not c['passed']],
                       shutdown=report['shutdown'], kinds=report['kinds'],
                       client_status=report['client_status'])
    print(json.dumps(verdict))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
