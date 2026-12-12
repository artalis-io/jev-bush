#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/benchmark_serving.py; shared-component candidate.
# Adapted: decision latency and throughput for N concurrent clients and for
# several jb-serve processes with explicit OpenMP placement; no GPU, SSE,
# time-to-first-token, tool turns, profiles or native companion report.
# Jev Bush addition: --sweep, the fixed-budget process-scaling sweep with the
# microbatching measurement (docs/design/cpu-serving-qualification.md §2).
"""Latency and throughput of owned jb-serve processes; never an existing endpoint.

Single process: one jb-serve, then each concurrency level in --clients runs a
seeded mix of decision requests (the qualify_http.py corpus) after a warm-up.
Process scaling: --processes P starts P jb-serve processes, each on its own
kernel-assigned loopback port with OMP_NUM_THREADS and a disjoint OMP_PLACES
range, and drives them together. There is no --port option: the tool only
talks to servers it started, in a process group it owns (tools/process_tree.py).

Every request must answer 200 and every repetition of a request must give the
same answer; otherwise the run fails and the timings are kept but not claimed.
Writes a JSON receipt with percentiles and a Markdown summary (default under
.build/). --dry-run measures the CPU provider double, which only exercises the
tool: its numbers say nothing about the model.

Sweep (--sweep): a fixed budget of --budget-cores physical cores (default 64)
split as P processes x T OpenMP threads for each of --shapes (default
1x64,2x32,4x16,8x8). Process i gets physical cores [i*T, (i+1)*T) of the
ordered core list (Linux: sysfs topology, else lscpu; one logical CPU per core,
SMT siblings idle), as an explicit OMP_PLACES list with OMP_PROC_BIND=close and,
on Linux, a process affinity of the same CPUs. For each shape the servers start
one after another (startup time each), then for each --clients level (per
process: 1,2,4) closed-loop clients send the soak mix (tools/soak_serving.py's
24 requests, small/medium/large 0.5/0.35/0.15, no disturbances) for
--warmup-seconds and then --seconds (default 600) measured: throughput
(answers completed in the measured interval / its length), p50/p95/p99, RSS
and PSS per process (PSS on Linux only), and the page-cache share of the
checkpoint shards (mincore on a shared read-only map; unavailable otherwise).
Every answer must be 200 and repeat identically within a shape; agreement
across shapes is recorded, not required (the thread counts differ). Then, with
the servers stopped, `jb MODEL eval` runs one same-schema JSONL batch
(--microbatch-rows rows) with JB_MICROBATCH=1 and 4 at the recommended shape's
thread count on its first process's cores; each run's time minus the time of
loading the model on an empty file gives rows/s, and a ratio of at least 1.3
opens a JB_SERVE_MICROBATCH milestone, otherwise the item is closed. The
recommended deployment shape and the rule that chose it are in the receipt
(serving-scaling-DATE.json/.md). A model sweep first checks for competing load
and refuses unless --allow-shared, like the soak. --dry-run sweeps the fake
with a 4-core budget (1x4,2x2,4x1) for seconds and skips microbatching."""
import argparse
import concurrent.futures
import ctypes
import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualify_http import (FAKE, ROOT, SENTENCES, Client, Server, build_identity,  # noqa: E402
                          canonical, corpus, digest, model_identity, summary, without_model,
                          add_device_arguments, check_device_arguments, device_environment,
                          gpu_guard)
from soak_serving import (DEFAULT_MIX, check_host, competing_load, proc_resources,  # noqa: E402
                          soak_requests)


def placement(args, index):
    """OpenMP environment of process INDEX: its own contiguous CPU range."""
    env = {'OMP_NUM_THREADS': str(args.threads), 'OMP_PROC_BIND': args.omp_proc_bind}
    if args.processes > 1 and args.cpu_stride:
        start = args.first_cpu + index * args.cpu_stride
        env['OMP_PLACES'] = f'{{{start}}}:{args.threads}:1'
    else:
        env['OMP_PLACES'] = args.omp_places
    return env


def start(args, key, index, work, phase):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('JB_', 'OMP_', 'GOMP_', 'KMP_', 'NOTIFY_SOCKET', 'WATCHDOG_',
                                'CUDA_VISIBLE_DEVICES'))}
    env.update(placement(args, index))
    env.update(device_environment(args))
    if args.dry_run:
        env.update(JB_HTTP_TEST_KEY=key, JB_HTTP_TEST_RETAINED='64', JB_HTTP_TEST_QUEUED='64')
        command = [str(args.server)]
    else:
        env.update(JB_API_KEY=key, JB_TOKENIZER_SHA256=args.identity['tokenizer_sha256'],
                   JB_WEIGHTS_SHA256=','.join(args.identity['weights_sha256']))
        command = [str(args.server), str(args.model), '0']
    server = Server(command, env, work / f'{phase}-server-{index}.stderr.log', args.dry_run,
                    timeout=args.startup_timeout)
    return server, dict(command=command, placement=placement(args, index),
                        startup_seconds=server.startup_seconds)


def drive(clients, bodies, concurrency, answers):
    """Send BODIES over CLIENTS (round robin) with CONCURRENCY threads."""
    jobs = [(i, clients[i % len(clients)], name, body) for i, (name, body) in enumerate(bodies)]

    def one(job):
        _, client, name, body = job
        started = time.monotonic()
        status, headers, data, _ = client.read('/v1/systemone', body)
        elapsed = time.monotonic() - started
        if status != 200:
            raise ValueError(f'{name}: HTTP {status}')
        model = None
        for part in headers.get('server-timing', '').split(','):
            if part.strip().startswith('model;dur='):
                model = float(part.split('=', 1)[1]) / 1000
        return name, canonical(without_model(json.loads(data))), elapsed, model
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(one, jobs))
    wall = time.monotonic() - started
    for name, answer, _, _ in results:
        if answers.setdefault(name, answer) != answer:
            raise ValueError(name + ': the same request gave a different answer')
    latencies = [r[2] for r in results]
    model = [r[3] for r in results if r[3] is not None]
    return dict(concurrency=concurrency, requests=len(results), wall_seconds=wall,
                throughput_rps=len(results) / wall if wall else None,
                latency_seconds=summary(latencies), model_seconds=summary(model))


def mix(requests, count, rng):
    return [rng.choice(requests) for _ in range(count)]


def campaign(args, work):
    key = secrets.token_hex(32)
    requests = corpus(args.seed, args.generated, args.dry_run)
    rng = random.Random(args.seed)
    report = dict(format_version=1, tool='tools/benchmark_serving.py',
                  date=datetime.date.today().isoformat(),
                  mode='dry-run' if args.dry_run else 'model',
                  scope=('Tool self-test against the CPU provider double; no model timings'
                         if args.dry_run else 'jb-serve decision latency and throughput'),
                  seed=args.seed, warmup=args.warmup, requests_per_level=args.requests,
                  threads_per_process=args.threads, build=args.build, model=args.identity,
                  corpus={name: digest_bytes(body) for name, body in requests},
                  single=[], scaling=None, passed=False)
    answers = {}
    servers = []
    try:
        server, info = start(args, key, 0, work, 'single')
        servers.append(server)
        report['single_process'] = info
        client = Client(server.port, key, args.request_timeout)
        drive([client], mix(requests, args.warmup, rng), 1, answers)
        for level in args.clients:
            result = drive([client], mix(requests, args.requests, rng), level, answers)
            report['single'].append(result)
            print(json.dumps(dict(processes=1, clients=level,
                                  rps=round(result['throughput_rps'], 3),
                                  p50=round(result['latency_seconds']['p50'], 4))), flush=True)
        client.idle()
        code, _ = server.stop(args.shutdown_timeout)
        if code:
            raise ValueError('Server exited %d' % code)
        if args.processes > 1:
            servers = []
            infos = []
            for index in range(args.processes):
                server, info = start(args, key, index, work, 'scaling')
                servers.append(server)
                infos.append(info)
            clients = [Client(s.port, key, args.request_timeout) for s in servers]
            for c in clients:
                drive([c], mix(requests, args.warmup, rng), 1, answers)
            levels = []
            for level in args.clients:
                total = level * args.processes
                result = drive(clients, mix(requests, args.requests * args.processes, rng),
                               total, answers)
                result['clients_per_process'] = level
                levels.append(result)
                print(json.dumps(dict(processes=args.processes, clients=total,
                                      rps=round(result['throughput_rps'], 3),
                                      p50=round(result['latency_seconds']['p50'], 4))), flush=True)
            for c in clients:
                c.idle()
            for s in servers:
                code, _ = s.stop(args.shutdown_timeout)
                if code:
                    raise ValueError('Server exited %d' % code)
            report['scaling'] = dict(processes=args.processes, servers=infos, levels=levels)
        report['passed'] = True
    except Exception as error:
        report['failure'] = f'{type(error).__name__}: {error}'[:2000]
    finally:
        for s in servers:
            s.kill()
    if not args.dry_run and (digest(args.server) != args.build['server']['sha256'] or
                             model_identity(args.model) != args.identity):
        report.update(passed=False, failure='Server or model changed during the run')
    return report


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def markdown(report):
    lines = [f'# Serving benchmark ({report["mode"]}) — {report["date"]}', '',
             report['scope'] + '.', '',
             f'**Result: {"passed" if report["passed"] else "FAILED"}**'
             + (f' — {report["failure"]}' if report.get('failure') else '')
             + f'. Seed {report["seed"]}; {report["requests_per_level"]} requests per level per '
             f'process after {report["warmup"]} warm-up requests; '
             f'{report["threads_per_process"]} threads per process.', '',
             '| Processes | Clients | Requests | Throughput (req/s) | p50 s | p95 s | p99 s | '
             'Model p50 s |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    rows = [(1, r) for r in report['single']]
    if report.get('scaling'):
        rows += [(report['scaling']['processes'], r) for r in report['scaling']['levels']]
    for processes, r in rows:
        lat, model = r['latency_seconds'], r['model_seconds']
        lines.append(f'| {processes} | {r["concurrency"]} | {r["requests"]} | '
                     f'{r["throughput_rps"]:.3f} | {lat["p50"]:.4f} | {lat["p95"]:.4f} | '
                     f'{lat["p99"]:.4f} | '
                     + (f'{model["p50"]:.4f}' if model.get('count') else '') + ' |')
    build = report['build']
    p = build['platform']
    lines += ['', f'Source `{build["git_revision"]}`'
              + (' (modified working tree)' if build['git_dirty'] else '')
              + f'; {build["compiler"]}; {p["system"]} {p["machine"]}, {p["cpu"]}, '
              f'{p["cpus"]} logical CPUs.']
    if report.get('model'):
        lines.append(f'Model `{report["model"]["directory"]}`, tokenizer '
                     f'`{report["model"]["tokenizer_sha256"]}`.')
    if report.get('scaling'):
        lines += ['', 'Placement per process:', '']
        lines += [f'- {json.dumps(s["placement"])}' for s in report['scaling']['servers']]
    lines += ['', 'Latency is client wall clock over loopback HTTP; model time is the server\'s '
              '`Server-Timing` model duration. One decision runs at a time per process, so '
              'more clients than processes measure queueing.', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------- sweep (§2)
# Original Jev Bush addition (docs/design/cpu-serving-qualification.md §2).

def physical_cores():
    """One logical CPU per physical core, in a stable order, and where that came from.

    Linux: /sys/devices/system/cpu/cpuN/topology (package, core) for the online
    CPUs, else `lscpu -p=CPU,CORE,SOCKET`; each core is represented by its lowest
    logical CPU and the cores are ordered by that CPU, so a contiguous slice of
    the list is a set of distinct physical cores (SMT siblings stay idle).
    Only CPUs in the process's affinity mask count, so `taskset -c 4-63` keeps
    the sweep off cores 0-3. Elsewhere every logical CPU counts as a core and
    the receipt says so."""
    found = {}
    sysfs = Path('/sys/devices/system/cpu')
    try:
        online = set()
        text = (sysfs / 'online').read_text().strip()
        for part in text.split(','):
            lo, _, hi = part.partition('-')
            online.update(range(int(lo), int(hi or lo) + 1))
        if hasattr(os, 'sched_getaffinity'):
            online &= os.sched_getaffinity(0)  # honour taskset / cpusets
        for cpu in sorted(online):
            topology = sysfs / f'cpu{cpu}' / 'topology'
            key = (int((topology / 'physical_package_id').read_text()),
                   int((topology / 'core_id').read_text()))
            found.setdefault(key, cpu)
        source = 'sysfs topology (physical_package_id, core_id) within the affinity mask'
    except (OSError, ValueError):
        found = {}
    if not found and shutil.which('lscpu'):
        result = subprocess.run(['lscpu', '-p=CPU,CORE,SOCKET'], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if line and not line.startswith('#'):
                cpu, core, socket_ = (int(v) if v else 0 for v in line.split(','))
                found.setdefault((socket_, core), cpu)
        source = 'lscpu -p=CPU,CORE,SOCKET'
    if not found:
        count = os.cpu_count() or 1
        return [dict(cpu=c, package=0, core=c) for c in range(count)], \
            'no topology source: logical CPUs counted as cores'
    cores = sorted((cpu, package, core) for (package, core), cpu in found.items())
    return [dict(cpu=c, package=p, core=k) for c, p, k in cores], source


def pinned(command, cpus):
    """COMMAND with its process affinity set to CPUS (Linux), through exec so the PID is kept."""
    if not hasattr(os, 'sched_setaffinity'):
        return command
    code = ('import os,sys;os.sched_setaffinity(0,{%s});os.execv(sys.argv[1],sys.argv[1:])'
            % ','.join(map(str, cpus)))
    return [sys.executable, '-c', code, *command]


def omp_environment(threads, cpus):
    return {'OMP_NUM_THREADS': str(threads), 'OMP_PROC_BIND': 'close',
            'OMP_PLACES': ','.join('{%d}' % c for c in cpus)}


def page_cache(paths):
    """Bytes of PATHS resident in the page cache (mincore on a shared read-only map)."""
    if not paths:
        return dict(available=False, reason='no checkpoint (dry run)')
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        page = os.sysconf('SC_PAGE_SIZE')
        resident = total = 0
        for path in paths:
            size = path.stat().st_size
            if not size:
                continue
            fd = os.open(path, os.O_RDONLY)
            try:
                address = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
                if address in (None, ctypes.c_void_p(-1).value):
                    raise OSError(ctypes.get_errno(), 'mmap failed')
                try:
                    pages = (size + page - 1) // page
                    vector = ctypes.create_string_buffer(pages)
                    if libc.mincore(address, size, vector):
                        raise OSError(ctypes.get_errno(), 'mincore failed')
                    resident += sum(1 for b in vector.raw if b & 1) * page
                finally:
                    libc.munmap(address, size)
            finally:
                os.close(fd)
            total += size
        return dict(available=True, method='mincore', resident_bytes=min(resident, total),
                    total_bytes=total, share=min(resident, total) / total if total else None)
    except (OSError, AttributeError) as error:
        return dict(available=False, reason=f'{type(error).__name__}: {error}'[:200])


def parse_shapes(text, budget):
    shapes = []
    for part in text.split(','):
        processes, _, threads = part.strip().lower().partition('x')
        shapes.append((int(processes), int(threads)))
    if not shapes or any(p < 1 or t < 1 or p * t != budget for p, t in shapes):
        raise ValueError('every shape PxT must use exactly the budget')
    return shapes


def closed_loop(clients, pool, per_server, warmup, seconds, seed, answers, failures):
    """PER_SERVER closed-loop clients on each of CLIENTS for WARMUP + SECONDS."""
    by_size = {size: [(n, b) for n, s, b in pool if s == size] for size in ('small', 'medium', 'large')}
    weights = [float(v) for v in DEFAULT_MIX.split(',')]
    lock = threading.Lock()
    done, deadline = [], []
    started = time.monotonic()
    measure_from, until = started + warmup, started + warmup + seconds

    def one(index):
        client = clients[index % len(clients)]
        rng = random.Random(seed * 7919 + index)
        while time.monotonic() < until:
            size = rng.choices(('small', 'medium', 'large'), weights)[0]
            name, body = rng.choice(by_size[size])
            begin = time.monotonic()
            try:
                status, headers, data, _ = client.read('/v1/systemone', body)
            except (OSError, http.client.HTTPException) as error:
                with lock:
                    failures.append(f'{name}: {type(error).__name__}: {error}'[:300])
                continue
            end = time.monotonic()
            if status == 504 and DEADLINE_TEXT in data:
                # Over capacity: queue wait plus run time passed the deadline.
                # Measured, not a defect; the point cannot be recommended.
                with lock:
                    deadline.append(name)
                continue
            if status != 200:
                with lock:
                    failures.append(f'{name}: HTTP {status} {data[:120]!r}')
                continue
            answer = canonical(without_model(json.loads(data)))
            with lock:
                if answers.setdefault(name, answer) != answer:
                    failures.append(f'{name}: the same request gave a different answer '
                                    f'(request id {headers.get("x-request-id")})')
                if measure_from <= end <= until:
                    done.append((end - begin, size))
    threads = [threading.Thread(target=one, args=(i,), daemon=True)
               for i in range(per_server * len(clients))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    latencies = [d[0] for d in done]
    return dict(clients_per_process=per_server, clients=len(threads), decisions=len(done),
                deadline_exceeded=len(deadline),
                throughput_per_second=len(done) / seconds,
                latency_seconds=summary(latencies),
                by_size={size: summary([d[0] for d in done if d[1] == size]) for size in by_size})


def microbatch(args, work, threads, cpus):
    """`jb MODEL eval` on one same-schema JSONL batch with JB_MICROBATCH=1 and 4."""
    rng = random.Random(args.seed ^ 0xba7c4)
    template = json.loads(next(b for n, s, b in soak_requests(args.seed, False) if s == 'medium'))
    rows = []
    for i in range(args.microbatch_rows):
        body = dict(template, id=f'microbatch-{i}',
                    state=' '.join(rng.sample(SENTENCES, rng.randint(1, 3))))
        rows.append(json.dumps(body, separators=(',', ':')))
    batch, empty = work / 'microbatch.jsonl', work / 'empty.jsonl'
    batch.write_text('\n'.join(rows) + '\n')
    empty.write_text('')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('JB_', 'OMP_', 'GOMP_', 'KMP_'))}
    env.update(omp_environment(threads, cpus))
    runs = {}
    for label, path, factor in (('load_only', empty, 1), ('microbatch_1', batch, 1),
                                ('microbatch_4', batch, 4)):
        started = time.monotonic()
        result = subprocess.run(pinned([str(args.jb), str(args.model), 'eval', str(path)], cpus),
                                capture_output=True, env=dict(env, JB_MICROBATCH=str(factor)),
                                timeout=args.request_timeout * max(1, args.microbatch_rows))
        seconds = time.monotonic() - started
        if result.returncode:
            raise ValueError(f'jb eval ({label}) failed: {result.stderr.decode()[-400:]}')
        runs[label] = dict(seconds=seconds, rows=len(result.stdout.splitlines()),
                           output_sha256=hashlib.sha256(result.stdout).hexdigest(),
                           lines=result.stdout.splitlines())
    one, four = runs['microbatch_1'], runs['microbatch_4']
    if one['rows'] != len(rows) or four['rows'] != len(rows):
        raise ValueError('jb eval did not answer every row')
    load = runs['load_only']['seconds']
    work1, work4 = one['seconds'] - load, four['seconds'] - load
    ratio = work1 / work4 if work4 > 0 else None
    def answer(line):  # timing_ms differs on every run; the rest must not
        row = json.loads(line)
        row.pop('timing_ms', None)
        return row
    same = sum(answer(a) == answer(b) for a, b in zip(one['lines'], four['lines']))
    for r in runs.values():
        del r['lines']
    return dict(threads=threads, cpus=cpus, rows=len(rows),
                schema='one medium soak request (its questions); states vary',
                runs=runs, rows_per_second_1=len(rows) / work1 if work1 > 0 else None,
                rows_per_second_4=len(rows) / work4 if work4 > 0 else None,
                throughput_ratio=ratio, identical_rows=same, threshold=1.3,
                decision=('a JB_SERVE_MICROBATCH milestone is worth its cost'
                          if ratio is not None and ratio >= 1.3 else
                          'closed: the batch path gains less than 1.3x'),
                method='wall time of each run minus the wall time of loading the model '
                       'and evaluating an empty file')


DEADLINE_TEXT = b'Request deadline exceeded'


def eligible(point):
    """A point counts only if every request in it was answered within its deadline."""
    return not point.get('failures') and not point.get('deadline_exceeded')


def recommend(points, limits):
    """The deployment shape the data supports, and the rule that chose it."""
    best = {}
    for point in filter(eligible, points):
        key = (point['processes'], point['threads'])
        if point['throughput_per_second'] > best.get(key, {}).get('throughput_per_second', -1):
            best[key] = point
    if not best:
        return None
    top = max(p['throughput_per_second'] for p in best.values())
    near = [p for p in best.values() if p['throughput_per_second'] >= .95 * top]
    chosen = min(near, key=lambda p: (p['processes'], -p['throughput_per_second']))
    shape = [p for p in filter(eligible, points) if (p['processes'], p['threads']) ==
             (chosen['processes'], chosen['threads'])]
    saturating = min((p for p in shape if p['throughput_per_second'] >=
                      .95 * chosen['throughput_per_second']),
                     key=lambda p: p['clients_per_process'])
    c = saturating['clients_per_process']
    queued = 2 * c
    return dict(
        processes=chosen['processes'], threads=chosen['threads'],
        placement=chosen['placement'], clients_per_process=c,
        throughput_per_second=saturating['throughput_per_second'],
        p95_seconds=saturating['latency_seconds'].get('p95'),
        limits_per_process=dict(JB_SERVE_QUEUED=queued, JB_SERVE_RETAINED=queued + 2,
                                JB_SERVE_PER_PRINCIPAL=queued + 2),
        server_defaults=limits,
        rule=('Only points where every request was answered (no deadline 504, no failure) '
              'count. Shape: the highest-throughput such point of each P x T; among shapes '
              'within 5% of '
              'the best, the fewest processes (less memory, fewer model loads). Concurrency c: '
              'the fewest clients per process reaching 95% of that shape\'s best throughput. '
              'Limits per process: QUEUED = 2c (a burst of twice the saturating concurrency '
              'waits instead of getting 529, while one decision runs at a time), RETAINED = '
              'QUEUED + 2 (the running decision and one finished answer awaiting delivery), '
              'PER_PRINCIPAL = RETAINED. Placement: each process on its own physical cores, '
              'as measured.'))


def sweep(args, work):
    key = secrets.token_hex(32)
    pool = soak_requests(args.seed, args.dry_run)
    cores, source = physical_cores()
    if args.budget_cores > len(cores) and not args.dry_run:
        raise ValueError(f'--budget-cores {args.budget_cores} exceeds the {len(cores)} '
                         f'physical cores found ({source})')
    shards = sorted(args.model.glob('model-*-of-*.safetensors')) if args.model else []
    report = dict(
        format_version=1, tool='tools/benchmark_serving.py --sweep',
        date=datetime.date.today().isoformat(), mode='dry-run' if args.dry_run else 'model',
        scope=('Sweep self-test against the CPU provider double; no model timings, no '
               'microbatching' if args.dry_run else
               'Process-scaling sweep of jb-serve at a fixed CPU budget'),
        seed=args.seed, budget_cores=args.budget_cores,
        shapes=[f'{p}x{t}' for p, t in args.shapes], clients_per_process=args.clients,
        warmup_seconds=args.warmup_seconds, seconds=args.seconds, mix=DEFAULT_MIX,
        topology=dict(source=source, physical_cores=len(cores), logical_cpus=os.cpu_count(),
                      mapping=('process i of P x T gets cores [i*T, (i+1)*T) of the ordered '
                               'physical-core list; OMP_PLACES lists one logical CPU per core, '
                               'OMP_PROC_BIND=close'
                               + (', and the process affinity is set to the same CPUs'
                                  if hasattr(os, 'sched_setaffinity') else
                                  '; process affinity is not set on this OS'))),
        host_load=args.host_load, build=args.build, model=args.identity,
        corpus={name: digest_bytes(body) for name, _, body in pool},
        server_limits=(dict(retained=64, queued=64) if args.dry_run else
                       dict(retained=16, queued=8, per_principal=8, note='jb-serve defaults')),
        points=[], servers=[], failures=[], passed=False, device=args.device,
        gpu=dict(uuid=args.gpu, preflights=[], rechecks=0) if args.device == 'cuda' else None)
    report['page_cache_before'] = page_cache(shards)
    answers_by_shape = {}
    servers = []
    try:
        for processes, threads in args.shapes:
            shape = f'{processes}x{threads}'
            answers = answers_by_shape.setdefault(shape, {})
            servers, infos = [], []
            if report['gpu']:
                # Idle before each shape: the previous shape's servers have
                # exited, but the utilization reading can still show their work.
                settle = 30 if report['gpu']['preflights'] else 0
                report['gpu']['preflights'].append(
                    gpu_guard.preflight(args.gpu, settle_seconds=settle))
            for index in range(processes):
                cpus = [c['cpu'] for c in cores[index * threads:(index + 1) * threads]] \
                    if not args.dry_run or len(cores) >= args.budget_cores else []
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(('JB_', 'OMP_', 'GOMP_', 'KMP_', 'NOTIFY_SOCKET',
                                            'WATCHDOG_', 'CUDA_VISIBLE_DEVICES'))}
                env.update(omp_environment(threads, cpus) if cpus else
                           {'OMP_NUM_THREADS': str(threads)})
                env.update(device_environment(args))
                if args.dry_run:
                    env.update(JB_HTTP_TEST_KEY=key, JB_HTTP_TEST_RETAINED='64',
                               JB_HTTP_TEST_QUEUED='64')
                    command = [str(args.server)]
                else:
                    env.update(JB_API_KEY=key, JB_TOKENIZER_SHA256=args.identity['tokenizer_sha256'],
                               JB_WEIGHTS_SHA256=','.join(args.identity['weights_sha256']))
                    command = pinned([str(args.server), str(args.model), '0'], cpus)
                server = Server(command, env, work / f'{shape}-server-{index}.stderr.log',
                                args.dry_run, timeout=args.startup_timeout)
                servers.append(server)
                infos.append(dict(shape=shape, index=index, cpus=cpus,
                                  placement={k: env[k] for k in env if k.startswith('OMP_')},
                                  startup_seconds=server.startup_seconds))
            report['servers'] += infos
            cache = page_cache(shards)
            clients = [Client(s.port, key, args.request_timeout) for s in servers]
            for level in args.clients:
                failures = []
                result = closed_loop(clients, pool, level, args.warmup_seconds, args.seconds,
                                     args.seed + level, answers, failures)
                for c in clients:
                    c.idle(args.request_timeout)
                gpu = None
                if report['gpu']:
                    # Only this shape's servers may use the card.
                    gpu = gpu_guard.recheck(args.gpu, {s.process.pid for s in servers})
                    report['gpu']['rechecks'] += 1
                memory = []
                for s in servers:
                    r = proc_resources(s.process.pid)
                    memory.append({k: r.get(k) for k in ('rss_bytes', 'pss_bytes', 'smaps',
                                                         'threads', 'source')})
                result.update(processes=processes, threads=threads, shape=shape,
                              placement=[i['cpus'] for i in infos],
                              startup_seconds=[i['startup_seconds'] for i in infos],
                              memory=memory, page_cache=cache, failures=failures[:50],
                              gpu_memory_mib=gpu and gpu['memory_used_mib'])
                report['points'].append(result)
                report['failures'] += [f'{shape} c={level}: {f}' for f in failures[:50]]
                print(json.dumps(dict(shape=shape, clients_per_process=level,
                                      rps=round(result['throughput_per_second'], 3),
                                      p95=result['latency_seconds'].get('p95'),
                                      deadline_exceeded=result['deadline_exceeded'],
                                      failures=len(failures))), flush=True)
            for s in servers:
                code, _ = s.stop(args.shutdown_timeout)
                if code:
                    report['failures'].append(f'{shape}: server exited {code}')
            servers = []
        shapes = list(answers_by_shape.values())
        common = set.intersection(*(set(a) for a in shapes)) if shapes else set()
        report['answers_identical_across_shapes'] = dict(
            compared=len(common),
            identical=all(len({a[n] for a in shapes}) == 1 for n in common),
            note='informational: thread counts differ between shapes')
        report['recommendation'] = recommend(report['points'], report['server_limits'])
        if args.dry_run or args.skip_microbatch:
            report['microbatching'] = dict(
                skipped='dry run: needs the model' if args.dry_run else '--skip-microbatch')
        elif report['recommendation']:
            rec = report['recommendation']
            report['microbatching'] = microbatch(
                args, work, rec['threads'], [c['cpu'] for c in cores[:rec['threads']]])
        report['passed'] = not report['failures'] and bool(report['points'])
    except Exception as error:
        report['failure'] = f'{type(error).__name__}: {error}'[:2000]
    finally:
        for s in servers:
            s.kill()
    report['page_cache_after'] = page_cache(shards)
    if not args.dry_run and (digest(args.server) != args.build['server']['sha256'] or
                             model_identity(args.model) != args.identity):
        report.update(passed=False, failure='Server or model changed during the run')
    return report


def rescore(path):
    """Re-derive a sweep receipt's verdict and recommendation with the current rule.

    Receipts written before deadline 504s were separated listed them as
    failures (at most 50 per point). They move to deadline_exceeded, marked as a
    lower bound when the list was capped. The measurements are not touched; the
    previous recommendation is kept under recommendation_previous."""
    report = json.loads(path.read_text())
    moved = 0
    for point in report['points']:
        if 'deadline_exceeded' in point:
            continue
        kept = [f for f in point['failures'] if DEADLINE_TEXT.decode() not in f]
        point['deadline_exceeded'] = len(point['failures']) - len(kept)
        point['deadline_exceeded_lower_bound'] = len(point['failures']) >= 50
        moved += point['deadline_exceeded']
        point['failures'] = kept
    report['failures'] = [f for f in report['failures'] if DEADLINE_TEXT.decode() not in f]
    report['recommendation_previous'] = report.get('recommendation')
    report['recommendation'] = recommend(report['points'], report['server_limits'])
    report['passed'] = not report['failures'] and bool(report['points'])
    report['rescored'] = dict(
        date=datetime.date.today().isoformat(), tool_revision=subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None,
        note=f'{moved} deadline 504s moved from failures to deadline_exceeded; latency '
             'percentiles cover answered requests only, so points with deadline 504s '
             'understate their tail')
    path.write_text(json.dumps(report, indent=2) + '\n')
    path.with_suffix('.md').write_text(sweep_markdown(report))
    return report


def sweep_markdown(report):
    def f(v, d=4):
        return '' if v is None else f'{v:.{d}f}'
    lines = [f'# Serving scaling sweep ({report["mode"]}) — {report["date"]}', '',
             report['scope'] + '.', '',
             f'**Result: {"passed" if report["passed"] else "FAILED"}**'
             + (f' — {report["failure"]}' if report.get('failure') else '')
             + f'. Budget {report["budget_cores"]} physical cores; shapes '
             f'{", ".join(report["shapes"])}; {report["warmup_seconds"]} s warm-up and '
             f'{report["seconds"]} s measured per point; soak mix {report["mix"]} without '
             f'disturbances; seed {report["seed"]}.', '',
             '| P × T | Clients/process | Decisions | Deadline 504s | Per second | p50 s | p95 s | '
             'p99 s | Startup s (max) | RSS MiB/process (max) | PSS MiB/process (max) |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for p in report['points']:
        lat = p['latency_seconds']
        rss = [m['rss_bytes'] for m in p['memory'] if m.get('rss_bytes')]
        pss = [m['pss_bytes'] for m in p['memory'] if m.get('pss_bytes')]
        missed = p.get('deadline_exceeded', 0)
        missed = f'≥{missed}' if p.get('deadline_exceeded_lower_bound') else str(missed)
        lines.append(f'| {p["shape"]} | {p["clients_per_process"]} | {p["decisions"]} | {missed} | '
                     f'{p["throughput_per_second"]:.3f} | {f(lat.get("p50"))} | '
                     f'{f(lat.get("p95"))} | {f(lat.get("p99"))} | '
                     f'{max(p["startup_seconds"]):.2f} | '
                     f'{f(max(rss) / (1 << 20), 1) if rss else "n/a"} | '
                     f'{f(max(pss) / (1 << 20), 1) if pss else "unavailable"} |')
    cache = report['page_cache_before']
    lines += ['', 'Page cache of the checkpoint: '
              + (f'{cache["share"]:.1%} resident before the sweep'
                 if cache.get('available') else f'unavailable ({cache.get("reason")})')
              + '; per point in the JSON.']
    rec = report.get('recommendation')
    if rec:
        lines += ['', '## Recommended deployment shape', '',
                  f'{rec["processes"]} process(es) × {rec["threads"]} OpenMP threads, '
                  f'{rec["clients_per_process"]} concurrent client(s) per process '
                  f'({rec["throughput_per_second"]:.3f} decisions/s, p95 '
                  f'{f(rec["p95_seconds"])} s); limits per process '
                  f'`{json.dumps(rec["limits_per_process"])}`.', '',
                  'Placement (logical CPUs, one per physical core): '
                  + '; '.join(f'process {i}: {",".join(map(str, c))}'
                              for i, c in enumerate(rec['placement'])) + '.', '',
                  'Rule: ' + rec['rule']]
    mb = report.get('microbatching', {})
    lines += ['', '## Microbatching', '']
    if 'skipped' in mb:
        lines.append('Not measured: ' + mb['skipped'] + '.')
    elif mb:
        lines.append(f'`jb MODEL eval`, {mb["rows"]} same-schema rows, {mb["threads"]} threads: '
                     f'{f(mb["rows_per_second_1"], 3)} rows/s with JB_MICROBATCH=1, '
                     f'{f(mb["rows_per_second_4"], 3)} with 4 — ratio '
                     f'{f(mb["throughput_ratio"], 3)} (threshold 1.3): **{mb["decision"]}**. '
                     + (f'{mb["identical_rows"]}/{mb["rows"]} rows identical (timing_ms '
                        'excluded). ' if mb.get('identical_rows') is not None else
                        f'{mb.get("identical_rows_invalid", "")} ') + f'{mb["method"]}.')
    t = report['topology']
    build = report['build']
    pl = build['platform']
    hl = report['host_load']
    lines += ['', '## Placement and identity', '',
              f'- Topology: {t["physical_cores"]} physical cores, {t["logical_cpus"]} logical CPUs '
              f'({t["source"]}); {t["mapping"]}.',
              f'- Source `{build["git_revision"]}`' + (' (modified working tree)'
                                                       if build['git_dirty'] else '')
              + (f' ({build["provenance"]})' if build.get('provenance') else '')
              + f'; {build["compiler"]}; {pl["system"]} {pl["machine"]}, {pl["cpu"]}.',
              f'- Competing load before the run: load average {hl["load_average"]}, '
              f'{len(hl["processes_over_one_core"])} other process(es) over one core'
              + (' — **run with --allow-shared**' if hl.get('allowed_shared') else '') + '.']
    if report.get('model'):
        lines.append(f'- Model `{report["model"]["directory"]}`, tokenizer '
                     f'`{report["model"]["tokenizer_sha256"]}`.')
    if report['failures']:
        lines += ['', '## Failures', ''] + [f'- {x}' for x in report['failures'][:20]]
    lines += ['', 'Latency is client wall clock over loopback HTTP. One decision runs at a time '
              'per process, so more clients than processes measure queueing. The load '
              'generator itself is not pinned.', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path)
    p.add_argument('--server', type=Path)
    p.add_argument('--threads', type=int, help='OMP_NUM_THREADS per process')
    p.add_argument('--processes', type=int, default=1)
    p.add_argument('--first-cpu', type=int, default=0)
    p.add_argument('--cpu-stride', type=int,
                   help='CPUs between process ranges (default --threads); 0 keeps --omp-places')
    p.add_argument('--omp-places', default='cores')
    p.add_argument('--omp-proc-bind', default='close')
    p.add_argument('--clients', default='1,2,4', help='concurrency levels per process')
    p.add_argument('--requests', type=int, default=32, help='measured requests per level')
    p.add_argument('--warmup', type=int, default=4)
    p.add_argument('--generated', type=int, default=12)
    p.add_argument('--seed', type=int, default=6006)
    p.add_argument('--report', type=Path)
    p.add_argument('--request-timeout', type=int, default=900)
    p.add_argument('--startup-timeout', type=int, default=900)
    p.add_argument('--shutdown-timeout', type=int, default=90)
    p.add_argument('--dry-run', action='store_true')
    add_device_arguments(p)
    sweep_options = p.add_argument_group('sweep (§2)')
    sweep_options.add_argument('--sweep', action='store_true',
                               help='fixed-budget P x T process-scaling sweep')
    sweep_options.add_argument('--rescore', type=Path, metavar='RECEIPT',
                               help='re-derive a sweep receipt\'s verdict and recommendation')
    sweep_options.add_argument('--budget-cores', type=int,
                               help='physical cores split between processes (64; dry run 4)')
    sweep_options.add_argument('--shapes', help='PxT list using the whole budget '
                               '(default 1xB,2xB/2,4xB/4,8xB/8 where they divide it)')
    sweep_options.add_argument('--seconds', type=float, help='measured seconds per point (600; dry 0.5)')
    sweep_options.add_argument('--warmup-seconds', type=float, help='warm-up per point (60; dry 0.2)')
    sweep_options.add_argument('--microbatch-rows', type=int, default=64)
    sweep_options.add_argument('--skip-microbatch', action='store_true')
    sweep_options.add_argument('--jb', type=Path, default=ROOT / 'jb', help='jb CLI (microbatching)')
    sweep_options.add_argument('--max-load', type=float, default=2.0)
    sweep_options.add_argument('--allow-shared', action='store_true',
                               help='run despite competing load (recorded)')
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    check_device_arguments(p, args)
    if args.rescore:
        report = rescore(args.rescore)
        print(json.dumps(dict(passed=report['passed'], recommendation=report['recommendation'])))
        return 0 if report['passed'] else 1
    if args.sweep:
        sweep_main(p, args)
        return
    try:
        args.clients = [int(c) for c in args.clients.split(',')]
    except ValueError:
        p.error('--clients is a comma-separated list of integers')
    if not all(1 <= c <= 64 for c in args.clients) or not 1 <= args.processes <= 64 or \
            not 1 <= args.requests <= 100000 or not 0 <= args.warmup <= 1000 or \
            not 0 <= args.seed <= 0xffffffff or not 3 <= args.generated <= 1000:
        p.error('Invalid benchmark bounds')
    if sys.platform == 'win32':
        p.error('POSIX only, as jb-serve is')
    if args.dry_run:
        args.server = (args.server or FAKE).resolve(strict=True)
        args.threads = args.threads or 1
    else:
        if not args.model or not args.threads:
            p.error('--model and --threads are required (or --dry-run)')
        args.model = args.model.resolve(strict=True)
        args.server = (args.server or ROOT / 'jb-serve').resolve(strict=True)
    if args.cpu_stride is None:
        args.cpu_stride = args.threads
    if args.processes > 1 and args.cpu_stride and \
            args.first_cpu + args.processes * args.cpu_stride > (os.cpu_count() or 1) \
            and not args.dry_run:
        p.error('Process CPU ranges exceed the logical CPUs; lower --processes or --threads')
    stamp = datetime.date.today().isoformat()
    args.report = (args.report or ROOT / '.build/qualification' /
                   f'serving-benchmark{"-dry-run" if args.dry_run else ""}-{stamp}.json').resolve()
    if args.report.suffix != '.json':
        p.error('--report must end in .json')
    if not args.child:
        from process_tree import run
        if args.report.exists():
            p.error(f'{args.report} exists; choose another --report')
        args.report.parent.mkdir(parents=True, exist_ok=True)
        result = run([sys.executable, str(Path(__file__).resolve()), '--child', *sys.argv[1:]],
                     timeout=24 * 3600)
        raise SystemExit(result.returncode)
    args.identity = None if args.dry_run else model_identity(args.model)
    args.build = build_identity(args.server, None)
    with tempfile.TemporaryDirectory(prefix='jb-benchmark-') as scratch:
        report = campaign(args, Path(scratch))
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    args.report.with_suffix('.md').write_text(markdown(report))
    print(json.dumps(dict(passed=report['passed'], report=str(args.report))))
    raise SystemExit(0 if report['passed'] else 1)


def sweep_main(p, args):
    try:
        args.clients = [int(c) for c in args.clients.split(',')]
    except ValueError:
        p.error('--clients is a comma-separated list of integers')
    dry = args.dry_run
    args.budget_cores = args.budget_cores or (4 if dry else 64)
    default_shapes = ','.join(f'{n}x{args.budget_cores // n}' for n in (1, 2, 4, 8)
                              if args.budget_cores % n == 0 and n <= args.budget_cores)
    try:
        args.shapes = parse_shapes(args.shapes or default_shapes, args.budget_cores)
    except ValueError as error:
        p.error(f'--shapes: {error}')
    args.seconds = args.seconds or (0.5 if dry else 600)
    args.warmup_seconds = args.warmup_seconds if args.warmup_seconds is not None else \
        (0.2 if dry else 60)
    if not all(1 <= c <= 64 for c in args.clients) or not 1 <= args.budget_cores <= 4096 or \
            not 0 < args.seconds <= 86400 or not 0 <= args.warmup_seconds <= 86400 or \
            not 1 <= args.microbatch_rows <= 10000 or not 0 <= args.seed <= 0xffffffff:
        p.error('Invalid sweep bounds')
    if sys.platform == 'win32':
        p.error('POSIX only, as jb-serve is')
    if dry:
        args.server = (args.server or FAKE).resolve(strict=True)
        args.model = None
    else:
        if not args.model:
            p.error('--model is required (or --dry-run)')
        args.model = args.model.resolve(strict=True)
        args.server = (args.server or ROOT / 'jb-serve').resolve(strict=True)
        if not args.skip_microbatch:
            args.jb = args.jb.resolve(strict=True)
    stamp = datetime.date.today().isoformat()
    args.report = (args.report or ROOT / '.build/qualification' /
                   f'serving-scaling{"-dry-run" if dry else ""}-{stamp}.json').resolve()
    if args.report.suffix != '.json':
        p.error('--report must end in .json')
    if not args.child:
        from process_tree import run
        if args.report.exists():
            p.error(f'{args.report} exists; choose another --report')
        check_host(args, p)  # refuse a model run under competing load before anything starts
        args.report.parent.mkdir(parents=True, exist_ok=True)
        result = run([sys.executable, str(Path(__file__).resolve()), '--child', *sys.argv[1:]],
                     timeout=48 * 3600)
        raise SystemExit(result.returncode)
    args.host_load = competing_load(args.max_load, args.gpu)
    args.host_load['allowed_shared'] = args.host_load['competing'] and args.allow_shared
    args.identity = None if dry else model_identity(args.model)
    args.build = build_identity(args.server, None if dry or args.skip_microbatch else args.jb)
    with tempfile.TemporaryDirectory(prefix='jb-scaling-') as scratch:
        report = sweep(args, Path(scratch))
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    args.report.with_suffix('.md').write_text(sweep_markdown(report))
    print(json.dumps(dict(passed=report['passed'], recommendation=(report.get('recommendation') or {})
                          .get('processes'), report=str(args.report))))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
