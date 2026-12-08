#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/benchmark_serving.py; shared-component candidate.
# Adapted: decision latency and throughput for N concurrent clients and for
# several jb-serve processes with explicit OpenMP placement; no GPU, SSE,
# time-to-first-token, tool turns, profiles or native companion report.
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
tool: its numbers say nothing about the model."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualify_http import (FAKE, ROOT, Client, Server, build_identity, canonical, corpus,  # noqa: E402
                          digest, model_identity, summary, without_model)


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
           if not k.startswith(('JB_', 'OMP_', 'GOMP_', 'KMP_', 'NOTIFY_SOCKET', 'WATCHDOG_'))}
    env.update(placement(args, index))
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
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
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


if __name__ == '__main__':
    main()
