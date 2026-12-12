#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Adapted from inkleberry 319b0c3 tools/run_cuda_smoke.py (the idle-GPU guard);
# shared-component candidate. Adapted: a library for the qualification tools
# with a run-time re-check that allows the tool's own servers and a settle
# period for the utilization reading after them; no Windows
# desktop reservation; does not start the child itself.
"""Idle-GPU guard for qualification on a reserved card (docs/design/cuda-serving.md §2).

Before a run, the approved GPU must be idle: its UUID answers, no compute
process uses it, utilization is 0% and at most --max-memory-mib is in use.
During a run, recheck() refuses any compute process on it that the tool did
not start; xid_events() reads the card's Xid errors from the kernel log. A
refusal raises Refused; the tools turn it into a failed receipt instead of a
skewed one. Reads nvidia-smi and journalctl only; changes no GPU setting.

    tools/gpu_guard.py --gpu GPU-…        # the preflight, as JSON; exit 1 if refused
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time

UUID = re.compile(r'GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
IDLE_MEMORY_MIB = 256


class Refused(Exception):
    """The GPU is not the approved idle card, or something foreign uses it."""


def valid_uuid(uuid):
    return bool(uuid) and UUID.fullmatch(uuid) is not None


def smi(*arguments, timeout=30):
    tool = shutil.which('nvidia-smi')
    if not tool:
        raise Refused('nvidia-smi is not installed')
    try:
        return subprocess.run([tool, *arguments], capture_output=True, text=True, check=True,
                              timeout=timeout).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        raise Refused(f'nvidia-smi failed: {type(error).__name__}') from error


def number(value, what):
    try:
        return int(value)
    except ValueError:
        raise Refused(f'{what} is not measurable ({value!r}); refusing to run') from None


def state(uuid):
    """One reading of the card and of every compute process on it."""
    if not valid_uuid(uuid):
        raise Refused('the GPU must be named by its UUID (GPU-…)')
    row = smi('-i', uuid, '--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu,'
              'driver_version', '--format=csv,noheader,nounits').strip()
    fields = [x.strip() for x in row.split(',')]
    if len(fields) != 6 or fields[0] != uuid:
        raise Refused('GPU identity preflight failed')
    processes = []
    for line in smi('--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                    '--format=csv,noheader,nounits').splitlines():
        row = [x.strip() for x in line.split(',')]
        if not line.strip() or row[0] != uuid:
            continue
        if len(row) != 4 or not row[1].isdigit():
            raise Refused('a compute process on the GPU is not observable')
        processes.append(dict(pid=int(row[1]), name=row[2], memory_mib=row[3]))
    return dict(time=round(time.time(), 3), uuid=uuid, name=fields[1],
                memory_used_mib=number(fields[2], 'GPU memory'),
                memory_total_mib=number(fields[3], 'GPU memory'),
                utilization_percent=number(fields[4], 'GPU utilization'),
                driver=fields[5], processes=processes)


def preflight(uuid, max_memory_mib=IDLE_MEMORY_MIB, settle_seconds=0):
    """The approved card is idle; returns the reading for the receipt.

    Utilization is nvidia-smi's average over its last sample period, so right
    after a tool's own servers exit it can still show their work. With
    settle_seconds, a busy or occupied reading is read again once a second
    for up to that long before it is refused. A compute process is refused at
    once."""
    deadline = time.monotonic() + settle_seconds
    while True:
        s = state(uuid)
        if s['processes']:
            raise Refused(f'the GPU has {len(s["processes"])} compute process(es): '
                          + ', '.join(f'{p["name"]} ({p["pid"]})' for p in s['processes']))
        if s['utilization_percent'] != 0:
            reason = f'the GPU is {s["utilization_percent"]}% busy'
        elif s['memory_used_mib'] > max_memory_mib:
            reason = (f'{s["memory_used_mib"]} MiB of GPU memory is in use '
                      f'(at most {max_memory_mib} when idle)')
        else:
            return s
        if time.monotonic() >= deadline:
            raise Refused(reason)
        time.sleep(1)


def recheck(uuid, owned):
    """During a run: every compute process on the card is one of ours."""
    s = state(uuid)
    foreign = [p for p in s['processes'] if p['pid'] not in set(owned)]
    if foreign:
        raise Refused('a foreign compute process appeared on the GPU: '
                      + ', '.join(f'{p["name"]} ({p["pid"]})' for p in foreign))
    return s


XID = re.compile(r'NVRM: Xid \(PCI:([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)[^)]*\)')


def pci_address(text):
    """(domain, bus, device) from nvidia-smi's 00000000:C1:00.0 or the kernel's 0000:c1:00."""
    parts = text.strip().split(':')
    if len(parts) != 3:
        raise Refused(f'the PCI address {text.strip()!r} is not readable')
    return int(parts[0], 16), int(parts[1], 16), int(parts[2].split('.')[0], 16)


def xid_events(uuid, since):
    """The kernel log's NVIDIA Xid errors for this card since a wall-clock
    time (seconds since the epoch), from journalctl -k. Raises Refused when
    the kernel log cannot be read: an unread log is not a clean one."""
    if not valid_uuid(uuid):
        raise Refused('the GPU must be named by its UUID (GPU-…)')
    card = pci_address(smi('-i', uuid, '--query-gpu=pci.bus_id', '--format=csv,noheader'))
    tool = shutil.which('journalctl')
    if not tool:
        raise Refused('journalctl is not installed; the kernel log is not observable')
    try:
        log = subprocess.run([tool, '-k', '--no-pager', '-o', 'short-iso',
                              '--since', f'@{int(since)}'], capture_output=True, text=True,
                             check=True, timeout=60).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        raise Refused(f'the kernel log is not observable: {type(error).__name__}') from error
    events = []
    for line in log.splitlines():
        m = XID.search(line)
        if m and tuple(int(x, 16) for x in m.groups()) == card:
            events.append(line.strip()[:300])
    return events


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gpu', required=True, help='approved GPU UUID')
    p.add_argument('--max-memory-mib', type=int, default=IDLE_MEMORY_MIB)
    args = p.parse_args(argv)
    try:
        print(json.dumps(dict(passed=True, **preflight(args.gpu, args.max_memory_mib))))
    except Refused as error:
        print(json.dumps(dict(passed=False, gpu=args.gpu, refused=str(error))))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
