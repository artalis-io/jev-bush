#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Pull-based, unattended model-backed release gate for signed Jev Bush tags.

Runs on the qualification host (docs/design/cpu-serving-qualification.md §4,
deploy/release-gate/README.md). Nothing from GitHub executes here unless it is
a tag object signed by an allowed maintainer key. Each tick:

  1. takes an exclusive lock in the work directory (another tick: exit 75);
  2. lists the repository's releases and selects non-draft `v*` releases with
     no `model-release-TAG.json` asset;
  3. refreshes a mirror clone and verifies each candidate's tag object in a
     dedicated GnuPG home holding only the pinned key: GOODSIG and VALIDSIG by
     an allowed fingerprint, a tag object named like its ref, pointing at a
     commit. Lightweight, unsigned, bad or foreign tags are refused and never
     run;
  4. checks for competing load and defers if the host is busy (exit 75);
  5. checks the verified commit out into a fresh run directory, verifies the
     model against that commit's benchmarks/golden-fixture.json and the
     dataset against its eval/fetch_openjev.py (fetching it with that script
     when missing), and runs the steps of .github/workflows/model-release.yml
     plus `make qualify-http` under `nice -n 19 ionice -c3`, each with a
     timeout and a log;
  6. with a "gpu" section, and only once every CPU step has passed: if the
     tag's own tools/gpu_guard.py finds the reserved card idle, builds with
     -DJB_CUDA and runs the self-test, golden and invariance, and
     `make qualify-http` with --device cuda on that card. A busy card, or a
     tag older than the guard, leaves the receipt "GPU not qualified" and the
     CPU steps decide; a GPU step that runs and fails fails the gate;
  7. uploads model-release-TAG.{json,md} and http-qualification-TAG.{json,md}
     (and -cuda for the GPU run) with `gh release upload` (never --clobber).
     A failed gate uploads a receipt with "passed": false, so the tag is not
     retried endlessly.

Modes (exactly one of --once, --plan, or --tag TAG [--plan]):
  --once       one tick (what the systemd timer runs)
  --plan       list, fetch and verify; print what would run; build nothing,
               upload nothing. Works without a token on a public repository.
  --tag TAG    one tick restricted to TAG (still verified and load-checked)

Configuration (--config FILE, JSON; `~` is expanded in paths):
  repo                  "artalis-io/jev-bush"
  remote                clone URL (default https://github.com/<repo>.git)
  workdir               state, lock, mirror, keyring and run directories
  model                 checkpoint directory (digests from the tag's fixture)
  dataset               OpenJev JSONL path; fetched with the tag's
                        eval/fetch_openjev.py when missing
  threads               OMP_NUM_THREADS for the gate (32 on core)
  allowed_fingerprints  list of primary-key fingerprints allowed to sign tags
  maintainer_key        armored public key file; it must hold only allowed keys
  token_file            fine-grained token (Contents: read and write on this
                        repository only); a regular file owned by this user,
                        mode 0600. Read here, passed only to `gh` as GH_TOKEN,
                        never logged
  load                  {"max_loadavg_1m": 8.0, "busy_cpu_percent": 100,
                         "max_busy_processes": 0, "max_gpu_compute_apps": 0,
                         "ignore_commands": [], "sample_seconds": 2}
                        With a "gpu" section, GPU compute applications no longer
                        defer the CPU steps; the per-device guard decides the GPU
                        steps instead
  gpu                   {"uuid": "GPU-…", "max_memory_mib": 256}: the card
                        reserved for the GPU steps (docs/design/cuda-serving.md)
  ignore_tags           tags never gated, e.g. ["v0.4.0"] (its receipt was made by hand)
  keep_runs             run directories kept after pruning (default 5)
  max_attempts          interrupted runs before a failed receipt (default 2)
  step_timeouts         {"build": 3600, ...} seconds per step
  host_label            host name printed in receipts (default: hostname)
  python, make, cc, git, gpg, gh   executables (defaults: names on PATH)

Exit codes (deploy/release-gate/jev-bush-release-gate.service):
  0 nothing to do, or a passing receipt uploaded; 1 unexpected error;
  2 configuration or usage error; 3 --tag refused or not eligible;
  4 gate failed and its failed receipt was uploaded; 5 upload or GitHub error;
  75 deferred: lock held or host busy (systemd treats it as success).
"""

import argparse
import contextlib
import datetime
import fcntl
import fnmatch
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

EXIT_OK, EXIT_ERROR, EXIT_CONFIG, EXIT_REFUSED, EXIT_GATE_FAILED, EXIT_UPLOAD = 0, 1, 2, 3, 4, 5
EXIT_DEFERRED = 75

TAG_NAME = re.compile(r'^v[0-9A-Za-z][0-9A-Za-z._+-]{0,63}$')
FPR = re.compile(r'^[0-9A-F]{40}$')
BAD_STATUS = ('BADSIG', 'ERRSIG', 'EXPSIG', 'EXPKEYSIG', 'REVKEYSIG', 'NO_PUBKEY', 'FAILURE')
STEP_TIMEOUTS = {'inputs': 3600, 'build': 3600, 'selftest': 600, 'golden-invariance': 5400,
                 'library-faults': 3600, 'library-concurrency': 3600, 'provider': 3600,
                 'qualify-http': 5400, 'manifest': 1800, 'gpu-guard': 300,
                 'cuda-build': 3600, 'cuda-selftest': 600, 'cuda-golden-invariance': 5400,
                 'cuda-qualify-http': 5400}
GPU_UUID = re.compile(r'^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
LOAD_DEFAULTS = {'max_loadavg_1m': 8.0, 'busy_cpu_percent': 100.0, 'max_busy_processes': 0,
                 'max_gpu_compute_apps': 0, 'ignore_commands': [], 'sample_seconds': 2.0}
COMPILE = '-O3 -std=c11 -Wall -Wextra -pedantic -Werror'
KEPT_ENV = ('PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'XDG_RUNTIME_DIR')

log = logging.getLogger('release-gate')


class ConfigError(Exception):
    pass


class GitHubError(Exception):
    pass


# ---------------------------------------------------------------- configuration

def load_config(path):
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ConfigError(f'cannot read config {path}: {e}') from None
    if not isinstance(raw, dict):
        raise ConfigError('config must be a JSON object')
    cfg = dict(raw)
    for key in ('repo', 'workdir', 'model', 'dataset', 'threads', 'allowed_fingerprints',
                'maintainer_key'):
        if key not in cfg:
            raise ConfigError(f'config is missing "{key}"')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', str(cfg['repo'])):
        raise ConfigError('repo must be OWNER/NAME')
    for key in ('workdir', 'model', 'dataset', 'maintainer_key', 'token_file'):
        if cfg.get(key):
            cfg[key] = Path(os.path.expanduser(str(cfg[key]))).absolute()
    if not isinstance(cfg['threads'], int) or cfg['threads'] < 1:
        raise ConfigError('threads must be a positive integer')
    fprs = cfg['allowed_fingerprints']
    if isinstance(fprs, str):
        fprs = [fprs]
    fprs = [str(f).replace(' ', '').upper() for f in fprs]
    if not fprs or not all(FPR.match(f) for f in fprs):
        raise ConfigError('allowed_fingerprints must list 40-hex-digit fingerprints')
    cfg['allowed_fingerprints'] = fprs
    cfg.setdefault('remote', f'https://github.com/{cfg["repo"]}.git')
    cfg['load'] = {**LOAD_DEFAULTS, **cfg.get('load', {})}
    cfg['step_timeouts'] = {**STEP_TIMEOUTS, **cfg.get('step_timeouts', {})}
    if cfg.get('gpu') is not None:
        gpu = cfg['gpu']
        if not isinstance(gpu, dict) or not GPU_UUID.match(str(gpu.get('uuid', ''))) or \
                not isinstance(gpu.get('max_memory_mib', 256), int):
            raise ConfigError('gpu must be {"uuid": "GPU-…"} with an optional integer '
                              'max_memory_mib')
        cfg['gpu'] = {'uuid': gpu['uuid'], 'max_memory_mib': gpu.get('max_memory_mib', 256)}
    cfg.setdefault('keep_runs', 5)
    cfg['ignore_tags'] = list(cfg.get('ignore_tags', []))
    cfg.setdefault('max_attempts', 2)
    cfg.setdefault('host_label', socket.gethostname().split('.')[0])
    for tool in ('python', 'make', 'cc', 'git', 'gpg', 'gh'):
        cfg.setdefault(tool, 'python3' if tool == 'python' else tool)
    return cfg


def read_token(path):
    """The token, if `path` is a regular file owned by this user with mode 0600 or stricter."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    except OSError as e:
        raise ConfigError(f'cannot open token file {path}: {e.strerror}') from None
    with os.fdopen(fd, 'r') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ConfigError(f'token file {path} is not a regular file')
        if st.st_uid != os.getuid():
            raise ConfigError(f'token file {path} is not owned by this user')
        if st.st_mode & 0o077:
            raise ConfigError(f'token file {path} must have mode 0600 '
                              f'(has {stat.S_IMODE(st.st_mode):04o})')
        token = f.read().strip()
    if not token or any(c.isspace() for c in token):
        raise ConfigError(f'token file {path} is empty or malformed')
    return token


# ---------------------------------------------------------------- subprocesses

def run(argv, **kw):
    kw.setdefault('stdout', subprocess.PIPE)
    kw.setdefault('stderr', subprocess.PIPE)
    kw.setdefault('text', True)
    if 'input' not in kw:
        kw.setdefault('stdin', subprocess.DEVNULL)
    return subprocess.run([str(a) for a in argv], check=False, **kw)


def git_env(gnupghome=None):
    env = {k: os.environ[k] for k in KEPT_ENV if k in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT='0',
               LC_ALL='C')
    if gnupghome:
        env['GNUPGHOME'] = str(gnupghome)
    return env


def git(cfg_git, git_dir, *args, gnupghome=None, gpg='gpg', check=True):
    argv = [cfg_git, '-c', f'gpg.program={gpg}', '-c', 'gpg.format=openpgp',
            '--git-dir', str(git_dir), *args]
    r = run(argv, env=git_env(gnupghome))
    if check and r.returncode:
        raise RuntimeError(f'git {" ".join(map(str, args))} failed: {r.stderr.strip()[-500:]}')
    return r


def gh_env(token):
    env = {k: os.environ[k] for k in KEPT_ENV if k in os.environ}
    env.update(GH_TOKEN=token, GH_PROMPT_DISABLED='1', GH_NO_UPDATE_NOTIFIER='1',
               NO_COLOR='1')
    return env


# ---------------------------------------------------------------- releases

def list_releases(cfg, token):
    """[{tag_name, draft, prerelease, assets: [names]}] for every release."""
    if token is None:
        return list_releases_anonymous(cfg['repo'])
    r = run([cfg['gh'], 'api', '--paginate',
             f'repos/{cfg["repo"]}/releases?per_page=100',
             '--jq', '.[] | {tag_name, draft, prerelease, assets: [.assets[].name]}'],
            env=gh_env(token))
    if r.returncode:
        raise GitHubError(f'gh api releases failed (exit {r.returncode}): '
                          f'{r.stderr.strip()[-300:]}')
    releases = []
    for line in r.stdout.splitlines():
        if line.strip():
            releases.append(json.loads(line))
    return releases


def list_releases_anonymous(repo):
    releases, page = [], 1
    while True:
        url = f'https://api.github.com/repos/{repo}/releases?' + urllib.parse.urlencode(
            {'per_page': 100, 'page': page})
        req = urllib.request.Request(url, headers={'Accept': 'application/vnd.github+json',
                                                   'User-Agent': 'jev-bush-release-gate'})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                chunk = json.load(resp)
        except (OSError, ValueError) as e:
            raise GitHubError(f'anonymous release listing failed: {e}') from None
        if not chunk:
            return releases
        releases += [{'tag_name': x['tag_name'], 'draft': x['draft'],
                      'prerelease': x['prerelease'],
                      'assets': [a['name'] for a in x.get('assets', [])]} for x in chunk]
        page += 1


def receipt_name(tag):
    return f'model-release-{tag}.json'


def select_candidates(releases, pattern='v*'):
    """Non-draft releases of `pattern` tags without a gate receipt, oldest name first."""
    out = []
    for rel in releases:
        tag = rel.get('tag_name') or ''
        if rel.get('draft') or not fnmatch.fnmatchcase(tag, pattern):
            continue
        if not TAG_NAME.match(tag):
            log.warning('ignoring release with unsafe tag name %r', tag)
            continue
        if receipt_name(tag) in (rel.get('assets') or []):
            continue
        out.append(rel)
    return sorted(out, key=lambda r: version_key(r['tag_name']))


def version_key(tag):
    return [(0, int(p), '') if p.isdigit() else (1, 0, p) for p in re.split(r'[.+-]', tag[1:])]


# ---------------------------------------------------------------- signatures

def prepare_keyring(gnupghome, key_file, allowed, gpg='gpg'):
    """A fresh GnuPG home holding only `key_file`, whose primary keys must all be allowed."""
    gnupghome = Path(gnupghome)
    if gnupghome.exists():
        if shutil.which('gpgconf'):
            run(['gpgconf', '--homedir', gnupghome, '--kill', 'all'])
        shutil.rmtree(gnupghome)
    gnupghome.mkdir(mode=0o700, parents=True)
    # Public-key import and verification need no agent; do not leave one running.
    (gnupghome / 'gpg.conf').write_text('no-autostart\n')
    # The exit status is not decisive (gpg reports agent socket trouble as an error even
    # though public-key import needs no agent); the listing below is.
    imported = run([gpg, '--batch', '--homedir', gnupghome, '--import', key_file])
    r = run([gpg, '--batch', '--homedir', gnupghome, '--with-colons', '--fingerprint'])
    primary, previous = [], ''
    for line in r.stdout.splitlines():
        fields = line.split(':')
        if fields[0] == 'fpr' and previous == 'pub':
            primary.append(fields[9].upper())
        if fields[0] != 'fpr':
            previous = fields[0]
    foreign = sorted(set(primary) - set(allowed))
    if not primary:
        raise ConfigError(f'cannot import maintainer key {key_file}: '
                          f'{imported.stderr.strip()[-300:]}')
    if foreign:
        raise ConfigError(f'maintainer key file {key_file} must hold only allowed keys '
                          f'(found {", ".join(primary)})')
    trust = ''.join(f'{f}:6:\n' for f in primary)
    r = run([gpg, '--batch', '--homedir', gnupghome, '--import-ownertrust'], input=trust)
    if r.returncode:
        raise ConfigError(f'cannot set trust in {gnupghome}: {r.stderr.strip()[-300:]}')
    return primary


def verify_tag(git_dir, tag, gnupghome, allowed, git_exe='git', gpg='gpg'):
    """Accept `tag` only if it is an annotated tag object of that name, pointing at a
    commit, with a good signature by an allowed primary fingerprint."""
    result = {'tag': tag, 'accepted': False, 'reason': None, 'tag_object': None,
              'commit': None, 'fingerprint': None}
    allowed = {f.upper() for f in allowed}

    def refuse(reason):
        result['reason'] = reason
        return result

    if not TAG_NAME.match(tag):
        return refuse('unsafe tag name')
    r = git(git_exe, git_dir, 'rev-parse', '--verify', '--quiet', f'refs/tags/{tag}',
            check=False)
    if r.returncode:
        return refuse('tag not found in the mirror')
    oid = r.stdout.strip()
    result['tag_object'] = oid
    kind = git(git_exe, git_dir, 'cat-file', '-t', oid).stdout.strip()
    if kind != 'tag':
        return refuse(f'lightweight tag (ref points at a {kind}, not a signed tag object)')
    header = git(git_exe, git_dir, 'cat-file', 'tag', oid).stdout.split('\n\n', 1)[0]
    fields = dict(line.split(' ', 1) for line in header.splitlines() if ' ' in line)
    if fields.get('type') != 'commit':
        return refuse(f'tag object points at a {fields.get("type")}, not a commit')
    if fields.get('tag') != tag:
        return refuse(f'tag object is named {fields.get("tag")!r}, not {tag!r}')
    r = git(git_exe, git_dir, 'verify-tag', '--raw', oid, gnupghome=gnupghome, gpg=gpg,
            check=False)
    status = [line.split()[1:] for line in r.stderr.splitlines() if line.startswith('[GNUPG:] ')]
    names = {s[0] for s in status if s}
    bad = sorted(names.intersection(BAD_STATUS))
    if bad:
        return refuse(f'signature not accepted ({", ".join(bad)})')
    if 'GOODSIG' not in names or 'VALIDSIG' not in names:
        return refuse('unsigned tag (no good signature)')
    if r.returncode:
        return refuse(f'git verify-tag failed (exit {r.returncode})')
    signers = set()
    for s in status:
        if s and s[0] == 'VALIDSIG':
            signers.add(s[1].upper())
            if len(s) > 10:
                signers.add(s[10].upper())
    match = sorted(signers & allowed)
    if not match:
        return refuse(f'signed by a key that is not allowed ({", ".join(sorted(signers))})')
    result.update(accepted=True, fingerprint=match[0], commit=fields['object'],
                  reason='good signature by an allowed key')
    return result


# ---------------------------------------------------------------- mirror and checkout

def refresh_mirror(cfg, mirror):
    if not (mirror / 'HEAD').exists():
        if mirror.exists():
            shutil.rmtree(mirror)
        r = run([cfg['git'], 'clone', '--quiet', '--mirror', cfg['remote'], mirror],
                env=git_env())
        if r.returncode:
            raise GitHubError(f'git clone --mirror failed: {r.stderr.strip()[-300:]}')
    r = git(cfg['git'], mirror, 'fetch', '--quiet', '--prune', '--tags', 'origin', check=False)
    if r.returncode:
        raise GitHubError(f'git fetch failed: {r.stderr.strip()[-300:]}')


def checkout(cfg, mirror, commit, src):
    git(cfg['git'], mirror, 'worktree', 'prune')
    git(cfg['git'], mirror, 'worktree', 'add', '--quiet', '--detach', src, commit)


def prune_runs(cfg, runs, mirror, keep):
    if not runs.is_dir():
        return
    dirs = sorted((d for d in runs.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    for d in dirs[:max(0, len(dirs) - keep)]:
        log.info('pruning run directory %s', d)
        shutil.rmtree(d, ignore_errors=True)
    if (mirror / 'HEAD').exists():
        git(cfg['git'], mirror, 'worktree', 'prune', check=False)


# ---------------------------------------------------------------- inputs

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pinned_inputs(src):
    """(model id, {file: sha256}, dataset revision, dataset sha256) from the tag itself."""
    fixture = json.loads((src / 'benchmarks/golden-fixture.json').read_text())['model']
    text = (src / 'eval/fetch_openjev.py').read_text()
    revision = re.search(r'^REVISION = "([0-9a-f]{40})"$', text, re.M)
    digest = re.search(r'^SHA256 = "([0-9a-f]{64})"$', text, re.M)
    if not revision or not digest:
        raise ValueError('eval/fetch_openjev.py has no REVISION/SHA256 constants')
    return fixture['id'], dict(fixture['files']), revision.group(1), digest.group(1)


# ---------------------------------------------------------------- load

def observe_load(limits, gpu=None):
    obs = {'loadavg_1m': os.getloadavg()[0], 'cpus': os.cpu_count(), 'busy_processes': [],
           'gpu_compute_apps': None}
    ignore = set(limits.get('ignore_commands', []))
    own = {os.getpid(), os.getppid()}
    for pid, cmd, pct in busy_processes(float(limits['sample_seconds'])):
        if pid not in own and cmd not in ignore and pct > float(limits['busy_cpu_percent']):
            obs['busy_processes'].append({'pid': pid, 'command': cmd, 'cpu_percent': round(pct)})
    if shutil.which('nvidia-smi'):
        r = run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
        if r.returncode == 0:
            obs['gpu_compute_apps'] = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    reasons = []
    if obs['loadavg_1m'] > float(limits['max_loadavg_1m']):
        reasons.append(f'1-minute load {obs["loadavg_1m"]:.2f} > {limits["max_loadavg_1m"]}')
    if len(obs['busy_processes']) > int(limits['max_busy_processes']):
        reasons.append(f'{len(obs["busy_processes"])} processes over '
                       f'{limits["busy_cpu_percent"]}% CPU')
    # With a reserved card, the per-device guard decides the GPU steps and
    # work on any GPU does not hold up the CPU steps.
    if not gpu and obs['gpu_compute_apps'] and len(obs['gpu_compute_apps']) > int(
            limits['max_gpu_compute_apps']):
        reasons.append(f'{len(obs["gpu_compute_apps"])} GPU compute applications')
    obs['busy'] = reasons
    return obs


def busy_processes(seconds):
    """[(pid, command, cpu percent)] over a short sample (Linux /proc), else from ps."""
    if Path('/proc/self/stat').exists():
        def sample():
            out = {}
            for d in Path('/proc').iterdir():
                if d.name.isdigit():
                    try:
                        text = (d / 'stat').read_text()
                    except OSError:
                        continue
                    comm = text[text.index('(') + 1:text.rindex(')')]
                    rest = text[text.rindex(')') + 2:].split()
                    out[int(d.name)] = (comm, int(rest[11]) + int(rest[12]))
            return out
        hz = os.sysconf('SC_CLK_TCK')
        first, start = sample(), time.monotonic()
        time.sleep(seconds)
        second, elapsed = sample(), time.monotonic() - start
        return [(pid, comm, 100.0 * (ticks - first[pid][1]) / hz / elapsed)
                for pid, (comm, ticks) in second.items() if pid in first]
    r = run(['ps', '-A', '-o', 'pid=,%cpu=,comm='])
    out = []
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            with contextlib.suppress(ValueError):
                out.append((int(parts[0]), os.path.basename(parts[2]), float(parts[1])))
    return out


# ---------------------------------------------------------------- gate steps

def gate_steps(cfg, model, dataset, digests, qualify_dir):
    """(name, display command, [(argv, extra env)]) in model-release.yml order."""
    py, mk, cc, t = cfg['python'], cfg['make'], cfg['cc'], str(cfg['threads'])
    shards = [digests[k] for k in sorted(digests) if k.endswith('.safetensors')]
    m, d = str(model), str(dataset)
    return [
        ('build', f"make clean; make CFLAGS='{COMPILE}' OMPFLAGS=-fopenmp; jb-sequential; "
                  'library-model-faults; test-provider; jb-serve', [
            ([mk, 'clean'], {}),
            ([mk, f'CFLAGS={COMPILE}', 'OMPFLAGS=-fopenmp'], {}),
            ([cc, *COMPILE.split(), '-fopenmp', '-DJB_CANVAS_SEQUENTIAL', 'dist/jb.c', '-lm',
              '-o', 'jb-sequential'], {}),
            ([cc, '-O2', '-std=c11', '-Wall', '-Wextra', '-pedantic', '-Werror', '-Iinclude',
              'test/library_model_faults.c', 'libjb.a', '-fopenmp', '-lm', '-o',
              'library-model-faults'], {}),
            ([mk, 'test-provider', 'OMPFLAGS=-fopenmp'], {}),
            ([mk, 'OMPFLAGS=-fopenmp', 'jb-serve'], {})]),
        ('selftest', './jb --selftest', [(['./jb', '--selftest'], {})]),
        ('golden-invariance', 'tools/release_model_check.sh ./jb ./jb-sequential ./libjb.so '
                              'MODEL DATASET',
         [(['sh', 'tools/release_model_check.sh', './jb', './jb-sequential', './libjb.so', m, d],
           {})]),
        ('library-faults', f'OMP_NUM_THREADS={t} ./library-model-faults MODEL '
                           'examples/request.json',
         [(['./library-model-faults', m, 'examples/request.json'], {})]),
        ('library-concurrency', 'OMP_NUM_THREADS=1 tools/check_library_concurrency.py ./libjb.so '
                                'MODEL examples/request.json --workers 4 --iterations 2',
         [([py, 'tools/check_library_concurrency.py', './libjb.so', m, 'examples/request.json',
            '--workers', '4', '--iterations', '2'], {'OMP_NUM_THREADS': '1'})]),
        ('provider', f'OMP_NUM_THREADS={t} ./test-provider MODEL examples/request.json '
                     '<tokenizer and shard digests>',
         [(['./test-provider', m, 'examples/request.json', digests['tokenizer.json'], *shards],
           {})]),
        ('qualify-http', f'make OMPFLAGS=-fopenmp qualify-http MODEL=... THREADS={t}',
         [([mk, 'OMPFLAGS=-fopenmp', 'qualify-http', f'MODEL={m}', f'THREADS={t}',
            f'QUALIFY_DIR={qualify_dir}'], {})]),
    ]


def cuda_steps(cfg, uuid, model, dataset, qualify_dir):
    """The GPU steps, run on the reserved card after the CPU steps passed. The
    CUDA build replaces the CPU binaries, which the manifest has recorded."""
    py, mk, cc = cfg['python'], cfg['make'], cfg['cc']
    m, d = str(model), str(dataset)
    flags, libs = f'{COMPILE} -DJB_CUDA', 'LDLIBS=-lm -ldl -lpthread'
    card = {'CUDA_VISIBLE_DEVICES': uuid}
    return [
        ('cuda-build', f"make clean; make CFLAGS='{flags}' OMPFLAGS=-fopenmp; jb-sequential; "
                       'jb-serve', [
            ([mk, 'clean'], {}),
            ([mk, f'CFLAGS={flags}', 'OMPFLAGS=-fopenmp', libs], {}),
            ([cc, *flags.split(), '-fopenmp', '-DJB_CANVAS_SEQUENTIAL', 'dist/jb.c', '-lm',
              '-ldl', '-lpthread', '-o', 'jb-sequential'], {}),
            ([mk, f'CFLAGS={flags}', 'OMPFLAGS=-fopenmp', libs, 'jb-serve'], {})]),
        ('cuda-selftest', 'CUDA_VISIBLE_DEVICES=GPU ./jb --selftest',
         [(['./jb', '--selftest'], card)]),
        ('cuda-golden-invariance', 'CUDA_VISIBLE_DEVICES=GPU tools/release_model_check.sh ./jb '
                                   './jb-sequential ./libjb.so MODEL DATASET',
         [(['sh', 'tools/release_model_check.sh', './jb', './jb-sequential', './libjb.so', m, d],
           card)]),
        ('cuda-qualify-http', f'make qualify-http MODEL=... QUALIFY_ARGS="--device cuda --gpu GPU"',
         [([mk, 'OMPFLAGS=-fopenmp', f'CFLAGS={flags}', libs, 'qualify-http', f'MODEL={m}',
            f'THREADS={cfg["threads"]}', f'QUALIFY_DIR={qualify_dir}',
            f'QUALIFY_ARGS=--device cuda --gpu {uuid}'], {})]),
    ]


def run_cuda(cfg, receipt, record, src, env, logs, out, tag, model, dataset, run_dir):
    """The GPU steps behind the tag's own idle-GPU guard. Returns the files to
    upload; sets receipt['gpu'] and, when a GPU step fails, failed_step."""
    gpu = cfg['gpu']
    info = receipt['gpu'] = {'uuid': gpu['uuid'], 'qualified': False, 'reason': None,
                             'preflights': []}
    if not (src / 'tools/gpu_guard.py').exists():
        info['reason'] = 'GPU not qualified: this tag predates CUDA serving qualification'
        return []
    qualify_dir = run_dir / 'qualification-cuda'
    files = []
    for name, display, commands in cuda_steps(cfg, gpu['uuid'], model, dataset, qualify_dir):
        guard = logs / f'gpu-guard-{name}.json'
        run_step('gpu-guard', [([cfg['python'], 'tools/gpu_guard.py', '--gpu', gpu['uuid'],
                                 '--max-memory-mib', str(gpu['max_memory_mib'])], {})],
                 src, env, cfg['step_timeouts']['gpu-guard'], logs / 'gpu-guard.log',
                 stdout_to=guard)
        try:
            verdict = json.loads(guard.read_text())
        except (OSError, ValueError):
            verdict = {'passed': False, 'refused': 'the guard gave no verdict'}
        info['preflights'].append(dict(verdict, before=name))
        if not verdict.get('passed'):
            info['reason'] = f'GPU not qualified: before {name}, {verdict.get("refused")}'
            receipt['notes'].append(info['reason'] + '; the CPU steps decide this gate.')
            return files
        started = time.monotonic()
        ok, summary = run_step(name, commands, src, env, cfg['step_timeouts'][name],
                               logs / f'{name}.log')
        if ok and name != 'cuda-build':
            tail = last_line(logs / f'{name}.log')
            summary = f'passed: {tail}' if tail else 'passed'
        if name == 'cuda-qualify-http':
            qjson = sorted(qualify_dir.glob('http-qualification-*.json'))
            q = json.loads(qjson[-1].read_text()) if qjson else {}
            if qjson:
                qname = f'http-qualification-{tag}-cuda'
                shutil.copy(qjson[-1], out / f'{qname}.json')
                files.append(out / f'{qname}.json')
                if qjson[-1].with_suffix('.md').exists():
                    shutil.copy(qjson[-1].with_suffix('.md'), out / f'{qname}.md')
                    files.append(out / f'{qname}.md')
                info['http_qualification'] = f'{qname}.json'
            if 'gpu_preflight' in q.get('failed', []):
                # The card turned busy between the guard and the tool's own check.
                info['reason'] = 'GPU not qualified: qualify-http found the card busy'
                receipt['notes'].append(info['reason'] + '; the CPU steps decide this gate.')
                record(name, display, 'not run: the card was busy', time.monotonic() - started)
                return files
            if ok and not q.get('passed'):
                ok = False
                summary = f'failed: see http-qualification-{tag}-cuda.json'
        record(name, display, summary, time.monotonic() - started)
        if not ok:
            receipt['failed_step'] = name
            receipt['notes'].append(f'GPU step {name} failed on {gpu["uuid"]}; the step log is '
                                    f'kept on the host in {logs / (name + ".log")}.')
            return files
    info.update(qualified=True, reason=None)
    return files


def priority_prefix():
    prefix = ['nice', '-n', '19']
    if shutil.which('ionice'):
        prefix += ['ionice', '-c3']
    return prefix


def step_env(cfg, tmp):
    env = {k: os.environ[k] for k in KEPT_ENV if k in os.environ}
    env.update(OMP_NUM_THREADS=str(cfg['threads']), OMP_PROC_BIND='close', OMP_PLACES='cores',
               TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE='1')
    return env


def run_step(name, commands, cwd, env, timeout, logfile, stdout_to=None):
    """(passed, summary). Each command runs in its own process group under the deadline."""
    deadline = time.monotonic() + timeout
    with open(logfile, 'a') as logf:
        for argv, extra in commands:
            logf.write(f'$ {shlex.join(map(str, argv))}\n')
            logf.flush()
            out = open(stdout_to, 'w') if stdout_to else logf
            try:
                proc = subprocess.Popen(priority_prefix() + [str(a) for a in argv], cwd=cwd,
                                        env={**env, **extra}, stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=logf, start_new_session=True)
                try:
                    code = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    kill_group(proc)
                    logf.write(f'\n[release-gate] {name} timed out after {timeout} s\n')
                    return False, f'failed: timed out after {timeout} s'
            except OSError as e:
                logf.write(f'\n[release-gate] cannot start: {e}\n')
                return False, f'failed: cannot start {argv[0]}: {e.strerror}'
            finally:
                if stdout_to:
                    out.close()
            if code:
                logf.write(f'\n[release-gate] exit {code}\n')
                return False, f'failed: exit {code} from {Path(str(argv[0])).name}; ' \
                              f'{last_line(logfile)}'
    return True, 'passed'


def kill_group(proc):
    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def last_line(logfile, limit=300):
    try:
        lines = [x.strip() for x in Path(logfile).read_text(errors='replace').splitlines()]
    except OSError:
        return ''
    lines = [x for x in lines if x and not x.startswith(('$ ', '[release-gate]'))]
    return lines[-1][:limit] if lines else ''


# ---------------------------------------------------------------- receipts

def host_info(cfg):
    cpu = platform_cpu()
    os_name = ''
    with contextlib.suppress(OSError):
        for line in Path('/etc/os-release').read_text().splitlines():
            if line.startswith('PRETTY_NAME='):
                os_name = line.split('=', 1)[1].strip('"')
    if not os_name:
        os_name = f'{os.uname().sysname} {os.uname().release}'
    r = run([cfg['cc'], '--version'])
    compiler = r.stdout.splitlines()[0] if r.returncode == 0 and r.stdout else 'unknown'
    return {'name': cfg['host_label'], 'cpu': cpu, 'os': f'{os_name}, {compiler}',
            'threads': f'OMP_NUM_THREADS={cfg["threads"]} OMP_PROC_BIND=close OMP_PLACES=cores'}


def platform_cpu():
    name = ''
    if shutil.which('lscpu'):
        for line in run(['lscpu']).stdout.splitlines():
            if line.startswith('Model name:'):
                name = line.split(':', 1)[1].strip()
    elif sys.platform == 'darwin':
        name = run(['sysctl', '-n', 'machdep.cpu.brand_string']).stdout.strip()
    return f'{name or "unknown"} ({os.cpu_count()} logical CPUs)'


def write_receipt(receipt, directory, tag):
    path = directory / f'model-release-{tag}.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    md = path.with_suffix('.md')
    host = receipt['host']
    verdict = 'passed' if receipt['passed'] else f'FAILED at {receipt["failed_step"]}'
    lines = [f'# Model-backed release gate, {tag} ({receipt["date"]})', '',
             f'**Result: {verdict}.** Tag `{tag}` (object `{receipt["tag_object"][:12]}`, '
             f'signed by `{receipt["signer"]}`), commit `{(receipt["commit"] or "")[:7]}` on '
             f'`{host["name"]}` ({host["cpu"]}; {host["os"]}; `{host["threads"]}`),',
             f'checkpoint {receipt["model"]}. Machine-readable: [{path.name}]({path.name}).', '',
             '| Step | Result | Seconds |', '| --- | --- | --- |']
    for s in receipt['steps']:
        result = s['result'].replace('|', '\\|')
        lines.append(f'| {s["name"]} | {result} | '
                     f'{"" if s["seconds"] is None else s["seconds"]} |')
    gpu = receipt.get('gpu')
    if gpu:
        lines += ['', f'GPU `{gpu["uuid"]}`: ' + ('qualified (strict CUDA steps above).'
                                                if gpu['qualified'] else f'{gpu["reason"]}.')]
    if receipt['notes']:
        lines += ['', 'Notes:', ''] + [f'- {n}' for n in receipt['notes']]
    md.write_text('\n'.join(lines) + '\n')
    return [path, md]


def upload(cfg, token, tag, files, existing):
    """Upload files not yet on the release, the gate receipt JSON last. Never clobbers."""
    pending = [f for f in files if f.name not in existing]
    pending.sort(key=lambda f: f.name == receipt_name(tag))
    for f in pending:
        r = run([cfg['gh'], 'release', 'upload', tag, str(f), '--repo', cfg['repo']],
                env=gh_env(token))
        if r.returncode:
            raise GitHubError(f'gh release upload {f.name} failed (exit {r.returncode}): '
                              f'{r.stderr.strip()[-300:]}')
        log.info('uploaded %s to %s', f.name, tag)


# ---------------------------------------------------------------- state

def state_path(workdir, tag):
    return workdir / 'state' / f'{tag}.json'


def read_state(workdir, tag):
    try:
        return json.loads(state_path(workdir, tag).read_text())
    except (OSError, ValueError):
        return {}


def write_state(workdir, tag, state):
    p = state_path(workdir, tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(p)


# ---------------------------------------------------------------- the gate run

def run_gate(cfg, verification, mirror, runs, load):
    """Check out, verify inputs, run every step. Returns (receipt, files to upload)."""
    tag, commit = verification['tag'], verification['commit']
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = runs / f'{tag}-{stamp}'
    src, logs, out, tmp = (run_dir / n for n in ('src', 'logs', 'receipts', 'tmp'))
    for d in (logs, out, tmp):
        d.mkdir(parents=True)
    qualify_dir = run_dir / 'qualification'
    receipt = {
        'format_version': 1,
        'date': datetime.date.today().isoformat(),
        'kind': 'model-backed release gate (.github/workflows/model-release.yml steps and '
                'make qualify-http, run unattended by tools/release_gate.py)',
        'tag': tag, 'tag_object': verification['tag_object'], 'commit': commit,
        'signer': verification['fingerprint'], 'passed': False, 'failed_step': None,
        'notes': [], 'host': host_info(cfg), 'model': str(cfg['model']),
        'dataset': str(cfg['dataset']), 'load': load, 'steps': [], 'manifest': None,
        'http_qualification': None}
    files = []

    def record(name, command, result, seconds):
        receipt['steps'].append({'name': name, 'command': command, 'result': result,
                                 'seconds': None if seconds is None else round(seconds)})
        log.info('step %s: %s', name, result)

    env = step_env(cfg, tmp)
    log.info('checking out %s (%s) into %s', tag, commit, src)
    try:
        checkout(cfg, mirror, commit, src)
    except RuntimeError as e:
        record('checkout', f'git worktree add --detach {commit}', f'failed: {e}', None)
        receipt['failed_step'] = 'checkout'
        return receipt, write_receipt(receipt, out, tag)

    # Inputs pinned by the tag itself.
    started = time.monotonic()
    try:
        model_id, digests, revision, data_sha = pinned_inputs(src)
        model, dataset = cfg['model'], cfg['dataset']
        fetched = ''
        if not dataset.exists():
            dataset.parent.mkdir(parents=True, exist_ok=True)
            ok, summary = run_step('inputs', [([cfg['python'], 'eval/fetch_openjev.py', dataset],
                                               {})], src, env, cfg['step_timeouts']['inputs'],
                                   logs / 'inputs.log')
            if not ok:
                raise ValueError(f'dataset fetch {summary}')
            fetched = 'fetched with eval/fetch_openjev.py; '
        got = sha256(dataset)
        if got != data_sha:
            raise ValueError(f'dataset sha256 {got} differs from the tag\'s {data_sha}')
        for name, want in sorted(digests.items()):
            path = model / name
            if not path.is_file():
                raise ValueError(f'model file {name} is missing from {model}')
            if sha256(path) != want:
                raise ValueError(f'model file {name} differs from benchmarks/golden-fixture.json')
        receipt['model'] = f'{model_id}, digests equal benchmarks/golden-fixture.json'
        receipt['dataset'] = f'LocalLLaMA/typed-decisions {revision}, sha256 {data_sha}'
        record('inputs', 'sha256 of MODEL files and DATASET against the tag\'s pins',
               f'passed: {fetched}{len(digests)} model files and the dataset match',
               time.monotonic() - started)
    except (OSError, ValueError, KeyError) as e:
        record('inputs', 'sha256 of MODEL files and DATASET against the tag\'s pins',
               f'failed: {e}', time.monotonic() - started)
        receipt['failed_step'] = 'inputs'
        return receipt, write_receipt(receipt, out, tag)

    for name, display, commands in gate_steps(cfg, model, dataset, digests, qualify_dir):
        started = time.monotonic()
        log.info('step %s starting', name)
        ok, summary = run_step(name, commands, src, env, cfg['step_timeouts'][name],
                               logs / f'{name}.log')
        if ok and name != 'build':
            tail = last_line(logs / f'{name}.log')
            summary = f'passed: {tail}' if tail else 'passed'
        if name == 'qualify-http':
            qjson = sorted(qualify_dir.glob('http-qualification-*.json'))
            if qjson:
                q = json.loads(qjson[-1].read_text())
                qname = f'http-qualification-{tag}'
                shutil.copy(qjson[-1], out / f'{qname}.json')
                if qjson[-1].with_suffix('.md').exists():
                    shutil.copy(qjson[-1].with_suffix('.md'), out / f'{qname}.md')
                    files.append(out / f'{qname}.md')
                files.append(out / f'{qname}.json')
                receipt['http_qualification'] = f'{qname}.json'
                if ok and not q.get('passed'):
                    ok = False
                n = len(q.get('executed', []))
                summary = (f'passed: {n} actions, see {qname}.json' if ok else
                           f'failed: {len(q.get("failed", []))} of {n} actions failed, '
                           f'see {qname}.json')
        record(name, display, summary, time.monotonic() - started)
        if not ok:
            receipt['failed_step'] = name
            receipt['notes'].append(f'Step {name} failed; later steps were not run. The step '
                                    f'log is kept on the host in {logs / (name + ".log")}.')
            break

    if (src / 'jb').exists():
        started = time.monotonic()
        mfile = run_dir / 'release-manifest.json'
        ok, summary = run_step('manifest', [([cfg['python'], 'tools/capture_run_manifest.py',
                                              './jb', model, dataset,
                                              '--compiler-flags=-O3 -std=c11 -fopenmp'], {})],
                               src, env, cfg['step_timeouts']['manifest'], logs / 'manifest.log',
                               stdout_to=mfile)
        if ok:
            with contextlib.suppress(OSError, ValueError):
                receipt['manifest'] = json.loads(mfile.read_text())
        if not ok and receipt['failed_step'] is None:
            record('manifest', 'tools/capture_run_manifest.py ./jb MODEL DATASET', summary,
                   time.monotonic() - started)
            receipt['failed_step'] = 'manifest'
    if cfg.get('gpu') and receipt['failed_step'] is None:
        files += run_cuda(cfg, receipt, record, src, env, logs, out, tag, model, dataset, run_dir)
    elif cfg.get('gpu'):
        receipt['gpu'] = {'uuid': cfg['gpu']['uuid'], 'qualified': False,
                          'reason': 'GPU not qualified: a CPU step failed', 'preflights': []}
    receipt['passed'] = receipt['failed_step'] is None
    return receipt, files + write_receipt(receipt, out, tag)


# ---------------------------------------------------------------- tick

@contextlib.contextmanager
def exclusive_lock(workdir):
    fd = os.open(workdir / 'lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        yield False
        return
    try:
        yield True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def tick(cfg, plan=False, only_tag=None, out=print):
    workdir = cfg['workdir']
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive_lock(workdir) as held:
        if not held:
            log.info('another tick holds %s; skipping', workdir / 'lock')
            return EXIT_DEFERRED
        return locked_tick(cfg, plan, only_tag, out)


def locked_tick(cfg, plan, only_tag, out):
    workdir = cfg['workdir']
    token = None
    if cfg.get('token_file') and (not plan or cfg['token_file'].exists()):
        token = read_token(cfg['token_file'])
    elif not plan:
        raise ConfigError('token_file is required outside --plan')
    releases = list_releases(cfg, token)
    by_tag = {r['tag_name']: r for r in releases}
    candidates = [r for r in select_candidates(releases)
                  if r['tag_name'] not in cfg['ignore_tags']]
    if only_tag:
        if only_tag not in by_tag:
            out(f'{only_tag}: no GitHub release; create one before running the gate')
            return EXIT_REFUSED
        if receipt_name(only_tag) in by_tag[only_tag]['assets']:
            out(f'{only_tag}: release already has {receipt_name(only_tag)} (no --clobber)')
            return EXIT_REFUSED
        if by_tag[only_tag]['draft'] or not TAG_NAME.match(only_tag):
            out(f'{only_tag}: draft release or unsafe tag name')
            return EXIT_REFUSED
        candidates = [by_tag[only_tag]]
    if plan:
        out(f'repository {cfg["repo"]}: {len(releases)} releases, '
            f'{len(candidates)} without {receipt_name("TAG")}'
            + ('' if token else ' (anonymous listing)'))
        for r in releases:
            mark = 'candidate' if r in candidates else (
                'draft' if r['draft'] else 'has receipt' if receipt_name(
                    r['tag_name']) in r['assets'] else 'ignored' if r['tag_name'] in
                cfg['ignore_tags'] else 'not a gate tag')
            out(f'  {r["tag_name"]}: {mark}')
    if not candidates:
        log.info('no release needs the gate')
        return EXIT_OK

    mirror, gnupghome, runs = workdir / 'mirror.git', workdir / 'gnupg', workdir / 'runs'
    prepare_keyring(gnupghome, cfg['maintainer_key'], cfg['allowed_fingerprints'], cfg['gpg'])
    refresh_mirror(cfg, mirror)
    chosen = None
    for rel in candidates:
        v = verify_tag(mirror, rel['tag_name'], gnupghome, cfg['allowed_fingerprints'],
                       cfg['git'], cfg['gpg'])
        if plan:
            out(f'{v["tag"]}: {"ACCEPTED" if v["accepted"] else "REFUSED"}: {v["reason"]}'
                + (f'; signer {v["fingerprint"]}; commit {v["commit"]}' if v['accepted'] else ''))
        if not v['accepted']:
            note_refusal(workdir, v)
            continue
        if chosen is None:
            chosen = (rel, v)
    if chosen is None:
        return EXIT_REFUSED if only_tag else EXIT_OK
    rel, v = chosen
    tag = v['tag']
    load = observe_load(cfg['load'], cfg.get('gpu'))
    if plan:
        return show_plan(cfg, v, load, out)

    state = read_state(workdir, tag)
    if state.get('tag_object') != v['tag_object'] or state.get('uploaded'):
        # A new tag object, or the maintainer deleted an uploaded receipt to ask for a rerun.
        state = {'tag_object': v['tag_object'], 'attempts': 0}
    if state.get('receipts') and not state.get('uploaded'):
        log.info('%s: retrying the upload of a finished run', tag)
        return finish_upload(cfg, token, tag, state, rel)
    if load['busy']:
        log.info('%s: deferring, host busy: %s', tag, '; '.join(load['busy']))
        state['last_deferral'] = {'time': time.time(), 'load': load}
        write_state(workdir, tag, state)
        return EXIT_DEFERRED
    runs.mkdir(exist_ok=True)
    prune_runs(cfg, runs, mirror, max(0, int(cfg['keep_runs']) - 1))
    if state['attempts'] >= int(cfg['max_attempts']):
        receipt, files = interrupted_receipt(cfg, v, runs, load, state['attempts'])
    else:
        state['attempts'] += 1
        write_state(workdir, tag, state)
        log.info('%s: running the gate (attempt %d), load %s', tag, state['attempts'], load)
        receipt, files = run_gate(cfg, v, mirror, runs, load)
    state.update(receipts=[str(f) for f in files], passed=receipt['passed'],
                 failed_step=receipt['failed_step'], uploaded=False)
    write_state(workdir, tag, state)
    return finish_upload(cfg, token, tag, state, rel)


def interrupted_receipt(cfg, v, runs, load, attempts):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = runs / f'{v["tag"]}-{stamp}' / 'receipts'
    out.mkdir(parents=True)
    receipt = {'format_version': 1, 'date': datetime.date.today().isoformat(),
               'kind': 'model-backed release gate (tools/release_gate.py, unattended)',
               'tag': v['tag'], 'tag_object': v['tag_object'], 'commit': v['commit'],
               'signer': v['fingerprint'], 'passed': False, 'failed_step': 'interrupted',
               'notes': [f'{attempts} earlier runs ended without a receipt (timeout, reboot or '
                         'kill); the gate stopped retrying this tag.'],
               'host': host_info(cfg), 'model': str(cfg['model']), 'dataset': str(cfg['dataset']),
               'load': load, 'steps': [], 'manifest': None, 'http_qualification': None}
    return receipt, write_receipt(receipt, out, v['tag'])


def finish_upload(cfg, token, tag, state, rel):
    files = [Path(f) for f in state['receipts']]
    upload(cfg, token, tag, files, set(rel.get('assets') or []))
    state['uploaded'] = True
    write_state(cfg['workdir'], tag, state)
    log.info('%s: gate %s; receipts uploaded', tag,
             'passed' if state['passed'] else f'FAILED at {state["failed_step"]}')
    return EXIT_OK if state['passed'] else EXIT_GATE_FAILED


def note_refusal(workdir, v):
    p = workdir / 'state' / f'{v["tag"]}.refused.json'
    try:
        seen = json.loads(p.read_text())
    except (OSError, ValueError):
        seen = {}
    if seen.get('tag_object') == v['tag_object'] and seen.get('reason') == v['reason']:
        log.info('%s: still refused: %s', v['tag'], v['reason'])
        return
    log.warning('%s: REFUSED, not run: %s', v['tag'], v['reason'])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**v, 'time': time.time()}, indent=2) + '\n')


def show_plan(cfg, v, load, out):
    out(f'would run {v["tag"]} at commit {v["commit"]} in a fresh directory under '
        f'{cfg["workdir"] / "runs"}')
    model, dataset = cfg['model'], cfg['dataset']
    out(f'  model {model}: ' + ('present; digests checked against the tag\'s '
                                'benchmarks/golden-fixture.json' if model.is_dir() else 'MISSING'))
    out(f'  dataset {dataset}: ' + ('present; sha256 checked against the tag\'s '
                                    'eval/fetch_openjev.py' if dataset.exists() else
                                    'missing; would fetch with the tag\'s eval/fetch_openjev.py'))
    busy = '; '.join(load['busy']) or 'idle'
    out(f'  load: 1-minute {load["loadavg_1m"]:.2f} on {load["cpus"]} CPUs, '
        f'{len(load["busy_processes"])} busy processes, GPU apps '
        f'{load["gpu_compute_apps"]}: {busy}' + (' (would defer)' if load['busy'] else ''))
    fake = {'tokenizer.json': '<tokenizer sha256>', 'model-00001.safetensors': '<shard sha256>'}
    out(f'  steps under {" ".join(priority_prefix())}, OMP_NUM_THREADS={cfg["threads"]} '
        'OMP_PROC_BIND=close OMP_PLACES=cores:')
    out('    inputs: sha256 of MODEL files and DATASET against the tag\'s pins')
    for name, _, commands in gate_steps(cfg, model, dataset, fake, '<run>/qualification'):
        for argv, extra in commands:
            prefix = ''.join(f'{k}={v} ' for k, v in extra.items())
            out(f'    {name}: {prefix}{shlex.join(map(str, argv))}'
                f'  (timeout {cfg["step_timeouts"][name]} s)')
    out(f'    manifest: {cfg["python"]} tools/capture_run_manifest.py ./jb MODEL DATASET '
        '--compiler-flags=-O3 -std=c11 -fopenmp')
    out(f'  would upload http-qualification-{v["tag"]}.{{json,md}}, '
        f'model-release-{v["tag"]}.md, then {receipt_name(v["tag"])} (no --clobber)')
    out('plan only: nothing built, nothing uploaded')
    return EXIT_OK


# ---------------------------------------------------------------- entry

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='JSON configuration file')
    p.add_argument('--once', action='store_true', help='run one tick')
    p.add_argument('--plan', action='store_true', help='print what would run; build nothing')
    p.add_argument('--tag', help='consider only this tag (still verified)')
    p.add_argument('--verbose', action='store_true')
    ns = p.parse_args(argv)
    if not (ns.once or ns.plan or ns.tag):
        p.error('choose --once, --plan or --tag TAG')
    logging.basicConfig(level=logging.DEBUG if ns.verbose else logging.INFO,
                        format='%(levelname)s %(message)s', stream=sys.stderr)
    if ns.tag and not TAG_NAME.match(ns.tag):
        log.error('unsafe tag name %r', ns.tag)
        return EXIT_CONFIG
    try:
        cfg = load_config(ns.config)
        return tick(cfg, plan=ns.plan, only_tag=ns.tag)
    except ConfigError as e:
        log.error('%s', e)
        return EXIT_CONFIG
    except GitHubError as e:
        log.error('%s', e)
        return EXIT_UPLOAD
    except Exception:  # noqa: BLE001 - systemd should see a failure, with the traceback
        log.exception('unexpected error')
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
