#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/qualify_http.py; shared-component candidate.
# Adapted: OpenJev decision routes instead of chat/SSE; every /v1/systemone and
# /v1/decisions answer is compared exactly with `jb MODEL decide` on the same
# request bytes; deadline and drain actions; no GPU, MTP, tool or cohort probes.
"""Model-backed HTTP qualification of jb-serve.

Starts its own jb-serve in an owned process group (tools/process_tree.py) on a
loopback port the kernel assigns, with an ephemeral key and explicit OpenMP
placement, and never talks to any other endpoint. The core claim: every
/v1/systemone answer is, after OpenJev's rendering (jb-only fields dropped),
exactly the answer `jb MODEL decide REQUEST` prints for the same request bytes;
/v1/decisions answers equal the CLI's answer for the System One request the
route builds. Lifecycle actions: concurrent clients, library rejection,
missing and wrong keys, disconnect before headers, queued disconnect, metrics
accounting, graceful SIGTERM drain and, in a second owned service-mode
instance, the request deadline.

--dry-run runs every lifecycle action against the CPU provider double
(.build/serving/serving-http-host) so the tool itself can be exercised without
a model. The CLI equality checks are skipped there and the receipt says so.

--device cuda --gpu UUID runs jb-serve with JB_SERVE_DEVICE=cuda on that one
GPU, behind the idle-GPU guard (tools/gpu_guard.py): the card must be idle
before the first server starts, and after every action no foreign compute
process may use it, or the run ends with a failed receipt. The `jb decide`
references always run on the CPU (JB_CUDA=0), so strict CUDA answers are
compared with strict CPU answers.

--cuda-math fast qualifies a fast CUDA build (JB_SERVE_CUDA_MATH=fast) for
agreement instead of identity (docs/design/cuda-serving.md): --jb must still be
a strict build, every answer must be valid with the reference's decisions and
candidates, the argmax labels must agree on at least --min-label-agreement of
the decisions and the mean total variation must stay within
--max-mean-total-variation. Repeated and concurrent answers must still be
identical to the server's own sequential ones.

Writes a JSON receipt and a Markdown summary (default under .build/, never into
docs/ automatically). Replay a run with the same --seed."""
import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import random
import secrets
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import gpu_guard  # noqa: E402
FAKE = ROOT / '.build/serving/serving-http-host'
CONTEXT_TOKENS = 4096  # JB_MAX_CTX; a longer prompt is the library's request error
SENTENCES = [
    'I was charged twice this month and need the duplicate reversed before Friday.',
    'The export button does nothing when I click it in the reports page.',
    'Can you tell me your opening hours over the holidays?',
    'My password reset email never arrived and I am locked out.',
    'The invoice lists a plan we cancelled in March.',
    'Our whole team lost access to the dashboard an hour ago.',
    'Please update the billing address on our account.',
    'The mobile app crashes every time I open a shared document.',
    'I would like to know whether you offer a nonprofit discount.',
    'Payment failed although the card is valid and has funds.',
    'Thanks for the quick fix yesterday, everything works now.',
    'We need a copy of last year\'s receipts for an audit next week.',
]
QUESTIONS = [
    ('noul', 'is_billing', 'This is a billing issue.',
     {'true': 'The request concerns a charge, invoice, payment, or refund.',
      'false': 'The request does not concern billing.'}),
    ('noul', 'is_complaint', 'The customer is unhappy.',
     {'true': 'The customer expresses dissatisfaction.',
      'false': 'The customer is neutral or satisfied.'}),
    ('choice', 'route', 'Choose the team that should own this request.',
     {'billing': 'Handles charges, invoices, payments, and refunds.',
      'technical': 'Handles product failures and account access.',
      'general': 'Handles requests that fit neither specialist team.'}),
    ('choice', 'channel', 'Choose how to respond.',
     {'email': 'A written reply is enough.', 'call': 'Someone should phone the customer.'}),
    ('score', 'urgency', 'Score how urgently the request needs action.',
     ['Routine; no stated deadline.', 'Time-sensitive but not immediately harmful.',
      'Immediate action is needed to prevent material harm.']),
    ('score', 'effort', 'Score the expected effort to resolve the request.',
     ['Minutes.', 'Hours.', 'Days.', 'Weeks.']),
]


# ---------------------------------------------------------------- helpers

def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    """The rendering compared byte for byte: key order kept, numbers exact."""
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def candidates(answer):
    """A System One answer's candidate distribution: noul as true/false."""
    if answer['type'] == 'noul':
        p = float(answer['noul'])
        return {'true': p, 'false': 1 - p}
    return {str(k): float(v) for k, v in answer['probabilities'].items()}


class Agreement:
    """Fast answers against strict references: validity, label agreement and
    the distance between the candidate distributions (tools/compare_answers.py)."""

    def __init__(self, min_labels, max_mean_tv):
        self.bounds = dict(min_label_agreement=min_labels, max_mean_total_variation=max_mean_tv)
        self.decisions = self.labels = 0
        self.total_variation = self.max_abs = 0.0
        self.worst = None

    def add(self, name, expected, got):
        if list(expected['answers']) != list(got['answers']):
            raise ValueError(f'{name}: the decision keys differ from jb decide')
        if expected['usage'] != got['usage']:
            raise ValueError(f'{name}: the token usage differs from jb decide')
        for key, want in expected['answers'].items():
            have = got['answers'][key]
            if have['type'] != want['type'] or set(have) != set(want):
                raise ValueError(f'{name} {key}: the answer shape differs from jb decide')
            p, q = candidates(want), candidates(have)
            if set(p) != set(q):
                raise ValueError(f'{name} {key}: the candidates differ from jb decide')
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in q.values()) or \
                    abs(sum(q.values()) - 1) > 1e-4:
                raise ValueError(f'{name} {key}: not a probability distribution')
            self.decisions += 1
            self.labels += max(p, key=p.get) == max(q, key=q.get)
            self.total_variation += sum(abs(p[c] - q[c]) for c in p) / 2
            difference = max(abs(p[c] - q[c]) for c in p)
            if difference > self.max_abs:
                self.max_abs, self.worst = difference, f'{name} {key}'

    def result(self):
        if not self.decisions:
            raise ValueError('No decision was compared')
        labels = self.labels / self.decisions
        mean_tv = self.total_variation / self.decisions
        return dict(decisions=self.decisions, label_agreement=labels,
                    mean_total_variation=mean_tv, max_abs_probability_difference=self.max_abs,
                    largest_difference_at=self.worst, bounds=self.bounds,
                    passed=labels >= self.bounds['min_label_agreement'] and
                    mean_tv <= self.bounds['max_mean_total_variation'])


def device_labels(snapshot):
    """The labels of jb_serving_device's one sample."""
    keys = [k for k in snapshot if k.startswith('jb_serving_device{')]
    if len(keys) != 1:
        raise ValueError('/metrics has no single jb_serving_device sample')
    return dict(part.split('=', 1) for part in keys[0][len('jb_serving_device{'):-1]
                .replace('"', '').split(','))


def metrics(text):
    result = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        key, value = line.rsplit(' ', 1)
        number = float(value)
        if key in result or not math.isfinite(number) or number < 0:
            raise ValueError('Invalid metric sample: ' + key)
        result[key] = number
    return result


def summary(values):
    if not values:
        return dict(count=0)
    ordered = sorted(values)
    return dict(count=len(values), minimum=ordered[0], maximum=ordered[-1],
                mean=sum(ordered) / len(ordered),
                p50=ordered[(len(ordered) - 1) // 2],
                p95=ordered[math.ceil(len(ordered) * .95) - 1],
                p99=ordered[math.ceil(len(ordered) * .99) - 1])


def reset(connection):
    """Abort with RST, as a client that vanishes does."""
    if connection.sock:
        connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    connection.close()


def outcome(m, name):
    return m.get(f'jb_serving_jobs_total{{outcome="{name}"}}', 0)


def errors(m, status):
    return m.get(f'jb_http_errors_total{{status="{status}"}}', 0)


class Client:
    def __init__(self, port, key, timeout=600):
        self.port, self.key, self.timeout = port, key, timeout
        self.lock = threading.Lock()
        self.requests = 0

    def open(self, path, body=None, key=None, method=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=self.timeout)
        headers = {}
        key = self.key if key is None else key
        if key:
            headers['Authorization'] = 'Bearer ' + key
        if body is not None:
            headers['Content-Type'] = 'application/json'
        with self.lock:
            self.requests += 1
        c.request(method or ('GET' if body is None else 'POST'), path, body, headers)
        return c

    def read(self, path, body=None, key=None):
        started = time.monotonic()
        c = self.open(path, body, key)
        try:
            r = c.getresponse()
            data = r.read()
            headers = {k.lower(): v for k, v in r.getheaders()}
            return r.status, headers, data, time.monotonic() - started
        finally:
            c.close()

    def decide(self, path, body):
        status, headers, data, elapsed = self.read(path, body)
        if status != 200:
            raise ValueError(f'{path} answered HTTP {status}: {data[:300]!r}')
        return json.loads(data), headers, elapsed

    def snapshot(self):
        status, _, body, _ = self.read('/metrics')
        if status != 200:
            raise ValueError('Metrics unavailable: HTTP ' + str(status))
        return metrics(body.decode())

    def wait(self, predicate, seconds=60, what='serving state'):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            m = self.snapshot()
            if predicate(m):
                return m
            time.sleep(.005)
        raise ValueError('Expected ' + what + ' not reached')

    def idle(self, seconds=600):
        return self.wait(lambda m: not m['jb_serving_retained_jobs'] and
                         not m['jb_serving_active_jobs'] and not m['jb_serving_queued_jobs'] and
                         not m['jb_http_retained_responses'], seconds, 'idle server')


# ---------------------------------------------------------------- requests

def question(kind, instructions, criteria):
    return dict(type=kind, instructions=instructions, criteria=criteria)


def corpus(seed, count, dry_run):
    """examples/request.json plus a seeded mix of choice/score/noul requests,
    samples 1 and > 1. Each body is posted and handed to the CLI as these exact
    bytes, so noise seeds (which hash the request as sent) agree."""
    example = json.loads((ROOT / 'examples/request.json').read_text())
    requests = [('example', dict(model='jev-latest', **example))]
    rng = random.Random(seed)
    kinds = ['noul', 'choice', 'score']
    for i in range(count):
        chosen = rng.sample(QUESTIONS, rng.randint(1, 3))
        if i < len(kinds):  # every type appears alone at least once
            chosen = [q for q in QUESTIONS if q[0] == kinds[i]][:1]
        body = dict(model='jev-latest', id=f'qual-{seed}-{i}',
                    state=' '.join(rng.sample(SENTENCES, rng.randint(1, 3))),
                    questions={name: question(kind, text, criteria)
                               for kind, name, text, criteria in chosen})
        samples = [1, 1, 2, 4][i % 4] if i >= len(kinds) else 1
        if samples > 1:
            body['samples'] = samples
        requests.append((f'generated-{i}', body))
    return [(name, encode(body)) for name, body in requests]


def heavy(dry_run):
    """A decision that runs long enough to be observed active and cancelled."""
    if dry_run:
        return encode(dict(model='jev-latest', state='__slow__',
                           questions={'q': question('noul', 'x', {'true': 'a', 'false': 'b'})}))
    state = ' '.join(SENTENCES * 10)  # about 1,800 tokens: inside the context, long to prefill
    return encode(dict(model='jev-latest', id='qual-heavy', state=state, samples=8,
                       questions={name: question(kind, text, criteria)
                                  for kind, name, text, criteria in QUESTIONS}))


def rejected(dry_run):
    """A request the library refuses before inference: the prompt exceeds the context."""
    state = '__reject__' if dry_run else 'alpha ' * (CONTEXT_TOKENS * 2)
    return encode(dict(model='jev-latest', state=state,
                       questions={'q': question('noul', 'x', {'true': 'a', 'false': 'b'})}))


def decision_requests(seed):
    rng = random.Random(seed ^ 0x5eed)
    requests = []
    for i in range(3):
        questions = [dict(type='predicate', name='billing', instructions='This is a billing issue.')]
        questions.append(dict(type='choice', name='route', instructions='Choose the owning team.',
                              choices=[dict(value='billing', description='Charges and refunds.'),
                                       dict(value='technical', description='Product failures.'),
                                       dict(value='general', description='Anything else.')]))
        score = dict(type='score', instructions='How urgent is it?',
                     levels=[dict(label='low', description='No deadline.'),
                             dict(label='medium', description=' Soon. '), dict(label='high')])
        if i != 1:
            score['name'] = 'urgency'
        questions.append(score)
        if i == 2:
            rng.shuffle(questions)
        texts = rng.sample(SENTENCES, 2)
        text = texts[0] if i == 0 else [dict(role='user', content=texts[0]),
                                        dict(role='user', content=[dict(type='input_text',
                                                                        text=texts[1])])]
        requests.append((f'decisions-{i}', dict(model='jev-latest', input=text, questions=questions)))
    return requests


def translate(body):
    """The System One request /v1/decisions builds (openjev/decisions.py, as
    src/serving/http/openjev.c implements it) for string inputs and values."""
    source = body['input']
    if isinstance(source, str):
        state = source
    else:
        parts = []
        for message in source:
            content = message['content']
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.extend(p['text'] for p in content if p['type'] == 'input_text')
        state = '\n\n'.join(parts)
    questions = {}
    for i, q in enumerate(body['questions']):
        out = dict(type={'predicate': 'noul'}.get(q['type'], q['type']),
                   instructions=q.get('instructions'))
        if q['type'] == 'choice':
            out['criteria'] = {c['value']: c.get('description') for c in q['choices']}
        elif q['type'] == 'score':
            out['criteria'] = [l['label'] + ': ' + l['description'].strip()
                               if l.get('description') is not None else l['label']
                               for l in q['levels']]
        questions[str(i)] = out
    result = dict(model=body['model'], state=state, questions=questions)
    for option in ('steps', 'samples', 'think', 'sequential', 'priority'):
        if body.get(option) is not None:
            result[option] = body[option]
    return result


FIELDS = {'noul': ('noul',), 'choice': ('choice', 'probabilities', 'confidence'),
          'score': ('score', 'legend', 'probabilities', 'confidence')}


def as_systemone(result):
    """`jb decide` output in OpenJev's System One shape (docs/serving.md)."""
    answers = {}
    for key, a in result['answers'].items():
        answers[key] = dict(type=a['type'], **{f: a[f] for f in FIELDS[a['type']]})
    return dict(answers=answers,
                usage=dict(input_tokens=result['usage']['input_tokens'], output_tokens=0))


def as_decisions(body, result):
    """A System One answer for translate(body), in OpenAI's Decisions shape."""
    answers = []
    for i, q in enumerate(body['questions']):
        a = result['answers'][str(i)]
        item = dict(type=q['type'])
        if 'name' in q:
            item['name'] = q['name']
        if q['type'] == 'predicate':
            item['probability'] = a['noul']
            answers.append(item)
            continue
        if q['type'] == 'choice':
            item['choice'] = next(c['value'] for c in q['choices'] if c['value'] == a['choice'])
            item['probabilities'] = [dict(value=c['value'],
                                          probability=a['probabilities'].get(c['value'], 0.0))
                                     for c in q['choices']]
        else:
            item['score'] = a['score']
            item['probabilities'] = [dict(value=n, label=l['label'],
                                          probability=a['probabilities'].get(str(n), 0.0))
                                     for n, l in enumerate(q['levels'])]
        item['confidence'] = a['confidence']
        answers.append(item)
    tokens = result['usage']['input_tokens']
    return dict(answers=answers, usage=dict(
        input_tokens=tokens, input_tokens_details=dict(cached_tokens=0, cache_write_tokens=0),
        output_tokens=0, output_tokens_details=dict(reasoning_tokens=0), total_tokens=tokens))


def without_model(response):
    return {k: v for k, v in response.items() if k != 'model'}


# ---------------------------------------------------------------- identity

def run_text(command, **kwargs):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, **kwargs)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return 'unavailable: ' + str(error)


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.lower().startswith(('model name', 'cpu model')):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    if sys.platform == 'darwin':
        return run_text(['sysctl', '-n', 'machdep.cpu.brand_string'])
    return platform.processor() or 'unknown'


def build_identity(server, jb):
    git = lambda *a: run_text(['git', '-C', str(ROOT), *a])
    repository = (ROOT / '.git').exists()
    status = git('status', '--porcelain', '--untracked-files=no') if repository else ''
    identity = dict(
        # An exported tree (git archive) has no .git: the operator states the
        # revision it came from in JB_SOURCE_REVISION.
        git_revision=git('rev-parse', 'HEAD') if repository
        else os.environ.get('JB_SOURCE_REVISION') or None,
        git_dirty=bool(status) if repository else None,
        git_modified_files=len(status.splitlines()) if status else 0,
        version=(ROOT / 'VERSION').read_text().strip(),
        compiler=run_text([os.environ.get('CC', 'cc'), '--version']).splitlines()[0],
        server=dict(path=str(server), sha256=digest(server),
                    version=run_text([str(server), '--version'])
                    if server.name == 'jb-serve' else 'CPU provider double (no --version)'),
        platform=dict(system=platform.system(), release=platform.release(),
                      machine=platform.machine(), cpu=cpu_model(), cpus=os.cpu_count(),
                      python=platform.python_version()))
    if jb:
        # jb has no --version; its usage line names the version, --selftest the kernels.
        usage = run_text([str(jb)]).splitlines()
        identity['jb'] = dict(path=str(jb), sha256=digest(jb), version=usage[0] if usage else '',
                              selftest=run_text([str(jb), '--selftest']))
    return identity


def model_identity(model, tokenizer=None, weights=None):
    shards = sorted(model.glob('model-*-of-*.safetensors'))
    if not shards:
        raise ValueError('No model-NNNNN-of-NNNNN.safetensors shards in ' + str(model))
    computed = dict(tokenizer_sha256=digest(model / 'tokenizer.json'),
                    weights_sha256=[digest(p) for p in shards])
    if tokenizer and tokenizer != computed['tokenizer_sha256']:
        raise ValueError('tokenizer.json does not match --tokenizer-sha256')
    if weights and weights.split(',') != computed['weights_sha256']:
        raise ValueError('Shards do not match --weights-sha256')
    pinned = json.loads((ROOT / 'benchmarks/golden-fixture.json').read_text())['model']
    files = dict(zip([p.name for p in shards], computed['weights_sha256']),
                 **{'tokenizer.json': computed['tokenizer_sha256']})
    golden = all(pinned['files'].get(name) == value for name, value in files.items()) and \
        len([n for n in pinned['files'] if n.endswith('.safetensors')]) == len(shards)
    return dict(directory=str(model), shards=[p.name for p in shards],
                golden_fixture_checkpoint=pinned['id'] if golden else None, **computed)


# ---------------------------------------------------------------- servers

class Server:
    """One owned server process. It runs in this controller's process group,
    which tools/process_tree.py kills as a whole when the controller ends."""

    def __init__(self, command, env, log, dry_run, timeout=900):
        self.dry_run = dry_run
        self.log = log.open('x')
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, env=env)
        started = time.monotonic()
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            self.kill()
            raise ValueError('No listening event within %d s' % timeout)
        line = self.process.stdout.readline()
        try:
            self.port = int(line) if dry_run else json.loads(line)['port']
        except (ValueError, KeyError, TypeError):
            self.kill()
            tail = log.read_text(errors='replace')[-1500:] if log.exists() else ''
            raise ValueError(f'No listening line (exit {self.process.returncode}): '
                             f'{line[:200]!r}; stderr: {tail}')
        self.startup_seconds = time.monotonic() - started
        self.tail = []
        self.reader = threading.Thread(target=self.drain, daemon=True)
        self.reader.start()

    def drain(self):
        for line in self.process.stdout:
            self.tail.append(line)

    def stop(self, timeout):
        """SIGTERM and wait: the graceful drain. Returns (exit code, seconds)."""
        started = time.monotonic()
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            code = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            raise ValueError('Server did not exit within %d s of SIGTERM' % timeout)
        self.reader.join(timeout=5)
        self.log.close()
        return code, time.monotonic() - started

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=15)
        if not self.log.closed:
            self.log.close()


def clean_environment(args):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('JB_', 'OMP_', 'GOMP_', 'KMP_', 'NOTIFY_SOCKET', 'WATCHDOG_',
                                'CUDA_VISIBLE_DEVICES'))}
    env.update(args.placement)
    return env


def add_device_arguments(p):
    """--device, --gpu and --gpu-margin-mib, shared by the qualification tools."""
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                   help='JB_SERVE_DEVICE for jb-serve (cuda needs --gpu)')
    p.add_argument('--gpu', help='the approved idle GPU, by UUID (with --device cuda)')
    p.add_argument('--gpu-margin-mib', type=int, help='JB_SERVE_GPU_MARGIN_MIB')


def check_device_arguments(p, args):
    if (args.device == 'cuda') != bool(args.gpu) or \
            (args.gpu and not gpu_guard.valid_uuid(args.gpu)):
        p.error('--device cuda takes --gpu GPU-UUID, and --gpu needs --device cuda')
    if args.gpu_margin_mib is not None and (args.device != 'cuda' or args.gpu_margin_mib < 1):
        p.error('--gpu-margin-mib is a positive MiB count, with --device cuda')
    if getattr(args, 'cuda_math', 'strict') == 'fast' and args.device != 'cuda':
        p.error('--cuda-math fast needs --device cuda')


def device_environment(args):
    """The server's device: explicit, so it fails closed either way."""
    if args.dry_run:
        env = dict(JB_HTTP_TEST_DEVICE=args.device)
        if args.gpu:
            env.update(JB_HTTP_TEST_DEVICE_UUID=args.gpu,
                       JB_HTTP_TEST_MATH=getattr(args, 'cuda_math', 'strict'))
        return env
    env = dict(JB_SERVE_DEVICE=args.device)
    if args.device == 'cuda':
        env.update(CUDA_VISIBLE_DEVICES=args.gpu,
                   JB_SERVE_CUDA_MATH=getattr(args, 'cuda_math', 'strict'))
        if args.gpu_margin_mib:
            env['JB_SERVE_GPU_MARGIN_MIB'] = str(args.gpu_margin_mib)
    return env


def start_main(args, key, work):
    env = clean_environment(args)
    env.update(device_environment(args))
    if args.dry_run:
        env.update(JB_HTTP_TEST_KEY=key, JB_HTTP_TEST_RETAINED='8', JB_HTTP_TEST_QUEUED='4')
        command = [str(args.server)]
    else:
        env.update(JB_API_KEY=key, JB_TOKENIZER_SHA256=args.identity['tokenizer_sha256'],
                   JB_WEIGHTS_SHA256=','.join(args.identity['weights_sha256']))
        command = [str(args.server), str(args.model), '0']  # port 0: the kernel picks a free port
    return Server(command, env, work / 'server.stderr.log', args.dry_run), command


def start_deadline(args, key, work):
    """Development mode cannot set the deadline, so this instance runs in
    service mode (--serve): every setting from JB_SERVE_*, the key from a 0600
    file. Service mode requires a fixed port, so a free one is picked first."""
    env = clean_environment(args)
    env.update(device_environment(args))
    if args.dry_run:
        env.update(JB_HTTP_TEST_KEY=key, JB_HTTP_TEST_DEADLINE_MS=str(args.deadline_ms))
        return Server([str(args.server)], env, work / 'deadline.stderr.log', True), \
            [str(args.server)]
    keyfile = work / 'deadline.key'
    descriptor = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as f:
        f.write(key + '\n')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env.update(JB_SERVE_MODEL=str(args.model), JB_API_KEY_FILE=str(keyfile),
               JB_TOKENIZER_SHA256=args.identity['tokenizer_sha256'],
               JB_WEIGHTS_SHA256=','.join(args.identity['weights_sha256']),
               JB_SERVE_PORT=str(port), JB_SERVE_DEADLINE_MS=str(args.deadline_ms),
               JB_SERVE_QUEUE_MS=str(args.deadline_ms))
    command = [str(args.server), '--serve']
    server = Server(command, env, work / 'deadline.stderr.log', False)
    if server.port != port:
        server.kill()
        raise ValueError('Service-mode server reported an unexpected port')
    return server, command


# ---------------------------------------------------------------- campaign

class Campaign:
    def __init__(self, args, work):
        self.args, self.work = args, work
        self.actions = []
        self.timings = {}
        self.owned = set()  # server processes, the only ones allowed on the GPU
        self.gpu = dict(uuid=args.gpu, preflight=None, rechecks=0) if args.device == 'cuda' \
            else None

    def guard(self):
        """After each action of a CUDA run: nothing foreign on the card. A
        refusal ends the run (main writes the failed receipt)."""
        if self.gpu is None or self.gpu['preflight'] is None:
            return
        self.gpu['last'] = gpu_guard.recheck(self.args.gpu, self.owned)
        self.gpu['rechecks'] += 1

    def action(self, name, function, skip=None):
        entry = dict(name=name)
        if skip:
            entry.update(status='skipped', reason=skip)
            self.actions.append(entry)
            print(json.dumps(dict(action=name, status='skipped')), flush=True)
            return None
        started = time.monotonic()
        try:
            detail = function()
            entry.update(status='passed', detail=detail if not isinstance(detail, tuple) else
                         dict(port=detail[0].port, startup_seconds=detail[0].startup_seconds))
        except Exception as error:  # every failure is recorded; later actions still run
            entry.update(status='failed', error=f'{type(error).__name__}: {error}'[:2000])
            detail = None
        entry['seconds'] = round(time.monotonic() - started, 6)
        self.actions.append(entry)
        print(json.dumps(dict(action=name, status=entry['status'], seconds=entry['seconds'])),
              flush=True)
        self.guard()
        return detail

    def reference(self, name, body):
        """`jb MODEL decide FILE` on the exact bytes the server receives."""
        path = self.work / 'requests' / (name + '.json')
        path.write_bytes(body)
        started = time.monotonic()
        # The reference is strict CPU, whatever the server runs on.
        result = subprocess.run([str(self.args.jb), str(self.args.model), 'decide', str(path)],
                                capture_output=True, text=True,
                                env=dict(clean_environment(self.args), JB_CUDA='0'),
                                timeout=self.args.request_timeout)
        elapsed = time.monotonic() - started
        if result.returncode:
            return dict(ok=False, stderr=result.stderr.strip()[-500:], seconds=elapsed)
        return dict(ok=True, result=json.loads(result.stdout), seconds=elapsed)


def run_campaign(args):
    work = args.work
    (work / 'requests').mkdir(parents=True)
    campaign = Campaign(args, work)
    key = secrets.token_hex(32)
    dry = args.dry_run
    no_cli = 'dry run: the CPU provider double is not the model, so CLI equality is not claimed'
    requests = corpus(args.seed, args.generated, dry)
    decisions = decision_requests(args.seed)
    slow, refused = heavy(dry), rejected(dry)
    report = dict(
        format_version=1, tool='tools/qualify_http.py',
        date=datetime.date.today().isoformat(), mode='dry-run' if dry else 'model',
        scope=('Lifecycle and protocol self-test against the CPU provider double; '
               'no model, numerics or CLI equality' if dry else
               'Model-backed HTTP qualification: fast answers in agreement with jb decide '
               '(strict), lifecycle and drain' if args.cuda_math == 'fast' else
               'Model-backed HTTP qualification: CLI-identical answers, lifecycle and drain'),
        seed=args.seed, clients=args.clients, deadline_ms=args.deadline_ms,
        thread_placement=args.placement, build=args.build, model=args.identity,
        requests={name: hashlib.sha256(body).hexdigest() for name, body in requests},
        heavy_request_sha256=hashlib.sha256(slow).hexdigest(),
        rejected_request_sha256=hashlib.sha256(refused).hexdigest(),
        server_loads=0, actions=campaign.actions, passed=False, device=args.device,
        math=args.cuda_math if args.device == 'cuda' else None, gpu=campaign.gpu)
    fast = args.cuda_math == 'fast'
    agreement = Agreement(args.min_label_agreement, args.max_mean_total_variation) \
        if fast else None
    expected_via = {}  # decisions: the CLI's System One answer to the translation
    started = time.monotonic()
    expected_sys, expected_dec = {}, {}

    # Reference answers first: the CLI and the server never hold the model at once.
    def references():
        cli = {}
        for name, body in requests:
            ref = campaign.reference(name, body)
            if not ref['ok']:
                raise ValueError(f'jb decide failed on {name}: {ref["stderr"]}')
            if ref['result'].get('math') != 'strict':
                raise ValueError('The references must come from a strict jb (--jb)')
            expected_sys[name] = as_systemone(ref['result'])
            cli[name] = ref['seconds']
        for name, body in decisions:
            ref = campaign.reference(name, encode(translate(body)))
            if not ref['ok']:
                raise ValueError(f'jb decide failed on {name}: {ref["stderr"]}')
            expected_dec[name] = as_decisions(body, ref['result'])
            expected_via[name] = as_systemone(ref['result'])
            cli[name] = ref['seconds']
        ref = campaign.reference('rejected', refused)
        if ref['ok'] or 'exceeds DiffusionGemma context' not in ref['stderr']:
            raise ValueError('jb decide did not refuse the over-context request')
        campaign.timings['cli_seconds'] = summary(list(cli.values()))
        return dict(requests=len(cli), rejected_by_cli=ref['stderr'])
    campaign.action('cli_reference', references, skip=no_cli if dry else None)

    if campaign.gpu is not None:
        def preflight():
            campaign.gpu['preflight'] = gpu_guard.preflight(args.gpu)
            return dict(uuid=args.gpu, name=campaign.gpu['preflight']['name'])
        campaign.action('gpu_preflight', preflight)
        if campaign.gpu['preflight'] is None:
            report.update(failed=['gpu_preflight'], executed=['gpu_preflight'], skipped=[],
                          timings={}, elapsed_seconds=time.monotonic() - started,
                          failure='The GPU is not idle; no server was started')
            return report

    def server_start():
        started = start_main(args, key, work)
        # Owned before the action's GPU re-check sees it on the card.
        campaign.owned.add(started[0].process.pid)
        return started
    server = campaign.action('server_start', server_start)
    if server:
        server, command = server
        report.update(server_loads=1, command=command, startup_seconds=server.startup_seconds)
        client = Client(server.port, key, args.request_timeout)
        sequential = {}
        baseline = {}
        try:
            def recovery():
                name, body = requests[0]
                response, _, _ = client.decide('/v1/systemone', body)
                if name in sequential and canonical(without_model(response)) != sequential[name]:
                    raise ValueError('Recovery answer drifted after a disruption')

            def health():
                for path in ('/health', '/health/live', '/health/ready'):
                    status, headers, body, _ = client.read(path, key='')
                    if status != 200 or 'x-request-id' not in headers:
                        raise ValueError(f'{path}: HTTP {status}')
                status, _, body, _ = client.read('/v1/models')
                if status != 200:
                    raise ValueError('/v1/models: HTTP %d' % status)
                baseline.update(client.snapshot())
                if baseline['jb_serving_ready'] != 1 or baseline['jb_serving_jobs_admitted_total']:
                    raise ValueError('Fresh server is not ready and empty')
                labels = device_labels(baseline)
                want = dict(kind=args.device, uuid=args.gpu or '')
                if args.device == 'cuda':
                    want['math'] = args.cuda_math
                if any(labels.get(k) != v for k, v in want.items()):
                    raise ValueError(f'jb_serving_device is {labels}, not {want}')
                return dict(models=[m.get('name') for m in json.loads(body).get('models', [])])
            campaign.action('health_and_metrics_before', health)

            def collected():
                latencies, timings, equal = [], [], 0
                for name, body in requests:
                    response, headers, elapsed = client.decide('/v1/systemone', body)
                    latencies.append(elapsed)
                    timings.append(headers.get('server-timing', ''))
                    sequential[name] = canonical(without_model(response))
                    if name in expected_sys and fast:
                        agreement.add(name, expected_sys[name], without_model(response))
                        equal += sequential[name] == canonical(expected_sys[name])
                    elif name in expected_sys:
                        if sequential[name] != canonical(expected_sys[name]):
                            raise ValueError(f'{name}: HTTP answer differs from jb decide:\n'
                                             f'  http {sequential[name][:400]}\n'
                                             f'  cli  {canonical(expected_sys[name])[:400]}')
                        equal += 1
                    again, _, _ = client.decide('/v1/systemone', body)
                    if canonical(without_model(again)) != sequential[name]:
                        raise ValueError(name + ': a repeated request changed its answer')
                campaign.timings['systemone_seconds'] = summary(latencies)
                return dict(requests=len(requests), repeated=len(requests), cli_identical=equal,
                            server_timing_example=timings[0])
            campaign.action('collected_systemone', collected)

            def decisions_route():
                equal = 0
                for name, body in decisions:
                    response, _, _ = client.decide('/v1/decisions', encode(body))
                    got = canonical(without_model(response))
                    # The route must agree with System One on the request it builds.
                    via, _, _ = client.decide('/v1/systemone', encode(translate(body)))
                    if got != canonical(as_decisions(body, via)):
                        raise ValueError(name + ': /v1/decisions differs from /v1/systemone on its '
                                         'System One translation')
                    if name in expected_dec and fast:
                        agreement.add(name, expected_via[name], without_model(via))
                        equal += got == canonical(expected_dec[name])
                    elif name in expected_dec:
                        if got != canonical(expected_dec[name]):
                            raise ValueError(name + ': /v1/decisions differs from jb decide')
                        equal += 1
                return dict(requests=len(decisions), cli_identical=equal)
            campaign.action('collected_decisions', decisions_route)

            if fast:
                def fast_agreement():
                    report['agreement'] = agreement.result()
                    if not report['agreement']['passed']:
                        raise ValueError('Fast answers are outside the agreement bounds: '
                                         + json.dumps(report['agreement']))
                    return report['agreement']
                campaign.action('fast_agreement', fast_agreement, skip=no_cli if dry else None)

            def concurrent_clients():
                jobs = [(name, body) for name, body in requests] * args.clients
                random.Random(args.seed + 1).shuffle(jobs)
                with concurrent_pool(args.clients) as pool:
                    results = list(pool.map(lambda j: (j[0], client.decide('/v1/systemone', j[1])),
                                            jobs))
                for name, (response, _, _) in results:
                    if canonical(without_model(response)) != sequential.get(name):
                        raise ValueError(name + ': concurrent answer differs from the sequential one')
                campaign.timings['concurrent_seconds'] = summary([r[1][2] for r in results])
                return dict(clients=args.clients, requests=len(jobs))
            campaign.action('concurrent_clients', concurrent_clients,
                            skip=None if sequential else 'collected answers unavailable')

            def reject():
                before = client.snapshot()
                status, _, data, _ = client.read('/v1/systemone', refused)
                body = json.loads(data)
                if status != 400 or 'exceeds DiffusionGemma context' not in str(body.get('detail')):
                    raise ValueError(f'Library rejection answered HTTP {status}: {data[:200]!r}')
                after = client.idle()
                if outcome(after, 'rejected') != outcome(before, 'rejected') + 1 or \
                        not after['jb_serving_ready']:
                    raise ValueError('Rejection was not accounted as rejected, or readiness was lost')
                recovery()
                return dict(status=status, detail=body['detail'])
            campaign.action('reject_library_400', reject)

            def unauthorized():
                before = client.snapshot()
                name, body = requests[0]
                got = {}
                for label, key_value, want in (('missing', '', 403), ('wrong', 'wrong-key', 401)):
                    for path, payload in (('/v1/systemone', body), ('/metrics', None)):
                        status, headers, data, _ = client.read(path, payload, key=key_value)
                        if status != want:
                            raise ValueError(f'{label} key on {path}: HTTP {status}, expected {want}')
                        if path == '/v1/systemone' and \
                                json.loads(data)['detail']['error_type'] != 'authentication_error':
                            raise ValueError('Refusal is not an authentication_error')
                        got[f'{label}:{path}'] = status
                after = client.snapshot()
                if errors(after, 403) - errors(before, 403) != 2 or \
                        errors(after, 401) - errors(before, 401) != 2:
                    raise ValueError('Authentication refusals were not counted')
                if after['jb_serving_jobs_admitted_total'] != before['jb_serving_jobs_admitted_total']:
                    raise ValueError('An unauthenticated request was admitted')
                return got
            campaign.action('unauthorized_403_401', unauthorized)

            def disconnect_before_headers():
                before = client.idle()
                c = client.open('/v1/systemone', slow)
                try:
                    client.wait(lambda m: m['jb_serving_active_jobs'] == 1, 120, 'active decision')
                finally:
                    reset(c)
                after = client.idle()
                if outcome(after, 'cancelled') != outcome(before, 'cancelled') + 1:
                    raise ValueError('Disconnect did not cancel the running decision')
                recovery()
                return dict(cancelled=1)
            campaign.action('disconnect_before_headers', disconnect_before_headers)

            def queued_disconnect():
                before = client.idle()
                with concurrent_pool(1) as pool:
                    running = pool.submit(client.read, '/v1/systemone', slow)
                    client.wait(lambda m: m['jb_serving_active_jobs'] == 1, 120, 'active decision')
                    queued = client.open('/v1/systemone', requests[0][1])
                    try:
                        client.wait(lambda m: m['jb_serving_queued_jobs'] == 1, 60, 'queued decision')
                    finally:
                        reset(queued)
                    status = running.result()[0]
                if status != 200:
                    raise ValueError('Running decision ahead of the cancelled one failed: %d' % status)
                after = client.idle()
                if outcome(after, 'cancelled') != outcome(before, 'cancelled') + 1:
                    raise ValueError('Queued disconnect was not cancelled exactly once')
                recovery()
                return dict(running_status=status, cancelled=1)
            campaign.action('queued_disconnect', queued_disconnect)

            def accounting():
                m = client.idle()
                retired = m['jb_serving_jobs_retired_total']
                outcomes = sum(v for k, v in m.items() if k.startswith('jb_serving_jobs_total{'))
                if m['jb_serving_jobs_admitted_total'] != retired or outcomes != retired:
                    raise ValueError('Admitted, retired and outcome totals disagree')
                if not m['jb_serving_ready']:
                    raise ValueError('Server is not ready after the disruptions')
                delta = {k: m[k] - baseline.get(k, 0) for k in m
                         if k.startswith(('jb_serving_jobs_total', 'jb_http_errors_total',
                                          'jb_serving_jobs_', 'jb_http_requests_total'))
                         and m[k] - baseline.get(k, 0)}
                report['metrics_before'], report['metrics_after'] = baseline, m
                return dict(admitted=m['jb_serving_jobs_admitted_total'], retired=retired,
                            deltas=delta)
            campaign.action('metrics_after', accounting, skip=None if baseline else 'no baseline')

            def drain():
                with concurrent_pool(1) as pool:
                    running = pool.submit(lambda: client.read('/v1/systemone', slow))
                    client.wait(lambda m: m['jb_serving_active_jobs'] == 1, 120, 'active decision')
                    code, seconds = server.stop(args.shutdown_timeout)
                    try:
                        status, _, data, _ = running.result(timeout=30)
                    except (OSError, http.client.HTTPException) as error:
                        raise ValueError('In-flight request got no HTTP answer during drain: ' +
                                         str(error))
                if code:
                    raise ValueError('Server exited %d after SIGTERM' % code)
                # 0.5.1: SIGTERM closes admission and lets admitted decisions finish.
                if status != 200:
                    raise ValueError('In-flight request answered HTTP %d during drain '
                                     '(a decision admitted before SIGTERM must finish)' % status)
                detail = dict(exit_code=code, seconds=seconds, in_flight_status=status)
                if dry and server.tail:
                    final = json.loads(server.tail[-1])
                    if final['admitted'] != final['finished'] or final['poisoned']:
                        raise ValueError('Fake host summary: unretired or poisoned work')
                    detail['host_summary'] = final
                return detail
            campaign.action('sigterm_drain', drain)
        finally:
            if server.process.poll() is None:
                server.kill()
            report['http_requests'] = client.requests
    else:
        for name in ('health_and_metrics_before', 'collected_systemone', 'collected_decisions',
                     'concurrent_clients', 'reject_library_400', 'unauthorized_403_401',
                     'disconnect_before_headers', 'queued_disconnect', 'metrics_after',
                     'sigterm_drain'):
            campaign.action(name, None, skip='the server did not start')

    # The deadline needs a short JB_SERVE_DEADLINE_MS: a second owned instance,
    # started only after the first has exited so the model is loaded once at a time.
    def deadline():
        second, command2 = start_deadline(args, key, work)
        campaign.owned.add(second.process.pid)
        report['server_loads'] += 1
        report['deadline_command'] = command2
        try:
            c2 = Client(second.port, key, args.request_timeout)
            started2 = time.monotonic()
            status, _, data, _ = c2.read('/v1/systemone', slow)
            elapsed = time.monotonic() - started2
            if status != 504 or json.loads(data)['detail']['error_type'] != 'api_error':
                raise ValueError(f'Deadline answered HTTP {status}: {data[:200]!r}')
            m = c2.idle()
            if outcome(m, 'deadline') != 1 or not m['jb_serving_ready']:
                raise ValueError('Deadline not accounted, or readiness lost afterwards')
            status, _, _, _ = c2.read('/health', key='')
            if status != 200:
                raise ValueError('Unhealthy after a deadline')
            code, seconds = second.stop(args.shutdown_timeout)
            if code:
                raise ValueError('Deadline instance exited %d' % code)
            return dict(status=504, seconds=elapsed, deadline_ms=args.deadline_ms)
        finally:
            second.kill()
    campaign.action('deadline_504', deadline)

    executed = [a for a in campaign.actions if a['status'] != 'skipped']
    report.update(
        elapsed_seconds=time.monotonic() - started, timings=campaign.timings,
        executed=[a['name'] for a in executed],
        skipped=[dict(name=a['name'], reason=a['reason'])
                 for a in campaign.actions if a['status'] == 'skipped'],
        failed=[a['name'] for a in executed if a['status'] == 'failed'])
    report['passed'] = bool(executed) and not report['failed']
    if not dry:
        # Artifacts must not change under the run.
        if digest(args.server) != args.build['server']['sha256'] or \
                digest(args.jb) != args.build['jb']['sha256'] or \
                model_identity(args.model) != args.identity:
            report.update(passed=False, failure='Binaries or model changed during the run')
    return report


def concurrent_pool(n):
    return concurrent.futures.ThreadPoolExecutor(n)


# ---------------------------------------------------------------- receipts

def markdown(report):
    lines = [f'# HTTP qualification ({report["mode"]}) — {report["date"]}', '',
             report['scope'] + '.', '',
             f'**Result: {"passed" if report["passed"] else "FAILED"}** '
             f'({len(report["executed"])} executed, {len(report["skipped"])} skipped, '
             f'{len(report["failed"])} failed). Seed {report["seed"]}; '
             f'{report["clients"]} concurrent clients; {report.get("http_requests", 0)} HTTP '
             f'requests; {report["server_loads"]} server loads.', '',
             '| Action | Status | Seconds | Detail |', '| --- | --- | --- | --- |']
    for a in report['actions']:
        detail = a.get('error') or a.get('reason') or json.dumps(a.get('detail'))[:160]
        detail = ' '.join(detail.replace('|', '/').split())
        lines.append(f'| {a["name"]} | {a["status"]} | {a.get("seconds", "")} | {detail} |')
    build, model = report['build'], report['model']
    lines += ['', '## Identity', '',
              f'- Source: `{build["git_revision"]}`' + (' (modified working tree)'
                                                        if build['git_dirty'] else ''),
              f'- Version: {build["version"]}; compiler: {build["compiler"]}',
              f'- Server: `{build["server"]["version"]}`, sha256 `{build["server"]["sha256"]}`']
    if 'jb' in build:
        lines.append(f'- CLI: `{build["jb"]["version"]}`, sha256 `{build["jb"]["sha256"]}`, '
                     f'selftest `{build["jb"]["selftest"]}`')
    p = build['platform']
    lines += [f'- Host: {p["system"]} {p["release"]} {p["machine"]}, {p["cpu"]}, '
              f'{p["cpus"]} logical CPUs',
              f'- Thread placement: `{json.dumps(report["thread_placement"])}`',
             f'- Device: {report.get("device", "cpu")}'
             + (f', {report["math"]} math' if report.get('math') else '') + (
                 (f' on `{report["gpu"]["uuid"]}`, idle at the start, '
                  f'{report["gpu"]["rechecks"]} re-checks with no foreign process'
                  if report['gpu']['preflight'] else f' on `{report["gpu"]["uuid"]}`, refused: '
                  'the card was not idle') if report.get('gpu') else '')]
    if model:
        lines += [f'- Model: `{model["directory"]}`'
                  + (f' (the golden fixture\'s pinned `{model["golden_fixture_checkpoint"]}`)'
                     if model.get('golden_fixture_checkpoint') else ' (not the pinned checkpoint)')
                  + f'; tokenizer `{model["tokenizer_sha256"]}`',
                  '- Shards: ' + ', '.join(f'`{n}` `{d}`' for n, d in
                                           zip(model['shards'], model['weights_sha256']))]
    else:
        lines.append('- Model: none (CPU provider double)')
    if report.get('agreement'):
        a = report['agreement']
        lines += ['', '## Fast agreement with strict', '',
                  f'{a["decisions"]} decisions against strict `jb decide`: labels agree on '
                  f'{a["label_agreement"]:.2%} (at least {a["bounds"]["min_label_agreement"]:.0%}), '
                  f'mean total variation {a["mean_total_variation"]:.4f} (at most '
                  f'{a["bounds"]["max_mean_total_variation"]}), largest probability difference '
                  f'{a["max_abs_probability_difference"]:.4f} ({a["largest_difference_at"]}). '
                  'Agreement, not identity: fast answers are not claimed equal to strict.']
    if report.get('timings'):
        lines += ['', '## Timings (seconds)', '', '| Series | n | p50 | p95 | max |',
                  '| --- | --- | --- | --- | --- |']
        for name, s in report['timings'].items():
            if s.get('count'):
                lines.append(f'| {name} | {s["count"]} | {s["p50"]:.4f} | {s["p95"]:.4f} | '
                             f'{s["maximum"]:.4f} |')
    if report['skipped']:
        lines += ['', '## Not executed', '']
        lines += [f'- {s["name"]}: {s["reason"]}' for s in report['skipped']]
    lines += ['', 'Timings are wall clock on the recorded host and include HTTP and JSON; they '
              'are not a throughput claim. See tools/benchmark_serving.py.', '']
    return '\n'.join(lines)


def write_receipts(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    path.with_suffix('.md').write_text(markdown(report))


# ---------------------------------------------------------------- entry

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, help='checkpoint directory (required unless --dry-run)')
    p.add_argument('--server', type=Path, help='jb-serve (default ./jb-serve; dry run: the fake host)')
    p.add_argument('--jb', type=Path, default=ROOT / 'jb', help='jb CLI (default ./jb)')
    p.add_argument('--report', type=Path, help='JSON receipt path; Markdown is written beside it')
    p.add_argument('--seed', type=int, default=6006)
    p.add_argument('--generated', type=int, default=12, help='seeded generated requests')
    p.add_argument('--clients', type=int, default=4)
    p.add_argument('--deadline-ms', type=int, default=None,
                   help='deadline instance (default 150 dry run, 50 with a model)')
    p.add_argument('--threads', type=int, help='OMP_NUM_THREADS for jb-serve and jb')
    p.add_argument('--omp-places', default='cores')
    p.add_argument('--omp-proc-bind', default='close')
    p.add_argument('--tokenizer-sha256')
    p.add_argument('--weights-sha256', help='comma-separated, shard order')
    p.add_argument('--request-timeout', type=int, default=900)
    p.add_argument('--shutdown-timeout', type=int, default=90)
    p.add_argument('--dry-run', action='store_true', help='CPU provider double; no model')
    add_device_arguments(p)
    p.add_argument('--cuda-math', choices=('strict', 'fast'), default='strict',
                   help='JB_SERVE_CUDA_MATH: the build\'s math mode (fast is qualified for '
                   'agreement, not identity)')
    p.add_argument('--min-label-agreement', type=float, default=0.85,
                   help='--cuda-math fast: the share of argmax labels equal to strict')
    p.add_argument('--max-mean-total-variation', type=float, default=0.15,
                   help='--cuda-math fast: mean total variation from strict')
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    check_device_arguments(p, args)
    if not 0 <= args.seed <= 0xffffffff or not 3 <= args.generated <= 1000 or \
            not 1 <= args.clients <= 64:
        p.error('Invalid seed, request count or client count')
    if not 0 <= args.min_label_agreement <= 1 or not 0 <= args.max_mean_total_variation <= 1:
        p.error('Agreement bounds are fractions')
    if sys.platform == 'win32':
        p.error('POSIX only, as jb-serve is')
    if args.dry_run:
        args.server = (args.server or FAKE)
        if not args.server.exists():
            p.error(f'{args.server} is missing: make .build/serving/serving-http-host')
        args.deadline_ms = args.deadline_ms or 150
    else:
        if not args.model:
            p.error('--model is required (or --dry-run)')
        if not args.threads:
            p.error('--threads is required: thread placement is part of the receipt')
        args.server = args.server or ROOT / 'jb-serve'
        args.model = args.model.resolve(strict=True)
        args.jb = args.jb.resolve(strict=True)
        args.deadline_ms = args.deadline_ms or 50
    if not 1 <= args.deadline_ms <= 600000:
        p.error('Invalid deadline')
    args.server = args.server.resolve(strict=True)
    stamp = datetime.date.today().isoformat()
    default = ROOT / '.build/qualification' / (
        f'http-qualification{"-dry-run" if args.dry_run else ""}-{stamp}.json')
    args.report = (args.report or default).resolve()
    if args.report.suffix != '.json':
        p.error('--report must end in .json')
    return p, args


def main():
    parser, args = parse()
    if not args.child:
        # The controller runs as a child in its own process group; every server it
        # starts is in that group and is killed with it, whatever happens here.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from process_tree import run
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            parser.error(f'{args.report} exists; choose another --report')
        command = [sys.executable, str(Path(__file__).resolve()), '--child', *sys.argv[1:]]
        result = run(command, timeout=24 * 3600)
        if not args.report.exists():
            write_receipts(dict(passed=False, failure='controller exited %d' % result.returncode,
                                mode='dry-run' if args.dry_run else 'model'), args.report)
        raise SystemExit(result.returncode)
    args.placement = {'OMP_PROC_BIND': args.omp_proc_bind, 'OMP_PLACES': args.omp_places}
    if args.threads:
        args.placement['OMP_NUM_THREADS'] = str(args.threads)
    args.identity = None if args.dry_run else model_identity(
        args.model, args.tokenizer_sha256, args.weights_sha256)
    args.build = build_identity(args.server, None if args.dry_run else args.jb)
    with tempfile.TemporaryDirectory(prefix='jb-qualify-http-') as scratch:
        args.work = Path(scratch)
        try:
            report = run_campaign(args)
        except Exception as error:
            report = dict(passed=False, failure=f'{type(error).__name__}: {error}'[:2000],
                          mode='dry-run' if args.dry_run else 'model', seed=args.seed)
            args.report.write_text(json.dumps(report, indent=2) + '\n')
            raise
    write_receipts(report, args.report)
    print(json.dumps(dict(passed=report['passed'], executed=len(report['executed']),
                          skipped=len(report['skipped']), failed=report['failed'],
                          report=str(args.report))))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
