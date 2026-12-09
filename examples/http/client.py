#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""A standard-library jb-serve client that retries overload and unavailability.

    examples/http/client.py [--base-url URL] [--key-file PATH]
                            [--route systemone|decisions] [--budget SECONDS]
                            REQUEST.json

BASE_URL defaults to $JB_BASE_URL, then http://127.0.0.1:8080; the key file to
$JB_API_KEY_FILE. Prints the response JSON on stdout and each retry on stderr.
Exit status: 0 answered, 1 refused or out of time, 2 usage.

Retry policy (docs/serving-operations.md, "Overload and retries"):

- 529 (queue full) and 503 (draining or engine unavailable) are retried, as
  are connection failures before a response (a restarting process).
- The wait is exponential backoff with full jitter, never shorter than the
  server's Retry-After (1 s for 529, 2 s for 503).
- Every attempt fits in one total time budget; the client gives up rather than
  start a wait that would overrun it.
- Any other status, including 504 and every other 4xx, is returned at once: the
  request itself or its deadline is the problem, and repeating it adds load.

A decision has no side effects and the same request gets the same answer, so
retrying a request is safe.
"""
import argparse
import http.client
import json
import os
import random
import socket
import sys
import time
import urllib.error
import urllib.request

RETRY_STATUSES = (503, 529)
ROUTES = {'systemone': '/v1/systemone', 'decisions': '/v1/decisions'}


class DecisionError(Exception):
    """The final refusal: HTTP status (None for a connection failure), body, attempts."""

    def __init__(self, status, body, attempts, reason):
        super().__init__(f'{reason} after {attempts} attempt(s)')
        self.status, self.body, self.attempts = status, body, attempts


def read_key(path):
    with open(path, encoding='ascii') as f:
        key = f.readline().strip()
    if not key:
        raise ValueError(f'empty key file: {path}')
    return key


def retry_after(headers):
    """Seconds from a Retry-After header (jb-serve sends whole seconds), else 0."""
    value = headers.get('Retry-After') if headers else None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def decide(base_url, key, request, route='/v1/systemone', budget=300.0, base_delay=0.5,
           max_delay=30.0, log=None, sleep=time.sleep, clock=time.monotonic,
           uniform=random.uniform):
    """POST REQUEST (a dict or JSON bytes) and return (answer dict, attempts).

    Raises DecisionError when the server refuses it or BUDGET seconds run out."""
    body = request if isinstance(request, bytes) else json.dumps(request).encode()
    url = base_url.rstrip('/') + route
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    give_up = clock() + budget
    attempt = 0
    while True:
        attempt += 1
        remaining = give_up - clock()
        if remaining <= 0:
            raise DecisionError(None, b'', attempt - 1, 'time budget exhausted')
        status, data, hint = None, b'', 0.0
        try:
            r = urllib.request.Request(url, data=body, headers=headers, method='POST')
            with urllib.request.urlopen(r, timeout=remaining) as response:
                return json.loads(response.read()), attempt
        except urllib.error.HTTPError as e:
            status, data, hint = e.code, e.read(), retry_after(e.headers)
            if status not in RETRY_STATUSES:
                raise DecisionError(status, data, attempt, f'HTTP {status}') from None
        except (TimeoutError, socket.timeout):
            # The decision may still be running; closing the connection has
            # cancelled it. Out of budget either way.
            raise DecisionError(None, b'', attempt, 'timed out') from None
        except (urllib.error.URLError, ConnectionError, http.client.HTTPException) as e:
            if isinstance(getattr(e, 'reason', None), (TimeoutError, socket.timeout)):
                raise DecisionError(None, b'', attempt, 'timed out') from None
            data = str(getattr(e, 'reason', e)).encode()
        # Full jitter, floored at the server's hint.
        delay = max(hint, uniform(0, min(max_delay, base_delay * 2 ** (attempt - 1))))
        if clock() + delay >= give_up:
            raise DecisionError(status, data, attempt,
                                f'HTTP {status}' if status else 'connection failed')
        if log:
            log(f'attempt {attempt}: {status or "connection failed"}; '
                f'retrying in {delay:.2f} s')
        sleep(delay)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('request', help='JSON request body (examples/http/systemone.json, ...)')
    p.add_argument('--base-url', default=os.environ.get('JB_BASE_URL', 'http://127.0.0.1:8080'))
    p.add_argument('--key-file', default=os.environ.get('JB_API_KEY_FILE'))
    p.add_argument('--route', choices=sorted(ROUTES), default='systemone')
    p.add_argument('--budget', type=float, default=300.0,
                   help='total seconds for every attempt and wait (default 300)')
    a = p.parse_args()
    if not a.key_file:
        p.error('--key-file or JB_API_KEY_FILE is required')
    try:
        key = read_key(a.key_file)
        with open(a.request, 'rb') as f:
            body = f.read()
    except (OSError, ValueError) as e:
        p.error(str(e))

    def log(line):
        print(line, file=sys.stderr, flush=True)

    try:
        answer, attempts = decide(a.base_url, key, body, ROUTES[a.route], a.budget, log=log)
    except DecisionError as e:
        log(f'failed: {e}')
        if e.body:
            log(e.body.decode('utf-8', 'replace'))
        return 1
    log(f'answered after {attempts} attempt(s)')
    print(json.dumps(answer, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
