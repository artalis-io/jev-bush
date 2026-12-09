#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""POST /v1/decisions to jb-serve through the OpenAI Python SDK, if installed.

    examples/http/openai_decisions.py [--base-url URL] [--key-file PATH] [REQUEST.json]

BASE_URL defaults to $JB_BASE_URL, then http://127.0.0.1:8080; the key file to
$JB_API_KEY_FILE; the request to decisions.json beside this script. The SDK has
no Decisions resource, so this uses its generic `client.post`, which sends the
key as `Authorization: Bearer`; `cast_to=object` returns the parsed JSON body.

Without the `openai` package it prints "skipped: openai not installed" and
exits 0. Otherwise it prints the response JSON and exits 0, or exits 1 on an
API error.

The SDK retries 408, 409, 429 and every 5xx (so 503, 504 and 529) itself,
`max_retries` times (default 2), and honours Retry-After. `--max-retries`
sets it; jb-serve's 504 means the request's deadline passed, which a retry
usually repeats.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('request', nargs='?', default=str(Path(__file__).with_name('decisions.json')))
    p.add_argument('--base-url', default=os.environ.get('JB_BASE_URL', 'http://127.0.0.1:8080'))
    p.add_argument('--key-file', default=os.environ.get('JB_API_KEY_FILE'))
    p.add_argument('--max-retries', type=int, default=2)
    p.add_argument('--timeout', type=float, default=180.0, help='seconds per attempt')
    a = p.parse_args()
    try:
        import openai
    except ImportError:
        print('skipped: openai not installed')
        return 0
    if not a.key_file:
        p.error('--key-file or JB_API_KEY_FILE is required')
    try:
        with open(a.key_file, encoding='ascii') as f:
            key = f.readline().strip()
        with open(a.request, encoding='utf-8') as f:
            request = json.load(f)
    except (OSError, ValueError) as e:
        p.error(str(e))
    client = openai.OpenAI(base_url=a.base_url.rstrip('/') + '/v1', api_key=key,
                           max_retries=a.max_retries, timeout=a.timeout)
    try:
        answer = client.post('/decisions', cast_to=object, body=request)
    except openai.APIError as e:
        print(f'failed: {type(e).__name__}: {e}', file=sys.stderr)
        return 1
    print(json.dumps(answer, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
