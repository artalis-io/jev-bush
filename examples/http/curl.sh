#!/bin/sh
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Ask jb-serve one System One and one Decisions question set with curl.
#
#   examples/http/curl.sh [BASE_URL [KEY_FILE]]
#
# BASE_URL defaults to $JB_BASE_URL, then http://127.0.0.1:8080. KEY_FILE
# defaults to $JB_API_KEY_FILE; it holds the bearer key on its first line. The
# key is passed to curl on standard input, never on its command line. Prints
# each response body and exits nonzero on the first failure. No retries: see
# client.py for a client that retries 529 and 503.
set -eu

base=${1:-${JB_BASE_URL:-http://127.0.0.1:8080}}
key_file=${2:-${JB_API_KEY_FILE:-}}
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

[ -n "$key_file" ] || { echo 'usage: curl.sh [BASE_URL [KEY_FILE]] (or set JB_API_KEY_FILE)' >&2; exit 2; }
[ -r "$key_file" ] || { echo "Cannot read key file: $key_file" >&2; exit 2; }
command -v curl >/dev/null || { echo 'curl is required' >&2; exit 2; }
base=${base%/}

# Readiness is unauthenticated: 200 {"status":"ready"} or 503 {"status":"unready"}.
printf 'GET %s/health/ready\n' "$base"
curl --silent --show-error --fail-with-body --max-time 10 "$base/health/ready"
printf '\n'

# The bearer header goes to curl as a config file on stdin (-K -). Escape the
# two characters that are special inside a quoted curl config value.
key=$(sed -n '1{s/\\/\\\\/g;s/"/\\"/g;p;q;}' "$key_file")
[ -n "$key" ] || { echo "Empty key file: $key_file" >&2; exit 2; }

post() {
    printf 'POST %s%s\n' "$base" "$1"
    # --fail-with-body prints an error body and makes curl exit 22 on >= 400.
    # The server's own deadline (JB_SERVE_DEADLINE_MS, default 120 s) answers
    # 504 first; --max-time only guards against a stuck connection.
    printf 'header = "Authorization: Bearer %s"\n' "$key" |
        curl --silent --show-error --fail-with-body --max-time 180 -K - \
            -H 'Content-Type: application/json' --data-binary "@$here/$2" "$base$1"
    printf '\n'
}

post /v1/systemone systemone.json
post /v1/decisions decisions.json
