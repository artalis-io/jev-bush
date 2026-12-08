#!/bin/sh
# Switch only a named, already-installed user service; preserve every release.
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 deploy/activate.sh; shared-component candidate.
set -eu
[ "$(uname -s)" = Linux ] || { echo 'Linux required' >&2; exit 2; }
[ "$#" = 3 ] || { echo 'usage: activate.sh INSTANCE RELEASE_DIRECTORY TRUSTED_SUMS_SHA256' >&2; exit 2; }
instance=$1
case "$instance" in ''|*[!a-zA-Z0-9_-]*) echo 'Invalid instance' >&2; exit 2;; esac
[ "${#instance}" -le 40 ] || exit 2
base="$HOME/.local/share/jev-bush/$instance"
config="${XDG_CONFIG_HOME:-$HOME/.config}/jev-bush/$instance.env"
key="${XDG_CONFIG_HOME:-$HOME/.config}/jev-bush/$instance.key"
unit="jev-bush@$instance.service"
[ -d "$base/releases" ] && [ -f "$config" ] && [ -f "$key" ] || { echo 'Install release/config/key first' >&2; exit 2; }
for tool in flock sha256sum realpath systemctl systemd-run curl sed; do
    command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 2; }
done
exec 9>"$base/activation.lock"
flock -n 9 || { echo 'Another activation is running' >&2; exit 1; }
trusted=$3
case "$trusted" in *[!0-9a-f]*|'') echo 'Invalid trusted checksum' >&2; exit 2;; esac
[ "${#trusted}" = 64 ] || exit 2
release=$(realpath -e -- "$2")
releases=$(realpath -e -- "$base/releases")
case "$release" in "$releases/"*) ;; *) echo 'Release must be under this instance releases directory' >&2; exit 2;; esac
# Trust originates in the operator-verified archive SHA256 at installation.
printf '%s  %s\n' "$trusted" "$release/SHA256SUMS" | sha256sum --check --status
(cd "$release" && sha256sum --check --strict --status SHA256SUMS)
[ -x "$release/bin/jb-serve" ] || exit 2
# The installed template must be ours. Do not take over an unrelated unit.
fragment=$(systemctl --user show "$unit" -p FragmentPath --value)
[ -n "$fragment" ] && cmp -s "$fragment" "$release/share/jev-bush/jev-bush@.service" || { echo 'Unit template differs; review/install it before activation' >&2; exit 2; }
check=$(systemd-run --user --quiet --wait --pipe --collect --unit "jev-bush-check-$instance-$$" \
    --property="EnvironmentFile=$config" --property="LoadCredential=api-key:$key" \
    "$release/bin/jb-serve" --check-config)
port=$(printf '%s\n' "$check" | sed -n 's/^.*"port":\([0-9][0-9]*\),.*$/\1/p')
case "$port" in ''|*[!0-9]*) echo 'Invalid preflight response' >&2; exit 1;; esac
old=''
if [ -e "$base/current" ] || [ -L "$base/current" ]; then
    [ -L "$base/current" ] || { echo 'Current release must be a symlink' >&2; exit 2; }
    old=$(realpath -e -- "$base/current")
    case "$old" in "$releases/"*) ;; *) echo 'Unsafe prior selection' >&2; exit 2;; esac
    (cd "$old" && sha256sum --check --strict --status SHA256SUMS)
fi
was_active=0
systemctl --user is-active --quiet "$unit" && was_active=1
changed=0
reset_failure() {
    # An inactive instance may be garbage-collected between manager calls.
    # reset-failed rejects an unloaded unit; only failed units need it.
    if systemctl --user is-failed --quiet "$unit"; then
        systemctl --user reset-failed "$unit"
    fi
}
restore() {
    result=$?
    trap - EXIT HUP INT TERM
    if [ "$result" -ne 0 ] && [ "$changed" = 1 ]; then
        systemctl --user stop "$unit" || true
        if [ -n "$old" ]; then
            ln -s "$old" "$base/.restore-$$"
            mv -Tf "$base/.restore-$$" "$base/current"
            if [ "$was_active" = 1 ]; then
                reset_failure
                systemctl --user start "$unit" || echo 'Rollback service start failed: operator intervention required' >&2
            fi
        else
            rm -f "$base/current"
        fi
        echo 'Activation failed; previous release selection restored' >&2
    fi
    exit "$result"
}
trap restore EXIT
trap 'exit 1' HUP INT TERM
# Stop and wait before switching. Never reuse a live worker across artifacts.
changed=1
systemctl --user stop "$unit"
ln -s "$release" "$base/.next-$$"
mv -Tf "$base/.next-$$" "$base/current"
changed=1
reset_failure
systemctl --user start "$unit"
# Type=notify becomes active only after this worker binds its own listener.
pid=$(systemctl --user show "$unit" -p MainPID --value)
[ "$pid" -gt 0 ] && [ "$(readlink -f "/proc/$pid/exe")" = "$release/bin/jb-serve" ]
[ "$(systemctl --user show "$unit" -p StatusText --value)" = "Serving 127.0.0.1:$port" ]
curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:$port/health/ready" >/dev/null
systemctl --user is-active --quiet "$unit"
changed=0
printf 'Activated %s\n' "$release"
