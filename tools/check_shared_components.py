#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Every file copied from Inkleberry Finn is registered with its source.

config/shared-components.json lists each copy: its upstream path, commit and
the upstream file's SHA-256. A registered copy names that source in its header;
an unregistered file that claims to be a copy fails. With --upstream PATH (an
Inkleberry checkout) the recorded upstream hashes are checked too, so a later
three-way merge starts from the right bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CLAIM = ('Copied from inkleberry', 'Adapted from inkleberry')
SCANNED = ('src/serving', 'include/serving', 'apps', 'deploy', 'test', 'tools', 'mk')


def verify(root, upstream=None):
    config = json.loads((root / 'config/shared-components.json').read_text())
    listed = set()
    for entry in config['components']:
        path = root / entry['path']
        listed.add(entry['path'])
        if not path.is_file():
            # A source archive omits what the package policy excludes (.github/).
            excluded = json.loads((root / 'config/package.json').read_text())['excluded'] \
                if (root / 'config/package.json').is_file() else []
            if not (root / '.git').exists() and any(
                    entry['path'] == e or (e.endswith('/') and entry['path'].startswith(e))
                    for e in excluded):
                continue
            raise ValueError('Registered copy is missing: ' + entry['path'])
        if entry['class'] not in ('verbatim', 'adapted', 'pattern'):
            raise ValueError('Unknown class: ' + entry['path'])
        if 'upstream' not in entry:
            continue
        data = path.read_bytes()
        if path.suffix == '.json':
            # JSON has no provenance header. Pin the exact bytes of each copy.
            pin = 'adapted_sha256' if entry['class'] == 'adapted' else 'upstream_sha256'
            if hashlib.sha256(data).hexdigest() != entry[pin]:
                raise ValueError('JSON copy changed: ' + entry['path'])
        else:
            head = '\n'.join(data.decode().splitlines()[:8])
            source = f"{entry['commit'][:7]} {entry['upstream']}"
            if not any(claim in head for claim in CLAIM) or source not in head:
                raise ValueError(f"Header does not name {source}: {entry['path']}")
        if upstream:
            blob = subprocess.check_output(
                ['git', '-C', str(upstream), 'show', f"{entry['commit']}:{entry['upstream']}"])
            if hashlib.sha256(blob).hexdigest() != entry['upstream_sha256']:
                raise ValueError('Upstream hash differs: ' + entry['upstream'])
            if entry['path'] == 'config/serving-dependencies.json':
                manifest = json.loads(blob)
                manifest['dependencies'] = [d for d in manifest['dependencies'] if d['name'] != 'stb_image']
                if manifest != json.loads(data):
                    raise ValueError('Serving pins differ from Inkleberry')
    # Copied scopes come from Inkleberry; native ones are Jev Bush's own models.
    scopes = {entry['scope'] for entry in config.get('formal_scopes', [])}
    native = set(config.get('native_formal_scopes', []))
    if scopes & native:
        raise ValueError('Scope both copied and native: ' + str(sorted(scopes & native)))
    scopes |= native
    present = {p.name for p in (root / 'formal').iterdir() if p.is_dir()} \
        if (root / 'formal').is_dir() else set()
    if scopes != present:
        raise ValueError('Formal scopes and register differ: ' + str(sorted(scopes ^ present)))
    for directory in SCANNED:
        for path in sorted((root / directory).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or 'fixtures' in path.parts:
                continue
            name = path.relative_to(root).as_posix()
            try:
                head = '\n'.join(path.read_text().splitlines()[:8])
            except UnicodeDecodeError:
                continue
            if any(claim in head for claim in CLAIM) and name not in listed and \
                    name != 'tools/check_shared_components.py':
                raise ValueError('Copied file is not registered: ' + name)
    return len(listed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', help='Inkleberry checkout to verify upstream hashes against')
    args = parser.parse_args()
    try:
        print('Shared components registered:', verify(ROOT, args.upstream))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
