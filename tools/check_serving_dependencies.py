#!/usr/bin/env python3
# Copied from inkleberry 23eecb5 tools/check_serving_dependencies.py; shared-component candidate.
"""Verify pinned optional serving dependencies without fetching or modifying them."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    config = json.loads((root / 'config/serving-dependencies.json').read_text())
    for dependency in config['dependencies']:
        for name, expected in dependency['files'].items():
            path = root / name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Serving dependency changed: ' + name)
        prefix = root / dependency['root']
        observed = {p.relative_to(root).as_posix() for p in prefix.rglob('*')
                    if p.suffix in ('.c', '.h') and not (prefix/'build') in p.parents}
        expected = {p for p in dependency['files'] if Path(p).suffix in ('.c', '.h')}
        if observed != expected:
            raise ValueError('Unpinned dependency C/header source: ' + dependency['name'])
    return [(d['name'], d['version'], d['commit']) for d in config['dependencies']]


if __name__ == '__main__':
    try:
        for item in verify(ROOT):
            print('Pinned', *item)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
