#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 tools/check_serving_boundaries.py; shared-component
# candidate. Adapted: jb_ names, no tool adapter, and the library boundary.
"""Guard the replaceable transport and library boundaries; lexical, not a C proof."""
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[1]


def strip(source):
    """Blank comments/literals without moving source offsets or line numbers.
    Copied from inkleberry tools/check_audit_boundaries.py."""
    out = list(source); i = 0
    while i < len(source):
        if source.startswith('/*', i):
            end = source.find('*/', i + 2)
            if end < 0: raise ValueError('Unterminated block comment')
            end += 2
        elif source.startswith('//', i):
            end = source.find('\n', i)
            if end < 0: end = len(source)
        elif source[i] in "\"'":
            quote = source[i]; end = i + 1
            while end < len(source) and source[end] != quote:
                end += 2 if source[end] == '\\' else 1
            if end >= len(source): raise ValueError('Unterminated literal')
            end += 1
        else:
            i += 1; continue
        for k in range(i, end):
            if out[k] != '\n': out[k] = ' '
        i = end
    return ''.join(out)


def verify(root):
    generic = [root/'src/serving/core.c', *sorted((root/'src/serving/http').glob('*.[ch]')),
               root/'include/serving/jb_serving_common.h', root/'include/serving/jb_serving.h',
               root/'include/serving/jb_http.h', root/'include/serving/jb_transport.h']
    for path in generic:
        text = path.read_text()
        if re.search(r'(?<![.>])\b(?:printf|fprintf|puts|fputs|fwrite|fopen|open|write|pthread_create|pthread_cancel|jb_serve_log_\w*)\s*\(', strip(text)):
            raise ValueError('Direct logging/I/O or owned thread above composition root: ' + str(path))
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:serve_log|examples/|apps/)', text):
            raise ValueError('Composition-root log sink above application boundary: ' + str(path))
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:keel|cuda|systemd|internal\.h|core/|engine/|decision/|model/)', text, re.I):
            raise ValueError('Network/private-engine header above adapter: ' + str(path))
        if re.search(r'\b(?:Kl[A-Z]\w*|kl_\w+|sd_notify|sd_watchdog_enabled|jb_transport_keel_api)\b', strip(text)):
            raise ValueError('Concrete backend concept above adapter: ' + str(path))
        if re.search(r'\bjb_(?:session|model)_\w+\s*\(', strip(text)):
            raise ValueError('Library call instead of the provider table: ' + str(path))
    if re.search(r'#\s*include\s*[<"][^>"\n]*yyjson', (root/'src/serving/core.c').read_text()):
        raise ValueError('Protocol parser in the lifecycle core')
    adapter = root/'src/serving/transports/keel/transport.c'
    if re.search(r'#\s*include\s*[<"][^>"\n]*(?:yyjson|internal\.h|core/|engine/)', adapter.read_text()):
        raise ValueError('Protocol/private inference dependency in network adapter')
    if re.search(r'\b(?:yyjson_\w+|jb_serving_\w+|jb_infer_\w+)\s*\(', strip(adapter.read_text())):
        raise ValueError('Protocol/scheduler/provider work in network adapter')
    # The library and its amalgamation stay network-free.
    for path in [*sorted((root/'src').rglob('*.[ch]')), *sorted((root/'include').glob('*.h'))]:
        if 'serving' in path.relative_to(root).parts:
            continue
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:serving/|keel|yyjson|sys/socket)', path.read_text()):
            raise ValueError('Serving dependency inside the library: ' + str(path))
    return len(generic) + 1


if __name__ == '__main__':
    try:
        print('Serving transport boundaries verified:', verify(ROOT), 'modules/headers')
    except (OSError, ValueError) as error:
        sys.exit(str(error))
