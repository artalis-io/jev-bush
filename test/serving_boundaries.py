#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
# Copied from inkleberry 23eecb5 test/serving_boundaries.py; shared-component candidate.
"""Mutation tests for transport isolation and immutable dependency pins."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import check_serving_boundaries as boundaries
import check_serving_dependencies as dependencies
import check_shared_components as shared


class BoundaryTests(unittest.TestCase):
    def test_current_tree(self):
        self.assertGreater(boundaries.verify(ROOT), 1)
        self.assertEqual(dependencies.verify(ROOT)[0][1], '3.6.0')

    def test_concrete_network_concepts_are_rejected_above_adapter(self):
        for changed, injected in [('src/serving/http/server.c', '\nKlHttpResponse *jb_bad;\n'),
                                  ('include/serving/jb_transport.h', '\n#include <keel/async.h>\n'),
                                  ('src/serving/http/server.c', '\n#include <systemd/sd-daemon.h>\n'),
                                  ('src/serving/core.c', '\nvoid jb_bad(void){kl_async_cancel(0,0);}\n'),
                                  ('src/serving/core.c', '\nvoid jb_bad(void){printf("request");}\n'),
                                  ('src/serving/core.c', '\n#include <yyjson.h>\n'),
                                  ('src/serving/http/openjev.c', '\nvoid jb_bad(void){jb_session_free(0);}\n'),
                                  ('src/serving/http/server.c', '\nvoid jb_bad(void){jb_serve_log_observe(0,0);}\n'),
                                  ('include/serving/jb_http.h', '\n#include "../../apps/serve/serve_log.h"\n'),
                                  ('src/serving/http/server.c', '\n#include "core/internal.h"\n'),
                                  ('src/serving/transports/keel/transport.c', '\n#include <yyjson.h>\n'),
                                  ('src/engine/engine.c', '\n#include <serving/jb_serving.h>\n'),
                                  ('include/jb.h', '\n#include <keel/keel.h>\n')]:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for tree in ('src', 'include'):
                    shutil.copytree(ROOT/tree, root/tree)
                with (root/changed).open('a') as out:
                    out.write(injected)
                with self.assertRaises(ValueError):
                    boundaries.verify(root)

    def test_copies_are_registered(self):
        self.assertGreater(shared.verify(ROOT), 30)
        for mutation in ('unregistered', 'header', 'json'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for tree in ('src/serving', 'include/serving', 'apps', 'deploy', 'tools', 'mk',
                             'config'):
                    shutil.copytree(ROOT/tree, root/tree)
                for name in ('test/serving.c', 'test/serving_provider.h', 'test/serving_http_host.c',
                             'test/serving_http.py', 'test/serve_options.c', 'test/serve_options.py',
                             'test/serving_supervisor.py', 'test/serving_boundaries.py'):
                    (root/name).parent.mkdir(exist_ok=True)
                    shutil.copy(ROOT/name, root/name)
                if mutation == 'unregistered':
                    (root/'apps/serve/extra.c').write_text('/* Copied from inkleberry 23eecb5 x.c */\n')
                elif mutation == 'header':
                    path = root/'src/serving/core.c'
                    path.write_text(path.read_text().replace('Copied from inkleberry', 'From'))
                else:
                    path = root/'config/serving-dependencies.json'
                    path.write_text(path.read_text() + ' ')
                with self.assertRaises(ValueError):
                    shared.verify(root)

    def test_dependency_changes_and_extra_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'vendor/dep').mkdir(parents=True); (root/'config').mkdir()
            source = root/'vendor/dep/dep.c'; source.write_text('original')
            dependency = dict(name='dep', version='1', commit='0'*40, root='vendor/dep',
                files={'vendor/dep/dep.c': hashlib.sha256(source.read_bytes()).hexdigest()})
            (root/'config/serving-dependencies.json').write_text(json.dumps(dict(dependencies=[dependency])))
            dependencies.verify(root)
            source.write_text('changed')
            with self.assertRaises(ValueError):
                dependencies.verify(root)
            source.write_text('original'); (root/'vendor/dep/injected.c').write_text('unreviewed')
            with self.assertRaises(ValueError):
                dependencies.verify(root)


if __name__ == '__main__':
    unittest.main()
