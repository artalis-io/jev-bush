#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""The error-boundary and parallel-region guards catch the shapes the
13 December 2026 audit found them blind to (M4, L13): duplicate definitions,
definitions led by a macro or by the name, braceless nested loops, macros,
provider entry points and frames that do not leave. Small C snippets, no
build."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PARALLEL = ROOT / 'tools/check_parallel_regions.py'
BOUNDARIES = ROOT / 'tools/check_error_boundaries.py'

HEADER = '''
#define JB_API
JB_API int jb_open(void);
JB_API void jb_free(void *p);
'''

# The frames the boundary guard expects, so that only the case under test fails.
FRAMES = ''.join(f'''
int {name}(void) {{
    jmp_buf j;
    jb_frame_enter(&f, 0);
    if (setjmp(j)) return jb_frame_fail(&f);
    jb_frame_leave(&f);
    return 0;
}}
''' for name in ('dg_test_nonfinite_activation', 'jb_session_create', 'jb_session_create_json',
                 'main'))
CLEANUP = ''.join(f'''
int {name}(void) {{
    jmp_buf j;
    jb_frame_enter(&f, 0);
    if (setjmp(j)) return jb_frame_fail(&f);
    jb_cleanup_push(&f, jb_call_cleanup, 0);
    jb_cleanup_disarm(&f, jb_call_cleanup, 0);
    jb_frame_leave(&f);
    return 0;
}}
''' for name in ('jb_session_decide_batch_call', 'jb_session_decide_call',
                 'jb_session_decide_json_batch_call', 'jb_session_decide_json_call'))
LOAD_CLEANUP = '''
int jb_model_load_impl(void) {
    jmp_buf j;
    jb_frame_enter(&f, 0);
    if (setjmp(j)) return jb_frame_fail(&f);
    jb_cleanup_push(&f, jb_model_load_cleanup, 0);
    jb_cleanup_disarm(&f, jb_model_load_cleanup, 0);
    jb_frame_leave(&f);
    return 0;
}
'''


def provider(*functions):
    return ('static const jb_infer_api_v1 jb_infer_api = {' + ', '.join(functions) + '};\n')


class Guards(unittest.TestCase):
    def run_guard(self, script, source, *extra):
        with tempfile.TemporaryDirectory() as scratch:
            c = Path(scratch) / 'jb.c'
            c.write_text(source)
            args = [sys.executable, str(script), str(c)]
            if extra:
                h = Path(scratch) / 'jb.h'
                h.write_text(extra[0])
                args.append(str(h))
            r = subprocess.run(args, capture_output=True, text=True, cwd=ROOT / 'tools')
            return r.returncode, r.stdout + r.stderr

    def boundaries(self, body):
        return self.run_guard(BOUNDARIES, FRAMES + LOAD_CLEANUP + CLEANUP + body, HEADER)

    def test_boundary_baseline_passes(self):
        code, out = self.boundaries('int jb_open(void) { return jb_session_create(); }\n'
                                    'void jb_free(void *p) { free(p); }\n' + provider('jb_open'))
        self.assertEqual(code, 0, out)

    def test_provider_entry_points_are_roots(self):
        code, out = self.boundaries('int jb_open(void) { return 0; }\n'
                                    'void jb_free(void *p) { free(p); }\n'
                                    'static int run(void) { die("x"); return 0; }\n'
                                    + provider('jb_open', 'run'))
        self.assertEqual(code, 1, out)
        self.assertIn('provider failure bypasses an error frame: run -> die', out)

    def test_every_definition_of_a_name_counts(self):
        code, out = self.boundaries('''
#if HAVE_ACCEL
static void lock(void) { die("x"); }
#else
static void lock(void) {}
#endif
int jb_open(void) { return 0; }
void jb_free(void *p) { lock(); }
''' + provider('jb_open'))
        self.assertEqual(code, 1, out)
        self.assertIn('jb_free -> lock -> die', out)

    def test_macro_led_definitions_and_macros_are_followed(self):
        code, out = self.boundaries('''
#define CLOCK(name) uint64_t name = now()
JB_PRINTF(1, 2) static void say(const char *f, ...) { die("x"); }
static uint64_t
now(void) { die("clock"); return 0; }
int jb_open(void) { return 0; }
void jb_free(void *p) { CLOCK(t); }
''' + provider('jb_open', 'say'))
        self.assertEqual(code, 1, out)
        self.assertIn('jb_free -> CLOCK -> now -> die', out)
        self.assertIn('say -> die', out)

    def test_a_frame_must_leave_and_fail(self):
        code, out = self.boundaries('''
int jb_open(void) {
    jmp_buf j;
    jb_frame_enter(&f, 0);
    if (setjmp(j)) return 1;
    return 0;
}
void jb_free(void *p) {}
''' + provider('jb_open'))
        self.assertEqual(code, 1, out)
        self.assertIn('jb_open does not enter, leave and fail its error frame', out)
        self.assertIn('unreviewed error frames: jb_open', out)

    def test_parallel_regions(self):
        base = 'static void work(int i) { xmalloc(i); }\n'
        for region in [
                '#pragma omp parallel for\nfor (i = 0; i < n; i++)\n    for (j = 0; j < m; j++)\n'
                '        work(j);\n',
                '#pragma omp parallel for\nfor (i = 0; i < n; i++)\n    if (i) x(); else work(i);\n',
                '#pragma omp parallel\n{ GROW(i); }\n']:
            with self.subTest(region=region):
                code, out = self.run_guard(PARALLEL, base + '#define GROW(i) work(i)\n'
                                           'void f(int n, int m) {\n    int i, j;\n'
                                           + region + '}\n')
                self.assertEqual(code, 1, out)
                self.assertIn('can fail or allocate', out)
        code, out = self.run_guard(PARALLEL, base + 'void f(int n) {\n    int i;\n'
                                   '#pragma omp parallel for\nfor (i = 0; i < n; i++)\n'
                                   '    for (int j = 0; j < n; j++)\n        y[j] = i;\n'
                                   '    work(n);\n}\n')
        self.assertEqual(code, 0, out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
