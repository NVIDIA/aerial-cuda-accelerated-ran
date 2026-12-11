#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-test of an installed copy of the tool: no GPU, no Nsight, no network.

Three checks, each on this tree as it is:

* every module imports (in a release tree);
* every installed command answers ``--help``;
* the generated sections of README.md and QUICKSTART.md match the tree.

Needs the standard library and the tool's own requirements. A check that
needs something absent is skipped with the reason, and a run with any skip
exits 77, which ctest reports as skipped rather than passed::

    PYTHONPATH=.. python3 -m gpu_perf_profile.selftest.selftest_suite
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.selftest.selftest_suite')

import argparse
import importlib
import os
import re
import subprocess
import sys
import unittest
from typing import Dict, Iterator, List, Optional, Tuple

from .. import _layout
from ..common import doc_sections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = __package__.rpartition('.')[0]
SKIP_EXIT = 77

#: Third-party modules the tool uses only on some paths. A module that cannot
#: import for want of one of these is skipped; any other import error fails.
OPTIONAL = ('bokeh', 'pandas', 'matplotlib', 'yaml', 'pptx')


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [os.path.dirname(ROOT)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    env.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    return env


def _run(module: str, *argv: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, '-m', f'{PACKAGE}.{module}', *argv],
                          cwd=ROOT, env=_env(), capture_output=True, text=True,
                          timeout=timeout)


def _missing_optional(text: str) -> Optional[str]:
    m = re.search(r"No module named '([\w.]+)'", text)
    return m.group(1) if m and m.group(1).split('.')[0] in OPTIONAL else None


def _modules() -> Iterator[str]:
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if not d.startswith(('.', '_')) and d != 'runs')
        if '__init__.py' not in files:
            continue
        rel = os.path.relpath(dirpath, ROOT)
        pkg = PACKAGE if rel == '.' else f'{PACKAGE}.{rel.replace(os.sep, ".")}'
        for f in sorted(files):
            if f.endswith('.py') and f != '__init__.py':
                yield f'{pkg}.{f[:-3]}'


def _scripts() -> List[Tuple[str, str]]:
    path = os.path.join(ROOT, 'pyproject.toml')
    if not os.path.isfile(path):
        # An installed copy: no pyproject.toml, but the same commands as entry points.
        prefix = f'{PACKAGE}.'
        return [(name, dotted[len(prefix):]) for name, dotted in doc_sections.installed_scripts()]
    with open(path) as f:
        text = f.read()
    block = text.split('[project.scripts]', 1)[1].split('\n[', 1)[0] if '[project.scripts]' in text else ''
    return re.findall(r'^([\w-]+)\s*=\s*"' + re.escape(PACKAGE) + r'\.([\w.]+):main"', block, re.M)


class Imports(unittest.TestCase):
    def test_every_module_imports(self):
        if os.path.isdir(os.path.join(ROOT, 'tests')):
            self.skipTest('not a release tree: a checkout holds test and lab scripts that '
                          'run when imported')
        mods = list(_modules())
        self.assertTrue(mods, f'no modules found under {ROOT}')
        for mod in mods:
            with self.subTest(module=mod):
                try:
                    importlib.import_module(mod)
                except ImportError as exc:
                    dep = _missing_optional(str(exc))
                    if dep:
                        self.skipTest(f'{mod} needs {dep}, which is not installed')
                    raise


class Commands(unittest.TestCase):
    def test_every_command_answers_help(self):
        scripts = _scripts()
        self.assertTrue(scripts, 'pyproject.toml declares no commands')
        for name, module in scripts:
            with self.subTest(command=name):
                p = _run(module, '--help', timeout=120)
                dep = _missing_optional(p.stderr)
                if p.returncode and dep:
                    self.skipTest(f'{name} needs {dep}, which is not installed')
                self.assertEqual(p.returncode, 0, f'{name} --help: {p.stderr.strip()[-300:]}')
                self.assertIn('usage', p.stdout.lower(), f'{name} --help printed no usage')


class Docs(unittest.TestCase):
    def test_generated_sections_present_and_current(self):
        self.assertEqual(doc_sections.missing(ROOT), [])
        if not _layout.SOURCE_TREE:
            self.skipTest('an installed copy: currency is checked in the source tree, the only '
                          'place the docs are regenerated; the installed metadata does not '
                          'keep the declared command order the table follows')
        self.assertEqual(doc_sections.stale(ROOT), [],
                         f'regenerate with python3 -m {PACKAGE}.common.doc_sections')


def main(argv: Optional[List[str]] = None) -> int:
    argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=f'exit 0: passed; 1: failed; {SKIP_EXIT}: passed, but something was skipped').parse_args(argv)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    return SKIP_EXIT if result.skipped else 0


if __name__ == '__main__':
    sys.exit(main())
