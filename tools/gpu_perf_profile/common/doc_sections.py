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

"""The parts of README.md and QUICKSTART.md that restate what the tree contains.

A directory table, the list of installed commands and the experiment picker
are facts about the files beside them, and each of them drifted when it was
written by hand. Here they are computed from the tree -- its package
directories, its ``pyproject.toml`` and its ``experiments/`` -- and written
between markers::

    <!-- BEGIN GENERATED: layout -->
    ...
    <!-- END GENERATED: layout -->

Everything outside the markers is prose and is left alone. ``--check`` rewrites
nothing and exits 1 when a document is stale, which is what the tests run.

Standard library only, and it reads the tree rather than importing it, so it
runs the same in a checkout, a release tree, or an SDK copy without numpy.
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.common.doc_sections')

import argparse
import ast
import json
import os
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple

#: The tool root: one directory above this file.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The documents that carry generated sections, relative to a tree's root.
DOCS = ('README.md', os.path.join('docs', 'QUICKSTART.md'))

#: The sections each document has to carry. Without this a deleted marker pair
#: -- by hand, or by an editor that drops HTML comments -- leaves a hand-kept
#: table that nothing checks, and ``--check`` reports it current.
REQUIRED: Dict[str, Tuple[str, ...]] = {
    'README.md': ('commands', 'layout'),
    os.path.join('docs', 'QUICKSTART.md'): ('experiments',),
}

#: What each directory is for. A package directory missing from here is an
#: error, not an omitted row: the table is only worth having if it is complete.
DIRECTORIES: Dict[str, str] = {
    'common': 'The field and module manifests, the percentile ladder and the colour palette',
    'capture': 'Driving the workload and collecting captures; `capture/run_all.py` is the entry point',
    'capture/adapters': 'Per-workload integration, and the `WorkloadAdapter` base class',
    'measure': 'Captures in, objective measurements out',
    'measure/viz': 'The measurement dashboard',
    'compare': 'Two or more measurement documents, set against each other',
    'compare/viz': 'The comparison dashboard',
    'selftest': 'A self-test for an installed copy: no GPU, no Nsight',
    'experiments': 'Experiment configs, one per board and test case',
    'nsys_config': 'Nsight Systems GPU-metric pass configs, per GPU family',
    'docs': 'Documentation; start with `docs/QUICKSTART.md`',
}

_BEGIN = '<!-- BEGIN GENERATED: {name} -- do not edit; regenerate with `python3 -m gpu_perf_profile.common.doc_sections` -->'
_END = '<!-- END GENERATED: {name} -->'
_BLOCK_RX = re.compile(r'<!-- BEGIN GENERATED: (?P<name>[\w-]+)(?: [^>]*)?-->\n'
                       r'(?P<body>.*?)'
                       r'<!-- END GENERATED: (?P=name) -->', re.S)
_OPEN_RX = re.compile(r'<!-- (BEGIN|END) GENERATED: ([\w-]+)')

#: ``experiment.<role>.<chip>-<board>.<test case>.json``.
_EXPERIMENT_RX = re.compile(r'^experiment\.(\w+)\.(\w+)-(\w+)\.(\w+)\.json$')
#: The same, with the test case optional: an RU experiment has none.
_ANY_EXPERIMENT_RX = re.compile(r'^experiment\.(\w+)\.(\w+)-(\w+)(?:\.(\w+))?\.json$')


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _write(path: str, text: str) -> None:
    with open(path, 'w') as f:
        f.write(text)


def _table(header: Tuple[str, ...], rows: List[Tuple[str, ...]]) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def layout(root: str) -> str:
    """The directory table: every package directory, and the data ones present."""
    pkgs = sorted(os.path.relpath(dp, root).replace(os.sep, '/')
                  for dp, dns, fns in os.walk(root)
                  if '__init__.py' in fns and dp != root
                  and not any(p.startswith('.') for p in os.path.relpath(dp, root).split(os.sep)))
    undescribed = [p for p in pkgs if p not in DIRECTORIES]
    if undescribed:
        raise ValueError(f'package directories with no entry in doc_sections.DIRECTORIES: '
                         f'{undescribed}')
    present = [d for d in DIRECTORIES if os.path.isdir(os.path.join(root, d))]
    return _table(('Directory', 'What is in it'),
                  [(f'`{d}/`', DIRECTORIES[d]) for d in present])


def _scripts(root: str) -> List[Tuple[str, str]]:
    """``[project.scripts]`` from the tree's pyproject.toml, in file order.

    An installed copy has no pyproject.toml, so there the same list comes
    from the installed package's entry points.
    """
    path = os.path.join(root, 'pyproject.toml')
    if not os.path.isfile(path):
        return installed_scripts()
    text = _read(path)
    if '[project.scripts]' not in text:
        return []
    block = text.split('[project.scripts]', 1)[1].split('\n[', 1)[0]
    return re.findall(r'^([\w-]+) = "([\w.]+):\w+"$', block, re.M)


def installed_scripts() -> List[Tuple[str, str]]:
    """``(command, dotted module)`` for each installed console script of this package.

    In the order the installed metadata lists them, which setuptools sorts by
    name: not pyproject.toml's order, so a commands table rendered from this
    lists the same rows in a different order.
    """
    from importlib import metadata
    eps = metadata.entry_points()
    group = (eps.select(group='console_scripts') if hasattr(eps, 'select')
             else eps.get('console_scripts', []))
    package = __package__.rpartition('.')[0] + '.'
    return [(ep.name, ep.value.split(':')[0]) for ep in group
            if ep.value.startswith(package) and ep.value.endswith(':main')]


def _summary(root: str, dotted: str) -> str:
    """The first sentence of *dotted*'s docstring, without a "Step N --" label."""
    rel = dotted.split('.', 1)[1].replace('.', os.sep) + '.py'
    try:
        doc = ast.get_docstring(ast.parse(_read(os.path.join(root, rel)))) or ''
    except (OSError, SyntaxError):
        raise ValueError(f'{dotted}: the module a command runs is not in the tree')
    line = doc.strip().splitlines()[0] if doc.strip() else ''
    line = re.split(r'\.\s', line, maxsplit=1)[0].rstrip('.')
    line = re.sub(r'^Step \d+\s*--\s*', '', line)
    return (line[:1].upper() + line[1:]).replace('|', '\\|')


def commands(root: str) -> str:
    """The installed ``gpp-*`` commands, and the module each one runs."""
    rows = [(f'`{name}`', f'`python3 -m {dotted}`', _summary(root, dotted))
            for name, dotted in _scripts(root)]
    if not rows:
        raise ValueError('pyproject.toml declares no [project.scripts]')
    return _table(('Command', 'Same as', 'What it does'), rows)


def _gpu_parts(root: str) -> Dict[str, Dict]:
    """``GPU_PARTS`` from the adapters module, read as a literal."""
    path = os.path.join(root, 'capture', 'adapters', 'workload_adapters.py')
    for node in ast.parse(_read(path)).body:
        target = getattr(node, 'target', None) or (getattr(node, 'targets', None) or [None])[0]
        if isinstance(target, ast.Name) and target.id == 'GPU_PARTS':
            return ast.literal_eval(node.value)
    raise ValueError(f'{path} has no GPU_PARTS literal')


def _case(case: str) -> str:
    """``72a`` -> ``7-2a``, the O-RAN split as it is usually written."""
    m = re.fullmatch(r'(\d)(\d)([a-z])', case)
    return f'{m.group(1)}-{m.group(2)}{m.group(3)}' if m else case


def experiments(root: str) -> str:
    """The shipped experiments, one row per chip and board, one column per test case."""
    exp_dir = os.path.join(root, 'experiments')
    found: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for f in sorted(os.listdir(exp_dir)) if os.path.isdir(exp_dir) else ():
        m = _EXPERIMENT_RX.match(f)
        if m:
            role, chip, board, case = m.groups()
            found.setdefault((role, chip, board), {})[case] = f
    if not found:
        raise ValueError(f'no experiment.<role>.<chip>-<board>.<case>.json in {exp_dir}')
    parts = _gpu_parts(root)
    cases = sorted({c for v in found.values() for c in v})
    roles = {r for r, _c, _b in found}
    rows = []
    for (role, chip, board), by_case in sorted(found.items()):
        names = (parts.get(chip) or {}).get('boards', {}).get(board) or ()
        label = f'**{chip.upper()}** `{board}`'
        if len(roles) > 1:
            label = f'{role.upper()} {label}'
        shown = ' or '.join(names) if names else '--'
        rows.append((label, shown) + tuple(f'`{by_case[c]}`' if c in by_case else '--'
                                           for c in cases))
    return _table(('Chip, board', 'nvidia-smi name') + tuple(_case(c) for c in cases),
                  rows)


def _pins(path: str) -> str:
    """What an experiment fixes that a copy on another host would have to change."""
    try:
        exp = json.loads(_read(path))
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: not readable as JSON ({exc})')
    pins = []
    if isinstance(exp.get('sdk_root'), str) and os.path.isabs(exp['sdk_root']):
        pins.append(f'`sdk_root` {exp["sdk_root"]}')
    if exp.get('thresholds'):
        pins.append('`thresholds`')
    return ', '.join(pins) or '--'


def lab_experiments(root: str) -> str:
    """The experiments under ``experiments/lab/``, one row each, with what they pin."""
    lab = os.path.join(root, 'experiments', 'lab')
    rows = []
    parts = _gpu_parts(root)
    for f in sorted(os.listdir(lab)) if os.path.isdir(lab) else ():
        m = _ANY_EXPERIMENT_RX.match(f)
        if not m:
            continue
        role, chip, board, case = m.groups()
        names = (parts.get(chip) or {}).get('boards', {}).get(board) or ()
        rows.append((f'`{f}`', role.upper(), f'**{chip.upper()}** `{board}`',
                     ' or '.join(names) if names else '--',
                     _case(case) if case else '--', _pins(os.path.join(lab, f))))
    if not rows:
        raise ValueError(f'no experiment.<role>.<chip>-<board>[.<case>].json in {lab}')
    return _table(('File', 'Role', 'Chip, board', 'nvidia-smi name', 'Test case', 'Pins'),
                  rows)


#: Every section a document may carry, by marker name.
SECTIONS: Dict[str, Callable[[str], str]] = {
    'layout': layout,
    'commands': commands,
    'experiments': experiments,
    'lab-experiments': lab_experiments,
}


def render(text: str, root: str) -> str:
    """*text* with every generated section recomputed from the tree at *root*."""
    opened = _OPEN_RX.findall(text)
    names = [n for kind, n in opened if kind == 'BEGIN']
    if sorted(names) != sorted(n for kind, n in opened if kind == 'END'):
        raise ValueError(f'unbalanced GENERATED markers: {opened}')
    unknown = sorted(set(names) - set(SECTIONS))
    if unknown:
        raise ValueError(f'unknown generated section(s): {unknown}; known: {sorted(SECTIONS)}')
    cache: Dict[str, str] = {}

    def fill(m: 're.Match[str]') -> str:
        name = m.group('name')
        if name not in cache:
            cache[name] = SECTIONS[name](root)
        return f'{_BEGIN.format(name=name)}\n{cache[name]}{_END.format(name=name)}'
    return _BLOCK_RX.sub(fill, text)


def missing(root: str) -> List[str]:
    """Each required document or section that *root* lacks, as a message."""
    out = []
    for rel, names in REQUIRED.items():
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            out.append(f'{rel}: missing')
            continue
        present = {m.group('name') for m in _BLOCK_RX.finditer(_read(path))}
        out += [f'{rel}: no generated {n!r} section; restore its markers:\n'
                f'    {_BEGIN.format(name=n)}\n    {_END.format(name=n)}'
                for n in names if n not in present]
    return out


def stale(root: str, docs=DOCS) -> List[str]:
    """The documents under *root* whose generated sections are out of date."""
    out = []
    for rel in docs:
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            text = _read(path)
            if render(text, root) != text:
                out.append(rel)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true',
                    help='rewrite nothing; exit 1 if a document is stale')
    ap.add_argument('--root', default=ROOT, help='the tree to read and write (default: this one)')
    args = ap.parse_args(argv)
    absent = missing(args.root)
    for msg in absent:
        print(f'[missing] {msg}')
    if args.check:
        out = stale(args.root)
        for rel in out:
            print(f'[stale] {rel}: regenerate with python3 -m {__package__}.doc_sections')
        if not out and not absent:
            print(f'[ok] generated sections current in {", ".join(DOCS)}')
        return 1 if out or absent else 0
    for rel in DOCS:
        path = os.path.join(args.root, rel)
        if not os.path.isfile(path):
            continue
        text = _read(path)
        new = render(text, args.root)
        if new != text:
            _write(path, new)
            print(f'[ok] regenerated {rel}')
    return 1 if absent else 0


if __name__ == '__main__':
    sys.exit(main())
