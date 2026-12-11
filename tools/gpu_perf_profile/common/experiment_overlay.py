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

"""An experiment, varied by a small file rather than by a copy of it.

A comparison needs two or more arms that differ by one thing: the build (an
MR, or a stack of them), the platform, or the workload. Until now each arm
was a full copy of an experiment JSON, and ``experiment.mr5657.before.json``
and ``...after.json`` show what that costs -- 150 lines each, differing in
five, with nothing but a comment to say which five. A reviewer has to diff
them to find out what the arms were, and a later edit to the base experiment
reaches neither copy.

An overlay is the five lines. It is a JSON object deep-merged over the base
experiment: objects merge key by key, and anything else -- a string, a
number, a list -- replaces the base value outright. Lists replace rather than
concatenate because the lists an experiment holds (cells, passes, metric
names) are sets of choices, and appending to one is never what an overlay
for "a different build" means. ``null`` deletes the key.

``--set a.b.c=VALUE`` is the same thing for one field on the command line.
VALUE is parsed as JSON when it parses, and taken as a string otherwise, so
``--set cells=[19]`` is a list and ``--set build.build_dir=/x`` is a path.

**Each arm needs its own label.** The label names the run directory, the
latency-sweep cache and every output file, so two arms sharing one would
resume into each other's runs. An overlay that sets ``label`` uses it; one
that does not has ``label_suffix`` (or else the overlay file's stem) appended
to the label the experiment would otherwise get -- pinned, or derived by the
workload adapter (see :func:`finish_label`). ``--set`` alone never renames an experiment implicitly --
there is no name to derive from it -- so it must be paired with an overlay or
an explicit ``--set label=...``.

The merged experiment is what the run actually used, so ``run_all`` writes it
into the run directory as ``experiment_<label>.json``. That snapshot is how a
comparison later tells what differed between arms without trusting the
current state of files that may since have been edited.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Iterable, List, Sequence, Tuple

__all__ = ['merge', 'parse_set', 'apply', 'finish_label', 'load', 'snapshot_name']


def merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """*over* deep-merged onto a copy of *base*. See the module docstring."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_set(spec: str) -> Tuple[List[str], Any]:
    """``a.b.c=VALUE`` as (path, value)."""
    key, sep, raw = spec.partition('=')
    if not sep or not key.strip():
        raise ValueError(f'--set wants KEY=VALUE, got {spec!r}')
    try:
        val = json.loads(raw)
    except ValueError:
        val = raw
    return [p for p in key.strip().split('.') if p], val


def _nest(path: Sequence[str], val: Any) -> Dict[str, Any]:
    out: Any = val
    for p in reversed(path):
        out = {p: out}
    return out


def apply(base: Dict[str, Any], overlays: Iterable[Tuple[str, Dict[str, Any]]] = (),
          sets: Iterable[str] = ()) -> Dict[str, Any]:
    """*base* with each ``(name, overlay)`` then each ``--set`` applied.

    The result's ``label`` is unique to the variation; see the module
    docstring. Raises ValueError for a ``--set``-only variation with no label.
    """
    overlays, sets = list(overlays), list(sets)
    exp = copy.deepcopy(base)
    base_label = base.get('label')
    suffixes: List[str] = []
    labelled = False
    for name, over in overlays:
        over = dict(over)
        suffix = over.pop('label_suffix', None)
        over.pop('_comment', None)
        if 'label' in over:
            labelled = True
        else:
            suffixes.append(str(suffix or name))
        exp = merge(exp, over)
    for spec in sets:
        path, val = parse_set(spec)
        labelled = labelled or path == ['label']
        exp = merge(exp, _nest(path, val))
    exp.pop('label_suffix', None)
    if not labelled and suffixes:
        exp['label_suffix'] = '__'.join(suffixes)
    elif not labelled and sets:
        raise ValueError('--set changes the experiment but not its label, so the '
                         'run would share run directories with the base; add '
                         '--set label=NAME or use an overlay file')
    if overlays or sets:
        exp['overlay'] = {
            'base_label': base_label,
            'overlays': [n for n, _o in overlays],
            'sets': sets,
        }
    return exp


def finish_label(exp: Dict[str, Any]) -> Dict[str, Any]:
    """Append the overlay's ``label_suffix`` to *exp*'s label, in place.

    Separate from :func:`apply` because most experiments do not pin a label:
    the workload adapter derives one after normalisation, from the patterns
    and cells actually selected. The suffix has to go on the end of *that*,
    so the loader calls this once the label exists.
    """
    suffix = exp.pop('label_suffix', None)
    if suffix:
        if isinstance(exp.get('overlay'), dict):
            exp['overlay']['base_label'] = exp.get('label')
        exp['label'] = f"{exp.get('label')}__{suffix}"
    return exp


def load(path: str, overlays: Sequence[str] = (), sets: Sequence[str] = ()) -> Dict[str, Any]:
    """The experiment at *path* with the overlay files and ``--set`` edits applied."""
    with open(path) as fh:
        base = json.load(fh)
    loaded = []
    for p in overlays:
        with open(p) as fh:
            loaded.append((_stem(p), json.load(fh)))
    return apply(base, loaded, sets)


def _stem(path: str) -> str:
    name = os.path.basename(path)
    if name.endswith('.json'):
        name = name[:-len('.json')]
    return name.replace('overlay.', '').replace('.overlay', '')


def snapshot_name(label: str) -> str:
    """The file ``run_all`` writes the merged experiment to, in the run dir."""
    return f'experiment_{label}.json'
