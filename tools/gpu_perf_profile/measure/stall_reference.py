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

"""Warp stall-reason prose, read from the Nsight Compute on this host.

The seventeen ``smsp__*_warps_issue_stalled_*`` counters need a sentence each
before a reader can do anything with the breakdowns, and NVIDIA writes those
sentences: the Kernel Profiling Guide ships a "Warp Stall Reasons" table whose
entries give the definition *and* the mitigation for every reason.

This module reads that table at measure time and puts the result in the
document, rather than the tool carrying a copy. A copy was what it had, and a
copy is wrong twice over. It goes stale -- the text tracks the profiler, and a
constant in a chart module tracks whoever last edited the chart module -- and
it invites editing, which is how the copy came to say that ``lg_throttle`` was
a TEX-pipe stall, that ``misc`` was this tool's own bucketing, and that a high
``not_selected`` meant there was nothing to do. None of those were NVIDIA's
text. Reading it fresh makes the prose as reproducible as the numbers, and
pins it to the same toolchain that produced them: the text describes the
counters *this capture used*, which is exactly the version to quote.

Nothing here reads a capture. It reads the toolchain, the way
``device_info`` reads the device, and like ``device_info`` it reports where
each value came from so a reader can tell quoted text from ours.
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.measure.stall_reference')

import html
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

#: The reasons this tool plots, and so the ones worth carrying. The guide
#: documents more -- the ``*_not_issued`` variants, and reasons retired on
#: newer architectures -- and pulling those too would put text in the document
#: for counters no panel has.
REASONS: tuple = (
    'long_scoreboard', 'mio_throttle', 'lg_throttle', 'tex_throttle',
    'short_scoreboard', 'math_pipe_throttle', 'barrier', 'membar',
    'branch_resolving', 'wait', 'no_instruction', 'dispatch_stall',
    'drain', 'sleeping', 'misc', 'not_selected', 'selected',
)

#: The guide spells one of them as a plural. Kept as a map rather than a
#: suffix rule so that a second disagreement is a line here and not a
#: cleverer regex.
_GUIDE_ALIASES: Dict[str, str] = {'no_instruction': 'no_instructions'}

#: Each row of the guide's table: the counter in the first cell, the prose in
#: the second. Anchored on the counter name because the table has no id of its
#: own and its heading has been renamed at least once across releases.
_ROW = (r'smsp__pcsamp_warps_issue_stalled_(\w+)</span></code></p></td>'
        r'\s*<td><p>(.*?)</p></td>')

_QUERY = (r'"smsp__average_warps_issue_stalled_(\w+)_per_issue_active",'
          r'"[^"]*","[^"]*","([^"]*)"')


def _plain(fragment: str) -> str:
    """The text of an HTML fragment, with its markup and entities resolved."""
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', fragment))).strip()


def find_install(ncu: Optional[str] = None) -> Optional[Path]:
    """The Nsight Compute directory backing *ncu*, or the newest one found.

    Resolved from the binary rather than from a fixed path, so that a host
    with several toolkits installed describes the one it would actually
    profile with. ``ncu`` lives in ``<install>/ncu`` when it is the packaged
    launcher and in ``.../cuda/bin`` when the toolkit symlinks it, so the
    walk up looks for the directory holding ``docs`` rather than counting
    levels.
    """
    exe = ncu or shutil.which('ncu')
    if exe:
        here = Path(os.path.realpath(exe)).parent
        for cand in (here,) + tuple(here.parents)[:4]:
            if (cand / 'docs' / 'ProfilingGuide').is_dir():
                return cand
    found = sorted(Path('/opt/nvidia/nsight-compute').glob('*/docs/ProfilingGuide'))
    return found[-1].parent.parent if found else None


def from_guide(install: Path) -> Dict[str, str]:
    """The "Warp Stall Reasons" prose, per reason, from the shipped guide."""
    index = install / 'docs' / 'ProfilingGuide' / 'index.html'
    if not index.is_file():
        return {}
    text = index.read_text(encoding='utf-8', errors='replace')
    rows: Dict[str, str] = {}
    for m in re.finditer(_ROW, text, re.S):
        rows.setdefault(m.group(1), _plain(m.group(2)))
    out = {}
    for r in REASONS:
        got = rows.get(r) or rows.get(_GUIDE_ALIASES.get(r, ''))
        if got:
            out[r] = got
    return out


def from_query_metrics(ncu: Optional[str] = None) -> Dict[str, str]:
    """The one-line metric descriptions ``ncu --query-metrics`` prints.

    The fallback for a toolkit installed without its documentation. These are
    definitions only -- no mitigation -- so a document built from them says
    less than one built from the guide, and records which it got.
    """
    exe = ncu or shutil.which('ncu')
    if not exe:
        return {}
    try:
        res = subprocess.run([exe, '--query-metrics', '--csv'],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = {}
    for line in res.stdout.splitlines():
        m = re.match(_QUERY, line)
        if m and m.group(1) in REASONS:
            rows[m.group(1)] = m.group(2).strip()
    return rows


def version(install: Optional[Path], ncu: Optional[str] = None) -> Dict[str, str]:
    """What to call the toolchain the text came from."""
    out: Dict[str, str] = {}
    if install is not None:
        out['install'] = str(install)
        # The install directory is named for the Nsight Compute release; the
        # docs carry the CUDA version, which is the number most people have
        # in mind when they say which toolkit they are on. Both, since
        # neither alone identifies the text.
        out['nsight_compute'] = install.name
        vfile = install / 'docs' / 'VERSION'
        if vfile.is_file():
            out['cuda'] = vfile.read_text(encoding='utf-8', errors='replace').strip()
    exe = ncu or shutil.which('ncu')
    if exe:
        out['ncu'] = exe
    return out


def extract(ncu: Optional[str] = None) -> Dict[str, Any]:
    """The stall-reason reference for the document, as measured on this host.

    Always returns a block, never raises and never falls back to a copy of
    the text kept here -- there is none to fall back to, which is the point.
    A host that cannot be asked produces ``available: False`` and a stated
    reason, and the panel that would have drawn the table says so instead.
    That is a worse dashboard than one built where NCU is installed, and it
    is the honest version of it: the alternative is a release quoting a
    profiler it never found, at a version it is guessing.
    """
    install = find_install(ncu)
    reasons = from_guide(install) if install else {}
    origin = 'kernel_profiling_guide'
    if len(reasons) < len(REASONS):
        fallback = from_query_metrics(ncu)
        if fallback and len(fallback) > len(reasons):
            reasons, origin = fallback, 'ncu_query_metrics'
    block: Dict[str, Any] = {
        'available': bool(reasons),
        'source': origin if reasons else None,
        'reasons': reasons,
        **version(install, ncu),
    }
    if not reasons:
        block['note'] = ('no Nsight Compute installation was found on the '
                         'host that ran this analysis, so the warp stall-'
                         'reason text could not be read from it')
    elif len(reasons) < len(REASONS):
        block['note'] = ('%d of %d reasons were documented by this toolkit'
                         % (len(reasons), len(REASONS)))
    return block


#: How to say where the text came from, in a sentence a panel can print.
_SOURCE_NAMES = {
    'kernel_profiling_guide': 'Kernel Profiling Guide — “Warp Stall Reasons”',
    'ncu_query_metrics': 'ncu --query-metrics',
}


def describe(block: Optional[Dict[str, Any]]) -> str:
    """One line naming the toolchain a stall-reference block was read from."""
    if not block or not block.get('available'):
        return ''
    bits: List[str] = ['NVIDIA Nsight Compute']
    if block.get('nsight_compute'):
        bits.append(str(block['nsight_compute']))
    if block.get('cuda'):
        bits.append('(CUDA %s)' % block['cuda'])
    name = _SOURCE_NAMES.get(str(block.get('source')), str(block.get('source')))
    return '%s, %s' % (' '.join(bits), name)


if __name__ == '__main__':
    import json
    import sys
    json.dump(extract(), sys.stdout, indent=1)
    sys.stdout.write('\n')
