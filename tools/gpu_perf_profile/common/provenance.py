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

"""What build a capture was taken of.

A single measurement does not need this. It describes a machine in a state,
and the state is in the document: the GPU, the clocks, the pass configs, the
workload's own configuration. Which source tree produced the binary is not
part of what was measured.

A *comparison* of two measurements needs nothing more than this. Its entire
claim is "these two differ by one change", and that claim rests on nothing
the numbers themselves contain. Two arms with no recorded provenance are two
numbers with a story attached, and the story is unfalsifiable -- which is
exactly the failure mode an A/B is supposed to protect against. So the
comparison document has a provenance table, and this is what fills it.

Recorded here, and why each
---------------------------
``git_commit`` and ``git_dirty`` say where the tree was. The dirty flag
matters more than the commit: a clean tree at a known commit can be
reproduced by anyone, and a dirty one cannot be reproduced by anybody
including the person who ran it, so a comparison between two dirty trees is
worth recording as such rather than presenting as a commit-to-commit result.

``build_flags`` because two builds of one commit are not the same binary if
one of them turned an option off, and the flags that matter here -- the NVTX
scope, the cell-count ceiling -- are exactly the ones a profiling run changes.

``binary_sha256`` and ``library_sha256`` because they are the only entries
that are evidence rather than testimony. Everything above describes what
someone intended to build; the hashes identify what actually ran. Two arms
whose hashes are equal did not measure two different builds, whatever the
commits say, and that is a mistake this table catches and no chart does.

The hashes are of the executable and of the shared libraries it names in its
own ``NEEDED`` list and resolves through its ``RUNPATH`` -- so a change
confined to one shared library still shows up even when the executable is
byte-identical, which is the common case for a change to a kernel.

Nothing here is measured off the hardware, which is why it is the one part of
the document that can be absent: a tree with no git, a binary that has been
stripped and moved. Every key is therefore always present and null when it
could not be established, so "we did not record it" reads differently from
"there was nothing to record".
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.common.provenance')

import hashlib
import os
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence

__all__ = ['collect', 'sha256', 'git_describe', 'linked_libraries', 'EMPTY']

#: Every key the table carries, all null. The shape a consumer can rely on.
EMPTY: Dict[str, Any] = {
    'git_commit': None,
    'git_dirty': None,
    'build_flags': None,
    'binary_sha256': None,
    'library_sha256': None,
    'binary_path': None,
}

#: Shared libraries resolved through the binary's own RUNPATH rather than from
#: the system. A change to the workload lands in one of these; a change to
#: libc does not, and hashing the whole closure would make every arm differ
#: for reasons no reader cares about.
_SYSTEM_PREFIXES = ('/lib', '/usr/lib', '/usr/local/cuda')


def sha256(path: str) -> Optional[str]:
    """Hex digest of a file, or None if it cannot be read."""
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _run(cmd: Sequence[str], cwd: Optional[str] = None) -> Optional[str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def git_describe(tree: str) -> Dict[str, Any]:
    """``{'git_commit': ..., 'git_dirty': ...}`` for a working tree.

    ``git_dirty`` counts only tracked files: an untracked capture directory
    or a build log is not a difference between two arms, and counting it
    would flag every profiling run as unreproducible.
    """
    commit = _run(['git', '-C', tree, 'rev-parse', 'HEAD'])
    if commit is None:
        return {'git_commit': None, 'git_dirty': None}
    status = _run(['git', '-C', tree, 'status', '--porcelain',
                   '--untracked-files=no'])
    return {'git_commit': commit,
            'git_dirty': None if status is None else bool(status.strip())}


def linked_libraries(binary: str) -> List[str]:
    """The workload's own shared libraries, resolved, sorted.

    Read from the binary rather than from the build directory, so a run that
    was pointed at a stale or unexpected library records the library it
    actually loaded.
    """
    out = _run(['ldd', binary])
    if not out:
        return []
    paths = []
    for line in out.splitlines():
        m = re.search(r'=>\s+(/\S+)', line)
        if not m:
            continue
        p = m.group(1)
        if not p.startswith(_SYSTEM_PREFIXES):
            paths.append(p)
    return sorted(set(paths))


def _cmake_flags(build_dir: Optional[str]) -> Optional[Dict[str, str]]:
    """The build options that distinguish two builds of one commit.

    Read from ``CMakeCache.txt`` rather than from the command line that was
    typed, because the cache is what the compiler saw. Only the entries this
    tool's runs actually vary are kept: a full cache is a thousand lines and
    burying six meaningful flags in it helps nobody.
    """
    if not build_dir:
        return None
    cache = os.path.join(build_dir, 'CMakeCache.txt')
    if not os.path.isfile(cache):
        return None
    wanted = ('CMAKE_BUILD_TYPE', 'CMAKE_CUDA_ARCHITECTURES',
              'ENABLE_CUPHY_PHY_SCOPE', 'ENABLE_64C', 'ENABLE_CUMAC',
              'CMAKE_CXX_FLAGS_RELEASE', 'CMAKE_CUDA_FLAGS_RELEASE')
    out: Dict[str, str] = {}
    try:
        with open(cache, errors='ignore') as fh:
            for line in fh:
                name, _sep, value = line.partition('=')
                key = name.split(':', 1)[0].strip()
                if key in wanted:
                    out[key] = value.strip()
    except OSError:
        return None
    return out or None


def collect(binary: Optional[str], tree: Optional[str] = None,
            build_dir: Optional[str] = None) -> Dict[str, Any]:
    """The provenance table for one arm.

    *binary* is the workload executable that was run, *tree* the source tree
    it was built from, *build_dir* the directory it was built in. Any of them
    may be None or wrong, and the corresponding entries come back null rather
    than raising: a capture that has already been taken should still produce
    a document.
    """
    out = dict(EMPTY)
    if tree:
        out.update(git_describe(tree))
    out['build_flags'] = _cmake_flags(build_dir)
    if binary and os.path.isfile(binary):
        out['binary_path'] = os.path.abspath(binary)
        out['binary_sha256'] = sha256(binary)
        libs = {os.path.basename(p): sha256(p)
                for p in linked_libraries(binary)}
        out['library_sha256'] = libs or None
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write a provenance sidecar for a build that was already captured.

    ``run_all`` records this at capture time. This entry point exists for the
    captures taken before it did: point it at the binary that ran and it
    produces the same table, which ``run_compare.py --arm-provenance`` reads.
    The table it produces is the same either way, but it is collected later,
    so it is evidence about the binary as it is now rather than as it was --
    fine for an immutable build directory, and not for one that was rebuilt
    in between.
    """
    import argparse
    import json
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument('binary', help='the workload executable that was run')
    ap.add_argument('--tree', default=None, help='source tree it was built from')
    ap.add_argument('--build-dir', default=None, help='its build directory')
    ap.add_argument('-o', '--out', default=None)
    args = ap.parse_args(argv)
    doc = collect(args.binary, args.tree, args.build_dir)
    text = json.dumps(doc, indent=1)
    if args.out:
        with open(args.out, 'w') as fh:
            fh.write(text + '\n')
        print(f'wrote {args.out}')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
