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

"""Where the packages live, and how to launch a module in one of them.

The tool is one package, ``gpu_perf_profile``, and its modules import each
other relatively (``from ..common import layers``). Commands are run as
modules::

    PYTHONPATH=.. python3 -m gpu_perf_profile.capture.run_all --experiment ...

or, after ``pip install -e .``, through the ``gpp-*`` commands. A module run
by path has no package, so its relative imports cannot resolve; every entry
point says so and names the command instead.

What absence means
------------------
Some package directories are missing from a customer tree, and this is the
file that has to be fine with that. Importing an absent module fails as a
plain ImportError at the point of use rather than at startup.

The sibling tools
-----------------
The dashboards take their table styles from ``tools/viz_common.py`` when it is
there, and the tests compare copied code against its originals in
``tools/batchProcessNcuCaptures``. Both live one level above this tool, so
their directories are appended to ``sys.path`` -- after everything else, so
they can never shadow a module. The package's ``__init__`` imports this file,
which makes that true however the package was entered.
"""

from __future__ import annotations

__all__ = ['ROOT', 'PACKAGE', 'PACKAGES', 'DIRS', 'SOURCE_TREE', 'script', 'find',
           'have', 'module', 'optional', 'command', 'shell_command', 'env',
           'runs_dir', 'cache_dir']

import importlib
import os
import shlex
import sys
from types import ModuleType
from typing import Dict, List, Mapping, Optional

#: The tool root: the directory holding this file.
ROOT: str = os.path.dirname(os.path.abspath(__file__))

#: The name the package was imported under.
PACKAGE: str = __name__.rpartition('.')[0] or 'gpu_perf_profile'

#: The package directories. ``layers.MODULE_HOMES`` gives every module exactly
#: one of them.
PACKAGES: List[str] = [
    'common',
    'measure',
    os.path.join('measure', 'viz'),
    'capture',
    os.path.join('capture', 'adapters'),
    'selftest',
]

#: Absolute paths of the packages that actually exist here. Shorter than
#: PACKAGES in a released tree, which is the point.
DIRS: List[str] = [os.path.join(ROOT, p) for p in PACKAGES
                   if os.path.isdir(os.path.join(ROOT, p))]

#: True in a source tree -- a checkout, or an editable install of one -- and
#: False in a copy installed from a wheel, whose directory may not be writable.
#: Only a source tree has pyproject.toml beside the modules: the wheel ships
#: the modules and their data files, not the build file.
SOURCE_TREE: bool = os.path.isfile(os.path.join(ROOT, 'pyproject.toml'))

_TOOLS = os.path.dirname(ROOT)
for _d in (_TOOLS, os.path.join(_TOOLS, 'batchProcessNcuCaptures')):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)


def have(package: str) -> bool:
    """Whether *package* (a name from PACKAGES) is present in this tree.

    For the handful of places that want to say "that part of the tool is not
    installed" in their own words rather than let an ImportError say it.

    Args:
        package: a relative package directory, such as ``'capture'``.

    Returns:
        True when that directory exists under ROOT.
    """
    return os.path.isdir(os.path.join(ROOT, package))


def script(module: str) -> str:
    """The path to *module*'s file.

    Raises when it is not in any package here, so a caller that needs the
    module fails loudly and by name. ``layers.PATH_INVOCATIONS`` declares every
    module that is launched rather than imported, and ``test_layering.py``
    resolves all of them.

    Args:
        module: a module's bare name, without package or ``.py``.

    Returns:
        The absolute path of the first ``<module>.py`` found in ROOT or DIRS.

    Raises:
        FileNotFoundError: no package here holds the module.
    """
    for d in [ROOT] + DIRS:
        p = os.path.join(d, f'{module}.py')
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f'{module}.py is not in any package of {ROOT} '
        f'(looked in: {", ".join(os.path.relpath(d, ROOT) for d in DIRS)})')


def find(module: str) -> Optional[str]:
    """:func:`script`, but None when absent. For genuinely optional callees.

    Args:
        module: a module's bare name, without package or ``.py``.

    Returns:
        The module's path, or None when no package here holds it.
    """
    try:
        return script(module)
    except FileNotFoundError:
        return None


def module(name: str) -> str:
    """*name*'s dotted module path, ``gpu_perf_profile.capture.run_all``.

    Args:
        name: a module's bare name, such as ``'run_all'``.

    Returns:
        The dotted path under PACKAGE.

    Raises:
        FileNotFoundError: no package here holds the module.
    """
    rel = os.path.relpath(script(name), ROOT)[:-3]
    return '.'.join([PACKAGE] + rel.split(os.sep))


def optional(name: str) -> Optional[ModuleType]:
    """Module *name*, imported, or None when it cannot be -- for the imports a
    released tree answers with "not here".

    By module name rather than by package, so a released module never spells
    out the package it is reaching for and not finding. ``test_layering``
    counts these calls as guarded imports.

    Args:
        name: a module's bare name.

    Returns:
        The imported module, or None when it is absent or fails to import.
    """
    try:
        return importlib.import_module(module(name))
    except (FileNotFoundError, ImportError):
        return None


def command(name: str) -> List[str]:
    """The argv that runs *name* as a module. Pair with :func:`env`.

    Some modules here are run as subprocesses rather than imported -- a
    profiler pass that must not share the parent's CUDA context, a sampler that
    outlives the step that started it.

    Args:
        name: a module's bare name.

    Returns:
        ``[sys.executable, '-m', <dotted module>]``.

    Raises:
        FileNotFoundError: no package here holds the module.
    """
    return [sys.executable, '-m', module(name)]


def shell_command(name: str, python: Optional[str] = None) -> str:
    """:func:`command` as one shell word list, carrying its own PYTHONPATH.

    For the call sites that hand a shell a string -- under ``nohup``, inside a
    ``( ... && ... )`` chain, as a profiler's workload -- where no environment
    can be passed alongside.

    Args:
        name: a module's bare name.
        python: interpreter to run it with; defaults to ``sys.executable``.

    Returns:
        A shell-quoted string, ``env PYTHONPATH=... <python> -m <module>``.

    Raises:
        FileNotFoundError: no package here holds the module.
    """
    argv = ['env', f"PYTHONPATH={env()['PYTHONPATH']}",
            python or sys.executable, '-m', module(name)]
    return ' '.join(shlex.quote(a) for a in argv)


def env(base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """*base* (default: this process's environment) with the package importable.

    Puts the directory holding the tool first on ``PYTHONPATH``, so a child
    started with :func:`command` finds this tree whatever its working directory.

    Args:
        base: the environment to start from; defaults to ``os.environ``.

    Returns:
        A new dict; *base* is not modified.
    """
    out = dict(os.environ if base is None else base)
    parts = [p for p in out.get('PYTHONPATH', '').split(os.pathsep) if p]
    if _TOOLS not in parts:
        parts.insert(0, _TOOLS)
    out['PYTHONPATH'] = os.pathsep.join(parts)
    return out


def runs_dir() -> str:
    """The default root for run directories.

    ``runs/`` in the tool directory in a source tree, where it always was and
    where the docs point; ``runs/`` in the working directory for an installed
    copy, which must not write into site-packages. ``--out-dir`` overrides
    either.

    Returns:
        An absolute path. It is not created here.
    """
    return os.path.join(ROOT if SOURCE_TREE else os.getcwd(), 'runs')


def cache_dir(name: str) -> str:
    """Where to keep build output the tool can regenerate, such as a compiled helper.

    Args:
        name: the directory's name, such as ``'.pcsampling_build'``.

    Returns:
        *name* in the tool directory in a source tree; otherwise *name*,
        without its leading dot, under ``$XDG_CACHE_HOME/<package>`` (default
        ``~/.cache/<package>``). It is not created here.
    """
    if SOURCE_TREE:
        return os.path.join(ROOT, name)
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, PACKAGE, name.lstrip('.'))
