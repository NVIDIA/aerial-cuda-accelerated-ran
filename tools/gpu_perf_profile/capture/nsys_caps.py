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

"""What the installed Nsight Systems can actually collect, and for which part.

Two of the pass configs' DRAM rows are not DRAM counters. On the Grace-
Blackwell parts there is no DRAM attached to the GPU die and no ``dram__``
counter to read, so those configs meter the chip-to-chip link instead
(``ctc__{rx,tx}_bytes_data_user``) and call the result DRAM by proxy. That
substitution has two preconditions, and until this module neither was
checked at the point it mattered:

*Version.* The ``ctc__`` counters need nsys 2026.7 or newer. An older nsys
does not reject them -- it accepts the config, runs the capture, and returns
nothing for those rows. Every downstream layer then sees a clean run that
simply has no DRAM data, and the reason is four levels away from where the
symptom shows up. :func:`supports_ctc` is the check, and :func:`without_ctc`
is what to do about it: drop those two metrics from the config so the capture
asks only for counters it can get, and record that it happened, rather than
collect silence and let the reader guess.

*Part.* A ``ctc__`` counter is meaningless on a board whose GPU has its own
GDDR -- there is no chip-to-chip link in the path. Configs already declare
the chips they are written for, so :func:`config_chips` makes that declaration
checkable against the GPU in the machine instead of leaving it as a comment.

Dropping the two rows is not the same as losing the memory axis. The same
configs carry ``lts__t_sectors_lookup_miss_realtime``, which the analyzer
reports as ``dram_l2miss`` -- an independent estimate of the same traffic with
different blind spots. It is what remains, and it is measured rather than
inferred.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


__all__ = ['CTC_PREFIX', 'CTC_MIN_NSYS', 'version', 'version_str',
           'supports_ctc', 'config_chips', 'ctc_metric_ids', 'without_ctc']

#: Counter family that meters the chip-to-chip link.
CTC_PREFIX = 'ctc__'

#: First nsys that collects it. Below this the counters are accepted and
#: return nothing; see the banner in nsys_config/gb20y/gb20y-pass1-core.config
#: for the probe that established it.
CTC_MIN_NSYS: Tuple[int, int] = (2026, 7)


def version(nsys_bin: str = 'nsys') -> Optional[Tuple[int, ...]]:
    """The version of *nsys_bin* as a numeric tuple, or None if unreadable.

    ``nsys --version`` prints one line ending in a build string that is not
    dotted-numeric ("2026.3.1.157-263138048394v0"), so only the leading
    numeric components are taken.

    Args:
        nsys_bin: the nsys executable, a name on PATH or a path.

    Returns:
        ``(major, minor)`` or ``(major, minor, patch)``, for example
        ``(2026, 3, 1)``; None when nsys cannot be run or prints no version.
    """
    try:
        out = subprocess.run([nsys_bin, '--version'], capture_output=True,
                             text=True, timeout=30)
    except Exception:
        return None
    m = re.search(r'(\d+)\.(\d+)(?:\.(\d+))?', out.stdout or out.stderr or '')
    if not m:
        return None
    return tuple(int(g) for g in m.groups() if g is not None)


def version_str(v: Optional[Tuple[int, ...]]) -> str:
    """*v* as it would be written, or a word saying it could not be read.

    Args:
        v: a version tuple from :func:`version`, or None.

    Returns:
        The dotted version, or ``'unknown'`` when *v* is None or empty.

    Examples:
        >>> version_str((2026, 3, 1))
        '2026.3.1'
        >>> version_str(None)
        'unknown'
    """
    return '.'.join(str(n) for n in v) if v else 'unknown'


def supports_ctc(v: Optional[Tuple[int, ...]]) -> bool:
    """Whether an nsys of version *v* collects the ``ctc__`` counters.

    An unreadable version is treated as supporting them. The alternative is
    to silently drop a working signal because ``--version`` did not parse,
    which trades a loud failure for a quiet one in the wrong direction.

    Args:
        v: a version tuple from :func:`version`, or None.

    Returns:
        True when *v* is None or its (major, minor) is at least CTC_MIN_NSYS.

    Examples:
        >>> supports_ctc((2026, 7, 0))
        True
        >>> supports_ctc((2026, 3, 1))
        False
        >>> supports_ctc(None)
        True
    """
    return True if v is None else tuple(v[:2]) >= CTC_MIN_NSYS


def _metric_set(path: Any) -> Dict[str, Any]:
    """The single metricSet in an nsys GPU-metrics config, or an empty one."""
    try:
        import yaml
        doc = yaml.safe_load(Path(path).read_text())
        sets = (doc or {}).get('metricSets') or []
        return sets[0] if sets else {}
    except Exception:
        return {}


def config_chips(path: Any) -> List[str]:
    """The chip names *path* declares itself written for.

    Args:
        path: an nsys GPU-metrics config (YAML) file.

    Returns:
        The ``chips`` list of its first metricSet, as strings. Empty when the
        file is missing, unparsable, or declares none; nothing is raised.
    """
    return [str(c) for c in (_metric_set(path).get('chips') or [])]


def ctc_metric_ids(path: Any) -> List[str]:
    """The ``ctc__`` counter ids *path* asks for. Empty for most configs.

    Args:
        path: an nsys GPU-metrics config (YAML) file.

    Returns:
        The metric ids in its first metricSet that start with CTC_PREFIX.
        Empty when there are none or the file cannot be read.
    """
    return [str(m.get('id')) for m in (_metric_set(path).get('metrics') or [])
            if str(m.get('id') or '').startswith(CTC_PREFIX)]


def without_ctc(src: Any, dest: Any) -> Path:
    """Write *src* to *dest* with the ``ctc__`` metrics removed.

    A YAML round-trip, so the comment banner in the original is not carried
    over -- *dest* is a derived file for one run, and a banner describing
    counters that are no longer in it would be worse than none. A note saying
    where it came from is prepended in its place.

    Args:
        src: the nsys GPU-metrics config to copy.
        dest: where to write the copy; parent directories are created.

    Returns:
        *dest*, as a Path.

    Raises:
        ImportError: PyYAML is not installed.
        OSError: *src* cannot be read or *dest* cannot be written.
        yaml.YAMLError: *src* is not valid YAML.
    """
    import yaml
    doc = yaml.safe_load(Path(src).read_text())
    for ms in doc.get('metricSets') or []:
        ms['metrics'] = [m for m in (ms.get('metrics') or [])
                         if not str(m.get('id') or '').startswith(CTC_PREFIX)]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        f'# Derived from {Path(src).resolve()} by removing the {CTC_PREFIX}* metrics,\n'
        f'# which need nsys >= {".".join(str(n) for n in CTC_MIN_NSYS)} and collect\n'
        '# nothing without saying so on older builds. Memory traffic for this run\n'
        '# comes from L2 lookup-miss sectors instead.\n'
        + yaml.safe_dump(doc, sort_keys=False))
    return dest
