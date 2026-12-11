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

"""A workload's scaffolding kernels: launched by its harness, not by the workload.

Delays and timer spin-waits that pace the slots, timer and SM-id probes, empty
graph nodes, and the tensor conversions that load test vectors before the
first slot. None of it is the workload, and Nsight Compute replaying it costs
time and weighs it into every duration-weighted figure: a single 18-cell 7-2a
run launches the vector-loading ``convert_bits_to_bits_kernel`` over 700
times before any PHY kernel runs.

Which kernels those are depends on the workload, so each workload adapter
declares its own set (``WorkloadAdapter.infra_kernel_patterns``) and the
capture records it in the manifest. The capture filter, the analyzer and the
dashboards all read that one set, so what is not profiled and what is not
counted cannot drift apart. This module holds only the matching, plus
:data:`DEFAULT_INFRA_KERNELS`: the default workload's set, which is what a
manifest that records none was captured with.

A pattern is a regex matched, case-insensitively, at the start of the
kernel's *base name* -- what Nsight Compute's ``--kernel-name-base function``
matches ``-k`` against: no return type, namespace, template arguments or
parameters. So ``graphs_empty_kernel`` covers every ``graphs_empty_kernel_*``
variant, and ``<unnamed>::gpu_wait_until_kernel(unsigned long, ...)`` is
matched as ``gpu_wait_until_kernel``.

Where the default set is defined, in the SDK's PHY library:

* ``examples/common/util.cu``: ``delay_kernel_us``,
  ``delay_ns_wait_until``, ``sleep_kernel``, ``empty_kernel``,
  ``get_ptimer_kernel``, ``get_sm_id_kernel``;
* ``src/*/convert_tensor.cu``: the four ``convert_*`` kernels;
* ``src/*/empty_kernels.cu``: ``graphs_empty_kernel`` and variants.

``zero_memset_kernel`` is not in it: it clears channel buffers inside the
slot and is part of the workload.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence, Tuple

DEFAULT_INFRA_KERNELS: Tuple[str, ...] = (
    'delay_kernel_us',
    'delay_ns_wait_until',
    'sleep_kernel',
    'empty_kernel',
    'graphs_empty_kernel',
    'get_ptimer_kernel',
    'get_sm_id_kernel',
    'convert_kernel',
    'convert_bits_to_bits_kernel',
    'convert_from_bits_kernel',
    'convert_to_bits_kernel',
)

#: Matches nothing: the matcher for a workload that declares no scaffolding.
NO_INFRA_RX = re.compile(r'(?!)')


def base_name(name: Any) -> str:
    """*name*, demangled or not, reduced to its bare function name.

    ``void ns::<unnamed>::kern<128, (int)-1>(const T *, int)`` -> ``kern``.
    Parameters are cut at the first ``(`` outside template brackets, then a
    trailing template argument list, then everything up to the last ``::``
    and the last space (the return type).
    """
    s = str(name or '').strip()
    depth = 0
    for i, ch in enumerate(s):
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth = max(0, depth - 1)
        elif ch == '(' and depth == 0 and i > 0:
            s = s[:i]
            break
    s = s.rstrip()
    if s.endswith('>'):
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            if s[i] == '>':
                depth += 1
            elif s[i] == '<':
                depth -= 1
                if depth == 0:
                    s = s[:i]
                    break
    s = s.rsplit('::', 1)[-1]
    return s.split()[-1] if s.split() else ''


def compile_infra_rx(patterns: Optional[Sequence[str]]) -> 're.Pattern[str]':
    """The matcher for *patterns*; ``None`` means :data:`DEFAULT_INFRA_KERNELS`.

    An explicitly empty set is a workload that declares no scaffolding, and
    matches nothing.
    """
    pats = DEFAULT_INFRA_KERNELS if patterns is None else tuple(patterns)
    if not pats:
        return NO_INFRA_RX
    return re.compile('^(?:' + '|'.join(pats) + ')', re.IGNORECASE)


def is_infra_kernel(name: Any, rx: 're.Pattern[str]') -> bool:
    """True if *name* is one of the scaffolding kernels *rx* was compiled from."""
    return bool(rx.match(base_name(name)))


def ncu_kernel_filter(patterns: Optional[Sequence[str]]) -> Optional[str]:
    """Nsight Compute ``-k`` argument that profiles every kernel but *patterns*.

    ``None`` when there is nothing to exclude, so no ``-k`` is passed: the
    negative lookahead of an empty set would exclude every kernel.
    """
    pats = DEFAULT_INFRA_KERNELS if patterns is None else tuple(patterns)
    if not pats:
        return None
    return 'regex:^(?!' + '|'.join(pats) + ')'
