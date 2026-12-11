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

"""Device-memory allocation as a capacity axis.

Pure measurement layer: allocated bytes, a device total, and the ratio of the
two. No budget policy, and nothing concluded.

Why this source and not nsys allocation events
----------------------------------------------
The obvious way to measure device memory is to replay nsys ``cudaMalloc`` /
``cudaFree`` events in time order and take the peak instantaneous outstanding
allocation. That gives one whole-process number, and it cannot tell the
library's working buffers apart from the harness's test-vector staging buffers:
an allocation event carries an address, a size and a memory kind, and nothing
about who asked for it. Attributing it would need call-stack capture
(``--cudabacktrace``), which is expensive and still awkward to map onto channel
pipelines. The captures this tool takes today do not even contain the events,
because they run ``--trace cuda`` without ``--cuda-memory-usage``.

The workload sweep instead reports the library's own per-channel accounting under
``memoryUseMB``, which is both cheaper and better attributed: it is what the workload
believes each channel pipeline holds, so harness-owned memory never enters it.
That is the number this module reads. The trade-off is that it is a reported
figure rather than an independently observed one, and it is a steady-state
figure rather than a peak -- see :func:`allocation_detail` for what that means.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = ['TOTAL_KEYS', 'allocation_detail']

# Roll-up keys the sweep emits alongside the per-channel entries. Kept separate
# so they are never mistaken for a channel.
TOTAL_KEYS = ('total', 'totalNoBFW', 'totalUlNoBFW', 'totalDlNoBFW')

_UL_CHANNELS = ('PUSCH', 'PUCCH', 'PRACH', 'SRS', 'ULBFW', 'BFW')


def allocation_detail(payload: Dict[str, Any],
                      device_total_bytes: Optional[int] = None
                      ) -> Dict[str, Any]:
    """Per-channel device allocation at one load point.

    ``payload`` is the sweep JSON's per-load-point dict; the allocation figures
    live under its ``memoryUseMB`` key. Returns per-channel megabytes, the
    sweep's own roll-ups, and -- when a device total is known -- the fraction of
    the device the workload holds.

    ``basis`` records that this is the library's reported steady-state
    allocation, not an observed peak. A transient spike during setup, or memory
    held by the harness or the CUDA context itself, is outside it, so
    ``fraction_used`` is a lower bound on real device occupancy.
    """
    mem = payload.get('memoryUseMB')
    if not isinstance(mem, dict) or not mem:
        return {}
    channels: Dict[str, float] = {}
    totals: Dict[str, float] = {}
    for k, v in mem.items():
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        if k in TOTAL_KEYS:
            totals[k] = val
        else:
            channels[k] = val
    if not channels and not totals:
        return {}
    total_mb = totals.get('total')
    if total_mb is None:
        total_mb = sum(channels.values()) if channels else None
        derived_total = True
    else:
        derived_total = False
    out: Dict[str, Any] = {
        'available': True,
        'basis': 'workload_reported_steady_state',
        'unit': 'MB',
        'channels': dict(sorted(channels.items())),
        'totals': totals,
        'total_mb': total_mb,
        'total_is_derived': derived_total,
        'top_channel': None,
        'top_channel_mb': None,
        'device_total_mb': None,
        'fraction_used': None,
    }
    nonzero = {k: v for k, v in channels.items() if v > 0}
    if nonzero:
        top = max(nonzero, key=nonzero.get)
        out['top_channel'] = top
        out['top_channel_mb'] = nonzero[top]
        out['channel_share'] = {k: (v / total_mb) for k, v in sorted(nonzero.items())} if total_mb else None
    if device_total_bytes:
        dev_mb = float(device_total_bytes) / 1e6
        out['device_total_mb'] = dev_mb
        if total_mb is not None and dev_mb > 0:
            out['fraction_used'] = float(total_mb) / dev_mb
    return out


def scaling(details: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Fit allocated MB against load to get a fixed cost and a per-cell slope.

    A straight least-squares line, reported with its residual so a caller can
    see whether the linear reading is justified rather than taking it on faith.
    Two or fewer usable points yield ``None`` -- a slope through two points has
    no residual and would look artificially perfect.
    """
    pts = sorted((c, d.get('total_mb')) for c, d in details.items()
                 if d.get('total_mb') is not None)
    if len(pts) < 3:
        return {'points': len(pts), 'fixed_mb': None, 'per_cell_mb': None,
                'r_squared': None}
    import numpy as np
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        'points': len(pts),
        'fixed_mb': float(intercept),
        'per_cell_mb': float(slope),
        'r_squared': (1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
    }
