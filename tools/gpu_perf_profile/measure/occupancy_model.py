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

"""How much of an SM one launch can occupy, and what stops it occupying more.

The timeline's SM *breadth* -- a launch's CTA count over the SM count, capped
at one -- answers "how many SMs did this kernel reach". That turns out to be
the easy half. On a real 5G downlink trace almost every kernel reaches every
SM and still leaves the machine nearly idle, because reaching an SM and
filling it are different things: a channel-estimation kernel there supplies
about three CTAs per SM where twenty-four would fit.

So breadth alone cannot distinguish the two findings a reader needs to tell
apart, and they have opposite fixes:

**Supply-limited.** The grid is small. The SMs each take one or two CTAs and
sit mostly empty, and no amount of register tuning changes that -- the work
has to be decomposed differently, or batched across cells.

**Occupancy-limited.** The grid is large but each CTA is expensive in
registers or shared memory, so few fit per SM. Here register pressure or a
shared-memory budget is exactly the thing to attack.

Which one a kernel is, is arithmetic on numbers the capture already carries:
``registersPerThread``, ``staticSharedMemory``, ``dynamicSharedMemory`` and
the block shape sit in the same ``CUPTI_ACTIVITY_KIND_KERNEL`` row as the
grid dimensions, and the per-SM budgets they compete for
(``maxRegistersPerSm``, ``maxShmemPerSm``, ``maxWarpsPerSm``,
``maxBlocksPerSm``) sit in ``TARGET_INFO_GPU``. Nothing here needs a
profiling pass, an extra replay, or a table of architecture constants -- the
last of which is the point of querying rather than tabulating, because a
table of register-file sizes by compute capability is a table that is wrong
about the next part.

What this is not
----------------
This is the **theoretical** ceiling -- the classic occupancy calculation, run
per launch. It is not achieved occupancy, which is measured, and which the
report already carries as ``sm_warp_slot_pct`` from GPU_METRICS. The two
answer different questions and the gap between them is itself informative:
theory says what the launch configuration permits, measurement says what the
run got, and a large shortfall is a tail effect or a dependency stall rather
than a launch-shape problem. Both are reported; neither is subtracted from
the other and called a ruling.

Two further limits are stated rather than modelled. Register allocation is
granular -- the hardware rounds a CTA's register demand up to an allocation
unit that varies by architecture -- so the register-limited CTA count here is
an upper bound that the driver may not achieve. And a kernel whose CTAs do
not all start together sees a *wave* structure this does not attempt to
schedule. The wave count is reported as a plain ratio for that reason.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

__all__ = ['DeviceLimits', 'limits_from_config', 'occupancy']

#: The reasons a launch cannot put more CTAs on one SM, in the order they are
#: reported when two of them bind at once. Warp slots before the memories
#: because a warp-slot bind is a property of the block shape and is fixed by
#: changing it; a register or shared-memory bind is a property of the code.
_LIMITERS = ('warps', 'regs', 'shmem', 'blocks')


class DeviceLimits:
    """The per-SM budgets a CTA competes for, as the capture reported them.

    A missing budget is None and disables the term it governs rather than
    substituting a plausible one: a shared-memory ceiling guessed from the
    architecture would silently become the reported limiter on exactly the
    kernels whose shared-memory use is interesting.
    """

    __slots__ = ('sm_count', 'regs_per_sm', 'shmem_per_sm', 'warps_per_sm',
                 'blocks_per_sm', 'threads_per_warp')

    def __init__(self, sm_count=None, regs_per_sm=None, shmem_per_sm=None,
                 warps_per_sm=None, blocks_per_sm=None, threads_per_warp=32):
        self.sm_count = _int(sm_count)
        self.regs_per_sm = _int(regs_per_sm)
        self.shmem_per_sm = _int(shmem_per_sm)
        self.warps_per_sm = _int(warps_per_sm)
        self.blocks_per_sm = _int(blocks_per_sm)
        self.threads_per_warp = _int(threads_per_warp) or 32

    @property
    def usable(self) -> bool:
        """Is there enough here to bound CTAs per SM at all?

        Warp slots alone are enough for a floor, because every block costs
        warp slots whatever else it costs. Without them the whole calculation
        is unbounded and this returns nothing rather than a large number.
        """
        return bool(self.warps_per_sm)

    def to_dict(self) -> Dict[str, Any]:
        return {s: getattr(self, s) for s in self.__slots__}


def _int(v: Any) -> Optional[int]:
    try:
        i = int(v)
    except (TypeError, ValueError):
        return None
    return i if i > 0 else None


def limits_from_config(cfg: Any) -> DeviceLimits:
    """The device limits an analyzer config carries, however it got them."""
    get = (cfg.get if isinstance(cfg, dict)
           else lambda k, d=None: getattr(cfg, k, d))
    return DeviceLimits(
        sm_count=get('sm_count'),
        regs_per_sm=get('max_registers_per_sm'),
        shmem_per_sm=get('max_shmem_per_sm'),
        warps_per_sm=get('max_warps_per_sm'),
        blocks_per_sm=get('max_blocks_per_sm'),
        threads_per_warp=get('threads_per_warp') or 32,
    )


def occupancy(ctas: Any, threads_per_cta: Any, regs_per_thread: Any,
              shmem_bytes: Any, lim: DeviceLimits) -> Optional[Dict[str, Any]]:
    """What one launch of this shape can occupy, and what holds it back.

    Returns None when the capture did not record enough to say -- no launch
    geometry, or a device whose per-SM budgets the export omitted. Returning
    nothing is the point: a default here would be indistinguishable from a
    measurement in every consumer downstream.

    Args:
        ctas: grid size, total CTAs in the launch.
        threads_per_cta: block size.
        regs_per_thread: registers per thread; None or 0 when not recorded,
            and then the register budget is left out.
        shmem_bytes: shared memory per CTA, static plus dynamic; None or 0
            leaves the shared-memory budget out.
        lim: the device's per-SM budgets.

    Returns:
        None, or a dict with ``warps_per_cta`` and these fields:

        ``cta_per_sm``
            CTAs of this shape that fit on one SM at once, the minimum over every
            budget that is known.
        ``limiter``
            Which budget that minimum came from. ``'warps'`` means the block
            shape is doing it -- fixed by reshaping the launch. ``'regs'`` or
            ``'shmem'`` mean the code is, and are the ones worth a compiler flag
            or an algorithm change.
        ``occupancy``
            Warps resident over warp slots, at that CTA count. The classic
            theoretical occupancy.
        ``cta_per_sm_supplied``
            CTAs the grid actually provides per SM, which is the *other* way to
            leave an SM empty and the one breadth cannot see.
        ``fill``
            Supplied over capacity, capped at one. **This is the number worth
            reading first.** Low fill with a high ``cta_per_sm`` ceiling is a
            grid too small for the machine; fill at one with a low ceiling is a
            CTA too expensive for the SM.
        ``waves``
            Supplied over capacity uncapped -- how many times the SMs have to be
            refilled to retire the grid. Below one the launch does not fill the
            machine even once; a fractional part just above an integer is the
            classic tail, where the last wave runs nearly empty.
    """
    n_ctas = _int(ctas)
    thr = _int(threads_per_cta)
    if not n_ctas or not thr or not lim.usable:
        return None
    warps_per_cta = max(1, math.ceil(thr / lim.threads_per_warp))

    caps: Dict[str, int] = {'warps': lim.warps_per_sm // warps_per_cta}
    if lim.blocks_per_sm:
        caps['blocks'] = lim.blocks_per_sm
    regs = _int(regs_per_thread)
    if regs and lim.regs_per_sm:
        caps['regs'] = lim.regs_per_sm // (regs * thr)
    smem = _int(shmem_bytes)
    if smem and lim.shmem_per_sm:
        caps['shmem'] = lim.shmem_per_sm // smem

    cta_per_sm = max(0, min(caps.values()))
    if cta_per_sm <= 0:
        # A CTA that does not fit on an SM at all. Real -- an over-budget
        # shared-memory request fails the launch -- so it is reported as the
        # zero it is rather than clamped up to one.
        limiter = min(caps, key=lambda k: caps[k])
        return {'cta_per_sm': 0, 'limiter': limiter, 'occupancy': 0.0,
                'cta_per_sm_supplied': None, 'fill': 0.0, 'waves': None,
                'warps_per_cta': warps_per_cta}
    # Ties broken by _LIMITERS order rather than by dict order, so the same
    # launch shape names the same limiter on every run.
    limiter = min((k for k in caps if caps[k] == cta_per_sm),
                  key=lambda k: _LIMITERS.index(k) if k in _LIMITERS else 9)

    out: Dict[str, Any] = {
        'cta_per_sm': cta_per_sm,
        'limiter': limiter,
        'occupancy': min(1.0, cta_per_sm * warps_per_cta / lim.warps_per_sm),
        'warps_per_cta': warps_per_cta,
        'cta_per_sm_supplied': None,
        'fill': None,
        'waves': None,
    }
    if lim.sm_count:
        supplied = n_ctas / lim.sm_count
        out['cta_per_sm_supplied'] = supplied
        out['fill'] = min(1.0, supplied / cta_per_sm)
        out['waves'] = supplied / cta_per_sm
    return out
