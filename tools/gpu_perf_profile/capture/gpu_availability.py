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

"""Is the GPU free to be measured? Checked before anything is run on it.

A capture or a microbenchmark taken while another job holds the GPU measures
that job as much as its own workload: the timeline stretches, the counters mix
two tenants, and a benchmark that needs its kernels co-resident can wait
forever. Shared lab machines make this the ordinary case rather than the rare
one, so the check runs up front, locally or on a remote host over ssh.

Three readings, from ``nvidia-smi``:

* **reachable** -- the host answers and the driver responds.
* **compute processes** -- anything holding a CUDA context on the device. Any
  process not started by this run is a tenant, and its kernels are in the
  measurement.
* **utilization** -- sampled a few times. Busy with no process listed is
  reported rather than trusted: some parts (GB10) keep reporting the last
  kernel's utilization after its context is gone, and containers in another
  PID namespace can hide their processes from this one. Power and SM clock are
  sampled with it so the reader can tell the two apart; a GPU at idle power
  with a busy utilization reading is not running anything heavy.

Statuses: ``available``, ``busy`` (another process holds the device),
``suspect`` (busy reading, no process visible), ``unreachable``.

Usage:
    python3 -m gpu_perf_profile.capture.gpu_availability [-d 0] [--host user@host] [--samples 3]
Exit status: 0 available, 1 busy or suspect, 2 unreachable.
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.gpu_availability')

import argparse
import json
import shlex
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

__all__ = ['probe', 'AVAILABLE', 'BUSY', 'SUSPECT', 'UNREACHABLE']

AVAILABLE, BUSY, SUSPECT, UNREACHABLE = 'available', 'busy', 'suspect', 'unreachable'

#: Utilization at or above which an unexplained reading is reported.
BUSY_UTIL_PCT = 10.0


def _run(cmd: str, ssh: Optional[Sequence[str]], timeout: float) -> subprocess.CompletedProcess:
    argv = list(ssh) + [cmd] if ssh else ['bash', '-c', cmd]
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def _num(s: str) -> Optional[float]:
    try:
        return float(s.strip().split()[0])
    except (ValueError, IndexError):
        return None


def _span(xs: Sequence[float]) -> str:
    lo, hi = f'{min(xs):.0f}', f'{max(xs):.0f}'
    return lo if lo == hi else f'{lo}-{hi}'


def probe(device: int = 0, *, ssh: Optional[Sequence[str]] = None,
          samples: int = 3, interval_s: float = 1.0, timeout_s: float = 30.0,
          ignore_pids: Sequence[int] = ()) -> Dict[str, Any]:
    """Read the device's tenants and load.

    Args:
        device: nvidia-smi index of the GPU to probe.
        ssh: argv prefix that runs a command on a remote host (for example
            ``['ssh', 'host']``); None probes this host. Only its last element
            is recorded, since earlier ones can carry credentials.
        samples: utilization readings to take, *interval_s* apart.
        interval_s: seconds between readings.
        timeout_s: bound on each nvidia-smi call.
        ignore_pids: compute processes not to count as tenants, such as the
            caller's own.

    Returns:
        A dict with ``device``, ``host``, ``status`` (one of AVAILABLE, BUSY,
        SUSPECT, UNREACHABLE), ``reasons`` (list of str), ``processes``,
        ``samples``, ``util_pct_min`` / ``util_pct_max`` and, when read,
        ``gpu_name``. Failures are reported in ``status`` and ``reasons``
        rather than raised.
    """
    # Only the host: the ssh prefix can carry credentials.
    out: Dict[str, Any] = {'device': device, 'host': ssh[-1] if ssh else 'local',
                           'status': UNREACHABLE, 'reasons': [], 'processes': [],
                           'samples': []}
    q = (f'nvidia-smi -i {int(device)} --query-gpu=name,utilization.gpu,clocks.sm,power.draw '
         '--format=csv,noheader,nounits')
    try:
        first = _run(q, ssh, timeout_s)
    except (subprocess.TimeoutExpired, OSError) as e:
        out['reasons'].append(f'no answer: {e}')
        return out
    if first.returncode != 0 or not first.stdout.strip():
        out['reasons'].append((first.stderr or first.stdout or 'nvidia-smi failed').strip()[-300:])
        return out
    lines = [first.stdout]
    for _ in range(max(0, samples - 1)):
        time.sleep(interval_s)
        try:
            r = _run(q, ssh, timeout_s)
            if r.returncode == 0:
                lines.append(r.stdout)
        except (subprocess.TimeoutExpired, OSError):
            break
    for ln in lines:
        f = [x.strip() for x in ln.strip().split(',')]
        if len(f) >= 4:
            out['gpu_name'] = f[0]
            out['samples'].append({'util_pct': _num(f[1]), 'sm_mhz': _num(f[2]),
                                   'power_w': _num(f[3])})
    try:
        apps = _run(f'nvidia-smi -i {int(device)} --query-compute-apps=pid,process_name,'
                    'used_memory --format=csv,noheader,nounits', ssh, timeout_s)
        for ln in apps.stdout.splitlines():
            f = [x.strip() for x in ln.split(',')]
            if len(f) >= 2 and f[0].isdigit() and int(f[0]) not in set(ignore_pids):
                out['processes'].append({'pid': int(f[0]), 'name': f[1],
                                         'used_mib': _num(f[2]) if len(f) > 2 else None})
    except (subprocess.TimeoutExpired, OSError) as e:
        out['reasons'].append(f'process query failed: {e}')

    utils = [s['util_pct'] for s in out['samples'] if s['util_pct'] is not None]
    out['util_pct_min'] = min(utils) if utils else None
    out['util_pct_max'] = max(utils) if utils else None
    if out['processes']:
        out['status'] = BUSY
        out['reasons'].append(
            f"{len(out['processes'])} compute process(es) on the device: "
            + ', '.join(f"{p['name']} (pid {p['pid']})" for p in out['processes'][:4]))
    elif utils and min(utils) >= BUSY_UTIL_PCT:
        out['status'] = SUSPECT
        pw = [s['power_w'] for s in out['samples'] if s['power_w'] is not None]
        out['reasons'].append(
            f'utilization {_span(utils)}% with no compute process visible'
            + (f' at {_span(pw)} W' if pw else '')
            + ': a tenant in another PID namespace, or a stale reading')
    else:
        out['status'] = AVAILABLE
    return out


def summary(res: Dict[str, Any]) -> str:
    """One line describing a :func:`probe` result.

    Args:
        res: the dict :func:`probe` returned.

    Returns:
        ``"<gpu name> <device> on <host>: <status>"``, followed by
        ``" -- "`` and the reasons joined by ``"; "`` when there are any.

    Examples:
        >>> summary({'gpu_name': 'GPU X', 'device': 0, 'host': 'local',
        ...          'status': 'available', 'reasons': []})
        'GPU X 0 on local: available'
    """
    head = f"{res.get('gpu_name') or 'GPU'} {res['device']} on {res['host']}: {res['status']}"
    return head + (f" -- {'; '.join(res['reasons'])}" if res['reasons'] else '')


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-d', '--device', type=int, default=0)
    ap.add_argument('--host', default=None, help='user@host to check over ssh')
    ap.add_argument('--ssh', default='ssh -o BatchMode=yes -o ConnectTimeout=15',
                    help='ssh command used with --host')
    ap.add_argument('--samples', type=int, default=3)
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    ssh = shlex.split(a.ssh) + [a.host] if a.host else None
    res = probe(a.device, ssh=ssh, samples=a.samples)
    print(json.dumps(res, indent=2) if a.json else summary(res))
    return {AVAILABLE: 0, BUSY: 1, SUSPECT: 1}.get(res['status'], 2)


if __name__ == '__main__':
    raise SystemExit(main())
