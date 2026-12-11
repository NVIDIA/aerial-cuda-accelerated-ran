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

"""Step 0 -- verify the machine can actually run the study, before it runs.

Extracted from ``run_all.py``, where this was a single 398-line function. The
split is not cosmetic: preflight is the one step whose job is to be a wall of
independent checks, and a wall of independent checks wants to be a table of
small functions plus a runner. Adding a check should mean writing a function
and naming it in
``_CHECKS``, not finding the right place in a 400-line body.

Every check takes the run context and an ``add`` callback, emits one or more
``PASS``/``WARN``/``FAIL`` rows, and returns whether it found a *hard* failure.
The runner ANDs those results: ``False`` means ``run_all`` exits 2. Row order is
the order of ``_CHECKS``, and it is load-bearing for readability of the printed
table, so the sequence matches the original body exactly.

The severity split is a policy worth stating: ``FAIL`` is reserved for things
that would abort the run or silently produce empty data (a missing nsys, GPU
counter permissions that make nsys record nothing, absent test vectors,
one testbench folder asked to be both scope-ON and scope-OFF). Everything that
merely degrades a feature is a ``WARN``, so a lab machine without, say, the
ncu parser can still complete a study.

Note that two groups do more than probe -- ``_check_pcsampling`` compiles the
CUPTI sampler and ``_check_test_vectors`` stages files. That verify-and-repair
mix is inherited behavior, kept deliberately: doing it here means a slow build
or a file copy happens up front rather than failing mid-capture. It is called
out in those docstrings rather than hidden.
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.preflight')

import importlib
import importlib.util
import os
import shutil
import site
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
from .. import _layout

from . import nsys_caps as nc
from . import run_capture_sweep as rcs
from .run_common import (
    binary_dir,
    _build_cmd,
    _build_testbench_folder,
    _log,
    _read_yaml_cfg,
    _scope_build_dir,
    _section,
    _sm_allocation_target,
    _which,
    _yaml_testbench_folder,
    _yaml_value,
)


# --------------------------------------------------------------------------
# python dependency management (the one group that installs, not just checks)
# --------------------------------------------------------------------------


#: Imports the tool can do without, and what degrades when they are missing.
#: Everything the Aerial container already carries is here to be *reported*,
#: not fetched -- ``_ensure_dep`` only reaches for pip when the import fails,
#: which in the supported container is bokeh and nothing else.
_OPTIONAL_DEPS: Dict[str, Tuple[str, str]] = {
    'pandas': ('pandas', 'ncu parsing'),
    'bokeh': ('bokeh', 'dashboard'),
    'yaml': ('pyyaml', 'measure.py YAML'),
}

#: Same shape, filled at import by whatever optional modules are installed
#: beside us, for imports only they need. Empty is the normal case. Naming
#: those packages unconditionally would warn about -- and try to fetch --
#: something nothing in the tree can use, and point at a flag that is not
#: in its ``--help``.
EXTRA_DEPS: Dict[str, Tuple[str, str]] = {}


def _python_deps() -> Dict[str, Tuple[str, str]]:
    """The optional imports to check, given what is installed beside us."""
    return {**_OPTIONAL_DEPS, **EXTRA_DEPS}


def _enable_user_site() -> None:
    """Register the per-user site dir on sys.path for the running process.

    CPython prunes user-site from sys.path when the directory does not exist at
    interpreter startup, so a fresh `pip install --user` stays invisible to this
    process until the dir is added explicitly.
    """
    try:
        import site
        us = site.getusersitepackages() or ''
        if us and os.path.isdir(us) and us not in sys.path:
            site.addsitedir(us)
    except Exception:
        pass


def _pip_install(pkg: str) -> bool:
    """Best-effort install of *pkg* into the running interpreter.

    Three ways in, tried in order, because the two obvious ones each fail on an
    environment people actually run this in:

    - ``python -m pip``, which is refused on PEP 668 "externally managed"
      interpreters (a distro system python);
    - ``uv pip --python <interpreter>``, because a venv created by ``uv`` has
      no ``pip`` module in it at all -- the plain attempt there does not fail
      with a pip error, it fails with "No module named pip", and every optional
      dependency comes back uninstallable;
    - ``pip --user --break-system-packages``, the PEP 668 override.

    The override used to be gated on ``sys.prefix == sys.base_prefix``, on the
    reasoning that a venv does not need it. That is true, but it meant a venv
    got exactly one attempt, so a venv without pip had no path at all.
    """
    _log(f'installing missing python dependency: {pkg}')
    base = [sys.executable, '-m', 'pip', 'install']
    attempts = [('plain', base + [pkg])]
    uv = shutil.which('uv')
    if uv:
        attempts.append(('uv', [uv, 'pip', 'install', '--python', sys.executable, pkg]))
    attempts.append(('user+override',
                     base + ['--user', '--break-system-packages', pkg]))
    last = ''
    for (i, (kind, cmd)) in enumerate(attempts):
        p = subprocess.run(cmd, capture_output=True, text=True)
        last = ((p.stderr or '') + (p.stdout or '')).strip()
        managed = 'externally-managed-environment' in last
        nopip = 'No module named pip' in last
        if p.returncode == 0:
            if kind == 'uv':
                _log(f'{pkg}: installed with uv into {sys.prefix}')
            elif kind != 'plain':
                _log(f'{pkg}: installed into per-user site')
            return True
        if i + 1 < len(attempts):
            why = ('PEP 668 externally-managed environment' if managed
                   else 'this interpreter has no pip module' if nopip
                   else f'{kind} install failed')
            _log(f'{pkg}: {why} -> retrying as a {attempts[i + 1][0]} install')
            continue
    sys.stderr.write(f'pip install {pkg} failed:\n{last[-1000:]}\n' if last else f'pip install {pkg} failed\n')
    return False


def _ensure_dep(import_name: str, pkg: str, install: bool) -> bool:
    """Import ``import_name``; if missing and ``install``, pip install ``pkg``
    then retry the import. Returns True if the module is importable.
    """
    try:
        __import__(import_name)
        return True
    except Exception:
        pass
    if not install or not _pip_install(pkg):
        return False
    _enable_user_site()
    importlib.invalidate_caches()
    try:
        __import__(import_name)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# system probes
# --------------------------------------------------------------------------


def _nvml_available() -> Tuple[bool, str]:
    """Whether NVML can actually be used: pynvml imports AND nvmlInit() works.

    Mirrors power_sampler._try_nvml. Returns (ok, detail) where detail explains
    the failure when ok is False (so preflight can report why it will fall back
    to nvidia-smi). NVML is shut down again so this is side-effect free.
    """
    try:
        import pynvml
    except Exception:
        return (False, 'pynvml not installed')
    try:
        pynvml.nvmlInit()
    except Exception as e:
        return (False, f'nvmlInit failed: {e}')
    try:
        n = pynvml.nvmlDeviceGetCount()
    except Exception:
        n = (-1)
    try:
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return (True, f'{n} device(s)' if n >= 0 else 'init ok')


def _ncu_admin_only() -> Optional[str]:
    """Return RmProfilingAdminOnly value (\'0\'/\'1\') if discoverable, else None."""
    p = Path('/proc/driver/nvidia/params')
    try:
        for line in p.read_text().splitlines():
            if 'RmProfilingAdminOnly' in line:
                return line.split(':')[-1].strip()
        return None
    except Exception:
        return None


def _gpu_power_limit_range(dev: int=0) -> Tuple[Optional[float], Optional[float]]:
    """The board's settable power-limit window in watts, as (min, max).

    Returns (None, None) when nvidia-smi is unavailable or reports N/A, so
    callers degrade to a warning rather than blocking the run.
    """
    if not _which('nvidia-smi'):
        return (None, None)
    try:
        out = subprocess.run(['nvidia-smi', '-i', str(dev), '--query-gpu=power.min_limit,power.max_limit', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return (None, None)
        lo, hi = (f.strip() for f in out.stdout.strip().splitlines()[0].split(','))
        return (float(lo), float(hi))
    except Exception:
        return (None, None)


def _perf_event_paranoid() -> Optional[int]:
    """Linux ``kernel.perf_event_paranoid`` level, or None if unreadable.

    nsys CPU-side sampling (IP/backtrace + process-tree context-switch tracing)
    needs this <= 2; system-wide ``--cpuctxsw=system-wide`` needs <= 0. Higher
    values (when not root) make nsys print the "CPU profiling ... disabled" /
    "--cpuctxsw=system-wide requires ... a paranoid level of 0 or less" warnings.
    GPU-metrics sampling -- this tool's actual evidence -- is unaffected.
    """
    try:
        return int(Path('/proc/sys/kernel/perf_event_paranoid').read_text().strip())
    except Exception:
        return None


def _nsys_gpu_metrics_ok(nsys_bin: str, device: int=0, use_sudo: bool=False) -> Tuple[Optional[bool], str]:
    """Probe whether nsys can sample GPU metrics for ``device`` in the SAME
    privilege context the capture will run in.

    GPU perf-counter access must be granted to whoever runs nsys: either the
    driver is loaded with NVreg_RestrictProfilingToAdminUsers=0 (RmProfilingAdminOnly=0)
    so non-admins may sample, or the capture runs as root. When ``measure.sudo``
    is set the capture is wrapped in sudo, so probe under sudo too -- otherwise
    this would false-FAIL even though the real (root) capture would succeed.
    Non-root + admin-only => nsys aborts with ERR_NVGPUCTRPERM and no .nsys-rep.

    ``nsys profile --gpu-metrics-devices=help`` enumerates the devices whose
    metrics the current context may sample WITHOUT launching any application, so
    it is a fast, exact capability probe (better than trusting a single signal).
    Returns (ok, detail): True=accessible, False=blocked, None=undetermined.
    """
    cmd = (['sudo', '-n'] if use_sudo else []) + [nsys_bin, 'profile', '--gpu-metrics-devices=help']
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception as e:
        return (None, f'probe failed: {e}')
    text = (out.stdout or '') + (out.stderr or '')
    if use_sudo and ('a password is required' in text or 'a terminal is required' in text):
        return (False, 'passwordless sudo unavailable (measure.sudo=true needs `sudo -n nsys` to work)')
    if 'ERR_NVGPUCTRPERM' in text or 'Insufficient privilege' in text:
        return (False, 'ERR_NVGPUCTRPERM: GPU perf-counter access denied (RmProfilingAdminOnly=1)')
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(f'{int(device)}:') or s.startswith('all:'):
            ctx = ' (as root via sudo)' if use_sudo else ''
            return (True, f'device {device} accessible for nsys GPU metrics{ctx}')
    if 'None of the installed GPUs are supported' in text:
        return (False, 'nsys reports no GPUs support GPU metrics in this context')
    return (None, 'could not determine nsys GPU-metrics permission')


def _adapter(exp: Dict[str, Any]):
    """The workload adapter for *exp*.

    Imported here rather than at the top because workload_adapters imports
    this module. A one-line function so the deferral is written once instead
    of at each of the four call sites that need it.
    """
    from .adapters import workload_adapters as wa
    return wa.get_adapter(exp)


def _effective_binary_dir(exp: Dict[str, Any], build_auto: bool) -> Tuple[Optional[str], str]:
    """The workload build directory the capture steps will really use, and
    where that value came from.

    Mirrors the runtime precedence, which has three levels and is the sort of
    thing that is easier to get wrong than to notice: the scope-ON build tree
    wins when auto-build is on (main() assigns it after building), else the
    experiment's measure block, else the measure YAML's testbench_folder.
    """
    m = exp.get('measure') or {}
    if build_auto:
        tb = _build_testbench_folder(exp, True)
        if tb:
            return (tb, 'build.scope_on_build_dir')
    if binary_dir(m):
        return (binary_dir(m), 'the experiment measure block')
    y = m.get('yaml')
    v = _yaml_testbench_folder(y)
    if v:
        return (v, f'YAML {y}')
    return (None, 'unset')


# --------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Ctx:
    """What the checks are allowed to look at.

    ``need_captures`` / ``need_latency`` say which halves of the study are
    actually going to run, so a check can stay silent instead of reporting a
    problem with a step nobody asked for. The last four are the remediation
    switches: whether this invocation may pip-install, build the sampler, force
    a rebuild, and whether it is a dry run.
    """

    exp: Dict[str, Any]
    need_captures: bool
    need_latency: bool
    build_auto: bool = False
    install_deps: bool = True
    pcs_build: bool = False
    force_build: bool = False
    dry_run: bool = False


# add(name, status, detail) -> None
Add = Callable[..., None]


def _check_python_deps(ctx: Ctx, add: Add) -> bool:
    """numpy is required by the analyzer; everything else degrades a feature."""
    install_deps = ctx.install_deps
    hard_ok = True
    if _ensure_dep('numpy', 'numpy', install_deps):
        add('python: numpy', 'PASS', 'required by analyzer')
    else:
        add('python: numpy', 'FAIL', 'pip install numpy (required by analyzer)')
        hard_ok = False
    for mod, (pkg, why) in _python_deps().items():
        if _ensure_dep(mod, pkg, install_deps):
            add(f'python: {mod}', 'PASS', why)
        else:
            add(f'python: {mod}', 'WARN', f'pip install {pkg} ({why})')
    return hard_ok


def _check_nsys(ctx: Ctx, add: Add) -> bool:
    """nsys itself, plus the two permission gates that silently produce empty
    reports: GPU perf-counter access (hard) and perf_event_paranoid (soft)."""
    if not ctx.need_captures:
        return True
    exp = ctx.exp
    hard_ok = True
    nsys = exp.get('nsys_bin', 'nsys')
    nsys_found = bool(_which(nsys) or Path(nsys).exists())
    if nsys_found:
        add('nsys', 'PASS', nsys)
    else:
        add('nsys', 'FAIL', f'{nsys} not found (required for captures)')
        hard_ok = False
    # nsys GPU-metrics sampling runs as the invoking (non-root) user via
    # measure.py, so it needs non-admin GPU perf-counter access. When
    # RmProfilingAdminOnly=1 and we are not root, the capture aborts with
    # ERR_NVGPUCTRPERM and produces no report -- fail preflight up-front with an
    # actionable fix rather than failing mid-capture (empty `mv` symptom).
    if nsys_found and (exp.get('_passes') or exp.get('passes')):
        measure_sudo = bool((exp.get('measure') or {}).get('sudo'))
        gm_ok, gm_detail = _nsys_gpu_metrics_ok(nsys, exp.get('gpu_metrics_device', 0), use_sudo=measure_sudo)
        if gm_ok is True:
            add('nsys gpu-metrics perms', 'PASS', gm_detail)
        elif gm_ok is False and os.geteuid() != 0:
            if measure_sudo:
                fix = 'measure.sudo=true but the sudo probe still failed -- ensure passwordless sudo works and root can read GPU counters in this container'
            else:
                fix = 'grant GPU perf-counter access one of two ways: (recommended, cross-platform) set NVreg_RestrictProfilingToAdminUsers=0 on the HOST nvidia driver and reload/reboot so everything runs unprivileged; OR (no-reboot) set measure.sudo=true (and ncu.sudo=true) -- the profiler wrappers clear SUDO_UID/USER/GID so nsys does NOT de-escalate the MPS-client testbench to the login user, so it runs as root matching the root MPS server (no CUDA-init deadlock). The sudo path needs passwordless sudo + root counter access in this container'
            add('nsys gpu-metrics perms', 'FAIL', f'{gm_detail} -- fix: {fix}')
            hard_ok = False
        elif gm_ok is False:
            add('nsys gpu-metrics perms', 'WARN', gm_detail + ' (running as root -> capture will still work)')
        else:
            add('nsys gpu-metrics perms', 'WARN', gm_detail)
    # nsys CPU-side profiling (IP/backtrace sampling + CPU context-switch
    # tracing) needs kernel.perf_event_paranoid low enough (or root). When
    # it is too high and we are not root, nsys prints "CPU profiling ...
    # disabled" and "--cpuctxsw=system-wide requires ... a paranoid level of
    # 0 or less". The GPU-metrics sampling this tool relies on is unaffected,
    # so this is a WARN (with the fix), not a hard FAIL that would abort the
    # run -- flip the status to 'FAIL'/hard_ok=False if you want it to block.
    if nsys_found:
        para = _perf_event_paranoid()
        if os.geteuid() == 0:
            add('nsys cpu profiling', 'PASS', 'running as root (perf_event_paranoid bypassed)')
        elif para is None:
            add('nsys cpu profiling', 'WARN', 'could not read /proc/sys/kernel/perf_event_paranoid')
        elif para <= 0:
            add('nsys cpu profiling', 'PASS', f'perf_event_paranoid={para} (CPU IP + system-wide ctxsw sampling available)')
        elif para <= 2:
            add('nsys cpu profiling', 'PASS', f'perf_event_paranoid={para} (CPU IP sampling ok; system-wide --cpuctxsw needs <=0)')
        else:
            add('nsys cpu profiling', 'WARN', f'perf_event_paranoid={para} -> nsys CPU IP/backtrace + context-switch sampling disabled (GPU metrics unaffected); fix: sudo sysctl -w kernel.perf_event_paranoid=2 (persist via /etc/sysctl.d/*.conf), or run as root')
    return hard_ok


def _check_ncu(ctx: Ctx, add: Add) -> bool:
    """Nsight Compute and its profiling permissions."""
    if not ctx.need_captures:
        return True
    exp = ctx.exp
    ncu = exp['_ncu']
    hard_ok = True
    if ncu['enabled']:
        nb = ncu['ncu_bin']
        if _which(nb) or Path(nb).exists():
            add('ncu', 'PASS', nb)
        else:
            add('ncu', 'FAIL', f'{nb} not found (ncu.enabled=true)')
            hard_ok = False
        admin = _ncu_admin_only()
        if admin == '0':
            add('ncu perf perms', 'PASS', 'RmProfilingAdminOnly=0')
        else:
            if admin == '1' and (not ncu['sudo']):
                add('ncu perf perms', 'WARN', 'RmProfilingAdminOnly=1 and ncu.sudo=false -> may need sudo')
            else:
                add('ncu perf perms', 'WARN', 'could not verify; set ncu.sudo or NVreg_RestrictProfiling...=0')
    return hard_ok


def _check_gpu(ctx: Ctx, add: Add) -> bool:
    """Which GPU we are about to measure, and whether the experiment is for it."""
    if not ctx.need_captures:
        return True
    exp = ctx.exp
    name = None
    if _which('nvidia-smi'):
        try:
            out = subprocess.run(['nvidia-smi', '-i', str(exp.get('gpu_metrics_device', 0)), '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
            name = out.stdout.strip() if out.returncode == 0 else None
            add('GPU', 'PASS' if name else 'WARN', name or '(unknown)')
        except Exception as e:
            add('GPU', 'WARN', f'nvidia-smi error: {e}')
    else:
        add('GPU', 'WARN', 'nvidia-smi not found')
    return _check_board(exp, name, add)


def _nsys_device_chip(nsys_bin: str, device: int = 0, use_sudo: bool = False) -> Optional[str]:
    """The chip nsys enumerates *device* as, lower-cased, or None.

    ``nsys profile --gpu-metrics-devices=help`` prints one line per device,
    ``0: Blackwell GB20B | NVIDIA GB10 PCI[000f:01:00.0]``; the chip is the
    last word before the bar. It is what the pass configs' ``chips:`` lists
    are written against, which the marketing name is not.
    """
    cmd = (['sudo', '-n'] if use_sudo else []) + [nsys_bin, 'profile', '--gpu-metrics-devices=help']
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    unindexed = []
    for line in ((out.stdout or '') + (out.stderr or '')).splitlines():
        s = line.strip()
        if s.startswith(f'{int(device)}:') and '|' in s:
            words = s.split('|', 1)[0].split(':', 1)[1].split()
            return words[-1].lower() if words else None
        if '|' in s and 'PCI[' in s and ':' not in s.split('|', 1)[0]:
            unindexed.append(s.split('|', 1)[0].split())
    # A GPU nsys cannot sample (unsupported, or no counter permission) is
    # listed without its index, so only a lone one can be attributed.
    if len(unindexed) == 1 and unindexed[0]:
        return unindexed[0][-1].lower()
    return None


def _check_board(exp: Dict[str, Any], name: Optional[str], add: Add) -> bool:
    """Whether this GPU is the chip and board the experiment was written for.

    A wrong experiment runs to completion: the pass configs name counters of
    another family, the peaks and SM caps are another part's, and the numbers
    come out plausible and wrong. So a mismatch the tool can prove is a FAIL,
    and one it cannot confirm (a board not in ``GPU_PARTS``, no nsys) a WARN.
    """
    from .adapters import workload_adapters as wa
    ident = wa.experiment_identity(exp)
    chip, board = ident['chip'], ident['board']
    if not chip:
        add('GPU: experiment match', 'WARN',
            'the experiment declares no chip -- set "chip" (and "board") so '
            'this check can confirm it matches the GPU')
        return True
    nsys = exp.get('nsys_bin', 'nsys')
    seen = None
    if _which(nsys) or Path(nsys).exists():
        seen = _nsys_device_chip(nsys, exp.get('gpu_metrics_device', 0),
                                 use_sudo=bool((exp.get('measure') or {}).get('sudo')))
    named_chip, named_board = wa.board_for_name(name)
    want = f'{chip}/{board}' if board else chip
    if seen and seen != chip:
        add('GPU: experiment match', 'FAIL',
            f'experiment is for {want}, but nsys enumerates this GPU as {seen.upper()} '
            f'({name or "unknown name"}) -- use the experiment for this board')
        return False
    if named_chip and (named_chip != chip or (board and named_board != board)):
        add('GPU: experiment match', 'FAIL',
            f'experiment is for {want}, but "{name}" is {named_chip}/{named_board} '
            f'-- use the experiment for this board')
        return False
    if board and not named_board:
        add('GPU: experiment match', 'WARN',
            f'chip {chip} ' + ('confirmed by nsys' if seen else 'not confirmed (nsys unavailable)')
            + f'; board {board} cannot be confirmed from "{name or "unknown"}" '
            f'-- add its name to GPU_PARTS in capture/adapters/workload_adapters.py')
        return True
    if not seen and not named_chip:
        add('GPU: experiment match', 'WARN',
            f'cannot confirm {want}: nsys did not enumerate the device and '
            f'"{name or "unknown"}" is not in GPU_PARTS')
        return True
    add('GPU: experiment match', 'PASS', f'{want}' + (f' ({name})' if name else ''))
    return True


def _check_gpu_available(ctx: Ctx, add: Add) -> bool:
    """Nothing else is running on the GPU we are about to measure.

    A tenant's kernels land in every capture taken beside it, so another
    process holding the device is a hard failure. A busy reading with no
    process visible is a warning: it can be a container in another PID
    namespace, or a stale utilization figure.
    """
    if not (ctx.need_captures or ctx.need_latency) or not _which('nvidia-smi'):
        return True
    from . import gpu_availability as ga
    res = ga.probe(ctx.exp.get('gpu_metrics_device', 0), samples=3, interval_s=1.0)
    detail = ga.summary(res)
    if res['status'] == ga.BUSY:
        add('GPU available', 'FAIL', detail)
        return False
    add('GPU available', 'PASS' if res['status'] == ga.AVAILABLE else 'WARN', detail)
    return True


def _check_power_sampling(ctx: Ctx, add: Add) -> bool:
    """The power sampler, its data source (NVML or nvidia-smi) and its budget."""
    if not ctx.need_captures:
        return True
    exp, install_deps = ctx.exp, ctx.install_deps
    hard_ok = True
    pw = exp.get('_power') or {}
    if pw.get('enabled'):
        sampler = Path(_layout.script('power_sampler'))
        if not sampler.exists():
            add('power: sampler', 'FAIL', f'missing: {sampler}')
            hard_ok = False
        else:
            add('power: sampler', 'PASS', str(sampler))
        _ensure_dep('pynvml', 'nvidia-ml-py', install_deps)
        nvml_ok, nvml_detail = _nvml_available()
        if nvml_ok:
            add('power: source', 'PASS', f'NVML ({nvml_detail})')
        else:
            if _which('nvidia-smi'):
                add('power: source', 'PASS', f'nvidia-smi fallback (NVML unavailable: {nvml_detail})')
            else:
                add('power: source', 'WARN', 'no NVML and no nvidia-smi -> power.csv will be empty')
        if pw.get('budget_w'):
            add('power: budget_w', 'PASS', f"{pw['budget_w']} W (power-budget headroom)")
        else:
            add('power: budget_w', 'WARN', 'unset -> power-budget headroom unavailable (model/curves still produced)')
        if pw.get('lock_sm_clock_mhz'):
            add('power: clock lock', 'WARN', f"will lock SM clock to {pw['lock_sm_clock_mhz']} MHz (nvidia-smi -lgc; needs permissions)")
    return hard_ok


def _check_pcsampling(ctx: Ctx, add: Add) -> bool:
    """The CUPTI live warp-stall sampler.

    This is the one check group that *builds* rather than probes: the sampler
    is compiled here so a fresh build happens up front instead of mid-capture."""
    if not ctx.need_captures:
        return True
    exp, pcs_build, force_build, dry_run = ctx.exp, ctx.pcs_build, ctx.force_build, ctx.dry_run
    hard_ok = True
    ps = exp.get('_pcsampling') or {}
    if ps.get('enabled'):
        sampler = Path(_layout.script('pc_sampling_pass'))
        if not sampler.exists():
            add('pcsampling: helper', 'FAIL', f'missing: {sampler}')
            hard_ok = False
        else:
            add('pcsampling: helper', 'PASS', str(sampler))
        built = Path(_layout.ROOT) / '.pcsampling_build' / 'pc_sampling_continuous' / 'libpc_sampling_continuous.so'
        import importlib as _il
        # Build (or rebuild) the CUPTI sampler HERE, as part of preflight, so a
        # new build is done up-front rather than mid-capture. ``--force-build``
        # forces a fresh rebuild (re-applies the MPS lazy-enable source patch).
        do_build = bool(ps.get('build', True)) and pcs_build and (not dry_run)
        if do_build:
            try:
                _pcs = _il.import_module(_layout.module('pc_sampling_pass'))
                had = built.exists()
                arts = _pcs.build(force=force_build)
                lib = arts.get('inject_lib', str(built))
                if force_build:
                    detail = f'rebuilt (forced): {lib}'
                elif had:
                    detail = f'up to date: {lib}'
                else:
                    detail = f'built: {lib}'
                add('pcsampling: sampler', 'PASS', detail)
            except SystemExit as e:
                add('pcsampling: sampler', 'FAIL' if not built.exists() else 'WARN', f'build failed: {e}')
                if not built.exists():
                    hard_ok = False
            except Exception as e:
                add('pcsampling: sampler', 'FAIL' if not built.exists() else 'WARN', f'build error: {e}')
                if not built.exists():
                    hard_ok = False
        elif built.exists():
            add('pcsampling: sampler', 'PASS', 'already built' + (' (would rebuild: --force-build)' if force_build and dry_run else ''))
        else:
            try:
                _pcs = _il.import_module(_layout.module('pc_sampling_pass'))
                cuda = _pcs._cuda_home()
                add('pcsampling: sampler', 'PASS', f'will build once from {cuda} (CUPTI samples)')
            except SystemExit as e:
                add('pcsampling: sampler', 'WARN', f'cannot locate CUDA/CUPTI to build sampler: {e}')
            except Exception as e:
                add('pcsampling: sampler', 'WARN', f'build precheck: {e}')
        try:
            wl = rcs._pcsampling_workload(exp, exp['cells'][0])
        except Exception:
            wl = None
        add('pcsampling: workload', 'PASS' if wl else 'WARN', 'live run command resolved' if wl else 'no workload (set pc_sampling.workload / workload_cmd / measure)')
    return hard_ok


def _check_parity(ctx: Ctx, add: Add) -> bool:
    """The standalone per-channel NSYS<->NCU warp-stall parity captures."""
    exp, need_captures = ctx.exp, ctx.need_captures
    hard_ok = True
    parity = exp.get('_parity') or {}
    if need_captures and parity.get('enabled'):
        if exp.get('driver') != 'measure':
            add('parity: driver', 'FAIL', 'stall_parity requires driver=measure (per-channel isolation YAMLs)')
            hard_ok = False
        else:
            wsr = parity.get('wsr_passes') or []
            missing_wsr = [p for p in wsr if p not in exp['_passes']]
            pcells = parity.get('cells') or ([max(exp['cells'])] if exp.get('cells') else [])
            n_extra = len(parity.get('channels') or []) * len(wsr) * len(pcells)
            if not wsr:
                add('parity: wsr passes', 'WARN', 'no wsr passes configured/detected -> nothing to capture for parity')
            elif missing_wsr:
                add('parity: wsr passes', 'FAIL', f'wsr_passes {missing_wsr} are not in the experiment passes')
                hard_ok = False
            else:
                add('parity: wsr passes', 'PASS', f"{','.join(wsr)} x {','.join(parity.get('channels') or [])} @ cells {pcells} ({n_extra} extra nsys captures)")
            caps = {str(k).upper() for k, v in ((exp.get('sm_allocation') or {}).get('channels') or {}).items() if v}
            no_cap = [c for c in (parity.get('channels') or []) if c not in caps and c not in (parity.get('channel_overrides') or {})]
            if no_cap:
                add('parity: sm caps', 'WARN', f'no sm_allocation cap (or channel_overrides target) for {no_cap}; their --target may be wrong')
    return hard_ok


def _check_nvtx_scope(ctx: Ctx, add: Add) -> bool:
    """The capture scope the passes will use."""
    exp = ctx.exp
    hard_ok = True
    if exp.get('nvtx_range') and (not exp.get('capture_range')):
        # How the scope gets compiled in is per-workload, so the hint is the
        # adapter's (cuBB: -DENABLE_CUPHY_PHY_SCOPE=ON).
        from .adapters import workload_adapters as wa
        how = wa.get_adapter(exp).scope_hint(exp)
        add('NVTX scope', 'WARN', f"expects {exp['nvtx_range']} ({how}) or set capture_range")
    else:
        add('NVTX scope', 'PASS', exp.get('capture_range') or exp.get('nvtx_range'))
    return hard_ok


def _check_pass_configs(ctx: Ctx, add: Add) -> bool:
    """Every nsys pass config file must exist."""
    exp = ctx.exp
    hard_ok = True
    missing = [p['config'] for p in exp['_passes'].values() if not Path(p['config']).exists()]
    if missing:
        add('nsys pass configs', 'FAIL', f'missing: {missing}')
        hard_ok = False
    else:
        add('nsys pass configs', 'PASS', f"{len(exp['_passes'])} present")
        hard_ok &= _check_pass_config_chips(exp, add)
        _check_c2c_counters(exp, add)
    return hard_ok


def _check_pass_config_chips(exp: Dict[str, Any], add: Add) -> bool:
    """Whether every selected pass config is written for the same part.

    Each config declares the chips it targets, and the families do not
    overlap: a gb20x config names counters a GB20B does not have and the
    other way round. Mixing them in one experiment is a copy-paste that
    nsys reports one pass at a time, midway through a sweep, as counters it
    cannot find -- while the passes from the right family succeed, so the
    run half-works and the report is silently short of engines.
    """
    chips = {}
    for name, p in exp['_passes'].items():
        c = nc.config_chips(p['config'])
        if c:
            chips[name] = frozenset(c)
    if len(set(chips.values())) <= 1:
        one = next(iter(chips.values()), None)
        from .adapters import workload_adapters as wa
        chip = wa.experiment_identity(exp)['chip']
        if one and chip and chip not in {c.lower() for c in one}:
            add('nsys pass configs: chips', 'FAIL',
                f'the passes target {sorted(one)} but the experiment is for '
                f'{chip.upper()} -- use the pass configs of its family')
            return False
        add('nsys pass configs: chips', 'PASS',
            f"all target {sorted(one)}" if one else 'no chip declarations')
        return True
    groups = {}
    for name, c in chips.items():
        groups.setdefault(c, []).append(name)
    detail = '; '.join(f"{sorted(c)} <- {', '.join(sorted(n))}"
                       for c, n in groups.items())
    add('nsys pass configs: chips', 'FAIL',
        f'the selected passes target different chip families -- {detail}. '
        f'One experiment measures one part; pick the family that matches '
        f'this GPU for every pass.')
    return False


def _check_c2c_counters(exp: Dict[str, Any], add: Add) -> None:
    """Whether the C2C DRAM proxy will be collected, and if not, why not.

    Never a failure. On a board with its own DRAM no config asks for these
    and there is nothing to report; where they are asked for and this nsys
    is too old to return them, the capture drops them and the memory axis
    falls back to L2 lookup-miss sectors -- a real measurement, so the run
    is worth doing. The row exists so that is a decision the operator sees
    beforehand rather than an absence they find in the dashboard.
    """
    asked = sorted({m for p in exp['_passes'].values()
                    for m in nc.ctc_metric_ids(p['config'])})
    if not asked:
        add('nsys: C2C DRAM counters', 'PASS',
            'not used -- this part has its own DRAM counters')
        return
    v = nc.version(exp.get('nsys_bin', 'nsys'))
    need = '.'.join(str(n) for n in nc.CTC_MIN_NSYS)
    have = nc.version_str(v)
    if nc.supports_ctc(v):
        add('nsys: C2C DRAM counters', 'PASS',
            f'{len(asked)} counter(s), nsys {have} >= {need}')
        return
    add('nsys: C2C DRAM counters', 'WARN',
        f'nsys {have} < {need}: {", ".join(asked)} collect nothing on this '
        f'build and will be dropped from the pass configs. DRAM bandwidth '
        f'will come from L2 lookup-miss sectors (aggregate, no read/write '
        f'split). Install nsys {need} or newer for the direct rows.')


def _check_power_limit_range(ctx: Ctx, add: Add) -> bool:
    """A power limit outside the board's window aborts measure.py *after* the
    slow build, so resolve the effective value the way measure/cli.py does
    and range-check it here."""
    exp, need_captures, need_latency = ctx.exp, ctx.need_captures, ctx.need_latency
    hard_ok = True
    # measure.py sets the requested power limit via `nvidia-smi -pl` with
    # check=True, so a value outside the board's supported window aborts the
    # sweep/capture after the (slow) build step. Validate it here instead.
    if need_latency or need_captures:
        dev = exp.get('gpu_metrics_device', 0)
        lo, hi = _gpu_power_limit_range(dev)
        # A null power here does NOT mean "leave the board alone": measure/cli.py
        # expands the measure YAML's own `power:` key into argv whenever the flag
        # is absent from the CLI, so that value is what reaches `nvidia-smi -pl`.
        # Resolve the effective value the same way before range-checking it.
        eff: Dict[str, Tuple[Any, str]] = {}
        for blk in ('measure', 'latency_sweep'):
            b = exp.get(blk) or {}
            v, src = (b.get('power'), f'{blk}.power')
            if v is None:
                v, src = (_read_yaml_cfg(b.get('yaml')).get('power'), f'{blk} YAML power:')
            eff[blk] = (v, src)
        if lo is None or hi is None:
            add('power: limit range', 'WARN', 'could not query power.min_limit/max_limit from nvidia-smi -> measure.py may fail on `nvidia-smi -pl`')
        else:
            bad = {s: v for (v, s) in eff.values() if v is not None and (not lo <= float(v) <= hi)}
            if bad:
                detail = ', '.join((f'{s}={v}W' for (s, v) in sorted(bad.items())))
                add('power: limit range', 'FAIL', f'{detail} outside this GPU\'s supported window {lo:g}-{hi:g} W -> `nvidia-smi -pl` will fail and abort measure.py -- fix: set measure.power / latency_sweep.power to an in-range value; leaving them null falls through to the YAML\'s own power: key rather than skipping the flag')
                hard_ok = False
            else:
                shown = ', '.join((f'{s}={v}W' for (v, s) in sorted(eff.values(), key=lambda t: t[1]) if v is not None)) or 'unset in experiment and YAML (board limit untouched)'
                add('power: limit range', 'PASS', f'{shown} within {lo:g}-{hi:g} W')
    return hard_ok


def _check_test_vectors(ctx: Ctx, add: Add) -> bool:
    """Test vectors must exist, and are re-staged from vectors_source when a
    tmpfs copy did not survive a reboot.

    Also a builder, not just a prober: it copies files."""
    exp, need_captures, need_latency = ctx.exp, ctx.need_captures, ctx.need_latency
    hard_ok = True
    # The traffic generator opens every TV listed under the YAML's
    # config.vector_files with h5py directly, so a missing file surfaces as a
    # FileNotFoundError deep inside measure.py long after the build. The
    # experiment's vectors dir is what actually wins (CLI --vectors overrides
    # the YAML's testvectors_folder), so resolve it the same way and check --
    # for the channels the config actually turns on, see _enabled_vector_files.
    for blk, needed in (('measure', need_captures), ('latency_sweep', need_latency)):
        if not needed:
            continue
        b = exp.get(blk) or {}
        vdir = b.get('vectors') or _yaml_value(b.get('yaml'), 'vectors')
        cfg = _read_yaml_cfg(b.get('yaml')) or {}
        vf = _enabled_vector_files(cfg)
        names = sorted({n for v in vf.values() for n in (v if isinstance(v, (list, tuple)) else [v]) if isinstance(n, str) and n.endswith('.h5')})
        if not vdir or not names:
            continue
        missing = [n for n in names if not (Path(vdir).expanduser() / n).is_file()]
        # The sweep re-opens every TV ~780x per cell count, so `vectors` is expected to
        # point at a fast local store (tmpfs), which does not survive a reboot. When
        # `vectors_source` names a durable copy, re-stage rather than failing the run
        # over what is a sub-second file copy.
        src = b.get('vectors_source')
        staged: List[str] = []
        if missing and src and ctx.dry_run:
            stageable = [n for n in missing if (Path(str(src)).expanduser() / n).is_file()]
            add(f'{blk}: TV staging', 'WARN', f'dry run: would stage {len(stageable)}/{len(missing)} missing test vectors {src} -> {vdir}')
            # What a real run would still be missing after staging them.
            missing = [n for n in missing if n not in stageable]
        elif missing and src:
            src_dir, dst_dir = (Path(str(src)).expanduser(), Path(vdir).expanduser())
            try:
                dst_dir.mkdir(parents=True, exist_ok=True)
                for n in missing:
                    if (src_dir / n).is_file():
                        shutil.copy2(src_dir / n, dst_dir / n)
                        staged.append(n)
            except OSError as e:
                add(f'{blk}: TV staging', 'WARN', f'could not stage test vectors into {vdir}: {e}')
            missing = [n for n in names if not (dst_dir / n).is_file()]
            if staged:
                add(f'{blk}: TV staging', 'PASS', f'staged {len(staged)}/{len(names)} test vectors {src} -> {vdir}')
        if missing:
            why = f'and are absent from vectors_source {src} too' if src else f'and no {blk}.vectors_source is configured to stage them'
            add(f'{blk}: TV files', 'FAIL', f"{len(missing)}/{len(names)} test vectors missing under {vdir} (e.g. {', '.join(missing[:2])}) {why} -> measure.py aborts with an h5py FileNotFoundError; fix: testBenches/perf/copy_tvs_from_yaml.sh {Path(b.get('yaml') or 'config.yaml').name} <src_dir> {vdir}")
            hard_ok = False
        else:
            add(f'{blk}: TV files', 'PASS', f'{len(names)} test vectors present under {vdir}')
    return hard_ok


def _check_latency_sweep(ctx: Ctx, add: Add) -> bool:
    """The Step 1 driver: its YAML, cuphy/vectors dirs and measure.py."""
    exp, need_latency = ctx.exp, ctx.need_latency
    hard_ok = True
    if need_latency:
        ls = exp.get('latency_sweep') or {}
        if not ls.get('enabled', False):
            add('latency sweep', 'WARN', 'latency_sweep.enabled=false -> deadline axis unavailable (use --reuse-latency to supply one)')
        else:
            from .adapters import workload_adapters as wa
            drv = ls.get('driver', 'measure')
            if wa.workload_name(exp) != wa.DEFAULT_WORKLOAD:
                # The measure.py YAML / cuphy / vectors triple below is cuBB's
                # sweep driver. Another workload builds its own sweep command, so
                # ask it for one and report whether it could be built at all.
                try:
                    cmd, sdir, glob = wa.get_adapter(exp).latency_cmd(exp, Path('.'))
                    add('latency: driver', 'PASS', f'{wa.workload_name(exp)} sweep -> {glob} under {sdir}')
                except SystemExit as e:
                    add('latency: driver', 'FAIL', str(e))
                    hard_ok = False
            elif drv == 'measure':
                has_yaml = bool(ls.get('yaml'))
                if has_yaml:
                    yp = Path(str(ls['yaml'])).expanduser()
                    add('latency: yaml', 'PASS' if yp.exists() else 'FAIL', str(ls['yaml']) if yp.exists() else f"not found: {ls['yaml']}")
                    if not yp.exists():
                        hard_ok = False
                for key, why in [('cuphy', 'cuPHY build dir'), ('vectors', 'test vectors dir')]:
                    val = ls.get(key)
                    src = 'experiment'
                    if not val and has_yaml:
                            val = _yaml_value(ls.get('yaml'), key)
                            src = f"YAML {ls['yaml']}"
                    if val and Path(val).expanduser().exists():
                        add(f'latency: {key}', 'PASS', f'{val} (from {src})')
                    else:
                        if val:
                            add(f'latency: {key}', 'WARN', f'{val} (from {src}) -- not found from here')
                        else:
                            if has_yaml:
                                add(f'latency: {key}', 'WARN', f"{why}: not set and not found in YAML {ls['yaml']}")
                            else:
                                add(f'latency: {key}', 'FAIL', f'{why} missing: {val}')
                                hard_ok = False
                pd = ls.get('perf_dir')
                mp = ls.get('measure_py') or (Path(pd) / 'measure.py' if pd else None)
                if mp and Path(mp).expanduser().exists():
                    add('latency: measure.py', 'PASS', str(mp))
                else:
                    add('latency: measure.py', 'FAIL', f'not found: {mp}')
                    hard_ok = False
            else:
                if drv == 'cmd':
                    if ls.get('cmd'):
                        add('latency: cmd', 'PASS', 'custom command')
                    else:
                        add('latency: cmd', 'FAIL', 'driver=cmd requires \'cmd\'')
                        hard_ok = False
    return hard_ok


def _enabled_vector_files(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """``config.vector_files`` minus the channels the same config turns off.

    A channel's test vectors are listed whether or not the run uses it: the
    stock cubb_gpu_test_config.yaml names a cuMAC vector under ``MAC`` while
    setting ``mac: false`` two hundred lines further down, and that vector is
    not in the test-vector package at all. Requiring it fails preflight over
    a file the testbench will never open. The switch for a section is the
    section name lowercased, alongside ``vector_files`` in the same block.
    Absent switch means the channel is unconditional, so keep it.
    """
    vf = cfg.get('vector_files') or {}
    if not isinstance(vf, dict):
        return {}
    return {k: v for k, v in vf.items() if cfg.get(str(k).lower(), True) is not False}


def _check_capture_binary_dir(ctx: Ctx, add: Add) -> bool:
    """Which build directory the captures actually get, and whether a YAML
    disagrees with it."""
    exp, need_captures, build_auto = ctx.exp, ctx.need_captures, ctx.build_auto
    hard_ok = True
    # --cuphy has two possible sources (experiment/build tree vs the YAML's
    # testbench_folder) and the CLI flag always wins, so report which one the
    # captures actually get and flag a YAML that disagrees -- otherwise a stale
    # testbench_folder sits there looking authoritative (and does become live for
    # a direct `measure.py --yaml ...` run, where --cuphy is required).
    if need_captures and exp.get('driver') == 'measure':
        mb = exp.get('measure') or {}
        eff_tb, tb_src = _effective_binary_dir(exp, build_auto)
        if eff_tb:
            if Path(eff_tb).expanduser().exists():
                add('capture: binary dir', 'PASS', f'{eff_tb} (from {tb_src})')
            else:
                add('capture: binary dir', 'PASS' if build_auto else 'WARN', f'{eff_tb} (from {tb_src}) -- ' + ('does not exist yet; the scope-ON build creates it' if build_auto else 'not found from here'))
        ytb = _yaml_testbench_folder(mb.get('yaml'))
        if eff_tb and ytb and (not tb_src.startswith('YAML')) and (Path(ytb).expanduser() != Path(eff_tb).expanduser()):
            stale = '' if Path(ytb).expanduser().exists() else ' AND that path does not exist -- stale value; harmless here but a direct measure.py --yaml run would use it'
            add('capture: binary dir vs YAML', 'WARN', f'OVERRIDES {Path(str(mb["yaml"])).name} testbench_folder {ytb} -> --cuphy {eff_tb}{stale}')
    return hard_ok


def _check_build_scope(ctx: Ctx, add: Add) -> bool:
    """Whether the built binaries carry the right NVTX scope: ON for captures,
    OFF for latency, and never one folder serving both."""
    exp, need_captures, need_latency, build_auto = ctx.exp, ctx.need_captures, ctx.need_latency, ctx.build_auto
    hard_ok = True
    if build_auto:
        cmd, _ = _adapter(exp).build_cmd(exp, True)
        add('build: auto-recompile', 'PASS' if cmd else 'WARN', 'scope ON for captures / OFF for latency' if cmd else 'build.enabled but no build_script/scope_*_cmd set')
    else:
        if exp.get('driver') == 'measure':
            cap_blk = exp.get('measure') or {}
            cap_tb = binary_dir(cap_blk) or _yaml_testbench_folder(cap_blk.get('yaml'))
            need_scope = bool(exp.get('nvtx_range') and (not exp.get('capture_range')))
            if need_captures:
                cs = _adapter(exp).verify_scope(exp, cap_tb)
                if cs is True:
                    add('build: capture scope', 'PASS', 'scope ON (NVTX capture)')
                else:
                    if cs is False:
                        add('build: capture scope', 'FAIL' if need_scope else 'WARN', 'scope OFF -- captures need -DENABLE_CUPHY_PHY_SCOPE=ON for CUPHY_PHY_CHANNELS')
                        if need_scope:
                            hard_ok = False
                    else:
                        add('build: capture scope', 'WARN', f'testbench binary not found under {cap_tb}')
            if need_latency:
                ls = exp.get('latency_sweep') or {}
                lat_tb = binary_dir(ls) or _yaml_testbench_folder(ls.get('yaml'))
                lsc = _adapter(exp).verify_scope(exp, lat_tb)
                if lsc is True:
                    add('build: latency scope', 'WARN', 'scope ON -- perturbs latency; use a build WITHOUT -DENABLE_CUPHY_PHY_SCOPE for the latency sweep')
                else:
                    if lsc is False:
                        add('build: latency scope', 'PASS', 'scope OFF (clean latency)')
                    else:
                        add('build: latency scope', 'WARN', f'testbench binary not found under {lat_tb}')
                if need_captures and cap_tb and lat_tb and (Path(cap_tb).expanduser() == Path(lat_tb).expanduser()) and need_scope:
                                    add('build: two builds', 'FAIL', 'latency and capture use the SAME testbench folder; the scope cannot be ON (capture) and OFF (latency) in one binary -- point latency_sweep.cuphy at a no-scope build')
                                    hard_ok = False
    return hard_ok


def _check_config_scalars(ctx: Ctx, add: Add) -> bool:
    """Scalars that shape the analysis rather than the capture."""
    exp = ctx.exp
    hard_ok = True
    v = exp.get('slot_budget_us')
    # This is the slot PERIOD used to window duty cycle / end slack, not a
    # deadline: the D axis takes a per-channel deadline from the latency
    # sweep's `constraints` block (see utilization_analyzer._CHANNEL_TO_CONSTRAINT).
    add('config: slot_budget_us', 'PASS' if v else 'WARN',
        f'{v} (slot period for duty-cycle windowing; deadlines are per-channel from the sweep)'
        if v else 'unset (affects duty cycle / end slack windowing)')
    pk = exp.get('peak_dram_bw_gbps')
    add('config: peak_dram_bw_gbps', 'PASS', str(pk) if pk else 'auto-derived from nsys/ncu reports')
    return hard_ok


def _check_sm_budget(alloc: Dict[str, Any], add: Add) -> bool:
    """Whether each SM cap is one the device can actually give out.

    The caps are per-channel ratios, not slices of one shared budget: each one
    becomes its own subcontext with its own exec-affinity partition, so under
    MPS the total across subcontexts routinely exceeds the GPU's SM count on
    purpose and the run is correct. Only a SINGLE cap wider than the device is
    a problem, and not a fatal one -- the testbench clamps it ("SM target (100)
    capped by maxSmCount (82)") and carries on. What the clamp costs is the
    ratio: a 74:100 split measured on an 82-SM part is really 74:82, so warn
    rather than fail.

    This is never a hard check. ``CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY`` during
    a run comes from MPS daemon startup racing a previous run's teardown, not
    from cap arithmetic; retrying the run is what fixes that.
    """
    total = alloc.get('total_sms')
    caps = {k: v for k, v in (alloc.get('channels') or {}).items() if v}
    if not total or not caps:
        return True
    total = int(total)
    used = sum(int(v) for v in caps.values())
    split = ' + '.join(f'{k} {v}' for k, v in caps.items())
    widest_ch, widest = max(caps.items(), key=lambda kv: int(kv[1]))
    widest = int(widest)
    if widest > total:
        over = [f'{k} {v}' for k, v in caps.items() if int(v) > total]
        add('sm_allocation: budget', 'WARN',
            f'{", ".join(over)} exceed(s) total_sms {total} -- the testbench '
            f'clamps each to {total}, so the ratio you measure is not the '
            f'ratio configured here; scale the caps if the split matters')
    elif used > total:
        add('sm_allocation: budget', 'PASS',
            f'widest cap {widest_ch} {widest}/{total} SMs; caps sum to {used} '
            f'across {len(caps)} subcontexts, oversubscribed on purpose under '
            f'MPS ({split})')
    else:
        add('sm_allocation: budget', 'PASS', f'{used}/{total} SMs ({split})')
    return True


def _check_explicit_targets(exp: Dict[str, Any], order: Optional[List[str]],
                            yaml_name: str, add: Add) -> bool:
    """Whether each hand-written ``--target`` has one value per sub-context.

    measure.py rejects a target whose arity does not match the isolation
    strategy the YAML selects ("The number of arguments for --target does no
    match ..."), and it does so after the clocks have been pinned and the
    testbench launched. The arity is knowable here: it is the length of the
    sub-context order derived from the same YAML. Checking it turns a failure
    partway into a sweep into a row in this table.
    """
    ok = True
    derived, _o, _y, _m = _sm_allocation_target(exp, (exp.get('measure') or {}).get('yaml'))
    for blk_name in ('measure', 'latency_sweep'):
        raw = (exp.get(blk_name) or {}).get('target')
        if not raw:
            continue
        vals = str(raw).split()
        if order and len(vals) != len(order):
            add(f'{blk_name}: target', 'FAIL',
                f'{len(vals)} values [{" ".join(vals)}] but {yaml_name} selects '
                f'{len(order)} sub-contexts {order} -- measure.py rejects this; '
                f'drop {blk_name}.target to let sm_allocation derive it, or give '
                f'one value per context')
            ok = False
        else:
            # The adapter writes the derived split into the block before this
            # runs, so a value here is not proof that a person put it there.
            how = ('derived from sm_allocation' if derived and vals == list(derived)
                   else 'set in the experiment, wins over sm_allocation')
            add(f'{blk_name}: target', 'PASS',
                f'[{" ".join(vals)}] {how}' + (f' for {order}' if order else ''))
    return ok


def _check_sm_allocation(ctx: Ctx, add: Add) -> bool:
    """The derived --target SM split, and whether it overrides the YAML."""
    exp = ctx.exp
    hard_ok = True
    alloc = exp.get('sm_allocation')
    if alloc and exp.get('driver') == 'measure':
            m = exp.get('measure') or {}
            yaml_path = m.get('yaml') or (exp.get('latency_sweep') or {}).get('yaml')
            yaml_name = Path(yaml_path).name if yaml_path else 'YAML'
            tgt, order, yaml_t, missing = _sm_allocation_target(exp, yaml_path)
            caps = sorted((str(k).upper() for k, v in (alloc.get('channels') or {}).items() if v))
            # A target written into a driver block wins over sm_allocation
            # (see CuBBAdapter.apply_sm_allocation), so report that one --
            # otherwise this row names a --target the run will not use.
            hard_ok &= _check_explicit_targets(exp, order, yaml_name, add)
            hard_ok &= _check_sm_budget(alloc, add)
            if not order:
                add('sm_allocation', 'WARN', f'could not derive sub-context order from {yaml_name}')
            elif all((exp.get(b) or {}).get('target') for b in ('measure', 'latency_sweep')):
                pass
            else:
                if tgt is None:
                    add('sm_allocation', 'FAIL', f'channels {caps} miss SM caps for required contexts {order} (no {yaml_name} fallback)')
                    hard_ok = False
                else:
                    sm_str = ' '.join(tgt)
                    yaml_str = ' '.join(yaml_t) if yaml_t else '(none)'
                    def _as_ints(xs: Optional[List[str]]) -> List[int]:
                        out = []
                        for x in xs or []:
                            try:
                                out.append(int(x))
                            except (TypeError, ValueError):
                                return []
                        return out
                    if missing:
                        add('sm_allocation', 'WARN', f'no cap for {missing}; using {yaml_name} value -> --target [{sm_str}] (order {order})')
                    else:
                        if yaml_t and _as_ints(tgt) == _as_ints(yaml_t):
                            add('sm_allocation', 'PASS', f'in sync with {yaml_name} target [{sm_str}] (order {order})')
                        else:
                            add('sm_allocation', 'WARN', f'OVERRIDES {yaml_name} target [{yaml_str}] -> --target [{sm_str}] (order {order})')
    return hard_ok


# Order is the printed order of the table, and matches the original body.
_CHECKS: Tuple[Callable[[Ctx, Add], bool], ...] = (
    _check_python_deps,
    _check_nsys,
    _check_ncu,
    _check_gpu,
    _check_gpu_available,
    _check_power_sampling,
    _check_pcsampling,
    _check_parity,
    _check_nvtx_scope,
    _check_pass_configs,
    _check_power_limit_range,
    _check_test_vectors,
    _check_latency_sweep,
    _check_capture_binary_dir,
    _check_build_scope,
    _check_config_scalars,
    _check_sm_allocation,
)


#: The WARN and FAIL rows from the most recent :func:`preflight`, kept for
#: :func:`recap`.
LAST_PROBLEMS: List[Tuple[str, str, str]] = []


def recap() -> None:
    """Print what preflight found wrong, for a caller that has since printed
    enough of its own output to bury the Step 0 table.

    A dry run is the case that needs this: preflight runs first and the plan
    follows it, so on a full sweep the rows that need acting on are a few
    hundred lines above where the command finishes. The table stays where it
    is -- it is the complete record, and the detail belongs next to the check
    that produced it -- and this repeats only the part there is something to
    do about.
    """
    fails = [r for r in LAST_PROBLEMS if r[1] == 'FAIL']
    warns = [r for r in LAST_PROBLEMS if r[1] == 'WARN']
    if not (fails or warns):
        return
    _section('preflight: what needs fixing')
    if fails:
        w = max(len(r[0]) for r in fails)
        for name, _status, detail in fails:
            print(f'  FAIL  {name.ljust(w)}  {detail}')
    if warns:
        # Named but not detailed: a WARN does not stop the run, so the reader
        # needs to know it happened and where to look, not to re-read it.
        print(f'  WARN  {len(warns)} (see Step 0): '
              f'{", ".join(n for n, _s, _d in warns)}')
    if fails:
        _log(f'{len(fails)} hard check(s) FAILED. Nothing above this line ran '
             f'-- fix these first, or pass --skip-preflight to override.')


def preflight(exp: Dict[str, Any], *, need_captures: bool, need_latency: bool,
              build_auto: bool = False, install_deps: bool = True,
              pcs_build: bool = False, force_build: bool = False,
              dry_run: bool = False) -> bool:
    """Print a PASS/WARN/FAIL table. Return False if a HARD check fails.

    When ``install_deps`` is set, missing python dependencies are pip-installed
    into the running interpreter before being re-checked.
    """
    _section('Step 0: preflight')
    ctx = Ctx(exp=exp, need_captures=need_captures, need_latency=need_latency,
              build_auto=build_auto, install_deps=install_deps,
              pcs_build=pcs_build, force_build=force_build, dry_run=dry_run)
    rows: List[Tuple[str, str, str]] = []

    def add(name: str, status: str, detail: str = '') -> None:
        rows.append((name, status, detail))

    hard_ok = True
    for check in _CHECKS:
        # Every check runs even after one fails: the point of the table is to
        # show everything wrong in one pass, not to stop at the first problem.
        hard_ok = check(ctx, add) and hard_ok

    w = max((len(r[0]) for r in rows))
    for name, status, detail in rows:
        print(f'  {name.ljust(w)}  {status:4}  {detail}')
    LAST_PROBLEMS[:] = [r for r in rows if r[1] in ('WARN', 'FAIL')]
    if not hard_ok:
        _log('PREFLIGHT FAILED (hard checks). Fix the FAIL rows, or pass --skip-preflight to override.')
    return hard_ok


def main(argv: Optional[List[str]] = None) -> int:
    """Check this host against an experiment, and do nothing else.

    Builds nothing and installs nothing -- run_all does both when it runs this
    table itself. Exits 2 when a hard check fails, the code run_all uses.
    """
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    ap.add_argument('--experiment', required=True, help='experiment JSON to check against')
    ap.add_argument('--sdk-root', default=None, help='SDK checkout, when the experiment does not name one')
    ap.add_argument('--skip-latency', action='store_true', help='leave out what the latency sweep needs')
    ap.add_argument('--skip-captures', action='store_true', help='leave out what the metric captures need')
    args = ap.parse_args(argv)
    exp = rcs._load_experiment(args.experiment, sdk_root=args.sdk_root)
    ok = preflight(exp, need_captures=not args.skip_captures,
                   need_latency=not args.skip_latency,
                   build_auto=bool((exp.get('build') or {}).get('enabled')),
                   install_deps=False, pcs_build=False, dry_run=True)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
