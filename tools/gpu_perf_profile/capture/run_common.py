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

"""Helpers shared by ``run_all.py`` and ``preflight.py``.

This module exists because Step 0 was extracted out of ``run_all.py``: the
preflight checks and the orchestrator both need to log, locate binaries, read a
measure YAML, and work out what a build command should be. Putting that layer
here is what lets the two import each other's needs without a cycle
(``run_all`` imports ``preflight``, never the reverse).

Nothing here orchestrates anything or holds state. Three groups:

* **logging** -- ``_log`` / ``_section``, the run transcript format.
* **experiment + YAML resolution** -- reading the merged ``config:`` mapping the
  way ``measure/cli.py`` does, and resolving the SM-allocation target.
* **build resolution** -- turning the experiment's ``build`` block into a
  concrete command, and answering whether a built binary actually carries the
  ``CUPHY_PHY_CHANNELS`` NVTX scope.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Callable, Dict, Iterator, List, Optional, Tuple)

from .. import _layout

_HERE = Path(__file__).resolve().parent

# The names of the two things the build/scope helpers below need to know about
# a workload -- what its executable is called, and what NVTX literal proves the
# scope was compiled into it -- used to be module constants here, defaulted to
# cuBB's. Parameters with a default are not a boundary: a customer's adapter
# that did not override them got cuBB's silently, and got "binary not found"
# with no indication that the framework had been looking for someone else's
# executable. They are now required arguments, supplied from the adapter.
#
# The one workload word left in this file is the experiment schema's own,
# below.


#: What an experiment block calls the workload's build directory. ``cuphy`` is
#: cuBB's spelling and every experiment JSON in the repository uses it;
#: ``binary_dir`` is the workload-neutral name new ones should use. Accepting
#: both is what lets the schema be renamed without a flag day.
BINARY_DIR_KEYS: Tuple[str, ...] = ('binary_dir', 'cuphy')


def binary_dir(block: Optional[Dict[str, Any]]) -> Optional[str]:
    """The workload build directory named by an experiment block, or None."""
    for key in BINARY_DIR_KEYS:
        val = (block or {}).get(key)
        if val:
            return str(val)
    return None


def set_binary_dir(block: Dict[str, Any], value: str) -> None:
    """Point an experiment block at *value*, keeping the spelling it uses.

    The build steps rewrite this key after compiling, so that the captures run
    against the tree that was just built. Writing a fixed key would silently
    orphan the one the experiment actually declared -- the block would end up
    with both, and which one won would depend on read order.
    """
    for key in BINARY_DIR_KEYS:
        if block.get(key):
            block[key] = value
            return
    block[BINARY_DIR_KEYS[0]] = value


# --------------------------------------------------------------------------
# run transcript
# --------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _section(title: str) -> None:
    bar = '======================================================================'
    print(f'\n{bar}\n== {title}\n{bar}', flush=True)


#: Every step's elapsed time, in the order they ran, for the end-of-run
#: summary. Module-level rather than passed around because the steps are
#: declared in more than one module -- ``run_all`` owns the capture side and
#: an extension declares its own -- and a summary that only covered
#: whichever module happened to own the list would be worse than none.
_TIMINGS: List[Tuple[str, float]] = []


def _fmt_dur(secs: float) -> str:
    """Human-friendly duration, e.g. '0.42s', '12.3s', '1m23.4s', '1h02m'."""
    if secs < 60:
        return f'{secs:.2f}s'
    m, s = divmod(secs, 60)
    if m < 60:
        return f'{int(m)}m{s:04.1f}s'
    h, m = divmod(int(m), 60)
    return f'{h}h{m:02d}m{s:04.1f}s'


@contextmanager
def _timed(label: str) -> Iterator[None]:
    """Time a step, print its elapsed time when it completes, and record it
    for the end-of-run summary."""
    t0 = time.time()
    try:
        yield
    finally:
        dt = time.time() - t0
        _TIMINGS.append((label, dt))
        print(f"[{time.strftime('%H:%M:%S')}] ---- step '{label}' completed "
              f'in {_fmt_dur(dt)} ----', flush=True)


def _print_timing_summary(total: float) -> None:
    _section('timing summary')
    if _TIMINGS:
        w = max((len(name) for name, _ in _TIMINGS))
        for name, dt in _TIMINGS:
            print(f'  {name.ljust(w)}  {_fmt_dur(dt):>10}')
        print(f"  {'-' * (w + 12)}")
    print(f"  {'total'.ljust(max((len(n) for n, _ in _TIMINGS), default=5))}  {_fmt_dur(total):>10}")


# --------------------------------------------------------------------------
# post-analysis steps
# --------------------------------------------------------------------------
#
# The machinery, not the steps. A step is declared as data and run by
# _run_step, so the module that owns a step needs nothing from the module that
# runs it -- which is what lets the steps live in more than one place without
# an import cycle. ``run_all`` declares the ones it can always run; anything
# that needs a half of the tool which may not be installed declares its own.
#
# Every step is the same shape: announce a section, build an argv for a
# sibling script, echo it, run it, and react to the return code. Hand-written
# copies of that skeleton had drifted into slightly different opinions about
# when to check a prerequisite and how to word a failure, and -- worse -- the
# run's exit-code policy was spread across them. Declaring the steps as data
# puts that policy in one readable place.
#
# Prerequisites are per-step rather than universal on purpose: the dashboard
# is handed the document path and left to fail on its own terms, which is why
# its `prereq` is None.

#: Best-effort. A failure is logged and the run continues, because a missing
#: dashboard does not invalidate the measurement.
ADVISORY = 'advisory'
#: The step decides whether the run's numbers can be trusted, so a failure --
#: including being unable to run at all -- returns False and makes the caller
#: exit non-zero.
GATE = 'gate'
#: The step's output is part of what the run promises, so a failure makes the
#: run exit non-zero -- but later steps still run, and the numbers stand.
REQUIRED = 'required'


@dataclass(frozen=True)
class StepCtx:
    """Everything a step needs to build its command line.

    Populated once in ``main`` after the analysis has produced the document,
    so a step never reaches back into ``args`` or into the mutable experiment
    dict. Steps needing more than this subclass it rather than widening it,
    which keeps both the options and the artifacts of a half of the tool out
    of the half that ships.
    """

    measurement_json: Path
    run_dir: Path
    label: str
    dry_run: bool = False


@dataclass(frozen=True)
class Step:
    """One post-analysis step, declared rather than coded.

    ``timing`` is separate from ``title`` because the end-of-run timing summary
    uses a short label while the section banner spells the step out.
    """

    tag: str                                        # '4b', '4c', ... '5'
    title: str                                      # section banner text
    timing: str                                     # timing-summary label
    script: str                                     # sibling script to run
    argv: Callable[[StepCtx], List[str]]
    policy: str = ADVISORY
    prereq: Optional[Callable[[StepCtx], Path]] = None
    on_missing: Optional[Callable[[StepCtx, Path], None]] = None
    on_ok: Optional[Callable[[StepCtx], None]] = None
    on_fail: Optional[Callable[[StepCtx, int], None]] = None


def _run_step(step: Step, ctx: StepCtx) -> bool:
    """Run one step. Returns False when a GATE or REQUIRED step failed.

    The command is echoed before anything else, including under --dry-run, so
    the printed plan is the same command that would really be executed.
    """
    with _timed(step.timing):
        _section(f'Step {step.tag}: {step.title}')
        script = _layout.find(step.script[:-3])
        if script is None:
            _log(f'[skip] {step.script} is not installed')
            return True
        cmd = _layout.command(step.script[:-3]) + step.argv(ctx)
        _log('$ ' + ' '.join(shlex.quote(c) for c in cmd))
        if ctx.dry_run:
            return True
        prereq = step.prereq(ctx) if step.prereq else None
        if prereq is not None and not prereq.exists():
            if step.on_missing:
                step.on_missing(ctx, prereq)
            # A GATE that cannot even run has not established anything, so it
            # must fail rather than pass silently.
            return step.policy == ADVISORY
        rc = subprocess.run(cmd, env=_layout.env()).returncode
        if rc == 0:
            if step.on_ok:
                step.on_ok(ctx)
            return True
        if step.on_fail:
            step.on_fail(ctx, rc)
        return step.policy == ADVISORY


def _which(name: str) -> Optional[str]:
    return shutil.which(name)


# --------------------------------------------------------------------------
# experiment + measure-YAML resolution
# --------------------------------------------------------------------------


def _read_yaml_cfg(yaml_path: Optional[str]) -> Dict[str, Any]:
    """Best-effort read of a measure YAML's merged config mapping.

    Mirrors measure/cli.py: top-level keys are merged with the nested
    ``config:`` section, with ``config:`` winning on conflicts.
    """
    if not yaml_path or not Path(yaml_path).expanduser().exists():
        return {}
    try:
        import yaml
        raw = yaml.safe_load(Path(yaml_path).expanduser().read_text()) or {}
    except Exception:
        return {}
    root = raw.get('measure') if isinstance(raw.get('measure'), dict) else raw
    if not isinstance(root, dict):
        return {}
    cfg = {}
    if isinstance(root.get('config'), dict):
        cfg.update({k: v for k, v in root.items() if k!= 'config'})
        cfg.update(root['config'])
        return cfg
    cfg.update(root)
    return cfg


_YAML_ALIASES: Dict[str, Tuple[str, ...]] = {'cuphy': ('cuphy', 'testbench_folder'), 'vectors': ('vectors', 'testvectors_folder')}


def _yaml_value(yaml_path: Optional[str], cli_key: str) -> Optional[str]:
    """Resolve a CLI key\'s value from a measure YAML, honoring aliases."""
    cfg = _read_yaml_cfg(yaml_path)
    for k in _YAML_ALIASES.get(cli_key, (cli_key,)):
        if cfg.get(k):
            return str(cfg[k])
    return None


def _yaml_testbench_folder(yaml_path: Optional[str]) -> Optional[str]:
    """Best-effort read of testbench_folder (-> --cuphy) from a measure YAML."""
    return _yaml_value(yaml_path, 'cuphy')


def _truthy(cfg: Dict[str, Any], key: str, default: bool=False) -> bool:
    v = cfg.get(key, default)
    if isinstance(v, str):
        return v.strip().lower() in ['1', 'true', 'yes', 'on']
    return bool(v)


def _sm_context_order(yaml_cfg: Dict[str, Any]) -> List[str]:
    # irreducible cflow, using cdg fallback
    """Channels that occupy a --target slot, in the exact order measure.py
    requires (mirrors measure/cli.py ``selected_channels``: PRACH, PDCCH,
    PUCCH, PDSCH, PUSCH, SSB, SRS, MAC, MAC2)."""
    c = yaml_cfg
    order = []
    if _truthy(c, 'prach') and _truthy(c, 'prach_isolate'):
            order.append('PRACH')
    if _truthy(c, 'pdcch') and _truthy(c, 'pdcch_isolate'):
            order.append('PDCCH')
    if _truthy(c, 'pucch') and _truthy(c, 'pucch_isolate'):
            order.append('PUCCH')
    if not _truthy(c, 'no_pdsch'):
        order.append('PDSCH')
    if not _truthy(c, 'no_pusch'):
        order.append('PUSCH')
    if _truthy(c, 'ssb') and _truthy(c, 'ssb_isolate'):
            order.append('SSB')
    if _truthy(c, 'srs_isolate'):
        order.append('SRS')
    if _truthy(c, 'mac'):
        order.append('MAC')
    try:
        if int(c.get('mac2', 0) or 0) > 0:
            order.append('MAC2')
    except (TypeError, ValueError):
        pass
    return order


def _yaml_target_list(yaml_path: Optional[str]) -> Optional[List[str]]:
    """The YAML\'s positional ``target`` (SM-per-sub-context) as a string list."""
    t = _read_yaml_cfg(yaml_path).get('target')
    if t is None:
        return
    if isinstance(t, (list, tuple)):
        return [str(x) for x in t]
    return [str(x) for x in str(t).split()]


def _sm_allocation_target(exp: Dict[str, Any], yaml_path: Optional[str]) -> Tuple[Optional[List[str]], List[str], Optional[List[str]], List[str]]:
    """Build the positional ``--target`` list from ``sm_allocation`` in the
    order measure.py requires.

    Returns ``(target | None, order, yaml_target | None, missing_channels)``.
    ``target`` is None when it can't be built (a required context has neither
    an sm_allocation cap nor a YAML fallback). ``missing_channels`` are the
    contexts that fell back to the YAML value.
    """
    alloc = exp.get('sm_allocation') or {}
    caps = {str(k).upper(): v for k, v in (alloc.get('channels') or {}).items() if v}
    order = _sm_context_order(_read_yaml_cfg(yaml_path))
    yaml_t = _yaml_target_list(yaml_path)
    if not order or not caps:
        return (None, order, yaml_t, [])
    out = []
    missing = []
    ok = True
    for i, ch in enumerate(order):
        if ch in caps:
            out.append(str(int(caps[ch])))
        else:
            if yaml_t and i < len(yaml_t):
                out.append(str(yaml_t[i]))
                missing.append(ch)
            else:
                ok = False
                missing.append(ch)
    return (out if ok else None, order, yaml_t, missing)


# --------------------------------------------------------------------------
# build command resolution
# --------------------------------------------------------------------------


def _scope_build_dir(exp: Dict[str, Any], scope_on: bool) -> Optional[str]:
    """Build dir for a scope: scope_on/off_build_dir, else shared build_dir."""
    b = exp.get('build') or {}
    key = 'scope_on_build_dir' if scope_on else 'scope_off_build_dir'
    return b.get(key) or b.get('build_dir')


def _build_testbench_folder(exp: Dict[str, Any], scope_on: bool) -> Optional[str]:
    d = _scope_build_dir(exp, scope_on)
    if not d:
        return
    sub = (exp.get('build') or {}).get('testbench_subdir', 'testBenches')
    return str(Path(d) / sub)


def _build_cmd(exp: Dict[str, Any], scope_on: bool,
               bin_name: Optional[str] = None,
               scope_define: str = '-DENABLE_CUPHY_PHY_SCOPE'
               ) -> tuple[Optional[str], Optional[str]]:
    """Return (shell_cmd, workdir) to (re)build the testbench, or (None, None).

    Prefers explicit ``scope_on_cmd`` / ``scope_off_cmd`` templates; otherwise
    builds from ``build_script`` + ``args``, auto-targets the per-scope build
    dir via ``--build_dir`` (so the scoped and no-scope builds land in distinct
    trees), and appends an explicit ``-DENABLE_CUPHY_PHY_SCOPE=ON|OFF`` (explicit
    OFF flips a cached ON config).
    """
    b = exp.get('build') or {}
    workdir = b.get('workdir')
    if scope_on and b.get('scope_on_cmd'):
        return (str(b['scope_on_cmd']), workdir)
    if not scope_on and b.get('scope_off_cmd'):
        return (str(b['scope_off_cmd']), workdir)
    script = b.get('build_script')
    if not script:
        return (None, None)
    define = b.get('scope_cmake_define', scope_define)
    val = 'ON' if scope_on else 'OFF'
    default_args = (['--targets', bin_name] if bin_name else [])
    args = [str(a) for a in b.get('args') or default_args]
    pre = [str(script)]
    bdir = _scope_build_dir(exp, scope_on)
    if bdir and '--build_dir' not in args and ('-b' not in args):
                pre += ['--build_dir', str(bdir)]
    parts = pre + args + ['--', f'{define}={val}']
    return (' '.join((shlex.quote(x) for x in parts)), workdir)


def _find_testbench_bin(folder: Optional[str], bin_name: str) -> Optional[Path]:
    """Locate the workload's executable under its build folder.

    *bin_name* comes from the adapter and has no default, so a workload that
    has not said what its binary is called gets a TypeError here rather than a
    search for cuBB's.
    """
    if not folder:
        return
    base = Path(folder).expanduser()
    if not base.exists():
        return
    cands = [base / bin_name / bin_name, base / bin_name]
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    for c in base.rglob(bin_name):
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def _binary_has_scope(folder: Optional[str], scope_literal: str,
                      bin_name: str) -> Optional[bool]:
    """Whether the workload's binary was built with its NVTX scope compiled in.

    True or False when the binary can be found, None when it cannot -- three
    outcomes, because "not built with the scope" and "not built" call for
    different things from the person reading preflight.

    The test is a string scan of the executable: the scope literal only gets
    compiled in when the scope is enabled, so its presence is a reliable
    discriminator without running anything. Both the literal and the
    executable name are the workload's, and neither has a default here.
    """
    exe = _find_testbench_bin(folder, bin_name)
    if exe is None:
        return
    try:
        rc = subprocess.run(['grep', '-al', scope_literal, str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode
    except Exception:
        return None
    return rc == 0
