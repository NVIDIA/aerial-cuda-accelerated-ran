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

"""Per-workload behavior for the GPU-utilization orchestrator.

The orchestrator (``run_all.py`` -> ``run_capture_sweep.py``) is workload
agnostic in shape -- sweep a load axis, capture N nsys passes plus one ncu
report per load point, assemble a manifest, analyze -- but every *value* it
needs to do that is workload specific: which binary to build, which NVTX range
gates the capture, which kernels are pacing padding rather than work, how a
latency sweep is driven and parsed, and how SM partitioning is expressed.

Those values used to be cuBB constants spread across three modules. A
``WorkloadAdapter`` collects them behind one interface so a second workload can
be driven by the same control flow. The experiment JSON selects one with a
top-level ``"workload"`` key; absent, it is ``"cubb"``, so every existing
experiment file keeps working untouched.

The adapter that ships here is :class:`CuBBAdapter` -- the NVIDIA Aerial
cuBB / cuPHY testbench driven via ``measure.py``. It is pure delegation to
the pre-existing helpers in ``run_common`` / ``run_capture_sweep``, so the
commands it produces are byte-identical to what the tool emitted before the
adapter existed. Others register themselves through :func:`register` when
their module is installed alongside this one.

Design rule for the wiring: an adapter supplies workload-specific *values* and
whole commands, but does not own the orchestrator's control flow. Where moving
a decision into the adapter would have meant restructuring the
``run_all`` / ``run_capture_sweep`` bodies, the call site stays put and asks the
adapter for the value it needs instead.
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.adapters.workload_adapters')

import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import os

from ...common import layers as L

_HERE = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


#: A pattern name reduced to something safe in a path. Defined in ``layers``
#: because the measurement layer resolves the same slugs when it reads a sweep,
#: and neither layer may import the other.
pattern_slug = L.pattern_slug


#: Longest run-directory name a joined pattern list may produce. Well inside
#: the 255-byte filesystem limit, with room for the prefix and timestamp the
#: caller adds. A longer list is truncated and fingerprinted rather than
#: silently clipped, so two different sweeps cannot land in the same directory.
_MAX_SLUG_JOIN = 96


#: The GPUs an experiment can name, by chip: the nsys pass-config family the
#: chip takes, and the boards it ships in with the name each one reports to
#: ``nvidia-smi --query-gpu=name``. A board missing from here can still be
#: measured; preflight just cannot confirm the experiment was written for it.
GPU_PARTS: Dict[str, Dict[str, Any]] = {
    'gb20b': {'family': 'gb20y', 'boards': {
        'dgxspark': ('NVIDIA GB10',),
    }},
    'gb203': {'family': 'gb20x', 'boards': {
        'rtxpro4500': ('NVIDIA RTX PRO 4500 Blackwell',
                       'NVIDIA RTX PRO 4500 Blackwell Server Edition'),
        'rtx5080': ('NVIDIA GeForce RTX 5080',),
    }},
}

#: What the single ``gpu`` field of older experiments meant, as (chip, board).
#: It held a chip in some files and a board in others.
_LEGACY_GPU: Dict[str, Tuple[str, Optional[str]]] = {
    'gb10': ('gb20b', 'dgxspark'),
    'gb20b': ('gb20b', None),
    'gb203': ('gb203', None),
    'rtx4500': ('gb203', 'rtxpro4500'),
    'rtx5080': ('gb203', 'rtx5080'),
}


def experiment_identity(exp: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """The experiment's ``chip``, ``board`` and ``family``, lower-cased.

    Read from the fields of those names, else from the legacy ``gpu`` field.
    ``family`` defaults to the chip's entry in :data:`GPU_PARTS`.
    """
    chip, board = exp.get('chip'), exp.get('board')
    if not chip and exp.get('gpu'):
        legacy = str(exp['gpu']).lower()
        chip, legacy_board = _LEGACY_GPU.get(legacy, (legacy, None))
        board = board or legacy_board
    chip = str(chip).lower() if chip else None
    board = str(board).lower() if board else None
    family = exp.get('family') or (GPU_PARTS.get(chip or '') or {}).get('family')
    return {'chip': chip, 'board': board,
            'family': str(family).lower() if family else None}


def identity_slug(exp: Dict[str, Any]) -> str:
    """``<chip>-<board>``, or the chip alone, as run labels spell it."""
    ident = experiment_identity(exp)
    return '-'.join(pattern_slug(p) for p in (ident['chip'], ident['board']) if p)


def board_for_name(name: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """``(chip, board)`` for a device name from :data:`GPU_PARTS`, else Nones."""
    want = (name or '').strip().lower()
    for chip, part in GPU_PARTS.items():
        for board, names in part['boards'].items():
            if want in (n.lower() for n in names):
                return chip, board
    return None, None


def join_pattern_slugs(names: Sequence[Any]) -> str:
    """Every pattern in one path component: ``200mhz16l64abfp9-400mhz16l32abfp9``.

    A run covering several patterns has no single pattern name, so the folder
    is named after the set.
    """
    slugs = [pattern_slug(n) for n in names if n not in (None, '')]
    if not slugs:
        return 'nopattern'
    joined = '-'.join(slugs)
    if len(joined) <= _MAX_SLUG_JOIN:
        return joined
    import hashlib
    digest = hashlib.sha1('-'.join(slugs).encode('utf-8')).hexdigest()[:8]
    return f'{len(slugs)}pat-{digest}'


# ---------------------------------------------------------------------------
# common in-memory latency form
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LatencyPoint:
    """One load point's latency distribution, workload independent.

    ``samples_us`` is keyed by the *channel* (cuBB) or *stage* (RU) name that
    the analyzer will later look up, mapping to whatever samples the driver
    reported. ``median_us`` / ``p99_us`` are convenience summaries and may be
    ``None`` when the driver does not report them.
    """

    key: str                                  # sweep-JSON key, e.g. '05+00'
    load_point: int                           # integer load-point identity
    samples_us: Dict[str, List[float]] = field(default_factory=dict)
    median_us: Optional[float] = None
    p99_us: Optional[float] = None

    def is_empty(self) -> bool:
        """Whether this point captured no latency samples at all."""
        return not any(self.samples_us.get(k) for k in self.samples_us)


@dataclass(frozen=True)
class LatencySweep:
    """A parsed latency sweep: per-load-point distributions plus deadlines.

    ``constraints`` carries the per-channel deadline map in the same shape the
    analyzer's sweep schema uses. ``metadata`` is free-form provenance that the
    adapter may want preserved when it re-serializes the sweep.
    """

    points: Dict[str, LatencyPoint] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def empty_keys(self) -> List[str]:
        """The keys of every point that captured no samples."""
        return sorted(k for k, p in self.points.items() if p.is_empty())


def _percentile(sorted_samples: Sequence[float], pct: float) -> Optional[float]:
    """Linear-interpolated percentile of an already-sorted sequence.

    Only for the convenience summaries on :class:`LatencyPoint`; the analyzer
    does its own statistics from the full sample lists.
    """
    if not sorted_samples:
        return None
    if len(sorted_samples) == 1:
        return float(sorted_samples[0])
    pos = (pct / 100.0) * (len(sorted_samples) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_samples) - 1)
    frac = pos - lo
    return float(sorted_samples[lo] * (1.0 - frac) + sorted_samples[hi] * frac)


# ---------------------------------------------------------------------------
# the interface
# ---------------------------------------------------------------------------

class WorkloadAdapter:
    """What the orchestrator must know to drive one workload.

    Subclasses override the methods below. The grouping mirrors the pipeline:
    identification, pacing kernels, NVTX gating, the slot pattern, load points,
    capture commands, build + scope resolution, the latency sweep, SM
    partitioning, and per-channel isolation.

    Every method takes the experiment dict (``exp``) rather than holding state,
    matching the rest of the tool: the experiment is the single source of truth
    and is mutated in place by the orchestrator as it resolves paths.
    """

    # --- identification ----------------------------------------------------

    name: str = 'base'
    """Value of the experiment's ``workload`` key that selects this adapter."""

    description: str = 'abstract workload'
    """One line for the run transcript."""

    def describe(self, exp: Dict[str, Any]) -> str:
        """One-line summary for the run header."""
        return self.description

    # --- pacing / delay kernels (item 1) -----------------------------------

    def delay_kernel_patterns(self, exp: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
        """Regexes matching kernels that pad the timeline but do no work.

        Consumed by ``nsys_slot_metrics`` to trim leading/trailing pacing
        kernels out of the analysis window. An empty tuple means "this workload
        has no identifiable pacing kernels", which disables trimming.
        """
        raise NotImplementedError

    def delay_kernel_rx(self, exp: Optional[Dict[str, Any]] = None) -> re.Pattern:
        """Compiled :meth:`delay_kernel_patterns`, for ``nsys_slot_metrics``.

        Always a real pattern (a never-matching one when the workload has no
        named pacing kernel), so it is safe to pass to any ``delay_rx``
        parameter there.
        """
        from ...measure import nsys_slot_metrics as nsm
        return nsm.compile_delay_rx(self.delay_kernel_patterns(exp))

    def infra_kernel_patterns(self, exp: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
        """Base-name prefixes of the harness's scaffolding kernels.

        Not profiled by Nsight Compute and not counted in its aggregates; see
        ``common.infra_kernels``. A superset of the pacing kernels: it also
        holds timer probes and set-up kernels that never pad the timeline. An
        empty tuple means the workload declares none, and everything is
        profiled.
        """
        raise NotImplementedError

    # --- NVTX gating (item 2) ----------------------------------------------

    def default_nvtx_range(self) -> Optional[str]:
        """The experiment's ``nvtx_range`` default for this workload."""
        raise NotImplementedError

    def nvtx_gating_ranges(self, exp: Dict[str, Any]) -> Tuple[str, ...]:
        """Every NVTX range name that can gate a capture, widest first.

        The first entry is what ``nvtx_range`` defaults to; the rest are the
        alternatives a user may set. Used for preflight messages and for the
        capture command when the adapter drives nsys itself.
        """
        raise NotImplementedError

    def scope_literal(self, exp: Dict[str, Any]) -> Optional[str]:
        """String that must be present in the binary for the scope to exist.

        ``None`` when the scope is unconditionally compiled in and a binary
        scan cannot discriminate.
        """
        raise NotImplementedError

    def verify_scope(self, exp: Dict[str, Any], folder: Optional[str]) -> Optional[bool]:
        """True/False whether the built binary carries the gating scope.

        ``None`` when it cannot be determined (binary not found, or the scope
        is not discoverable by inspection) -- callers must warn, not fail.
        """
        raise NotImplementedError

    def scope_failure_message(self, exp: Dict[str, Any], folder: Optional[str]) -> str:
        """Actionable text for a build that produced a scope-less binary."""
        raise NotImplementedError

    def scope_hint(self, exp: Dict[str, Any]) -> str:
        """How a person gets the gating scope into the binary, in one clause.

        Read out by preflight when it warns that an NVTX range is expected but
        no capture range is set, so it has to say what to *do*: for a workload
        built with a compile flag that is the flag, and for one whose ranges
        are always present it is the list of ranges.
        """
        ranges = self.nvtx_gating_ranges(exp)
        return (f'ranges available: {", ".join(ranges)}' if ranges
                else 'no gating ranges declared by this workload')

    def binary_name(self, exp: Dict[str, Any]) -> Optional[str]:
        """The workload's executable, for finding it under a build directory.

        ``None`` when the workload is not launched through a binary this tool
        has to locate -- a script driver, say. run_common takes this as a
        required argument precisely so that "the adapter did not say" is
        distinguishable from "it is cuBB's".
        """
        return None

    # --- slot pattern (item 3) ---------------------------------------------

    def pattern_len(self, exp: Dict[str, Any]) -> int:
        """Slots in one pattern -- the capture length for nsys/ncu.

        1 means "a single slot/iteration" (FDD, or an unknown pattern).
        """
        raise NotImplementedError

    def slot_roles(self, exp: Dict[str, Any]) -> Optional[str]:
        """Per-slot D/S/U roles for one pattern, e.g. ``'DDDSUUDDDD'``.

        ``None`` when the workload does not express a slot pattern.
        """
        raise NotImplementedError

    # --- load points (item 7) ----------------------------------------------

    def load_points(self, exp: Dict[str, Any]) -> List[int]:
        """The load axis, as the integers the manifest and analyzer use.

        The analyzer's manifest schema requires an integer per load point, so
        a workload whose load is a *configuration* must still expose an integer
        identity here (and resolve it back to a config internally).
        """
        raise NotImplementedError

    def load_point_dir(self, exp: Dict[str, Any], lp: int) -> str:
        """Directory name for one load point under ``<run_dir>/<label>/``."""
        raise NotImplementedError

    # --- the two coordinates of a load point -------------------------------
    #
    # ``lp`` is an opaque integer token the adapter chooses: for a single
    # pattern cuBB uses the cell count itself, so nothing about an existing run
    # changes, while RU and a multi-pattern grid use a 1..N enumeration. What a
    # load point *is* comes from these two resolvers, and they are what reaches
    # the manifest -- so the document records a true cell count and a pattern
    # name rather than whichever integer the adapter found convenient.

    def load_point_cells(self, exp: Dict[str, Any], lp: int) -> int:
        """How many cells this load point ran.

        The historical default is that the token *is* the cell count, which is
        what cuBB means by it.
        """
        return int(lp)

    def load_point_pattern(self, exp: Dict[str, Any], lp: int) -> Optional[str]:
        """Which pattern this load point ran, or None if the workload has one.

        None is not "unknown": it is the shape of every run made before a run
        could hold more than one pattern, and ``layers.load_point_key`` reduces
        it to the bare cell count so those runs keep their identity.
        """
        return None

    def patterns(self, exp: Dict[str, Any]) -> List[str]:
        """Every pattern this run covers, in declaration order.

        Over the load points the run is actually doing, not the ones the
        experiment file declares: a run narrowed to one pattern has one
        pattern, and both its axis and its name should say so.
        """
        seen: List[str] = []
        for lp in (exp.get('cells') or self.load_points(exp)):
            p = self.load_point_pattern(exp, lp)
            if p not in (None, '') and str(p) not in seen:
                seen.append(str(p))
        return seen

    def parse_load_point_dir(self, exp: Dict[str, Any], name: str) -> Optional[int]:
        """Inverse of :meth:`load_point_dir`; None when *name* is not one."""
        raise NotImplementedError

    def describe_load_point(self, exp: Dict[str, Any], lp: int) -> str:
        """Human-readable load point for the transcript (e.g. '22 cells')."""
        raise NotImplementedError

    #: What the integers from :meth:`load_points` mean as an axis.
    #:
    #: ``'ordinal'`` -- a monotonic load ramp, where a larger integer is
    #: strictly more load. The analysis leans on this: the "cliff" is the
    #: *lowest* point that binds, the safe operating point is the *highest*
    #: that still meets its deadline, and a power law can be fitted across it.
    #:
    #: ``'categorical'`` -- an unordered set of configurations that happen to
    #: carry integer identities. None of the above holds: there is no "beyond"
    #: a point, so no ceiling, and fitting load-scaling across it is
    #: meaningless. Consumers must read :func:`layers.is_ordinal_axis` before
    #: drawing any such conclusion.
    LOAD_AXIS_KIND = 'ordinal'

    #: Noun for one unit of the axis, or None when the points are not counts.
    LOAD_AXIS_UNIT: Optional[str] = 'cells'

    #: Whether the workload paces itself to the slot clock rather than running
    #: flat out. A paced workload sits at a high duty cycle *by construction*,
    #: so duty-cycle saturation is not evidence that it has run out of slot.
    PACED = False

    #: Environment variables that set a tunable knob for this workload, keyed
    #: by the knob name the sweep driver uses. Knobs are workload-specific by
    #: nature -- an L2 carveout is requested through whatever env var the
    #: application happens to read -- so the mapping belongs here rather than
    #: in a sweep driver that would otherwise hard-code one application's
    #: variable name and silently do nothing for every other workload.
    KNOB_ENV: Dict[str, str] = {}

    def describe_workload(self, exp: Dict[str, Any]) -> str:
        """What this workload is, in one clause.

        Recorded in the measurement document as
        ``config.workload_description``, because prose that has to describe the
        workload to a reader (or to a model) lives downstream of the capture
        layer and never imports this module.
        """
        return self.description

    def knob_env_var(self, exp: Dict[str, Any], knob: str) -> Optional[str]:
        """The env var that sets *knob*, or None when this workload has no such
        knob.

        None is a real answer, not a failure: it means the knob cannot be swept
        on this workload, which the caller must report rather than sweep a
        variable the application never reads.
        """
        return self.KNOB_ENV.get(knob)

    def load_axis(self, exp: Dict[str, Any]) -> Dict[str, Any]:
        """The axis descriptor recorded in the manifest, for its consumers.

        Carried in the document rather than re-derived downstream, because by
        then the workload identity is gone: ``Config`` keeps only the fields it
        declares, so a consumer cannot ask the adapter anything.
        """
        # Keyed by the composite (pattern, cells) identity, because a cell
        # count no longer names a point once a run covers two patterns. The key
        # collapses to the bare cell count when there is no pattern, so a
        # single-pattern run's map is byte-identical to what it always was.
        def _key(lp: int) -> str:
            return L.load_point_key(self.load_point_cells(exp, lp),
                                    self.load_point_pattern(exp, lp))

        return {'kind': self.LOAD_AXIS_KIND, 'unit': self.LOAD_AXIS_UNIT,
                'paced': self.PACED,
                'pattern_unit': self.PATTERN_UNIT,
                'patterns': self.patterns(exp),
                'points': {_key(lp): self.load_point_name(exp, lp)
                           for lp in self.load_points(exp)},
                'tags': {_key(lp): self.load_point_dir(exp, lp)
                         for lp in self.load_points(exp)}}

    #: What one pattern is called for this workload, for axis titles. cuBB
    #: patterns are test configurations; an RU pattern is the slot pattern the
    #: benchmark replays.
    PATTERN_UNIT = 'pattern'

    #: Which side of the radio split this workload measures. Leads every run
    #: directory name, because it is the first thing a reader of a capture tree
    #: needs to know and the one thing no other name component implies.
    ROLE = 'du'

    def label_parts(self, exp: Dict[str, Any]) -> List[str]:
        """Name components between the GPU and the pattern.

        Whatever else distinguishes two runs of the same workload on the same
        GPU at the same pattern -- for cuBB, the functional split.
        """
        return []

    def run_label(self, exp: Dict[str, Any]) -> str:
        """The run's name: ``du_gb20b-dgxspark_ulpia_103``, ``ru_gb20b-dgxspark_200mhz16l64abfp9``.

        Derived rather than written down, so a run narrowed with ``--patterns``
        is named for the patterns it actually covered instead of for every
        pattern the experiment declares. An experiment may still pin ``label``
        explicitly; this is what is used when it does not.
        """
        parts = [self.ROLE, identity_slug(exp)]
        parts += [str(p) for p in self.label_parts(exp)]
        parts.append(join_pattern_slugs(self.label_patterns(exp)))
        return '_'.join(p for p in parts if p)

    def label_patterns(self, exp: Dict[str, Any]) -> List[str]:
        """The patterns to name the run after.

        Usually the ones the document records, but a workload may know which
        pattern it ran without recording it: a run with one implicit pattern
        writes the same document it always has, and still deserves a folder
        that says which pattern that was.
        """
        return self.patterns(exp)

    def load_point_name(self, exp: Dict[str, Any], lp: int) -> str:
        """Short label for one load point, for prose and axis ticks.

        Distinct from :meth:`describe_load_point`, which may spell out a whole
        configuration and is meant for a transcript line, not a tick.
        """
        unit = self.LOAD_AXIS_UNIT
        cells = self.load_point_cells(exp, lp)
        base = f'{cells} {unit}' if unit else str(cells)
        pat = self.load_point_pattern(exp, lp)
        if pat in (None, ''):
            return base
        # Both coordinates once there is more than one pattern: "8 cells"
        # repeated per pattern names nothing.
        return base if len(self.patterns(exp)) < 2 else f'{pat} / {base}'

    # --- captures ----------------------------------------------------------

    def capture_cmds(self, exp: Dict[str, Any], pass_cfg: Dict[str, Any],
                     stem: Path, lp: int) -> List[str]:
        """Shell commands that leave ``<stem>.nsys-rep`` on disk for one pass."""
        raise NotImplementedError

    def ncu_workload_cmd(self, exp: Dict[str, Any], lp: int) -> Optional[str]:
        """The program ``ncu`` should launch for one load point, or None.

        ``run_capture_sweep._ncu_cmds`` builds ``ncu <args> -o <dir>/ncu
        <workload>`` for ``ncu.driver=wrap`` and takes that trailing workload
        from the experiment's ``workload_cmd``. A workload whose invocation is
        already known to its adapter (the command is a per-load-point thing,
        not a ``{cells}`` template) supplies it here instead.

        ``None`` means "this adapter has no opinion" and the experiment must
        provide ``workload_cmd``, which is what cuBB does.
        """
        return None

    # --- build + binary location (item 6) ----------------------------------

    def build_cmd(self, exp: Dict[str, Any], scope_on: bool) -> Tuple[Optional[str], Optional[str]]:
        """``(shell_cmd, workdir)`` to (re)build, or ``(None, None)``."""
        raise NotImplementedError

    def binary_folder(self, exp: Dict[str, Any], scope_on: bool) -> Optional[str]:
        """Folder the built binary lands in for the given scope."""
        raise NotImplementedError

    def find_binary(self, exp: Dict[str, Any], folder: Optional[str]) -> Optional[Path]:
        """Locate the workload executable under *folder*, or None."""
        raise NotImplementedError

    # --- latency sweep (item 4) --------------------------------------------

    def latency_cmd(self, exp: Dict[str, Any], run_dir: Path) -> Tuple[str, str, str]:
        """``(shell_cmd, search_dir, result_glob)`` for the latency sweep."""
        raise NotImplementedError

    def parse_latency_sweep(self, exp: Dict[str, Any], path: Path) -> Optional[LatencySweep]:
        """Read a driver-native sweep result into :class:`LatencySweep`.

        ``None`` when the file cannot be read or holds no load points -- the
        caller then leaves the file alone rather than judging it.
        """
        raise NotImplementedError

    def emits_analyzer_sweep(self, exp: Dict[str, Any]) -> bool:
        """Whether the driver's own sweep file IS the analyzer's sweep schema.

        True -> the orchestrator copies it. False -> it is parsed with
        :meth:`parse_latency_sweep` and re-serialized with
        :meth:`write_analyzer_sweep`.
        """
        raise NotImplementedError

    def write_analyzer_sweep(self, exp: Dict[str, Any], sweep: LatencySweep, dest: Path) -> Path:
        """Serialize a :class:`LatencySweep` into the analyzer's sweep schema.

        A workload whose driver already emits that schema returns the file
        unchanged; one that does not (RU) translates.
        """
        raise NotImplementedError

    def sweep_point_key(self, exp: Dict[str, Any], lp: int) -> str:
        """The per-load-point key inside a sweep JSON (cuBB: ``'05+00'``)."""
        raise NotImplementedError

    def sweep_empty_points(self, exp: Dict[str, Any], path: Path) -> Optional[List[str]]:
        """Sweep keys carrying no latency samples (a crashed workload).

        ``None`` when the file cannot be read or holds no load points.
        """
        raise NotImplementedError

    def merge_sweep_file(self, exp: Dict[str, Any], base: Path, new: Path,
                         lps: Sequence[int]) -> int:
        """Merge ``lps``' entries from *new* into *base*; -1 on whole-file copy."""
        raise NotImplementedError

    def tagged_sweep_glob(self, exp: Dict[str, Any]) -> Optional[str]:
        """Glob for the use-case-tagged sweep the CDF renderer needs, or None."""
        raise NotImplementedError

    # --- SM partitioning (item 5) ------------------------------------------

    def apply_sm_allocation(self, exp: Dict[str, Any]) -> None:
        """Push ``sm_allocation`` into the driver blocks, in place."""
        raise NotImplementedError

    def sm_partition_summary(self, exp: Dict[str, Any]) -> Optional[str]:
        """One line describing how SMs are partitioned, or None."""
        raise NotImplementedError

    # --- per-channel isolation (item 8) ------------------------------------

    def isolable_channels(self, exp: Dict[str, Any], channels: Sequence[str]) -> Tuple[List[str], List[str]]:
        """Split *channels* into ``(isolable, rejected)`` for parity captures."""
        raise NotImplementedError

    def isolation_reject_reason(self, exp: Dict[str, Any]) -> str:
        """Why the channels :meth:`isolable_channels` rejected cannot run alone."""
        raise NotImplementedError

    def write_isolation_config(self, exp: Dict[str, Any], channel: str, dest: Path) -> Path:
        """Write a single-channel driver config to *dest* and return it."""
        raise NotImplementedError

    def parity_capture_cmds(self, exp: Dict[str, Any], iso_cfg: Path,
                            pass_cfg: Dict[str, Any], stem: Path, lp: int) -> List[str]:
        """Capture commands for one isolated channel's warp-stall pass."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# cuBB / cuPHY testbench (measure.py)
# ---------------------------------------------------------------------------

class CuBBAdapter(WorkloadAdapter):
    """The NVIDIA Aerial cuBB / cuPHY testbench, driven via ``measure.py``.

    Behavior-preserving by construction: every method delegates to the helper
    that already implemented it in ``run_common`` / ``run_capture_sweep`` /
    ``run_all``, so an experiment that does not set ``workload`` produces the
    same commands it did before adapters existed. The imports are deferred into
    the method bodies because those modules import this one.
    """

    name = 'cubb'
    description = 'cuBB / cuPHY testbench (measure.py driver)'

    #: cuPHY reads its L2 set-aside size from this variable, so an
    #: ``l2_carveout`` sweep sets it. It was hard-coded in the sweep driver --
    #: where it silently applied a cuPHY variable to whatever workload was
    #: being swept, which for any other workload meant sweeping a knob that
    #: nothing read and attributing the resulting noise to the carveout.
    KNOB_ENV = {'l2_carveout': 'CUPHY_L2_SETASIDE_BYTES'}

    # The testbench surrounds the cuPHY pipeline with spin "delay" kernels; see
    # nsys_slot_metrics._DELAY_KERNEL_PATTERNS for what each one is.
    _DELAY_PATTERNS: Tuple[str, ...] = (
        r'delay_kernel_us',
        r'delaykernel',
        r'sleep_kernel',
        r'delay_ns_wait_until',
        r'gpu_us_delay',
        r'gpu_ms_delay',
    )

    _PATTERN_LEN = {'dddsu': 4, 'dddsuudddd': 10, 'dddsuudddd_8slot': 8,
                    'dddsuudddd_mMIMO': 15}

    def delay_kernel_patterns(self, exp: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
        return self._DELAY_PATTERNS

    def infra_kernel_patterns(self, exp: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
        from ...common.infra_kernels import DEFAULT_INFRA_KERNELS
        return DEFAULT_INFRA_KERNELS

    # --- NVTX gating -------------------------------------------------------

    def default_nvtx_range(self) -> Optional[str]:
        return 'CUPHY_PHY_CHANNELS'

    def nvtx_gating_ranges(self, exp: Dict[str, Any]) -> Tuple[str, ...]:
        return ('CUPHY_PHY_CHANNELS',)

    #: The testbench executable, and the NVTX literal that is only compiled
    #: into it when -DENABLE_CUPHY_PHY_SCOPE=ON. Both were defaults in
    #: run_common until the framework stopped holding any workload's names.
    BINARY = 'cubb_gpu_test_bench'
    SCOPE_LITERAL = 'CUPHY_PHY_CHANNELS'
    SCOPE_DEFINE = '-DENABLE_CUPHY_PHY_SCOPE'

    def scope_literal(self, exp: Dict[str, Any]) -> Optional[str]:
        return self.SCOPE_LITERAL

    def binary_name(self, exp: Dict[str, Any]) -> Optional[str]:
        return self.BINARY

    def scope_hint(self, exp: Dict[str, Any]) -> str:
        return f'build testbench with {self.SCOPE_DEFINE}=ON'

    def verify_scope(self, exp: Dict[str, Any], folder: Optional[str]) -> Optional[bool]:
        from .. import run_common as rc
        return rc._binary_has_scope(folder, self.SCOPE_LITERAL, self.BINARY)

    def scope_failure_message(self, exp: Dict[str, Any], folder: Optional[str]) -> str:
        return (
            f"scope-ON build reported success but the testbench binary under {folder} lacks the "
            f"{exp.get('nvtx_range')} NVTX scope (USE_CUPHY_PHY_SCOPE not compiled in) -- "
            "--capture_via_nvtx would record nothing. The build source is most likely stale "
            "and missing the ENABLE_CUPHY_PHY_SCOPE option (re-sync the testbench source: "
            "testBenches/CMakeLists.txt + cubb_gpu_test_bench/*), or -DENABLE_CUPHY_PHY_SCOPE=ON "
            "is not flipping USE_CUPHY_PHY_SCOPE in this build tree. Fix the build, or set "
            "capture_range=cudaProfilerApi to fall back to a whole-pattern scope."
        )

    # --- slot pattern ------------------------------------------------------

    def _tdd_pattern(self, exp: Dict[str, Any]) -> Optional[str]:
        # An experiment-level value wins: the measure YAML usually sits under
        # /dev/shm, so analysis re-runs after a reboot (or on a host without
        # the SDK tree) read an empty config and would otherwise silently lose
        # slot segmentation entirely.
        if exp.get('tdd_pattern'):
            return str(exp['tdd_pattern'])
        from .. import run_common as rc
        for blk in ['measure', 'latency_sweep']:
            cfg = rc._read_yaml_cfg((exp.get(blk) or {}).get('yaml'))
            pat = cfg.get('tdd_pattern')
            if pat:
                return str(pat)
        return None

    def _sweep_test_config(self, exp: Dict[str, Any]) -> Dict[str, Any]:
        """``testConfig`` from the latency sweep JSON, if one has been written.

        The sweep JSON is written into the run directory next to the captures,
        so unlike the /dev/shm YAML it is still readable when analysis is
        re-run later or on another host.
        """
        p = exp.get('sweep_json')
        if not p or not Path(p).is_file():
            return {}
        try:
            with open(p) as f:
                return dict((json.load(f).get('testConfig') or {}))
        except Exception:
            return {}

    def pattern_len(self, exp: Dict[str, Any]) -> int:
        if exp.get('pattern_len'):
            return int(exp['pattern_len'])
        n = self._sweep_test_config(exp).get('pattern_len')
        if n:
            return int(n)
        pat = self._tdd_pattern(exp)
        if pat:
            n = self._PATTERN_LEN.get(pat)
            if n:
                return n
            # An unlisted pattern name still yields a count when it spells the
            # slots out (e.g. 'dddsuudddd').
            spelled = [c for c in pat.lower() if c in 'dsu']
            return len(spelled) or 1
        return 1

    def slot_roles(self, exp: Dict[str, Any]) -> Optional[str]:
        pat = self._tdd_pattern(exp) or self._sweep_test_config(exp).get('tdd_pattern')
        if not pat:
            return None
        pat = str(pat)
        # The YAML pattern name IS the role string (possibly with a suffix).
        head = pat.split('_')[0].upper()
        if not set(head) <= set('DSU'):
            return None
        # A suffixed variant can carry a slot count that disagrees with the
        # spelled-out roles ('dddsuudddd_8slot' is 8 slots, not 10). Which of
        # the ten roles the shorter pattern keeps is not recoverable from the
        # name, so return nothing and let the analyzer report slots unlabelled
        # rather than tag them from a string that does not line up.
        if len(head) != self.pattern_len(exp):
            return None
        return head

    # --- load points -------------------------------------------------------
    #
    # A cuBB run is a (pattern, cells) grid. Historically it was one pattern --
    # every shipped experiment runs perf103 -- so the pattern was left implicit
    # and the cell count alone identified a load point. An experiment that
    # declares ``patterns`` opts into the grid; one that does not behaves
    # exactly as it always has, down to the ``8C`` capture directory names,
    # which is what keeps existing runs assemblable and their documents
    # comparable.

    def _pattern_specs(self, exp: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The declared patterns, validated. Empty when none are declared."""
        raw = exp.get('patterns')
        if not raw:
            return []
        if not isinstance(raw, list):
            raise SystemExit("'patterns' must be a list of objects")
        out: List[Dict[str, Any]] = []
        seen = set()
        for i, p in enumerate(raw):
            if not isinstance(p, dict):
                raise SystemExit(f'patterns[{i}] must be an object')
            name = p.get('name')
            if name in (None, ''):
                raise SystemExit(
                    f"patterns[{i}] is missing 'name' -- the pattern's identity, "
                    'which becomes half of every load point key and appears on '
                    'every axis and label (e.g. "103")')
            if str(name) in seen:
                raise SystemExit(f'patterns has duplicate name={name!r}')
            seen.add(str(name))
            cells = p.get('cells') or exp.get('cells') or []
            if not cells:
                raise SystemExit(
                    f'patterns[{i}] ({name}) has no cells, and the experiment '
                    "declares no top-level 'cells' to fall back to")
            out.append({'name': str(name), 'cells': [int(c) for c in cells],
                        'yaml': p.get('yaml'), 'tdd_pattern': p.get('tdd_pattern')})
        return out

    def _grid(self, exp: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The (pattern, cells) grid, as one entry per load point.

        Indexed 1..N in declaration order. The index is the opaque token the
        rest of the capture layer passes around; the entry is what it means.
        """
        grid: List[Dict[str, Any]] = []
        for spec in self._pattern_specs(exp):
            for c in spec['cells']:
                grid.append({'pattern': spec['name'], 'cells': int(c),
                             'yaml': spec.get('yaml'),
                             'tdd_pattern': spec.get('tdd_pattern')})
        return grid

    def _grid_entry(self, exp: Dict[str, Any], lp: int) -> Optional[Dict[str, Any]]:
        grid = self._grid(exp)
        if not grid:
            return None
        i = int(lp) - 1
        if not (0 <= i < len(grid)):
            raise SystemExit(
                f'load point {lp} is outside the declared {len(grid)}-point '
                f'(pattern x cells) grid')
        return grid[i]

    def load_points(self, exp: Dict[str, Any]) -> List[int]:
        grid = self._grid(exp)
        if grid:
            return list(range(1, len(grid) + 1))
        return [int(c) for c in (exp.get('cells') or [])]

    def load_point_cells(self, exp: Dict[str, Any], lp: int) -> int:
        e = self._grid_entry(exp, lp)
        return int(e['cells']) if e else int(lp)

    def load_point_pattern(self, exp: Dict[str, Any], lp: int) -> Optional[str]:
        e = self._grid_entry(exp, lp)
        return e['pattern'] if e else None

    #: cuBB measures the DU side of the split.
    ROLE = 'du'

    #: The functional split in a test-config name: ``..._perf103_ULPIA_shm.yaml``.
    _SPLIT_RX = re.compile(r'_(?P<split>7_?2a|ulpi[-_]?a)_', re.I)
    #: The pattern in the same name. A cuBB pattern *is* a test config, and the
    #: ``perfNNN`` token is how the configs are identified everywhere from the
    #: YAML filenames to the performance tables.
    _PERF_RX = re.compile(r'perf(?P<pat>\d+)', re.I)

    def _yaml_name(self, exp: Dict[str, Any]) -> str:
        return Path(str((exp.get('measure') or {}).get('yaml') or '')).name

    def label_parts(self, exp: Dict[str, Any]) -> List[str]:
        """The functional split as a path label -- ``72a``, ``ulpia``.

        Declared if the experiment says so, otherwise read off the test-config
        name, which is where it is already written down.
        """
        if exp.get('split'):
            return [pattern_slug(exp['split'])]
        m = self._SPLIT_RX.search(self._yaml_name(exp))
        return [pattern_slug(m.group('split'))] if m else []

    def label_patterns(self, exp: Dict[str, Any]) -> List[str]:
        """``['103']`` -- from the declared grid, or from the test-config name.

        A run with one implicit pattern records no pattern in its document (so
        that document stays comparable with every run before it) but still
        knows which config it ran, and names its folder for it.
        """
        declared = self.patterns(exp)
        if declared:
            return declared
        m = self._PERF_RX.search(self._yaml_name(exp))
        return [m.group('pat')] if m else []

    def pattern_yaml(self, exp: Dict[str, Any], lp: int) -> Optional[str]:
        """The test config this load point runs, when the pattern names one.

        A pattern *is* a test config for cuBB, so a grid run needs the YAML per
        load point rather than per experiment.
        """
        e = self._grid_entry(exp, lp)
        return (e or {}).get('yaml')

    def load_point_dir(self, exp: Dict[str, Any], lp: int) -> str:
        """``8C``, or ``p103_8C`` once two patterns would collide on ``8C``."""
        e = self._grid_entry(exp, lp)
        if e is None:
            return f'{lp}C'
        if len(self._pattern_specs(exp)) < 2:
            # One pattern, so the cell count still names the directory and a
            # run stays layout-compatible with every run before it.
            return f"{e['cells']}C"
        return f"p{pattern_slug(e['pattern'])}_{e['cells']}C"

    _GRID_DIR_RX = re.compile(r'^p(?P<pat>.+)_(?P<cells>\d+)C$')

    def parse_load_point_dir(self, exp: Dict[str, Any], name: str) -> Optional[int]:
        """Recover the load-point token from a directory name.

        Both spellings are read: ``8C`` from every run to date, and the
        pattern-qualified form a grid writes. Returning the token (not the cell
        count) is what lets ``assemble`` rebuild a grid run whose two patterns
        both hold an ``8C``-worth of cells.
        """
        grid = self._grid(exp)
        if grid:
            m = self._GRID_DIR_RX.match(name)
            for i, e in enumerate(grid, start=1):
                if m is not None:
                    if (pattern_slug(e['pattern']) == m.group('pat')
                            and e['cells'] == int(m.group('cells'))):
                        return i
                elif (len(self._pattern_specs(exp)) < 2 and name.endswith('C')
                        and name[:-1].isdigit() and e['cells'] == int(name[:-1])):
                    return i
            return None
        if not name.endswith('C'):
            return None
        stem = name[:-1]
        return int(stem) if stem.isdigit() else None

    def describe_load_point(self, exp: Dict[str, Any], lp: int) -> str:
        e = self._grid_entry(exp, lp)
        if e is None:
            return f'{lp} cells'
        if len(self._pattern_specs(exp)) < 2:
            return f"{e['cells']} cells"
        return f"pattern {e['pattern']}, {e['cells']} cells"

    # --- captures ----------------------------------------------------------

    def capture_cmds(self, exp: Dict[str, Any], pass_cfg: Dict[str, Any],
                     stem: Path, lp: int) -> List[str]:
        from .. import run_capture_sweep as rcs
        if exp.get('driver') == 'measure':
            return rcs._measure_capture_cmds(exp, pass_cfg, stem, lp)
        return rcs._nsys_capture_cmd(exp, pass_cfg, stem, lp)

    # --- build + binary location -------------------------------------------

    def build_cmd(self, exp: Dict[str, Any], scope_on: bool) -> Tuple[Optional[str], Optional[str]]:
        from .. import run_common as rc
        return rc._build_cmd(exp, scope_on, self.BINARY, self.SCOPE_DEFINE)

    def binary_folder(self, exp: Dict[str, Any], scope_on: bool) -> Optional[str]:
        from .. import run_common as rc
        return rc._build_testbench_folder(exp, scope_on)

    def find_binary(self, exp: Dict[str, Any], folder: Optional[str]) -> Optional[Path]:
        from .. import run_common as rc
        return rc._find_testbench_bin(folder, self.BINARY)

    # --- latency sweep -----------------------------------------------------

    def latency_cmd(self, exp: Dict[str, Any], run_dir: Path) -> Tuple[str, str, str]:
        from .. import run_all
        return run_all._latency_cmd(exp, run_dir)

    _CELL_KEY_RX = re.compile(r'^\d+\+\d+$')
    _SWEEP_CHANNELS = ('PDSCH', 'PUSCH1', 'PUSCH2', 'PDCCH', 'PUCCH1', 'PUCCH2',
                       'PRACH', 'CSI-RS')

    def parse_latency_sweep(self, exp: Dict[str, Any], path: Path) -> Optional[LatencySweep]:
        try:
            data = json.loads(Path(path).read_text())
        except Exception:
            return None
        cells = {k: v for k, v in data.items()
                 if isinstance(v, dict) and self._CELL_KEY_RX.match(str(k))}
        if not cells:
            return None
        points: Dict[str, LatencyPoint] = {}
        for key, payload in cells.items():
            samples = {ch: [float(x) for x in payload[ch]]
                       for ch in self._SWEEP_CHANNELS
                       if isinstance(payload.get(ch), list) and payload.get(ch)}
            try:
                lp = int(str(key).split('+')[0])
            except ValueError:
                lp = -1
            points[key] = LatencyPoint(key=key, load_point=lp, samples_us=samples)
        meta = {k: v for k, v in data.items() if k not in cells and k != 'constraints'}
        return LatencySweep(points=points,
                            constraints=data.get('constraints') or {},
                            metadata=meta)

    def emits_analyzer_sweep(self, exp: Dict[str, Any]) -> bool:
        return True

    def write_analyzer_sweep(self, exp: Dict[str, Any], sweep: LatencySweep, dest: Path) -> Path:
        raise NotImplementedError(
            'cuBB measure.py already emits the analyzer sweep schema; the sweep '
            'file is copied, not translated'
        )

    def sweep_point_key(self, exp: Dict[str, Any], lp: int) -> str:
        from .. import run_all
        return run_all._sweep_cell_key(self.load_point_cells(exp, lp))

    def sweep_empty_points(self, exp: Dict[str, Any], path: Path) -> Optional[List[str]]:
        from .. import run_all
        return run_all._sweep_empty_cells(path)

    def merge_sweep_file(self, exp: Dict[str, Any], base: Path, new: Path,
                         lps: Sequence[int]) -> int:
        from .. import run_all
        return run_all._merge_sweep_file(base, new, list(lps))

    def tagged_sweep_glob(self, exp: Dict[str, Any]) -> Optional[str]:
        return '*_sweep_graphs_avg_*.json'

    # --- SM partitioning ---------------------------------------------------

    def apply_sm_allocation(self, exp: Dict[str, Any]) -> None:
        from .. import run_common as rc
        if not exp.get('sm_allocation') or exp.get('driver') != 'measure':
            return None
        for blk_name in ['measure', 'latency_sweep']:
            blk = exp.get(blk_name)
            if not isinstance(blk, dict) or blk.get('target'):
                continue
            tgt, _order, _yaml_t, _missing = rc._sm_allocation_target(exp, blk.get('yaml'))
            if tgt:
                blk['target'] = ' '.join(tgt)
                _log(f"sm_allocation -> {blk_name} --target {blk['target']} (overrides YAML)")

    def sm_partition_summary(self, exp: Dict[str, Any]) -> Optional[str]:
        caps = ((exp.get('sm_allocation') or {}).get('channels')) or {}
        if not caps:
            return None
        return 'measure.py --target ' + ' '.join(f'{k}={v}' for k, v in caps.items())

    # --- per-channel isolation ---------------------------------------------

    def isolable_channels(self, exp: Dict[str, Any], channels: Sequence[str]) -> Tuple[List[str], List[str]]:
        from .. import run_capture_sweep as rcs
        chans = [str(c).upper() for c in channels]
        rejected = [c for c in chans if c in rcs._NON_ISOLABLE_PARITY_CHANNELS]
        keep = [c for c in chans if c not in rcs._NON_ISOLABLE_PARITY_CHANNELS]
        return keep, rejected

    def isolation_reject_reason(self, exp: Dict[str, Any]) -> str:
        return ('measure.py requires PDSCH present for PDCCH/CSIRS and PUSCH for PUCCH, '
                'so they cannot be captured standalone for nsys warp-stall parity')

    def write_isolation_config(self, exp: Dict[str, Any], channel: str, dest: Path) -> Path:
        from .. import run_capture_sweep as rcs
        return rcs._write_isolation_yaml(exp, channel, dest)

    def parity_capture_cmds(self, exp: Dict[str, Any], iso_cfg: Path,
                            pass_cfg: Dict[str, Any], stem: Path, lp: int) -> List[str]:
        from .. import run_capture_sweep as rcs
        return rcs._measure_parity_cmds(exp, iso_cfg, pass_cfg, stem, lp)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

_ADAPTERS: Dict[str, type] = {
    CuBBAdapter.name: CuBBAdapter,
}


def register(cls: type) -> type:
    """Add an adapter to the table. For workloads that ship separately."""
    _ADAPTERS[cls.name] = cls
    return cls


def _load_sibling_adapters() -> None:
    """Import every ``*_adapter.py`` next to this file, for its ``register``.

    Adapters live in a directory rather than in this file so that adding a
    workload is adding a module, not editing ours. Finding them by name keeps
    that true in both directions: none of them is named here, so the set that
    exists in a given tree is the set that is installed in it.
    """
    import importlib
    for path in sorted(_HERE.glob('*_adapter.py')):
        importlib.import_module(f'{__package__}.{path.stem}')


_load_sibling_adapters()

DEFAULT_WORKLOAD = CuBBAdapter.name


def workload_name(exp: Dict[str, Any]) -> str:
    """The experiment's ``workload`` key, defaulting to ``'cubb'``."""
    return str(exp.get('workload') or DEFAULT_WORKLOAD)


def get_adapter(exp: Dict[str, Any]) -> WorkloadAdapter:
    """The adapter for this experiment, memoized into ``exp['_workload']``.

    Absent ``workload``, the cuBB adapter is returned, so every pre-adapter
    experiment file keeps its exact behavior.
    """
    cached = exp.get('_workload')
    if isinstance(cached, WorkloadAdapter):
        return cached
    name = workload_name(exp)
    cls = _ADAPTERS.get(name)
    if cls is None:
        raise SystemExit(
            f'unknown workload {name!r}; known: {sorted(_ADAPTERS)}'
        )
    ad = cls()
    exp['_workload'] = ad
    return ad


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='list known workloads')
    args = ap.parse_args(argv)
    if args.list:
        for n, cls in sorted(_ADAPTERS.items()):
            print(f'{n:10s} {cls.description}')
        return 0
    ap.error('nothing to do (try --list)')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
