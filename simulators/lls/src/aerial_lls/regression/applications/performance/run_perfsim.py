# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Run the aerial_lls performance cases with explicit 3GPP target verdicts.

The recommended frame counts estimate a Bernoulli error rate at the target
with a two-sided normal 95% confidence interval whose half-width is 20% of the
target.  They are statistical planning defaults, not frame counts prescribed
by 3GPP.  Use ``--frames`` to override them for smoke or extended campaigns.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import secrets
import subprocess
import sys
import tempfile
import time
import traceback as traceback
from contextlib import redirect_stderr as redirect_stderr
from contextlib import redirect_stdout as redirect_stdout
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Iterator, Literal, Mapping

import torch

from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case
from aerial_lls.prach import resolve_performance_case as resolve_prach_case
from aerial_lls.prach.tables import derive_prach_config
from aerial_lls.pucch import (
    performance_case_ids as pucch_performance_case_ids,
)
from aerial_lls.pucch import (
    resolve_performance_case as resolve_pucch_case,
)
from aerial_lls.pucch.transmitter import payload_lengths
from aerial_lls.pusch import performance_case_config, performance_case_spec
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.parallel_cases import (
    configure_gpu_ids as configure_gpu_ids,
)
from aerial_lls.regression.parallel_cases import (
    iter_indexed_case_calls,
    persistent_case_pool,
    resolve_cli_device,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig

_Tee = _command_output.FlushingTee

Channel = Literal["pusch", "pucch", "prach", "pdsch", "srs"]


def _resolve_runtime_device(
    args: argparse.Namespace,
) -> tuple[str, tuple[int, ...]]:
    """Resolve one performance command for CUDA workers or CPU workers."""

    device, gpu_ids = resolve_cli_device(
        args.device,
        args.gpu_ids,
        workers=args.workers,
    )
    args.device = device
    if device == "cpu":
        if args.require_graph:
            raise ValueError("--require-graph is unavailable with --device cpu")
        if args.backend == "graph":
            args.backend = "prepared"
            print("CPU execution selected; using prepared eager backend.")
    if gpu_ids and args.gpu_ids.strip().lower() == "least-loaded":
        print("Least-loaded GPU selection: " + ",".join(map(str, gpu_ids)))
    return device, gpu_ids


PUSCH_MODE7_NON40_CASES = frozenset(range(7701, 7749)) - {7737, 7738}
PDSCH_MODE7_NON40_CASES = frozenset(range(3701, 3765)) - {
    *range(3721, 3725),
    *range(3737, 3741),
    3745,
    3746,
    *range(3753, 3757),
    *range(3761, 3765),
}
PUSCH_CONFORMANCE_GROUP1_CASES = frozenset(
    {
        7004,
        7005,
        7006,
        7012,
        7013,
        7051,
        7052,
        7053,
        7054,
        7056,
        7059,
    }
)
PUCCH_CONFORMANCE_GROUP1_CASES = frozenset(
    {
        6003,
        6004,
        6015,
        6016,
        6102,
        6108,
        6202,
        6212,
        6303,
        6304,
        6308,
    }
)
PRACH_CONFORMANCE_GROUP1_CASES = frozenset({5003, 5004})
PUSCH_MODE7_CDLA_GROUP2_CASES = frozenset(
    {
        7703,
        7704,
        7711,
        7712,
        7719,
        7720,
        7727,
        7728,
        7735,
        7736,
        7743,
        7744,
    }
)
PDSCH_MODE7_CDLA_GROUP2_CASES = frozenset(
    {
        3703,
        3704,
        3711,
        3712,
        3719,
        3720,
        3727,
        3728,
        3735,
        3736,
        3743,
        3744,
        3751,
        3752,
        3759,
        3760,
    }
)
GROUP2_REQUIRED_ESTIMATED_SRS20_CASES: dict[Channel, frozenset[int]] = {
    "pusch": frozenset({7704, 7720, 7736}),
    "pdsch": frozenset({3704, 3720, 3736, 3752}),
}
# Five-frame, worst-UE RKHS boundaries qualified for the Group-2 required
# campaign. The source performance catalogs retain their MMSE SNRs.
GROUP2_REQUIRED_RKHS_SNR_DB: dict[int, float] = {
    3704: -7.50,
    3720: -7.90,
    3736: -7.45,
    3752: -1.80,
    7704: -2.35,
    7720: -6.90,
    7736: -2.15,
}
GROUP2_REQUIRED_DFT_SNR_DB: dict[int, float] = {
    3704: -7.50,
    3720: -7.90,
    3736: -7.45,
    3752: -1.30,
    7704: -2.35,
    7720: -6.65,
    7736: -2.15,
}
GROUP2_QUALIFICATION_FRAMES = 5
REQUIRED_BOUNDARY_SNR_OFFSETS_DB = (0.0, -0.25)
PUSCH_MODE10_MEASUREMENT_CASES = frozenset(range(7911, 7919))
GROUP3_DEFAULT_FRAMES = 2
GROUP3_DEFAULT_SNR_DB = tuple(float(value) for value in range(-6, 31, 6))
PUSCH_ESTIMATOR_SELECTORS = {"mmse": 1, "rkhs": 2, "dft": 4}
SRS_ESTIMATOR_SELECTORS = {"mmse": 0, "rkhs": 1, "dft": 2}
PUSCH_MODE11_BLER_CASES = frozenset(range(7950, 7984))
GROUP4_DEFAULT_FRAMES = 10
GROUP4_SNR_STEP_DB = 0.25


TEST_GROUP_CASES: dict[int, dict[Channel, frozenset[int]] | None] = {
    # Group 1 is the former Group-2 Release-16 gNB conformance campaign.
    1: {
        "pusch": PUSCH_CONFORMANCE_GROUP1_CASES,
        "pucch": PUCCH_CONFORMANCE_GROUP1_CASES,
        "prach": PRACH_CONFORMANCE_GROUP1_CASES,
        "pdsch": frozenset(),
    },
    # Group 2 owns the complete 28-case CDLA Mode-7 diagnostic/search set.
    # Its required campaign is narrowed after campaign selection.
    2: {
        "pusch": PUSCH_MODE7_CDLA_GROUP2_CASES,
        "pucch": frozenset(),
        "prach": frozenset(),
        "pdsch": PDSCH_MODE7_CDLA_GROUP2_CASES,
    },
    # Group 3 is the complete PUSCH Mode-10 UL-measurement campaign.
    3: {
        "pusch": PUSCH_MODE10_MEASUREMENT_CASES,
        "pucch": frozenset(),
        "prach": frozenset(),
        "pdsch": frozenset(),
    },
    # Group 4 qualifies the authored strict 30% BLER boundary for every
    # PUSCH Mode-11 MCS on an AWGN channel.
    4: {
        "pusch": PUSCH_MODE11_BLER_CASES,
        "pucch": frozenset(),
        "prach": frozenset(),
        "pdsch": frozenset(),
    },
}


@dataclass(frozen=True, slots=True)
class LevelStage:
    section: str
    name: str
    group: int | None
    campaign: str | None
    options: tuple[str, ...] = ()
    levels: tuple[int, ...] = (0,)
    verifier_mode: str | None = None


_GROUP2_ESTIMATED_CASES = "3704,3720,3736,3752,7704,7720,7736"

# The 23 result rows in Table 2. All qualifications use characterized points.
LEVEL_STAGES = (
    LevelStage("4", "group1_required", 1, "required", levels=(0, 1, 2)),
    LevelStage(
        "5.1",
        "group2_required_mmse",
        2,
        "required-snr",
        ("--srs-channel-estimator", "mmse"),
        (0, 1),
    ),
    LevelStage(
        "5.1",
        "group2_required_dft",
        2,
        "required-snr",
        ("--srs-channel-estimator", "dft"),
    ),
    LevelStage(
        "5.1",
        "group2_required_rkhs",
        2,
        "required-snr",
        ("--srs-channel-estimator", "rkhs"),
    ),
    LevelStage("5.3", "group2_post_snr_mmse", 2, "post-snr", ("--frames", "2")),
    LevelStage(
        "5.3",
        "group2_post_snr_dft",
        2,
        "post-snr",
        (
            "--srs-channel-estimator",
            "dft",
            "--case",
            _GROUP2_ESTIMATED_CASES,
            "--frames",
            "2",
        ),
    ),
    LevelStage(
        "5.3",
        "group2_post_snr_rkhs",
        2,
        "post-snr",
        (
            "--srs-channel-estimator",
            "rkhs",
            "--case",
            _GROUP2_ESTIMATED_CASES,
            "--frames",
            "2",
        ),
    ),
    LevelStage(
        "6.1",
        "group3_required_mmse",
        3,
        "required-snr",
        ("--pusch-channel-estimator", "mmse"),
        (0, 1),
    ),
    LevelStage(
        "6.1",
        "group3_required_dft",
        3,
        "required-snr",
        ("--pusch-channel-estimator", "dft"),
    ),
    LevelStage(
        "6.1",
        "group3_required_rkhs",
        3,
        "required-snr",
        ("--pusch-channel-estimator", "rkhs"),
    ),
    LevelStage(
        "6.1", "group3_required_perfect", 3, "required-snr", ("--perfect-channel",)
    ),
    LevelStage(
        "6.2",
        "group3_estimation_error_mmse",
        3,
        "estimation-error",
        ("--pusch-channel-estimator", "mmse", "--frames", "2"),
        (0, 1),
    ),
    LevelStage(
        "6.2",
        "group3_estimation_error_dft",
        3,
        "estimation-error",
        ("--pusch-channel-estimator", "dft", "--frames", "2"),
    ),
    LevelStage(
        "6.2",
        "group3_estimation_error_rkhs",
        3,
        "estimation-error",
        ("--pusch-channel-estimator", "rkhs", "--frames", "2"),
    ),
    LevelStage(
        "6.3",
        "group3_post_sinr_mmse",
        3,
        "post-sinr",
        ("--pusch-channel-estimator", "mmse", "--frames", "2"),
        (0, 1),
    ),
    LevelStage(
        "6.3",
        "group3_post_sinr_dft",
        3,
        "post-sinr",
        ("--pusch-channel-estimator", "dft", "--frames", "2"),
    ),
    LevelStage(
        "6.3",
        "group3_post_sinr_rkhs",
        3,
        "post-sinr",
        ("--pusch-channel-estimator", "rkhs", "--frames", "2"),
    ),
    LevelStage(
        "6.3",
        "group3_post_sinr_perfect",
        3,
        "post-sinr",
        ("--post-sinr-channel", "perfect", "--frames", "2"),
    ),
    LevelStage(
        "6.4", "group3_fixed_mcs_mmse", None, None, levels=(0, 1), verifier_mode="mmse"
    ),
    LevelStage("6.4", "group3_fixed_mcs_dft", None, None, verifier_mode="dft"),
    LevelStage("6.4", "group3_fixed_mcs_rkhs", None, None, verifier_mode="rkhs"),
    LevelStage("6.4", "group3_fixed_mcs_perfect", None, None, verifier_mode="perfect"),
    LevelStage("7", "group4_required", 4, "required-snr", levels=(0, 1, 2)),
)


def level_stages(level: int) -> tuple[LevelStage, ...]:
    if level not in (0, 1, 2):
        raise ValueError("level must be 0, 1, or 2")
    return tuple(stage for stage in LEVEL_STAGES if level in stage.levels)


@dataclass(frozen=True, slots=True)
class PerformanceTask:
    family_id: int
    channel: Channel
    case_id: int
    family: str
    metric: str
    target: float
    required_snr_db: float
    trials_per_frame: int
    frames: int = 0
    pusch_mode: int | None = None
    pusch_resource_blocks: int | None = None
    pusch_allocation_blocks: int | None = None
    pucch_format: int | None = None
    pucch_mode: int | None = None
    false_detection: bool = False
    strict_target: bool = False
    prach_threshold: float | None = None
    srs_channel: str | None = None
    catalog_acceptance: bool = False
    propagation_channel: str | None = None
    tber_reduction: Literal["aggregate", "worst-ue"] = "aggregate"


@dataclass(frozen=True, slots=True)
class PerformanceResult:
    task: PerformanceTask
    trials: int
    errors: int
    error_rate: float
    snr_offset_db: float = 0.0
    runtime_seconds: float = 0.0
    diagnostics: "PerformanceDiagnostics | None" = None
    details: object | None = None
    accepted: bool | None = None

    @property
    def passed(self) -> bool:
        if self.accepted is not None:
            return self.accepted
        # Compatibility for manually constructed results. Production
        # campaign outcomes receive the resolved AcceptanceSpec verdict.
        if self.task.strict_target:
            return self.error_rate < self.task.target
        return self.error_rate <= self.task.target


@dataclass(frozen=True, slots=True)
class PerformanceMeasurements:
    """Stable host-only optional measurements crossing the Block-2 boundary."""

    cber: float | None = None
    tber: float | None = None
    csi1_ber: float | None = None
    csi2_ber: float | None = None
    cfo_error_hz: float | None = None
    timing_error_microseconds: float | None = None
    sinr_measurement_db: float | None = None
    post_eq_sinr_measurement_db: float | None = None
    dmrs_evm_post_eq_sinr_db: float | None = None
    data_evm_post_eq_sinr_db: float | None = None
    sinr_error_db: float | None = None
    post_eq_sinr_error_db: float | None = None
    pfd: float | None = None
    pmd: float | None = None
    detected: bool | None = None
    snr_error_db: float | None = None
    hest_error_db: float | None = None
    snr_db: float | None = None
    channel_estimation_nmse_db: float | None = None
    code_blocks: int | None = None
    code_block_errors: int | None = None
    transport_blocks: int | None = None
    transport_block_errors: int | None = None


@dataclass(frozen=True, slots=True)
class PerformanceDiagnostics:
    """Explicit post-run graph/RNG/memory evidence for one performance point."""

    backend: str
    rng_final_offset: int | None
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    telemetry_counters: tuple[tuple[str, int], ...] = ()

    @property
    def graph_capture_count(self) -> int:
        return sum(
            value
            for name, value in self.telemetry_counters
            if name == "graph_capture_count" or name.endswith("_capture_count")
        )

    @property
    def graph_replay_count(self) -> int:
        return sum(
            value
            for name, value in self.telemetry_counters
            if name == "graph_replay_count" or name.endswith("_replay_count")
        )

    @property
    def graph_signature_count(self) -> int:
        return sum(
            value
            for name, value in self.telemetry_counters
            if name.endswith("_graph_signature_count")
        )


@dataclass(frozen=True, slots=True)
class SnrMarginResult:
    task: PerformanceTask
    baseline: PerformanceResult
    failed_point: PerformanceResult
    passed_point: PerformanceResult
    boundary_offset_db: float
    runtime_seconds: float = 0.0

    @property
    def margin_db(self) -> float:
        """Signed margin relative to the authored required SNR."""

        return -self.boundary_offset_db


@dataclass(frozen=True, slots=True)
class PerformanceWaveOutcome:
    """Sequence-compatible point projection retaining campaign timing."""

    results: tuple[tuple[PerformanceResult, str], ...]
    campaign: object

    def __iter__(self) -> Iterator[tuple[PerformanceResult, str]]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: int) -> tuple[PerformanceResult, str]:
        return self.results[index]


def required_trials(
    target: float,
    *,
    confidence: float = 0.95,
    relative_half_width: float = 0.20,
) -> int:
    """Return the binomial sample size for a relative Wald half-width."""

    if not 0.0 < target < 1.0:
        raise ValueError("target must be between zero and one")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if not 0.0 < relative_half_width < 1.0:
        raise ValueError("relative_half_width must be between zero and one")
    z_value = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    sample_size = z_value**2 * (1.0 - target) / (relative_half_width**2 * target)
    return math.ceil(sample_size)


def recommended_frames(
    task: PerformanceTask,
    *,
    confidence: float = 0.95,
    relative_half_width: float = 0.20,
) -> int:
    observations = required_trials(
        task.target,
        confidence=confidence,
        relative_half_width=relative_half_width,
    )
    return math.ceil(observations / task.trials_per_frame)


def selected_campaign_frames(task: PerformanceTask) -> int:
    """Return the documented ten-error plan with approved family overrides."""
    if task.family_id == 5:
        return 5
    if task.family_id == 19:
        return 100
    observations = math.ceil(10.0 / task.target)
    return math.ceil(observations / task.trials_per_frame)


def _inclusive(*ranges: tuple[int, int]) -> tuple[int, ...]:
    return tuple(case for first, last in ranges for case in range(first, last + 1))


def _pusch_tasks() -> list[PerformanceTask]:
    families = (
        (1, _inclusive((7001, 7030)), 0, "data detection", "TBER", 0.30),
        (2, (7051, 7052), 1, "UCI CSI Part 1", "CSI1 BER", 0.001),
        (3, (7053, 7054), 1, "UCI CSI Part 2", "CSI2 BER", 0.01),
        (4, _inclusive((7055, 7060)), 2, "transform-precoded data", "TBER", 0.30),
        (5, (7101,), 3, "ultra-low BLER", "TBER", 1e-5),
    )
    tasks: list[PerformanceTask] = []
    for family_id, cases, mode, family, metric, target in families:
        for case_id in cases:
            config = performance_case_config(case_id)
            trials = 10 * 2**config.carrier.numerology
            if metric == "CSI1 BER":
                trials *= config.csi_part1_bit_length
            elif metric == "CSI2 BER":
                trials *= config.csi_part2_bit_length
            tasks.append(
                PerformanceTask(
                    family_id=family_id,
                    channel="pusch",
                    case_id=case_id,
                    family=family,
                    metric=metric,
                    target=target,
                    required_snr_db=config.channel.snr_db,
                    trials_per_frame=trials,
                    pusch_mode=mode,
                )
            )
    for case_id in sorted(PUSCH_MODE7_NON40_CASES):
        spec = performance_case_spec(case_id)
        if spec.required_snr_db == 40.0:
            raise RuntimeError(f"non-40 dB PUSCH catalog includes TC{case_id}")
        users = (1, 2, 8)[(case_id - 7701) // 16]
        tasks.append(
            PerformanceTask(
                family_id=21,
                channel="pusch",
                case_id=case_id,
                family="mode 7 mMIMO data detection",
                metric="TBER",
                target=0.3,
                required_snr_db=spec.required_snr_db,
                trials_per_frame=20 * users,
                pusch_mode=7,
                strict_target=True,
            )
        )
    for case_id in sorted(PUSCH_MODE10_MEASUREMENT_CASES):
        config = performance_case_config(case_id)
        propagation_channel = getattr(config.channel, "profile", "AWGN")
        tasks.append(
            PerformanceTask(
                family_id=23,
                channel="pusch",
                case_id=case_id,
                family="mode 10 UL measurement accuracy",
                metric="measurement",
                target=0.0,
                required_snr_db=config.channel.snr_db,
                trials_per_frame=10 * 2**config.carrier.numerology,
                pusch_mode=10,
                catalog_acceptance=True,
                propagation_channel=propagation_channel,
            )
        )
    for case_id in sorted(PUSCH_MODE11_BLER_CASES):
        config = performance_case_config(case_id)
        tasks.append(
            PerformanceTask(
                family_id=24,
                channel="pusch",
                case_id=case_id,
                family="mode 11 AWGN BLER boundary",
                metric="TBER",
                target=0.3,
                required_snr_db=config.channel.snr_db,
                trials_per_frame=10 * 2**config.carrier.numerology,
                pusch_mode=11,
                strict_target=True,
            )
        )
    return tasks


def _pdsch_tasks() -> list[PerformanceTask]:
    tasks: list[PerformanceTask] = []
    for case_id in sorted(PDSCH_MODE7_NON40_CASES):
        case = pdsch_performance_case(case_id)
        if case.row.required_snr_db == 40.0:
            raise RuntimeError(f"non-40 dB PDSCH catalog includes TC{case_id}")
        users = (1, 2, 8, 16)[(case_id - 3701) // 16]
        tasks.append(
            PerformanceTask(
                family_id=22,
                channel="pdsch",
                case_id=case_id,
                family="mode 7 mMIMO data detection",
                metric="TBER",
                target=0.3,
                required_snr_db=case.row.required_snr_db,
                trials_per_frame=20 * users,
                strict_target=True,
            )
        )
    return tasks


def _pucch_tasks(version: str) -> list[PerformanceTask]:
    families = (
        (6, 0, 1, _inclusive((6001, 6012)), "DTX-to-ACK", 0.01),
        (7, 0, 2, _inclusive((6001, 6012)), "NACK-to-ACK", 0.001),
        (8, 0, 3, _inclusive((6001, 6012)), "ACK missed", 0.01),
        (9, 0, 6, _inclusive((6013, 6024)), "DTX-to-ACK with UCI", 0.01),
        (10, 0, 7, _inclusive((6013, 6024)), "NACK-to-ACK with UCI", 0.001),
        (11, 0, 8, _inclusive((6013, 6024)), "ACK missed with UCI", 0.01),
        (12, 1, 1, _inclusive((6101, 6112)), "DTX-to-ACK", 0.01),
        (13, 1, 2, _inclusive((6101, 6106)), "NACK-to-ACK", 0.001),
        (14, 1, 3, _inclusive((6107, 6112)), "ACK missed", 0.01),
        (15, 2, 1, _inclusive((6201, 6206)), "DTX-to-ACK", 0.01),
        (16, 2, 3, _inclusive((6201, 6206)), "ACK missed", 0.01),
        (17, 2, 4, _inclusive((6211, 6216)), "UCI BLER", 0.01),
        (18, 3, 4, _inclusive((6301, 6309), (6311, 6319)), "UCI BLER", 0.01),
    )
    configured = set(pucch_performance_case_ids(version))
    tasks: list[PerformanceTask] = []
    for family_id, format_type, mode, cases, family, target in families:
        for case_id in cases:
            if case_id not in configured:
                continue
            config = resolve_pucch_case(
                case_id,
                format_type=format_type,
                test_mode=mode,
                version=version,
            )
            trials_per_slot = (
                len(config.pdus)
                if mode == 4
                else sum(sum(payload_lengths(pdu)) for pdu in config.pdus)
            )
            tasks.append(
                PerformanceTask(
                    family_id=family_id,
                    channel="pucch",
                    case_id=case_id,
                    family=f"format {format_type} {family}",
                    metric="error rate" if mode != 4 else "BLER",
                    target=target,
                    required_snr_db=config.row.required_snr_db,
                    trials_per_frame=trials_per_slot * config.carrier.slots_per_frame,
                    pucch_format=format_type,
                    pucch_mode=mode,
                )
            )
    return tasks


def _prach_tasks() -> list[PerformanceTask]:
    tasks: list[PerformanceTask] = []
    for family_id, false_detection, family, metric, target in (
        (19, False, "missed-preamble detection", "PMD", 0.001),
        (20, True, "false-preamble detection", "PFD", 0.01),
    ):
        for case_id in range(5001, 5025):
            config = resolve_prach_case(case_id)
            opportunities = len(
                derive_prach_config(config.occasion, config.carrier).subframe_numbers
            )
            tasks.append(
                PerformanceTask(
                    family_id=family_id,
                    channel="prach",
                    case_id=case_id,
                    family=family,
                    metric=metric,
                    target=target,
                    required_snr_db=config.row.required_snr_db,
                    trials_per_frame=opportunities,
                    false_detection=false_detection,
                )
            )
    return tasks


def _apply_perfsim_frame_and_prach_profiles(
    authored,
    family_overrides,
    frame_override,
    test_group,
    frame_plan,
    confidence,
    relative_half_width,
):
    """Apply frame-budget precedence and the authored Group 1 PRACH threshold."""
    return tuple(
        (
            replace(
                task,
                frames=family_overrides[task.family_id]
                if task.family_id in family_overrides
                else frame_override
                if frame_override is not None
                else 959
                if test_group == 1 and task.family_id == 19
                else GROUP3_DEFAULT_FRAMES
                if test_group == 3 and task.catalog_acceptance
                else GROUP4_DEFAULT_FRAMES
                if test_group == 4 and task.pusch_mode == 11
                else 1
                if task.catalog_acceptance
                else selected_campaign_frames(task)
                if frame_plan == "selected"
                else recommended_frames(
                    task, confidence=confidence, relative_half_width=relative_half_width
                ),
                prach_threshold=8.2
                if test_group == 1 and task.channel == "prach"
                else task.prach_threshold,
            )
            for task in authored
        )
    )


def _print_perfsim_execution_profiles(args, plan) -> None:
    """Print the selected campaign qualification and frame-budget profiles."""
    if args.pusch_allocation_prbs is not None:
        print(
            f"PUSCH allocation: {args.pusch_allocation_prbs} PRBs; "
            "carrier grid: 273 PRBs; BWP: 273 PRBs.\n"
        )
    if args.test_group == 1:
        print(
            "Qualified Group 1 PRACH profile: Family 19 defaults to 959 "
            "frames; Families 19/20 thr0 = 8.2. Explicit frame overrides "
            "take precedence.\n"
        )
    if args.test_group == 2 and args.campaign == "required-snr":
        point_kind = (
            "Estimator-qualified"
            if args.srs_channel_estimator in ("rkhs", "dft")
            else "authored"
        )
        print(
            "Group 2 qualification profile: estimated channel with "
            f"srsSlotUpdate = 20; 5 frames at {point_kind} SNR and "
            f"{point_kind} SNR - 0.25 dB; PASS requires strict worst-UE "
            f"TBER < 0.3 at {point_kind} SNR and >= 0.3 at the lower point.\n"
        )
    elif args.test_group == 4 and args.campaign == "required-snr":
        point_kind = "searched" if args.result_json is not None else "authored"
        print(
            f"Group 4 qualification profile: {plan[0].frames} frames at "
            f"{point_kind} SNR and {point_kind} SNR - 0.25 dB; PASS requires "
            f"strict TBER < 0.3 at {point_kind} SNR and >= 0.3 at the lower point.\n"
        )
    elif args.frame_plan == "selected":
        print(
            "Frame plan: selected ten-error campaign with Family 5 = 5 "
            "and Family 19 = 100.\n"
        )
    else:
        print(
            f"Frame plan: {args.confidence:.1%} confidence, "
            f"±{args.relative_half_width:.1%} relative half-width.\n"
        )
    if args.test_group == 3 and args.campaign == "estimation-error":
        print(
            "Group 3 PUSCH Mode-10 profile: TC7911-TC7918, default SNR "
            "range = -6:6:30 dB, 2 frames per case/SNR point, with catalog "
            "CFO/timing/pre-SINR/post-SINR acceptance. Explicit frame "
            "overrides take precedence.\n"
        )
        print(
            "PUSCH channel estimator: "
            f"{(args.pusch_channel_estimator or 'mmse').upper()}.\n"
        )


def _print_perfsim_channel_family_timings(
    plan, family_ids, family_timings, family_wall_seconds
) -> None:
    """Print accumulated family timing in the existing channel order."""
    print("Channel accumulated family timing summary:")
    print(
        "Channel  Items  Family wall (s)  Numerical window (s)  Block-3 tail (s)  Max numerical item (s)"
    )
    print("-" * 91)
    for channel in tuple(dict.fromkeys((task.channel for task in plan))):
        channel_families = tuple(
            (
                family_id
                for family_id in family_ids
                if family_id in family_timings
                and any(
                    (
                        task.family_id == family_id and task.channel == channel
                        for task in plan
                    )
                )
            )
        )
        item_count = sum(
            (family_timings[family_id].item_count for family_id in channel_families)
        )
        print(
            f"{channel:7s} {item_count:6d} "
            f"{sum(family_wall_seconds[value] for value in channel_families):15.3f} "
            f"{sum(family_timings[value].numerical_window_seconds for value in channel_families):21.3f} "
            f"{sum(family_timings[value].observation_tail_seconds for value in channel_families):17.3f} "
            f"{max((family_timings[value].max_item_numerical_seconds for value in channel_families), default=0.0):22.3f}"
        )


def _report_perfsim_boundary_row(
    args, envelope, accepted_values, work, family_points, family_failed
):
    """Print one qualified boundary and retain its case counters."""
    points = tuple(envelope.points)
    case_passed = _required_boundary_passed(points, accepted_values)
    (authored, lower) = points
    family_points += 1
    family_failed += int(not case_passed)
    lower_snr_db = authored.task.required_snr_db + lower.snr_offset_db
    print(
        f"{authored.task.family_id:2d} {authored.task.channel:7s} {authored.task.case_id:4d} {authored.task.required_snr_db:12.2f} {authored.error_rate:14.5g} {lower_snr_db:10.2f} {lower.error_rate:10.5g} {('PASS' if case_passed else 'FAIL'):7s} {work.runtime_seconds:10.3f}"
    )
    _print_perfsim_graph_diagnostics(args, lower)
    return (family_points, family_failed)


def _append_perfsim_estimation_case(
    envelope, accepted_values, estimation_cases, estimation_passed, estimation_failed
):
    """Append one estimation case and retain point verdict counters."""
    case_points: list[dict[str, object]] = []
    for result, accepted in zip(envelope.points, accepted_values, strict=True):
        estimation_passed += int(bool(accepted))
        estimation_failed += int(not accepted)
        measurements = (
            asdict(result.details)
            if isinstance(result.details, PerformanceMeasurements)
            else {}
        )
        case_points.append(
            {
                **measurements,
                "snr_offset_db": result.snr_offset_db,
                "passed": bool(accepted),
                "runtime_seconds": result.runtime_seconds,
            }
        )
    estimation_cases.append(
        {
            "case_id": envelope.points[0].task.case_id,
            "channel": envelope.points[0].task.propagation_channel,
            "frames_per_point": envelope.points[0].task.frames,
            "points": case_points,
        }
    )
    return (estimation_passed, estimation_failed)


def _print_perfsim_family_heading(args, boundary_table, measurement_table):
    """Print the heading for the selected family result format."""
    if boundary_table:
        if args.test_group == 2:
            point_label = (
                "Qualified"
                if args.srs_channel_estimator in ("rkhs", "dft")
                else "Authored"
            )
        else:
            point_label = "Default"
        print(
            f"ID Channel TC   {point_label} SNR  {point_label} TBER  Lower SNR  Lower TBER Verdict Runtime(s)"
        )
        print("-" * 98)
    elif measurement_table:
        print(
            "ID TC   Channel             SNR      cfo_err  timing_err  snr_meas  sinr_err  post_eq_snr_meas  post_eq_snr_err  dmrs_evm_post_eq_sinr  data_evm_post_eq_sinr  chest_err Runtime(s)"
        )
        print("-" * 209)
    else:
        print(
            "ID Channel TC   Metric       Target       Trials     Errors         Rate Verdict Runtime(s)"
        )
        print("-" * 100)


def _report_perfsim_family_outcomes(
    args,
    boundary_table,
    measurement_table,
    family_outcomes,
    estimation_json,
    estimation_cases,
    estimation_errors,
):
    """Print family result rows and count accepted or failed cases and points."""
    _print_perfsim_family_heading(args, boundary_table, measurement_table)
    family_failed = 0
    family_points = 0
    estimation_passed = 0
    estimation_failed = 0
    for work in family_outcomes:
        if args.verbose and work.output:
            print(work.output, end="" if work.output.endswith("\n") else "\n")
        from aerial_lls.regression.performance_campaign import PerformanceSweepResult

        envelope = work.value
        if not isinstance(envelope, PerformanceSweepResult):
            family_failed += 1
            if estimation_json:
                estimation_errors.append(
                    {
                        "work": work.identity,
                        "error": str(work.error or "missing result"),
                    }
                )
            print(f"{work.identity}: FAIL {work.error or 'missing result'}")
            continue
        record = dict(work.observations).get("performance-result")
        accepted_values = tuple(getattr(record, "verdicts", ()))
        if estimation_json:
            (estimation_passed, estimation_failed) = _append_perfsim_estimation_case(
                envelope,
                accepted_values,
                estimation_cases,
                estimation_passed,
                estimation_failed,
            )
        if boundary_table:
            (family_points, family_failed) = _report_perfsim_boundary_row(
                args, envelope, accepted_values, work, family_points, family_failed
            )
            continue
        for result, accepted in zip(envelope.points, accepted_values, strict=True):
            family_points += 1
            status = "PASS" if accepted else "FAIL"
            family_failed += int(not accepted)
            _print_perfsim_regular_result(
                measurement_table=measurement_table,
                args=args,
                result=result,
                status=status,
            )
    return (family_failed, family_points, estimation_passed, estimation_failed)


def _validate_perfsim_plan_controls(
    test_group, frame_plan, frame_override, family_frame_overrides
):
    """Validate the selected group and frame plans and normalize family frame overrides."""
    if test_group not in TEST_GROUP_CASES:
        supported = ", ".join((str(value) for value in TEST_GROUP_CASES))
        raise ValueError(f"test_group must be one of: {supported}")
    if frame_plan not in ("statistical", "selected"):
        raise ValueError("frame_plan must be statistical or selected")
    if frame_override is not None and frame_override < 1:
        raise ValueError("frame_override must be positive")
    family_overrides = dict(family_frame_overrides or {})
    if any(
        (
            family_id < 1 or frames < 1
            for (family_id, frames) in family_overrides.items()
        )
    ):
        raise ValueError("family frame overrides require positive IDs and frames")
    return family_overrides


def _print_perfsim_regular_result(measurement_table, args, result, status) -> None:
    """Print a regular or measurement performance row and optional graph diagnostics."""
    if measurement_table and isinstance(result.details, PerformanceMeasurements):
        details = result.details
        print(
            f"{result.task.family_id:2d} "
            f"{result.task.case_id:4d} "
            f"{result.task.propagation_channel:19s} "
            f"{details.snr_db:8.3f} "
            f"{details.cfo_error_hz:8.3f} "
            f"{details.timing_error_microseconds:11.3f} "
            f"{details.sinr_measurement_db:9.3f} "
            f"{details.sinr_error_db:9.3f} "
            f"{details.post_eq_sinr_measurement_db:16.3f} "
            f"{details.post_eq_sinr_error_db:16.3f} "
            f"{details.dmrs_evm_post_eq_sinr_db:22.3f} "
            f"{details.data_evm_post_eq_sinr_db:22.3f} "
            f"{details.channel_estimation_nmse_db:10.3f} "
            f"{result.runtime_seconds:10.3f}"
        )
    else:
        print(
            f"{result.task.family_id:2d} "
            f"{result.task.channel:7s} "
            f"{result.task.case_id:4d} "
            f"{result.task.metric:10s} "
            f"{result.task.target:10.3g} "
            f"{result.trials:12d} {result.errors:10d} "
            f"{result.error_rate:12.5g} "
            f"{status:7s} {result.runtime_seconds:10.3f}"
        )
    _print_perfsim_graph_diagnostics(args, result)


def _print_perfsim_graph_diagnostics(args, result) -> None:
    """Print requested backend diagnostics for one completed performance result."""
    if args.report_backend_decisions and result.diagnostics is not None:
        diagnostics = result.diagnostics
        print(
            "  graph diagnostics: "
            f"backend={diagnostics.backend} "
            f"captures={diagnostics.graph_capture_count} "
            f"replays={diagnostics.graph_replay_count} "
            f"signatures={diagnostics.graph_signature_count} "
            f"peak_reserved_mib="
            f"{diagnostics.peak_reserved_bytes / (1024 * 1024):.1f} "
            f"rng_final_offset={diagnostics.rng_final_offset}"
        )


def build_plan(
    *,
    test_group: int = 1,
    channels: tuple[Channel, ...] = ("pusch", "pucch", "prach", "pdsch"),
    cases: frozenset[int] | None = None,
    families: frozenset[int] | None = None,
    version: str = "38.104.v16.4",
    confidence: float = 0.95,
    relative_half_width: float = 0.20,
    frame_plan: Literal["statistical", "selected"] = "statistical",
    frame_override: int | None = None,
    family_frame_overrides: Mapping[int, int] | None = None,
) -> tuple[PerformanceTask, ...]:
    family_overrides = _validate_perfsim_plan_controls(
        test_group=test_group,
        frame_plan=frame_plan,
        frame_override=frame_override,
        family_frame_overrides=family_frame_overrides,
    )
    authored: list[PerformanceTask] = []
    if "pusch" in channels:
        authored.extend(_pusch_tasks())
    if "pucch" in channels:
        authored.extend(_pucch_tasks(version))
    if "prach" in channels:
        authored.extend(_prach_tasks())
    if "pdsch" in channels:
        authored.extend(_pdsch_tasks())
    authored.sort(key=lambda task: (task.family_id, task.case_id))
    group_cases = TEST_GROUP_CASES[test_group]
    if group_cases is not None:
        authored = [
            task for task in authored if task.case_id in group_cases[task.channel]
        ]
    if test_group == 2:
        authored = [replace(task, tber_reduction="worst-ue") for task in authored]
    if cases is not None:
        authored = [task for task in authored if task.case_id in cases]
    if families is not None:
        authored = [task for task in authored if task.family_id in families]
    return _apply_perfsim_frame_and_prach_profiles(
        authored=authored,
        family_overrides=family_overrides,
        frame_override=frame_override,
        test_group=test_group,
        frame_plan=frame_plan,
        confidence=confidence,
        relative_half_width=relative_half_width,
    )


def _run_task(
    task: PerformanceTask,
    runtime: dict[str, object],
) -> PerformanceResult:
    """Compatibility worker projected over the registered campaign adapter."""

    from aerial_lls.regression.campaign import CaptureSpec
    from aerial_lls.regression.performance_campaign import (
        PERFORMANCE_ADAPTERS,
        PerformancePointRequest,
    )
    from aerial_lls.runtime import ExecutionPolicy

    policy = ExecutionPolicy(
        device=worker_device(str(runtime["device"])),
        fidelity=str(runtime["fidelity"]),  # type: ignore[arg-type]
        precision=str(runtime["precision"]),  # type: ignore[arg-type]
        noise_backend=str(runtime["noise_backend"]),  # type: ignore[arg-type]
        torch_threads=int(runtime["torch_threads"]),
    )
    reference = PERFORMANCE_ADAPTERS[task.channel]
    callback = getattr(
        __import__(reference.module, fromlist=(reference.function,)), reference.function
    )
    outcome = callback(
        PerformancePointRequest(
            task=task,
            snr_offsets_db=(float(runtime["snr_offset"]),),
            version=str(runtime["version"]),
            legacy_slot_channel=bool(runtime["legacy_slot_channel"]),
        ),
        policy,
        None,
        CaptureSpec(performance_counters=(task.metric,), diagnostics=True),
    )
    from aerial_lls.regression.performance_campaign import PerformanceSweepResult

    if not isinstance(outcome.value, PerformanceSweepResult):
        raise TypeError("performance campaign adapter returned invalid result")
    result = outcome.value.points[0]
    if not isinstance(result, PerformanceResult):
        raise TypeError("performance campaign adapter returned invalid point")
    return result


_RESULT_ROW = re.compile(
    r"^\s*(?P<family>\d+)\s+"
    r"(?P<channel>pusch|pucch|prach|pdsch)\s+"
    r"(?P<case>\d+)\s+.+?\s+"
    r"(?P<target>[0-9.eE+-]+)\s+"
    r"(?P<trials>\d+)\s+(?P<errors>\d+)\s+"
    r"(?P<rate>[0-9.eE+-]+)\s+(?P<verdict>PASS|FAIL)"
    r"(?:\s+(?P<runtime>[0-9.eE+-]+))?\s*$"
)


def read_baseline_results(
    path: Path,
    plan: tuple[PerformanceTask, ...],
) -> dict[tuple[int, Channel, int], PerformanceResult]:
    """Read the stable summary rows from a completed zero-offset run."""

    indexed = {(task.family_id, task.channel, task.case_id): task for task in plan}
    results: dict[tuple[int, Channel, int], PerformanceResult] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _RESULT_ROW.match(line)
        if match is None:
            continue
        key = (
            int(match["family"]),
            match["channel"],
            int(match["case"]),
        )
        task = indexed.get(key)
        if task is None:
            continue
        result = PerformanceResult(
            task=task,
            trials=int(match["trials"]),
            errors=int(match["errors"]),
            error_rate=float(match["rate"]),
            snr_offset_db=0.0,
            runtime_seconds=(
                float(match["runtime"]) if match["runtime"] is not None else 0.0
            ),
        )
        authored_verdict = match["verdict"] == "PASS"
        if result.passed != authored_verdict:
            raise ValueError(f"inconsistent baseline verdict for family/case {key}")
        results[key] = replace(result, accepted=authored_verdict)
    missing = set(indexed) - set(results)
    if missing:
        examples = ", ".join(
            f"{family}/{channel}/{case}"
            for family, channel, case in sorted(missing)[:5]
        )
        raise ValueError(
            f"baseline log is incomplete; missing {len(missing)} result(s): {examples}"
        )
    return results


def _interpolate_boundary(
    failed: PerformanceResult,
    passed: PerformanceResult,
) -> float:
    if failed.passed or not passed.passed:
        raise ValueError("SNR boundary requires one failed and one passed point")
    rate_span = failed.error_rate - passed.error_rate
    if rate_span <= 0.0:
        return (failed.snr_offset_db + passed.snr_offset_db) / 2.0
    fraction = (failed.error_rate - failed.task.target) / rate_span
    return failed.snr_offset_db + fraction * (
        passed.snr_offset_db - failed.snr_offset_db
    )


def _refinement_offset(
    failed: PerformanceResult,
    passed: PerformanceResult,
    fine_step_db: float,
) -> float | None:
    """Return the next fine-grid bisection point, or None when adjacent."""
    if failed.passed or not passed.passed:
        raise ValueError("SNR refinement requires one failed and one passed point")
    span_db = passed.snr_offset_db - failed.snr_offset_db
    if span_db <= 0.0:
        raise ValueError("failed SNR point must be below passed SNR point")
    fine_steps = round(span_db / fine_step_db)
    if not math.isclose(span_db, fine_steps * fine_step_db, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("SNR bracket endpoints must lie on the fine-step grid")
    if fine_steps <= 1:
        return None
    return failed.snr_offset_db + (fine_steps // 2) * fine_step_db


def _print_snr_margin_report(margins: list[SnrMarginResult]) -> None:
    print(
        "\nFamily ID Case Channel/family                         Required SNR  "
        "Required error rate  Measured error rate  SNR Margin  Frames  "
        "Runtime"
    )
    print("-" * 143)
    for result in margins:
        print(
            f"{result.task.family_id:9d} {result.task.case_id:4d} "
            f"{(result.task.channel + ' ' + result.task.family)[:38]:38s} "
            f"{result.task.required_snr_db:12.3f} "
            f"{result.task.target:19.5g} "
            f"{result.baseline.error_rate:19.5g} "
            f"{result.margin_db:+10.3f} "
            f"{result.task.frames:7d} {result.runtime_seconds:8.3f}"
        )


def _parse_integer_selection(values: list[str] | None) -> frozenset[int] | None:
    if not values:
        return None
    cases: set[int] = set()
    for value in values:
        for token in value.replace(",", " ").split():
            if "-" in token:
                first, last = (int(part) for part in token.split("-", 1))
                if last < first:
                    raise ValueError(f"descending case range {token!r}")
                cases.update(range(first, last + 1))
            else:
                cases.add(int(token))
    return frozenset(cases)


def _parse_family_frame_overrides(values: list[str] | None) -> dict[int, int]:
    overrides: dict[int, int] = {}
    for value in values or ():
        try:
            family_text, frames_text = value.split("=", 1)
            family_id = int(family_text)
            frames = int(frames_text)
        except ValueError as error:
            raise ValueError(
                "family frame overrides must use FAMILY_ID=FRAMES"
            ) from error
        if family_id < 1 or frames < 1:
            raise ValueError("family frame overrides require positive IDs and frames")
        if family_id in overrides:
            raise ValueError(f"duplicate frame override for family {family_id}")
        overrides[family_id] = frames
    return overrides


def _print_plan(plan: tuple[PerformanceTask, ...]) -> None:
    print(
        "ID Channel TC   Family                         Metric    Target      Frames  Trials/frame"
    )
    print("-" * 101)
    for task in plan:
        print(
            f"{task.family_id:2d} {task.channel:7s} {task.case_id:4d} "
            f"{task.family[:30]:30s} {task.metric:9s} {task.target:10.3g} "
            f"{task.frames:10d} {task.trials_per_frame:13d}"
        )
    print(f"\nPlanned simulations: {len(plan)}")
    widths = {
        task.pusch_allocation_blocks
        for task in plan
        if task.pusch_allocation_blocks is not None
    }
    if widths:
        print(
            f"PUSCH allocation: {', '.join(str(width) for width in sorted(widths))} PRBs; "
            "carrier grid: 273 PRBs; BWP: 273 PRBs"
        )


def _execute_performance_wave(
    plan: tuple[PerformanceTask, ...],
    args: argparse.Namespace,
    *,
    device: str,
    offsets: Mapping[tuple[int, Channel, int], float],
    point_offsets: tuple[float, ...] | None = None,
    identity: str,
    scheduler=None,
) -> PerformanceWaveOutcome:
    """Execute one dependency-ready wave through the common campaign engine."""

    from aerial_lls.regression.campaign import CampaignScheduler
    from aerial_lls.regression.performance_campaign import performance_campaign_plan
    from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=True,
        queue_capacity=max(2, 2 * int(args.workers)),
        destinations_managed_by_consumers=True,
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        optimization_backend=getattr(args, "backend", "auto"),
        graph_warmup=int(getattr(args, "graph_warmup", 3)),
        plan_cache_mib=int(getattr(args, "plan_cache_mib", 1024)),
        require_graph=bool(getattr(args, "require_graph", False)),
        report_backend_decisions=bool(getattr(args, "report_backend_decisions", False)),
    )
    campaign = performance_campaign_plan(
        tuple(plan),
        execution_policy=policy,
        observation=observation,
        snr_offsets=offsets,
        point_offsets=point_offsets,
        version=args.test_version,
        legacy_slot_channel=bool(args.legacy_slot_channel),
        identity=identity,
    )
    selected_scheduler = scheduler or CampaignScheduler(
        args.workers, native_threads=args.torch_threads
    )
    outcome = selected_scheduler.run(campaign)
    results = []
    from aerial_lls.regression.performance_campaign import (
        PerformanceReportRecord,
        PerformanceSweepResult,
    )

    for work in outcome.work:
        if not isinstance(work.value, PerformanceSweepResult):
            raise RuntimeError(
                f"performance work {work.identity} failed: {work.error or work.status}"
            )
        record = dict(work.observations).get("performance-result")
        if not isinstance(record, PerformanceReportRecord) or work.error:
            raise RuntimeError(
                f"performance observation {work.identity} failed: "
                f"{work.error or 'missing result observer'}"
            )
        results.extend(
            (
                replace(result, accepted=accepted),
                work.output if index == 0 else "",
            )
            for index, (result, accepted) in enumerate(
                zip(record.result.points, record.accepted, strict=True)
            )
        )
    return PerformanceWaveOutcome(tuple(results), outcome)


def _family_campaign_points(
    family_plan: tuple[PerformanceTask, ...],
    args: argparse.Namespace,
) -> tuple[tuple[PerformanceTask, ...], tuple[float, ...] | None]:
    """Expand specialized multi-point sweeps for the campaign engine."""

    if args.test_group in {2, 4} and args.campaign == "required-snr":
        tasks = tuple(
            task for task in family_plan for _ in REQUIRED_BOUNDARY_SNR_OFFSETS_DB
        )
        offsets = tuple(
            offset
            for _task in family_plan
            for offset in REQUIRED_BOUNDARY_SNR_OFFSETS_DB
        )
        return tasks, offsets
    if args.test_group != 3 or args.campaign != "estimation-error":
        return family_plan, None
    tasks = tuple(task for task in family_plan for _snr_db in GROUP3_DEFAULT_SNR_DB)
    offsets = tuple(
        snr_db - task.required_snr_db
        for task in family_plan
        for snr_db in GROUP3_DEFAULT_SNR_DB
    )
    return tasks, offsets


def _required_boundary_passed(
    points: tuple[PerformanceResult, ...],
    accepted: tuple[bool, ...],
) -> bool:
    """Require the authored point to pass and its -0.25 dB neighbor to fail."""

    if len(points) != len(REQUIRED_BOUNDARY_SNR_OFFSETS_DB):
        raise RuntimeError(
            "required boundary qualification requires exactly two SNR points"
        )
    if tuple(point.snr_offset_db for point in points) != (
        REQUIRED_BOUNDARY_SNR_OFFSETS_DB
    ):
        raise RuntimeError(
            "required boundary qualification requires authored and "
            "authored-0.25 dB points"
        )
    if len(accepted) != len(points):
        raise RuntimeError(
            "required boundary qualification has incomplete point verdicts"
        )
    target = float(points[0].task.target)
    return bool(
        accepted[0]
        and not accepted[1]
        and points[0].error_rate < target <= points[1].error_rate
    )


def _execute(plan: tuple[PerformanceTask, ...], args: argparse.Namespace) -> int:
    validate_workers(args.workers)
    if args.torch_threads < 1:
        raise ValueError("torch_threads must be positive")
    device, gpu_ids = _resolve_runtime_device(args)
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph or args.backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    print(
        f"Running {len(plan)} 3GPP performance simulations with "
        f"{args.workers} worker(s) on {device}; backend={args.backend}; "
        f"execution={args.fidelity}; precision={args.precision}; "
        f"noise={args.noise_backend}."
    )
    _print_perfsim_execution_profiles(args, plan)
    from aerial_lls.regression.campaign import (
        CampaignScheduler,
        summarize_work_timing,
    )
    from aerial_lls.regression.performance_campaign import performance_campaign_plan
    from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=True,
        queue_capacity=max(2, 2 * int(args.workers)),
        destinations_managed_by_consumers=True,
    )
    selected_offsets = {
        (task.family_id, task.channel, task.case_id): float(args.snr_offset)
        for task in plan
    }
    started = time.perf_counter()
    completed = 0
    failed = 0
    estimation_json = (
        args.test_group == 3
        and args.campaign == "estimation-error"
        and args.result_json is not None
    )
    estimation_cases: list[dict[str, object]] = []
    estimation_errors: list[dict[str, str]] = []
    estimation_passed = 0
    estimation_failed = 0
    family_ids = tuple(dict.fromkeys(task.family_id for task in plan))
    family_wall_seconds: dict[int, float] = {}
    family_scheduler_seconds: dict[int, float] = {}
    family_timings = {}
    policy = ExecutionPolicy(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        optimization_backend=args.backend,
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph or args.backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    with (
        runtime_config.activated(),
        CampaignScheduler(
            args.workers,
            native_threads=args.torch_threads,
        ) as scheduler,
    ):
        for family_id in family_ids:
            family_plan = tuple(task for task in plan if task.family_id == family_id)
            campaign_tasks, point_offsets = _family_campaign_points(family_plan, args)
            print(
                f"Family {family_id} started: {family_plan[0].channel} "
                f"{family_plan[0].family} ({len(family_plan)} case(s)).",
                flush=True,
            )
            campaign = performance_campaign_plan(
                campaign_tasks,
                execution_policy=policy,
                observation=observation,
                snr_offsets=selected_offsets,
                point_offsets=point_offsets,
                version=args.test_version,
                legacy_slot_channel=bool(args.legacy_slot_channel),
                pusch_channel_estimator=(
                    PUSCH_ESTIMATOR_SELECTORS.get(args.pusch_channel_estimator)
                ),
                srs_channel_estimator=(
                    SRS_ESTIMATOR_SELECTORS.get(args.srs_channel_estimator)
                ),
                mcs_index=(
                    args.required_snr_mcs
                    if args.test_group == 2 and args.campaign == "required-snr"
                    else None
                ),
                identity=(
                    f"perfsim-group-{args.test_group}-{args.campaign}-"
                    f"family-{family_id}"
                ),
            )
            family_started = time.perf_counter()
            outcome = scheduler.run(campaign)
            family_outcomes = tuple(outcome.work)
            measurement_table = all(task.catalog_acceptance for task in family_plan)
            boundary_table = (
                args.test_group in {2, 4} and args.campaign == "required-snr"
            )
            (
                family_failed,
                family_points,
                family_estimation_passed,
                family_estimation_failed,
            ) = _report_perfsim_family_outcomes(
                args=args,
                boundary_table=boundary_table,
                measurement_table=measurement_table,
                family_outcomes=family_outcomes,
                estimation_json=estimation_json,
                estimation_cases=estimation_cases,
                estimation_errors=estimation_errors,
            )
            estimation_passed += family_estimation_passed
            estimation_failed += family_estimation_failed
            family_count = family_points
            completed += family_count
            failed += family_failed
            family_timing = summarize_work_timing(family_outcomes)
            family_timings[family_id] = family_timing
            family_scheduler_seconds[family_id] = outcome.elapsed_seconds
            family_wall_seconds[family_id] = time.perf_counter() - family_started
            print(
                f"Family {family_id} complete: PASS = "
                f"{family_count - family_failed}, FAIL = {family_failed}, "
                f"wall time = {family_wall_seconds[family_id]:.3f} seconds, "
                f"scheduler = {outcome.elapsed_seconds:.3f} seconds, "
                f"max numerical item = "
                f"{family_timing.max_item_numerical_seconds:.3f} seconds, "
                f"Block-3 tail = "
                f"{family_timing.observation_tail_seconds:.3f} seconds.\n",
                flush=True,
            )
    _print_perfsim_channel_family_timings(
        plan=plan,
        family_ids=family_ids,
        family_timings=family_timings,
        family_wall_seconds=family_wall_seconds,
    )
    print(f"Total = {completed}, PASS = {completed - failed}, FAIL = {failed}")
    print(
        "Sequential family wall time is "
        f"{sum(family_wall_seconds.values()):.3f} seconds; "
        "scheduler time is "
        f"{sum(family_scheduler_seconds.values()):.3f} seconds."
    )
    elapsed_seconds = time.perf_counter() - started
    if estimation_json:
        payload = {
            "schema": "lls.group3-estimation-error.v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "test_group": 3,
                "cases": sorted(task.case_id for task in plan),
                "snr_db": list(GROUP3_DEFAULT_SNR_DB),
                "pusch_channel_estimator": args.pusch_channel_estimator or "mmse",
                "pusch_allocation_prbs": args.pusch_allocation_prbs,
                "execution": args.fidelity,
                "precision": args.precision,
                "noise_backend": args.noise_backend,
                "backend": args.backend,
                "workers": args.workers,
                "gpu_ids": list(gpu_ids),
            },
            "cases": sorted(estimation_cases, key=lambda case: int(case["case_id"])),
            "errors": estimation_errors,
            "summary": {
                "total_points": estimation_passed + estimation_failed,
                "passed": estimation_passed,
                "failed": estimation_failed,
                "case_errors": len(estimation_errors),
            },
            "elapsed_seconds": elapsed_seconds,
        }
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Structured results: {args.result_json}")
    print(f"Elapsed time is {elapsed_seconds:.3f} seconds.")
    return int(failed > 0 or not completed)


def _validate_perfsim_margin_search_steps(args):
    """Validate adaptive margin-search controls and retain the authored coarse and fine steps."""
    validate_workers(args.workers)
    fine_step = args.snr_margin_step
    coarse_step = args.snr_margin_coarse_step
    if fine_step <= 0.0 or not math.isfinite(fine_step):
        raise ValueError("snr_margin_step must be a finite positive number")
    if coarse_step < fine_step or not math.isfinite(coarse_step):
        raise ValueError(
            "snr_margin_coarse_step must be finite and at least snr_margin_step"
        )
    coarse_fine_ratio = coarse_step / fine_step
    if not math.isclose(
        coarse_fine_ratio, round(coarse_fine_ratio), rel_tol=0.0, abs_tol=1e-09
    ):
        raise ValueError(
            "snr_margin_coarse_step must be an integer multiple of snr_margin_step"
        )
    if args.snr_margin_limit < coarse_step or not math.isfinite(args.snr_margin_limit):
        raise ValueError("snr_margin_limit must be finite and at least one coarse step")
    if args.snr_offset != 0.0:
        raise ValueError("snr_offset must be zero when continuing a baseline log")
    return (fine_step, coarse_step)


def _search_perfsim_coarse_margin_brackets(
    args,
    family_plan,
    family_id,
    device,
    scheduler,
    account_wave,
    search_runtime,
    baseline,
    brackets,
    coarse_step,
) -> None:
    """Run ordered coarse waves until each family case has a pass/fail bracket."""
    unresolved = {
        key: (
            task,
            coarse_step if not baseline[key].passed else -coarse_step,
            baseline[key],
        )
        for (key, task) in (
            ((task.family_id, task.channel, task.case_id), task) for task in family_plan
        )
    }
    round_number = 0
    while unresolved:
        round_number += 1
        current = list(unresolved.items())
        print(
            f"Family {family_id} coarse round {round_number}: running {len(current)} unresolved case(s).",
            flush=True,
        )
        outcomes = _execute_performance_wave(
            tuple((task for (_key, (task, _offset, _previous)) in current)),
            args,
            device=device,
            offsets={key: offset for (key, (_task, offset, _previous)) in current},
            identity=f"snr-margin-family-{family_id}-coarse-{round_number}",
            scheduler=scheduler,
        )
        account_wave(outcomes)
        for (key, (task, offset, previous)), (result, output) in zip(
            current, outcomes, strict=True
        ):
            _update_perfsim_coarse_margin_bracket(
                search_runtime=search_runtime,
                args=args,
                baseline=baseline,
                brackets=brackets,
                coarse_step=coarse_step,
                key=key,
                result=result,
                output=output,
                previous=previous,
                task=task,
                offset=offset,
                unresolved=unresolved,
            )


def _refine_perfsim_margin_brackets(
    args,
    family_plan,
    brackets,
    fine_step,
    family_id,
    device,
    scheduler,
    account_wave,
    search_runtime,
) -> None:
    """Run ordered fine waves until each family bracket reaches the requested grid."""
    refinement_round = 0
    family_keys = frozenset(
        ((task.family_id, task.channel, task.case_id) for task in family_plan)
    )
    while True:
        current = []
        for key, (failed, passed) in brackets.items():
            if key not in family_keys:
                continue
            offset = _refinement_offset(failed, passed, fine_step)
            if offset is not None:
                current.append((key, failed.task, offset))
        if not current:
            break
        refinement_round += 1
        print(
            f"Family {family_id} fine round {refinement_round}: running {len(current)} bracketed case(s).",
            flush=True,
        )
        outcomes = _execute_performance_wave(
            tuple((task for (_key, task, _offset) in current)),
            args,
            device=device,
            offsets={key: offset for (key, _task, offset) in current},
            identity=f"snr-margin-family-{family_id}-fine-{refinement_round}",
            scheduler=scheduler,
        )
        account_wave(outcomes)
        for (key, task, offset), (result, output) in zip(
            current, outcomes, strict=True
        ):
            _update_perfsim_fine_margin_bracket(
                search_runtime=search_runtime,
                args=args,
                brackets=brackets,
                key=key,
                result=result,
                output=output,
                task=task,
                offset=offset,
            )


def _collect_perfsim_family_margins(family_plan, brackets, baseline, search_runtime):
    """Collect each family case margin from its adjacent final bracket and cumulative runtime."""
    family_margins = []
    for task in family_plan:
        key = (task.family_id, task.channel, task.case_id)
        (failed, passed) = brackets[key]
        family_margins.append(
            SnrMarginResult(
                task=task,
                baseline=baseline[key],
                failed_point=failed,
                passed_point=passed,
                boundary_offset_db=_interpolate_boundary(failed, passed),
                runtime_seconds=search_runtime[key],
            )
        )
    return family_margins


def _update_perfsim_coarse_margin_bracket(
    search_runtime,
    args,
    baseline,
    brackets,
    coarse_step,
    key,
    result,
    output,
    previous,
    task,
    offset,
    unresolved,
) -> None:
    """Account for and report one coarse search result, then update its pass/fail bracket."""
    search_runtime[key] += result.runtime_seconds
    if args.verbose and output:
        print(output, end="" if output.endswith("\n") else "\n")
    baseline_result = baseline[key]
    changed = result.passed != previous.passed
    print(
        f"{task.family_id:2d} {task.channel:7s} "
        f"{task.case_id:4d} offset={offset:+6.2f} dB "
        f"rate={result.error_rate:12.5g} "
        f"{'PASS' if result.passed else 'FAIL'}"
        f"{'  BRACKETED' if changed else ''}",
        flush=True,
    )
    if changed:
        (failed, passed) = (
            (previous, result) if not baseline_result.passed else (result, previous)
        )
        brackets[key] = (failed, passed)
        del unresolved[key]
        return
    next_offset = offset + (coarse_step if not baseline_result.passed else -coarse_step)
    if abs(next_offset) > args.snr_margin_limit + 1e-12:
        raise ValueError(
            f"family {task.family_id} {task.channel} case {task.case_id} did not cross the target within ±{args.snr_margin_limit:g} dB"
        )
    unresolved[key] = (task, next_offset, result)


def _update_perfsim_fine_margin_bracket(
    search_runtime, args, brackets, key, result, output, task, offset
) -> None:
    """Account for and report one fine search result, then update its pass/fail bracket."""
    search_runtime[key] += result.runtime_seconds
    if args.verbose and output:
        print(output, end="" if output.endswith("\n") else "\n")
    (failed, passed) = brackets[key]
    if result.passed:
        brackets[key] = (failed, result)
    else:
        brackets[key] = (result, passed)
    print(
        f"{task.family_id:2d} {task.channel:7s} "
        f"{task.case_id:4d} offset={offset:+6.2f} dB "
        f"rate={result.error_rate:12.5g} "
        f"{'PASS' if result.passed else 'FAIL'}",
        flush=True,
    )


def _execute_snr_margin(
    plan: tuple[PerformanceTask, ...],
    args: argparse.Namespace,
) -> int:
    fine_step, coarse_step = _validate_perfsim_margin_search_steps(args)
    baseline = read_baseline_results(args.snr_margin_from_log, plan)
    device, gpu_ids = _resolve_runtime_device(args)
    print(
        f"Continuing {len(plan)} baseline results with a {coarse_step:g} dB "
        f"coarse / {fine_step:g} dB fine SNR-margin search on {device}."
    )
    print(f"Search limit: ±{args.snr_margin_limit:g} dB.\n")
    started = time.perf_counter()
    family_ids = tuple(dict.fromkeys(task.family_id for task in plan))
    brackets: dict[
        tuple[int, Channel, int],
        tuple[PerformanceResult, PerformanceResult],
    ] = {}
    search_runtime = {
        (task.family_id, task.channel, task.case_id): 0.0 for task in plan
    }
    family_wall_seconds: dict[int, float] = {}
    scheduler_wall_seconds = 0.0
    margins: list[SnrMarginResult] = []

    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph or args.backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    from aerial_lls.regression.campaign import CampaignScheduler

    def account_wave(outcomes: object) -> None:
        nonlocal scheduler_wall_seconds
        if not isinstance(outcomes, PerformanceWaveOutcome):
            return
        campaign_outcome = outcomes.campaign
        scheduler_wall_seconds += float(campaign_outcome.elapsed_seconds)

    with (
        runtime_config.activated(),
        CampaignScheduler(args.workers, native_threads=args.torch_threads) as scheduler,
    ):
        for family_id in family_ids:
            family_plan = tuple(task for task in plan if task.family_id == family_id)
            print(
                f"Family {family_id} margin search started: "
                f"{family_plan[0].channel} {family_plan[0].family} "
                f"({len(family_plan)} case(s)).",
                flush=True,
            )
            family_started = time.perf_counter()
            _search_perfsim_coarse_margin_brackets(
                args=args,
                family_plan=family_plan,
                family_id=family_id,
                device=device,
                scheduler=scheduler,
                account_wave=account_wave,
                search_runtime=search_runtime,
                baseline=baseline,
                brackets=brackets,
                coarse_step=coarse_step,
            )

            _refine_perfsim_margin_brackets(
                args=args,
                family_plan=family_plan,
                brackets=brackets,
                fine_step=fine_step,
                family_id=family_id,
                device=device,
                scheduler=scheduler,
                account_wave=account_wave,
                search_runtime=search_runtime,
            )
            family_margins = _collect_perfsim_family_margins(
                family_plan=family_plan,
                brackets=brackets,
                baseline=baseline,
                search_runtime=search_runtime,
            )
            margins.extend(family_margins)
            _print_snr_margin_report(family_margins)
            family_wall_seconds[family_id] = time.perf_counter() - family_started
            print(
                f"Family {family_id} margin search complete: "
                f"{len(family_margins)} case(s), wall time = "
                f"{family_wall_seconds[family_id]:.3f} seconds.\n",
                flush=True,
            )
    print(
        "\nPositive SNR margin means the target is reached below the authored "
        "required SNR."
    )
    print(
        "Boundary offset is linearly interpolated between the adjacent "
        f"{fine_step:g} dB pass/fail points."
    )
    print("Runtime is cumulative simulation time for the margin-search points.")
    print(
        "Campaign wall time is "
        f"{scheduler_wall_seconds:.3f} seconds across sequential search waves."
    )
    print(f"Elapsed time is {time.perf_counter() - started:.3f} seconds.")
    return 0


def _validate_perfsim_group4_search_steps(args):
    """Validate the fixed Group 4 fine grid and its coarse bracketing controls."""
    validate_workers(args.workers)
    if not math.isclose(
        args.snr_margin_step, GROUP4_SNR_STEP_DB, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            f"Group 4 fixes the SNR search step at {GROUP4_SNR_STEP_DB:g} dB"
        )
    coarse_step = args.snr_margin_coarse_step
    if coarse_step < GROUP4_SNR_STEP_DB or not math.isfinite(coarse_step):
        raise ValueError("snr_margin_coarse_step must be finite and at least 0.25 dB")
    coarse_fine_ratio = coarse_step / GROUP4_SNR_STEP_DB
    if not math.isclose(
        coarse_fine_ratio, round(coarse_fine_ratio), rel_tol=0.0, abs_tol=1e-09
    ):
        raise ValueError(
            "snr_margin_coarse_step must be an integer multiple of 0.25 dB"
        )
    if args.snr_margin_limit < coarse_step or not math.isfinite(args.snr_margin_limit):
        raise ValueError("snr_margin_limit must be finite and at least one coarse step")
    return coarse_step


def _search_perfsim_group4_coarse_brackets(
    args, unresolved, coarse_step, run_wave, scheduler, brackets
) -> None:
    """Run Group 4 coarse waves until each case has a strict TBER bracket."""
    round_number = 0
    while unresolved:
        round_number += 1
        selected = []
        for key, (task, direction, previous) in unresolved.items():
            offset = previous.snr_offset_db + direction * coarse_step
            if abs(offset) > args.snr_margin_limit + 1e-12:
                raise ValueError(
                    f"TC{task.case_id} did not cross strict TBER < 0.3 within +/-{args.snr_margin_limit:g} dB"
                )
            selected.append((key, task, offset))
        print(
            f"Group 4 search round {round_number}: running {len(selected)} unresolved case(s).",
            flush=True,
        )
        for key, task, result in run_wave(
            selected,
            identity=f"perfsim-group-4-snr-search-round-{round_number}",
            scheduler=scheduler,
        ):
            (_task, direction, previous) = unresolved[key]
            if result.passed != previous.passed:
                (failed, passed) = (
                    (previous, result) if direction > 0 else (result, previous)
                )
                brackets[key] = (failed, passed)
                del unresolved[key]
                print(
                    f"TC{task.case_id} boundary found: "
                    f"{task.required_snr_db + failed.snr_offset_db:+.2f} dB "
                    f"FAIL, {task.required_snr_db + passed.snr_offset_db:+.2f} "
                    "dB PASS.",
                    flush=True,
                )
            else:
                unresolved[key] = (task, direction, result)


def _refine_perfsim_group4_brackets(
    plan, key_for, brackets, run_wave, scheduler
) -> None:
    """Refine Group 4 brackets on the authored quarter-dB grid."""
    refinement_round = 0
    while True:
        selected = []
        for task in plan:
            key = key_for(task)
            (failed, passed) = brackets[key]
            offset = _refinement_offset(failed, passed, GROUP4_SNR_STEP_DB)
            if offset is not None:
                selected.append((key, task, offset))
        if not selected:
            break
        refinement_round += 1
        print(
            f"Group 4 fine round {refinement_round}: running {len(selected)} bracketed case(s).",
            flush=True,
        )
        for key, _task, result in run_wave(
            selected,
            identity=f"perfsim-group-4-snr-search-fine-{refinement_round}",
            scheduler=scheduler,
        ):
            (failed, passed) = brackets[key]
            brackets[key] = (failed, result) if result.passed else (result, passed)


def _perfsim_group4_search_rows(plan, key_for, brackets, attempts):
    """Print and collect ordered Group 4 boundary rows with every attempted point."""
    rows: list[dict[str, object]] = []
    print(
        "\nTC   FRC            PRBs Authored SNR  Minimum SNR  TBER at minimum  "
        "Lower failed SNR  Lower TBER  Attempts Runtime(s)"
    )
    print("-" * 126)
    for task in plan:
        key = key_for(task)
        (failed, passed) = brackets[key]
        spec = performance_case_spec(task.case_id)
        config = performance_case_config(
            task.case_id, resource_blocks=task.pusch_resource_blocks
        )
        runtime_seconds = sum((point.runtime_seconds for point in attempts[key]))
        minimum_snr = task.required_snr_db + passed.snr_offset_db
        failed_snr = task.required_snr_db + failed.snr_offset_db
        print(
            f"{task.case_id:4d} {spec.frc:14s} "
            f"{config.allocation.rb_size:4d} {task.required_snr_db:12.2f} "
            f"{minimum_snr:12.2f} {passed.error_rate:16.5f} "
            f"{failed_snr:16.2f} {failed.error_rate:11.5f} "
            f"{len(attempts[key]):8d} {runtime_seconds:10.3f}"
        )
        rows.append(
            {
                "case_id": task.case_id,
                "frc": spec.frc,
                "resource_blocks": config.allocation.rb_size,
                "authored_snr_db": task.required_snr_db,
                "minimum_snr_db": minimum_snr,
                "minimum_tber": passed.error_rate,
                "lower_failed_snr_db": failed_snr,
                "lower_failed_tber": failed.error_rate,
                "runtime_seconds": runtime_seconds,
                "attempts": [
                    {
                        "snr_db": task.required_snr_db + point.snr_offset_db,
                        "snr_offset_db": point.snr_offset_db,
                        "frames": task.frames,
                        "transport_blocks": point.trials,
                        "transport_block_errors": point.errors,
                        "tber": point.error_rate,
                        "passed": point.passed,
                        "runtime_seconds": point.runtime_seconds,
                    }
                    for point in attempts[key]
                ],
            }
        )
    return rows


def _execute_group4_snr_search(
    plan: tuple[PerformanceTask, ...],
    args: argparse.Namespace,
) -> int:
    """Find the lowest adjacent 0.25 dB grid point with strict TBER < 0.3."""

    coarse_step = _validate_perfsim_group4_search_steps(args)
    device, gpu_ids = _resolve_runtime_device(args)
    backend = "graph" if torch.device(device).type == "cuda" else "prepared"

    print(
        f"Group 4 Mode-11 SNR search: {len(plan)} cases, "
        f"{plan[0].frames} frames per point, strict TBER < 0.3, "
        f"{coarse_step:g} dB coarse / {GROUP4_SNR_STEP_DB:g} dB fine, "
        f"backend={backend}, "
        f"workers={args.workers}."
    )
    print(f"Search limit: +/-{args.snr_margin_limit:g} dB.\n")

    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="performance",
        backend=backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    from aerial_lls.regression.campaign import CampaignScheduler

    def key_for(task: PerformanceTask) -> tuple[int, Channel, int]:
        return task.family_id, task.channel, task.case_id

    attempts: dict[tuple[int, Channel, int], list[PerformanceResult]] = {
        key_for(task): [] for task in plan
    }
    unresolved: dict[
        tuple[int, Channel, int],
        tuple[PerformanceTask, int, PerformanceResult],
    ] = {}
    brackets: dict[
        tuple[int, Channel, int],
        tuple[PerformanceResult, PerformanceResult],
    ] = {}
    started = time.perf_counter()

    def run_wave(
        selected: list[tuple[tuple[int, Channel, int], PerformanceTask, float]],
        *,
        identity: str,
        scheduler: CampaignScheduler,
    ) -> list[tuple[tuple[int, Channel, int], PerformanceTask, PerformanceResult]]:
        outcome = _execute_performance_wave(
            tuple(task for _key, task, _offset in selected),
            args,
            device=device,
            offsets={key: offset for key, _task, offset in selected},
            identity=identity,
            scheduler=scheduler,
        )
        projected = []
        for (key, task, _offset), (result, output) in zip(
            selected, outcome, strict=True
        ):
            if args.verbose and output:
                print(output, end="" if output.endswith("\n") else "\n")
            attempts[key].append(result)
            absolute_snr = task.required_snr_db + result.snr_offset_db
            print(
                f"TC{task.case_id} SNR={absolute_snr:+7.2f} dB "
                f"offset={result.snr_offset_db:+6.2f} dB "
                f"TB={result.trials:5d} errors={result.errors:5d} "
                f"TBER={result.error_rate:.5f} "
                f"{'PASS' if result.passed else 'FAIL'}",
                flush=True,
            )
            projected.append((key, task, result))
        return projected

    with (
        runtime_config.activated(),
        CampaignScheduler(args.workers, native_threads=args.torch_threads) as scheduler,
    ):
        baseline_selection = [(key_for(task), task, 0.0) for task in plan]
        print("Group 4 baseline round: running every authored SNR.", flush=True)
        for key, task, result in run_wave(
            baseline_selection,
            identity="perfsim-group-4-snr-search-baseline",
            scheduler=scheduler,
        ):
            direction = -1 if result.passed else 1
            unresolved[key] = (task, direction, result)

        _search_perfsim_group4_coarse_brackets(
            args=args,
            unresolved=unresolved,
            coarse_step=coarse_step,
            run_wave=run_wave,
            scheduler=scheduler,
            brackets=brackets,
        )

        _refine_perfsim_group4_brackets(
            plan=plan,
            key_for=key_for,
            brackets=brackets,
            run_wave=run_wave,
            scheduler=scheduler,
        )

    rows = _perfsim_group4_search_rows(
        plan=plan, key_for=key_for, brackets=brackets, attempts=attempts
    )

    elapsed = time.perf_counter() - started
    if args.result_json is not None:
        payload = {
            "schema": "lls.group4-snr-search.v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "test_group": 4,
                "pusch_mode": 11,
                "frames": plan[0].frames,
                "resource_blocks": sorted(
                    {int(row["resource_blocks"]) for row in rows}
                ),
                "tber_operator": "<",
                "tber_target": 0.3,
                "snr_step_db": GROUP4_SNR_STEP_DB,
                "snr_coarse_step_db": coarse_step,
                "snr_margin_limit_db": args.snr_margin_limit,
                "backend": "graph",
                "workers": args.workers,
                "gpu_ids": list(gpu_ids),
            },
            "cases": rows,
            "elapsed_seconds": elapsed,
        }
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _mcs_search_snr_values(
    args: argparse.Namespace,
    default: tuple[float, ...],
) -> tuple[float, ...]:
    """Return the ordered absolute-SNR points selected for an MCS search."""

    authored = args.mcs_snr_db
    if authored is None:
        return default
    tokens = (
        token
        for group in authored
        for token in (group if isinstance(group, (list, tuple)) else (group,))
    )
    values_list: list[float] = []
    for token in tokens:
        for value in str(token).split(","):
            value = value.strip()
            if not value:
                continue
            try:
                values_list.append(float(value))
            except ValueError as error:
                raise ValueError(
                    "mcs_snr_db values must be comma-separated numbers"
                ) from error
    if not values_list:
        raise ValueError("mcs_snr_db requires at least one SNR value")
    values = tuple(sorted(values_list))
    if any(not math.isfinite(value) for value in values):
        raise ValueError("MCS-search SNR values must be finite")
    if len(set(values)) != len(values):
        raise ValueError("MCS-search SNR values must be unique")
    return values


def _format_group2_trial_log(result: Mapping[str, object]) -> str:
    """Format every attempted MCS and all per-UE TBER/SNR measurements."""

    channel = str(result["channel"]).upper()
    case_id = int(result["case_id"])
    user_count = int(result["users"])
    lines = [
        f"{channel} TC{case_id} attempted MCS results "
        f"({user_count} UEs; UE numbering is zero-based):",
        "SNR(dB) MCS Frames Phase          Verdict Per-UE TBER | "
        "equation post-eq SNR dB | DMRS-EVM post-eq SNR dB | "
        "data-EVM post-eq SNR dB",
    ]
    trials = result["trials"]
    if not isinstance(trials, list):
        raise TypeError("Group-2 MCS-search trials must be a list")
    for trial in trials:
        if not isinstance(trial, Mapping):
            raise TypeError("Group-2 MCS-search trial must be a mapping")
        rates = trial["per_user_tber"]
        if not isinstance(rates, list):
            raise TypeError("Group-2 per-UE TBER must be a list")
        rendered_rates = ", ".join(
            f"UE{index}={float(value):.3f}" for index, value in enumerate(rates)
        )
        equation_values = trial.get("per_user_equation_post_eq_snr_db")
        evm_values = trial.get("per_user_dmrs_evm_post_eq_snr_db")
        data_evm_values = trial.get("per_user_data_evm_post_eq_snr_db")

        def render_metric(values: object) -> str:
            if not isinstance(values, list):
                return "n/a"
            return ", ".join(
                f"UE{index}={'n/a' if value is None else f'{float(value):.3f}'}"
                for index, value in enumerate(values)
            )

        lines.append(
            f"{float(trial['snr_db']):7.1f} "
            f"{int(trial['mcs']):3d} "
            f"{int(trial['frames']):6d} "
            f"{str(trial['phase']):14s} "
            f"{'PASS' if bool(trial['passed']) else 'FAIL':7s} "
            f"[{rendered_rates}] | [{render_metric(equation_values)}] | "
            f"[{render_metric(evm_values)}] | "
            f"[{render_metric(data_evm_values)}]"
        )
    return "\n".join(lines)


def _format_group2_post_snr_case_log(result: Mapping[str, object]) -> str:
    """Format one completed Group-2 post-SNR case as one log block."""

    lines = [
        f"{str(result['channel']).upper()} TC{result['case_id']} "
        f"complete on {result['device']} in "
        f"{float(result['runtime_seconds']):.3f} seconds.",
        "Channel TC   SNR MCS AWGN@TBER0.3(dB) UE-mean-equation(dB) "
        "UE-mean-DMRS-EVM(dB) UE-mean-data-EVM(dB)",
    ]
    rows = result["snr_results"]
    if not isinstance(rows, list):
        raise TypeError("Group-2 post-SNR rows must be a list")

    def metric(value: object) -> str:
        return "         n/a" if value is None else f"{float(value):12.3f}"

    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("Group-2 post-SNR row must be a mapping")
        lines.append(
            f"{str(row['channel']).upper():7s} "
            f"{int(row['case_id']):4d} "
            f"{float(row['snr_db']):5.1f} "
            f"{int(row['mcs']):3d} "
            f"{float(row['awgn_snr_at_tber_0p3_db']):16.2f} "
            f"{metric(row['equation_post_eq_snr_db'])} "
            f"{metric(row['dmrs_evm_post_eq_snr_db'])} "
            f"{metric(row['data_evm_post_eq_snr_db'])}"
        )
    return "\n".join(lines)


def _validate_perfsim_group3_boundary_settings(payload, channel_knowledge):
    """Validate the estimator profile recorded by a Group 3 boundary search."""
    settings = payload.get("configuration", {})
    if channel_knowledge == "perfect":
        if settings.get("channel_knowledge") != "perfect":
            raise ValueError(
                "Group 3 boundaries file must be a perfect-channel SNR-search result"
            )
    elif channel_knowledge == "dft":
        if (
            settings.get("estimated_channel_estimator") != "dft"
            or settings.get("channel_knowledge", "estimated") != "estimated"
        ):
            raise ValueError("Group 3 boundaries file must be a DFT SNR-search result")
    else:
        raise ValueError(f"Unsupported Group 3 channel knowledge: {channel_knowledge}")


def _load_group3_dft_boundaries(
    path: Path, selected_cases: set[int], *, channel_knowledge: str = "dft"
) -> dict[int, tuple[tuple[int, float], ...]]:
    """Load fully qualified DFT or perfect-channel SNR-search boundaries."""
    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        GROUP3_REQUIRED_BOUNDARIES,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "lls.group3-snr-search.v1":
        raise ValueError("Group 3 boundaries file has the wrong schema")
    _validate_perfsim_group3_boundary_settings(payload, channel_knowledge)
    result = {}
    for case in payload["cases"]:
        case_id = int(case["case_id"])
        if case_id in result:
            raise ValueError(f"duplicate DFT boundary case {case_id}")
        rows = case["boundaries"]
        expected_mcs = {mcs for (mcs, _) in GROUP3_REQUIRED_BOUNDARIES[case_id]}
        if {int(row["mcs"]) for row in rows} != expected_mcs:
            raise ValueError(f"DFT boundary case {case_id} has incomplete MCS coverage")
        if any(
            (
                row["status"] != "qualified" or row["qualified_snr_db"] is None
                for row in rows
            )
        ):
            raise ValueError(f"DFT boundary case {case_id} is not fully qualified")
        result[case_id] = tuple(
            ((int(row["mcs"]), float(row["qualified_snr_db"])) for row in rows)
        )
    missing = selected_cases - result.keys()
    if missing:
        raise ValueError(f"DFT boundaries missing case(s): {sorted(missing)}")
    return result


def _read_perfsim_group2_boundary_row(row, case_id, mcs, mcs_selection):
    """Validate one selected Group 2 boundary and read its passing SNR."""
    if (
        mcs is None
        and mcs_selection == 10
        and (row.get("mcs") != 10 or row.get("authored_mcs") != 10)
    ):
        raise ValueError(
            f"Group 2 DFT boundary case {case_id} must use authored MCS 10"
        )
    if mcs is not None and (
        row.get("mcs") != mcs
        or (mcs_selection == "authored" and row.get("authored_mcs") != mcs)
    ):
        raise ValueError(f"Group 2 boundary case {case_id} must use MCS {mcs}")
    if row["status"] != "bounded" or row["required_snr_db"] is None:
        raise ValueError(f"Group 2 DFT boundary case {case_id} is not bounded")
    selected_snr = float(row["required_snr_db"])
    if abs(float(row["adjacent_failed_snr_db"]) - (selected_snr - 0.25)) > 1e-06:
        raise ValueError(
            f"Group 2 DFT boundary case {case_id} lacks a 0.25 dB lower point"
        )
    return selected_snr


def _load_group2_dft_boundaries(
    path: Path,
    selected_cases: set[int],
    *,
    estimator: str = "dft",
    mcs: int | None = None,
) -> dict[int, float]:
    """Require matching bounded worst-UE search results for selected cases."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "lls.group2-required-snr-search.v2":
        raise ValueError("Group 2 boundaries file has the wrong schema")
    settings = payload.get("configuration", {})
    if settings.get("srs_channel_estimator") != estimator:
        raise ValueError(
            f"Group 2 boundaries file must be a {estimator.upper()} SRS search result"
        )
    mcs_selection = settings.get("mcs")
    if settings.get("tber_reduction") != "worst-ue":
        raise ValueError("Group 2 boundaries need worst-UE TBER")
    if mcs is None and mcs_selection not in ("authored", 10):
        raise ValueError(
            "Group 2 DFT boundaries need authored or MCS 10 and worst-UE TBER"
        )
    if mcs is not None and mcs_selection not in ("authored", mcs):
        raise ValueError(f"Group 2 boundaries must use MCS {mcs}")
    result: dict[int, float] = {}
    for row in payload["cases"]:
        case_id = int(row["case_id"])
        if case_id not in selected_cases:
            continue
        if case_id in result:
            raise ValueError(f"duplicate Group 2 DFT boundary case {case_id}")
        selected_snr = _read_perfsim_group2_boundary_row(
            row, case_id, mcs, mcs_selection
        )
        result[case_id] = selected_snr
    missing = selected_cases - result.keys()
    if missing:
        raise ValueError(f"Group 2 DFT boundaries missing case(s): {sorted(missing)}")
    return result


def _read_perfsim_group4_boundary_row(row, case_id, selected_by_id):
    """Validate one Group 4 boundary against its authored task and lower point."""
    task = selected_by_id[case_id]
    config = performance_case_config(
        case_id, resource_blocks=task.pusch_resource_blocks
    )
    if int(row["resource_blocks"]) != config.allocation.rb_size:
        raise ValueError(f"Group 4 boundary case {case_id} has the wrong PRB count")
    authored = float(row["authored_snr_db"])
    minimum = float(row["minimum_snr_db"])
    lower = float(row["lower_failed_snr_db"])
    if not all((math.isfinite(value) for value in (authored, minimum, lower))):
        raise ValueError(f"Group 4 boundary case {case_id} has a nonfinite SNR")
    if not math.isclose(authored, task.required_snr_db, abs_tol=1e-09):
        raise ValueError(f"Group 4 boundary case {case_id} has a stale authored SNR")
    if not math.isclose(minimum - lower, GROUP4_SNR_STEP_DB, abs_tol=1e-09):
        raise ValueError(
            f"Group 4 boundary case {case_id} lacks an adjacent lower point"
        )
    passing_tber = float(row["minimum_tber"])
    lower_tber = float(row["lower_failed_tber"])
    if not 0 <= passing_tber < 0.3 or not 0.3 <= lower_tber <= 1:
        raise ValueError(f"Group 4 boundary case {case_id} is not qualified")
    return minimum


def _load_group4_snr_boundaries(
    path: Path, selected: tuple[PerformanceTask, ...]
) -> dict[int, float]:
    """Read qualified Group 4 boundaries for a required-SNR replay."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "lls.group4-snr-search.v2":
        raise ValueError("Group 4 boundaries file has the wrong schema")
    settings = payload.get("configuration", {})
    if settings.get("test_group") != 4 or settings.get("pusch_mode") != 11:
        raise ValueError("Group 4 boundaries file has the wrong campaign")
    if not math.isclose(
        float(settings.get("snr_step_db", float("nan"))),
        GROUP4_SNR_STEP_DB,
        rel_tol=0.0,
        abs_tol=1e-09,
    ):
        raise ValueError("Group 4 boundaries require a 0.25 dB search grid")
    selected_by_id = {task.case_id: task for task in selected}
    if settings.get("frames") != selected[0].frames:
        raise ValueError("Group 4 boundaries have the wrong frame count")
    result: dict[int, float] = {}
    for row in payload["cases"]:
        case_id = int(row["case_id"])
        if case_id not in selected_by_id:
            continue
        if case_id in result:
            raise ValueError(f"duplicate Group 4 boundary case {case_id}")
        minimum = _read_perfsim_group4_boundary_row(row, case_id, selected_by_id)
        result[case_id] = minimum
    missing = selected_by_id.keys() - result.keys()
    if missing:
        raise ValueError(f"Group 4 boundaries missing case(s): {sorted(missing)}")
    return result


def _execute_group3_required(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Qualify the characterized Group-3 MCS/SNR boundaries."""

    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        GROUP3_REQUIRED_MCS,
        MCS_TABLE_NUMBER,
        REQUIRED_FRAMES,
        REQUIRED_SNR_DELTA_DB,
        TBER_TARGET,
    )

    boundaries = args.group3_selected_boundaries
    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    backend = "graph" if torch.device(device).type == "cuda" else "prepared"
    runtime = {
        "device": device,
        "backend": backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "estimated_channel_estimator": (
            None
            if args.perfect_channel
            else PUSCH_ESTIMATOR_SELECTORS.get(args.pusch_channel_estimator, 1)
        ),
        "perfect_channel": args.perfect_channel,
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    calls = [
        (
            "aerial_lls.regression.applications.performance.group3_mcs_search",
            "run_group3_case_required",
            (
                task.case_id,
                boundaries[task.case_id],
                runtime,
            ),
            {},
        )
        for task in plan
    ]
    boundary_count = sum(len(boundaries[task.case_id]) for task in plan)
    print(
        f"Group 3 required boundary qualification: {len(calls)} cases, "
        f"{boundary_count} MCS/SNR boundaries, table-{MCS_TABLE_NUMBER} "
        f"MCS {'/'.join(map(str, GROUP3_REQUIRED_MCS))}, "
        f"{REQUIRED_FRAMES} frames per point, required SNR "
        f"and required-{REQUIRED_SNR_DELTA_DB:g} dB; PASS requires "
        f"required TBER < {TBER_TARGET} and lower TBER > {TBER_TARGET}; "
        f"fast/fp32/torch, estimator={'perfect' if args.perfect_channel else args.pusch_channel_estimator or 'mmse'}, "
        f"backend={backend}, workers={args.workers}, "
        f"GPUs={gpu_ids}.",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n")
            results.append(result)
            print(
                f"TC{result['case_id']} complete on {result['device']} in "
                f"{float(result['runtime_seconds']):.3f} seconds: "
                f"{'PASS' if bool(result['passed']) else 'FAIL'}.",
                flush=True,
            )
    results.sort(key=lambda value: int(value["case_id"]))

    print(
        "\nTC   Channel             L MCS Required SNR Required TBER "
        "Lower SNR Lower TBER Verdict Runtime(s)"
    )
    print("-" * 111)
    passed = 0
    for result in results:
        boundaries = result["boundaries"]
        if not isinstance(boundaries, list):
            raise TypeError("Group-3 required boundaries must be a list")
        for row in boundaries:
            if not isinstance(row, Mapping):
                raise TypeError("Group-3 required boundary must be a mapping")
            accepted = bool(row["passed"])
            passed += int(accepted)
            print(
                f"{int(result['case_id']):4d} "
                f"{str(result['channel']):19s} "
                f"{int(result['layers']):1d} "
                f"{int(row['mcs']):3d} "
                f"{float(row['required_snr_db']):12.2f} "
                f"{float(row['required_tber']):13.4f} "
                f"{float(row['lower_snr_db']):9.2f} "
                f"{float(row['lower_tber']):10.4f} "
                f"{'PASS' if accepted else 'FAIL':7s} "
                f"{float(row['runtime_seconds']):10.3f}"
            )
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group3-required.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 3,
            "cases": sorted(task.case_id for task in plan),
            "mcs_table": MCS_TABLE_NUMBER,
            "mcs": list(GROUP3_REQUIRED_MCS),
            "frames_per_point": REQUIRED_FRAMES,
            "required_tber_operator": "<",
            "lower_tber_operator": ">",
            "tber_target": TBER_TARGET,
            "lower_snr_delta_db": -REQUIRED_SNR_DELTA_DB,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": backend,
            "pusch_channel_estimator": None
            if args.perfect_channel
            else args.pusch_channel_estimator or "mmse",
            "channel_knowledge": "perfect" if args.perfect_channel else "estimated",
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "summary": {
            "total": boundary_count,
            "passed": passed,
            "failed": boundary_count - passed,
        },
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(
        f"Total = {boundary_count}, PASS = {passed}, FAIL = {boundary_count - passed}"
    )
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return int(passed != boundary_count)


def _execute_group3_snr_search(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Search Group-3 TBER boundaries from qualified estimator SNRs."""

    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        GROUP3_REQUIRED_BOUNDARIES,
        MCS_TABLE_NUMBER,
        REQUIRED_FRAMES,
        TBER_TARGET,
        group3_required_boundaries,
    )

    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    starting_boundaries = (
        group3_required_boundaries("rkhs")
        if args.perfect_channel
        else GROUP3_REQUIRED_BOUNDARIES
    )
    starting_label = "qualified RKHS" if args.perfect_channel else "documented MMSE"
    progress_root = args.result_json.with_suffix("")
    progress_dir = progress_root.parent / f"{progress_root.name}_progress"
    runtime = {
        "device": device,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "estimated_channel_estimator": (
            None
            if args.perfect_channel
            else PUSCH_ESTIMATOR_SELECTORS.get(args.pusch_channel_estimator, 1)
        ),
        "perfect_channel": args.perfect_channel,
        "snr_step_db": args.snr_step,
        "direction": "up" if args.perfect_channel else None,
        # High-MCS genie boundaries can sit over 12 dB below the RKHS start.
        "max_steps": 24 if args.perfect_channel else 12,
        "progress_dir": str(progress_dir),
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    calls = [
        (
            "aerial_lls.regression.applications.performance.group3_mcs_search",
            "run_group3_case_snr_search",
            (task.case_id, starting_boundaries[task.case_id], runtime),
            {},
        )
        for task in plan
    ]
    print(
        f"Group 3 {'perfect' if args.perfect_channel else args.pusch_channel_estimator or 'mmse'} table-"
        f"{MCS_TABLE_NUMBER} SNR search: {len(calls)} cases, "
        f"{REQUIRED_FRAMES} frames per point, start at {starting_label} SNR, "
        f"bracket in the needed direction by {4 * args.snr_step:g} dB, refine by "
        f"{2 * args.snr_step:g}/{args.snr_step:g} dB until "
        f"TBER >= {TBER_TARGET}; "
        f"fast/fp32/torch, {args.backend}, workers={args.workers}, GPUs={gpu_ids}. "
        f"Per-point progress: {progress_dir}",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n")
            results.append(result)
            qualified = sum(
                row["status"] == "qualified" for row in result["boundaries"]
            )
            print(
                f"TC{result['case_id']} complete on {result['device']} in "
                f"{float(result['runtime_seconds']):.3f} seconds: "
                f"{qualified}/{len(result['boundaries'])} qualified.",
                flush=True,
            )
    results.sort(key=lambda value: int(value["case_id"]))
    print(
        "\nTC   MCS MMSE SNR Selected SNR Selected TBER Lower SNR Lower TBER Trials Status"
    )
    qualified_count = 0
    total = 0
    for result in results:
        for row in result["boundaries"]:
            total += 1
            qualified_count += row["status"] == "qualified"
            qualified_snr = row["qualified_snr_db"]
            qualified_tber = row["qualified_tber"]
            lower_snr = row["lower_snr_db"]
            lower_tber = row["lower_tber"]
            print(
                f"{int(result['case_id']):4d} {int(row['mcs']):4d} "
                f"{float(row['starting_snr_db']):8.2f} "
                f"{qualified_snr if qualified_snr is not None else '-':>8} "
                f"{qualified_tber if qualified_tber is not None else '-':>9} "
                f"{lower_snr if lower_snr is not None else '-':>9} "
                f"{lower_tber if lower_tber is not None else '-':>10} "
                f"{len(row['trials']):6d} {row['status']}"
            )
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group3-snr-search.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 3,
            "cases": sorted(task.case_id for task in plan),
            "mcs_table": MCS_TABLE_NUMBER,
            "starting_boundaries": f"{starting_label} required SNRs",
            "estimated_channel_estimator": None
            if args.perfect_channel
            else args.pusch_channel_estimator or "mmse",
            "channel_knowledge": "perfect" if args.perfect_channel else "estimated",
            "frames_per_point": REQUIRED_FRAMES,
            "snr_step_db": args.snr_step,
            "coarse_step_db": 4 * args.snr_step,
            "refinement_steps_db": [2 * args.snr_step, args.snr_step],
            "tber_operator": "<",
            "tber_target": TBER_TARGET,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": args.backend,
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
            "progress_dir": str(progress_dir),
        },
        "cases": results,
        "summary": {
            "total": total,
            "qualified": qualified_count,
            "unqualified": total - qualified_count,
        },
        "elapsed_seconds": elapsed,
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nStructured results: {args.result_json}")
    print(f"Total = {total}, qualified = {qualified_count}.")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return int(qualified_count != total)


def _execute_group3_mcs_search(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Find the highest confirmed table-2 MCS at each Group-3 SNR."""

    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        CONFIRMATION_FRAMES,
        MCS_TABLE_NUMBER,
        SEARCH_FRAMES,
        TBER_TARGET,
    )

    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    runtime = {
        "device": device,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "estimated_channel_estimator": PUSCH_ESTIMATOR_SELECTORS.get(
            args.pusch_channel_estimator
        ),
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=args.report_backend_decisions,
    )
    snr_db_values = _mcs_search_snr_values(args, GROUP3_DEFAULT_SNR_DB)
    calls = [
        (
            "aerial_lls.regression.applications.performance.group3_mcs_search",
            "run_group3_case_search",
            (
                task.case_id,
                snr_db_values,
                runtime,
                bool(args.perfect_channel),
            ),
            {},
        )
        for task in plan
    ]
    print(
        f"Group 3 table-{MCS_TABLE_NUMBER} MCS search: {len(calls)} cases, "
        f"SNR={snr_db_values}, screening={SEARCH_FRAMES} frame, "
        f"confirmation={CONFIRMATION_FRAMES} frames, TBER < {TBER_TARGET}; "
        f"steps=+8,+/-4,+/-2,+/-1; "
        f"channel={'perfect' if args.perfect_channel else 'estimated'}; "
        f"estimator={(args.pusch_channel_estimator or 'mmse').upper()}; "
        f"fast/fp32/torch, "
        f"backend={args.backend}, workers={args.workers}.",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n")
            results.append(result)
            print(
                f"TC{result['case_id']} complete on {result['device']} in "
                f"{float(result['runtime_seconds']):.3f} seconds.",
                flush=True,
            )
    results.sort(key=lambda value: int(value["case_id"]))

    print(
        "\nTC   Channel             L  SNR(dB) MCS   Qm  R/1024    TBS    TB  Err   TBER"
    )
    print("-" * 93)
    for result in results:
        for row in result["snr_results"]:
            confirmation = row["confirmation"]
            if confirmation is None:
                print(
                    f"{result['case_id']:4d} {result['channel']:19s} "
                    f"{result['layers']:1d} {row['snr_db']:8.1f}   -    -       -      -     -    -      -"
                )
                continue
            print(
                f"{result['case_id']:4d} {result['channel']:19s} "
                f"{result['layers']:1d} {row['snr_db']:8.1f} "
                f"{confirmation['mcs']:3d} {confirmation['modulation_order']:4d} "
                f"{confirmation['target_code_rate_x1024']:7.1f} "
                f"{confirmation['transport_block_size']:6d} "
                f"{confirmation['transport_blocks']:5d} "
                f"{confirmation['transport_block_errors']:4d} "
                f"{confirmation['tber']:6.3f}"
            )
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group3-mcs-search.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 3,
            "mcs_table": MCS_TABLE_NUMBER,
            "mcs_index_range": [0, 27],
            "snr_db": list(snr_db_values),
            "tber_operator": "<",
            "tber_target": TBER_TARGET,
            "search_frames": SEARCH_FRAMES,
            "search_steps": [8, 4, 2, 1],
            "confirmation_frames": CONFIRMATION_FRAMES,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "channel_knowledge": ("perfect" if args.perfect_channel else "estimated"),
            "estimated_channel_estimator": (
                None if args.perfect_channel else args.pusch_channel_estimator or "mmse"
            ),
            "perfect_channel_reference_case": (7992 if args.perfect_channel else None),
            "backend": args.backend,
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _format_group3_post_sinr_case_log(result: Mapping[str, object]) -> str:
    """Format one completed Group-3 post-SINR case as one flushed block."""

    lines = [
        f"TC{result['case_id']} complete on {result['device']} in "
        f"{float(result['runtime_seconds']):.3f} seconds.",
        "TC   Channel             L Knowledge SNR(dB) Pre-EQ(dB) "
        "Equation-postEQ(dB) DMRS-EVM-postEQ(dB) Data-EVM-postEQ(dB)",
    ]
    rows = result["snr_results"]
    if not isinstance(rows, list):
        raise TypeError("Group-3 post-SINR rows must be a list")
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("Group-3 post-SINR row must be a mapping")
        lines.append(
            f"{int(result['case_id']):4d} "
            f"{str(result['channel']):19s} "
            f"{int(result['layers']):1d} "
            f"{str(row['channel_knowledge']):9s} "
            f"{float(row['snr_db']):7.1f} "
            f"{float(row['pre_eq_snr_db']):10.3f} "
            f"{float(row['equation_post_eq_sinr_db']):19.3f} "
            f"{float(row['dmrs_evm_post_eq_sinr_db']):19.3f} "
            f"{float(row['data_evm_post_eq_sinr_db']):19.3f}"
        )
    return "\n".join(lines)


def _execute_group3_post_sinr(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Measure four SNR definitions with estimated and perfect channels."""

    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        MCS_TABLE_NUMBER,
        POST_SINR_FRAMES,
    )

    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    runtime = {
        "device": device,
        "allocation_resource_blocks": args.pusch_allocation_prbs,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=args.report_backend_decisions,
    )
    snr_db_values = _mcs_search_snr_values(args, GROUP3_DEFAULT_SNR_DB)
    frames = args.frames or POST_SINR_FRAMES
    calls = [
        (
            "aerial_lls.regression.applications.performance.group3_mcs_search",
            "run_group3_case_post_sinr",
            (task.case_id, snr_db_values, frames, runtime),
            {
                "estimated_channel_estimator": PUSCH_ESTIMATOR_SELECTORS.get(
                    args.pusch_channel_estimator
                ),
                "channel_knowledge": args.post_sinr_channel,
            },
        )
        for task in plan
    ]
    print(
        f"Group 3 post-SINR campaign: {len(calls)} cases, "
        f"SNR={snr_db_values}, {frames} frames/point, "
        f"table-{MCS_TABLE_NUMBER} MCS 0, "
        f"channel={args.post_sinr_channel}, "
        f"estimated-channel estimator="
        f"{(args.pusch_channel_estimator or 'mmse').upper() if args.post_sinr_channel != 'perfect' else 'none'}, "
        f"fast/fp32/torch, backend={args.backend}, workers={args.workers}, "
        f"allocation={args.pusch_allocation_prbs or 'catalog'} PRBs.",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls, args.workers, native_threads=args.torch_threads
        ):
            if output:
                print(
                    output,
                    end="" if output.endswith("\n") else "\n",
                    flush=True,
                )
            results.append(result)
            print(_format_group3_post_sinr_case_log(result), flush=True)
    results.sort(key=lambda value: int(value["case_id"]))
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group3-post-sinr.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 3,
            "cases": sorted(task.case_id for task in plan),
            "snr_db": list(snr_db_values),
            "frames": frames,
            "mcs_table": MCS_TABLE_NUMBER,
            "mcs": 0,
            "pusch_allocation_prbs": args.pusch_allocation_prbs,
            "channel_knowledge": (
                ["estimated", "perfect"]
                if args.post_sinr_channel == "both"
                else [args.post_sinr_channel]
            ),
            "estimated_channel_estimator": (
                None
                if args.post_sinr_channel == "perfect"
                else args.pusch_channel_estimator or "mmse"
            ),
            "perfect_channel_reference_case": (
                None if args.post_sinr_channel == "estimated" else 7992
            ),
            "metrics": [
                "pre_eq_snr_db",
                "equation_post_eq_sinr_db",
                "dmrs_evm_post_eq_sinr_db",
                "data_evm_post_eq_sinr_db",
            ],
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": args.backend,
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _execute_group2_mcs_search(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Find the highest table-2 MCS per UE or for the complete UE group."""

    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_DEFAULT_SNR_DB,
    )
    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        CONFIRMATION_FRAMES,
        MCS_TABLE_NUMBER,
        SEARCH_FRAMES,
        TBER_TARGET,
    )

    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    runtime = {
        "device": device,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=args.report_backend_decisions,
    )
    snr_db_values = _mcs_search_snr_values(args, GROUP2_DEFAULT_SNR_DB)
    calls = [
        (
            "aerial_lls.regression.applications.performance.group2_mcs_search",
            "run_group2_case_search",
            (task.channel, task.case_id, snr_db_values, runtime, args.mcs_scope),
            {},
        )
        for task in plan
    ]
    print(
        f"Group {args.test_group} table-{MCS_TABLE_NUMBER} MCS search: "
        f"{len(calls)} cases, "
        f"SNR={snr_db_values}, screening={SEARCH_FRAMES} frame, "
        f"confirmation={CONFIRMATION_FRAMES} frames, "
        f"scope={args.mcs_scope}, every-UE TBER < "
        f"{TBER_TARGET}; binary search starts at MCS 13; fast/fp32/torch, "
        f"backend={args.backend}, workers={args.workers}.",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n")
            results.append(result)
            print(
                f"{str(result['channel']).upper()} TC{result['case_id']} "
                f"complete on {result['device']} in "
                f"{float(result['runtime_seconds']):.3f} seconds.",
                flush=True,
            )
            print(_format_group2_trial_log(result), flush=True)
    results.sort(key=lambda value: (str(value["channel"]), int(value["case_id"])))

    print(
        "\nChannel TC   UE Layers SNR(dB) MCS  TBER  "
        "Equation-postEq-SNR(dB) DMRS-EVM-postEq-SNR(dB) "
        "Data-EVM-postEq-SNR(dB)"
    )
    print("-" * 108)
    for result in results:
        for row in result["snr_results"]:
            for ue, confirmation in enumerate(row["confirmations_per_user"]):
                prefix = (
                    f"{str(result['channel']).upper():7s} "
                    f"{int(result['case_id']):4d} {ue:3d} "
                    f"{int(result['layers_per_user']):6d} "
                    f"{float(row['snr_db']):7.1f} "
                )
                if confirmation is None:
                    print(prefix + "  - no qualifying MCS")
                    continue
                equation = confirmation["equation_post_eq_snr_db"]
                evm = confirmation["dmrs_evm_post_eq_snr_db"]
                data_evm = confirmation["data_evm_post_eq_snr_db"]
                print(
                    prefix
                    + f"{int(confirmation['mcs']):3d} "
                    + f"{float(confirmation['tber']):5.3f} "
                    + f"{'n/a' if equation is None else f'{float(equation):23.3f}'} "
                    + f"{'n/a' if evm is None else f'{float(evm):25.3f}'} "
                    + f"{'n/a' if data_evm is None else f'{float(data_evm):25.3f}'}"
                )
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group2-mcs-search.v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": args.test_group,
            "mcs_table": MCS_TABLE_NUMBER,
            "mcs_index_range": [0, 27],
            "snr_db": list(snr_db_values),
            "mcs_scope": args.mcs_scope,
            "acceptance": (
                "one common UE-group MCS with every UE TBER < 0.3"
                if args.mcs_scope == "ue-group"
                else "independent per-UE TBER < 0.3"
            ),
            "tber_operator": "<",
            "tber_target": TBER_TARGET,
            "search_frames": SEARCH_FRAMES,
            "search_algorithm": "binary from the MCS 0-27 midpoint",
            "confirmation_frames": CONFIRMATION_FRAMES,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": args.backend,
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _execute_group2_required_snr_search(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Find each Group-2 case's lowest passing reduced-TBER point."""

    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_REQUIRED_SNR_STEPS_DB,
    )
    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        TBER_TARGET,
    )

    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    backend = args.backend
    runtime = {
        "device": device,
        "backend": backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph and backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "srs_channel_estimator": (
            SRS_ESTIMATOR_SELECTORS.get(args.srs_channel_estimator)
        ),
    }
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph and backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    calls = [
        (
            "aerial_lls.regression.applications.performance.group2_mcs_search",
            "run_group2_case_required_snr_search",
            (
                task.channel,
                task.case_id,
                task.required_snr_db,
                task.frames,
                runtime,
                args.snr_margin_limit,
                args.snr_search_mcs,
                args.snr_search_tber_reduction,
            ),
            {},
        )
        for task in plan
    ]
    reduction_label = (
        "mean-UE" if args.snr_search_tber_reduction == "mean-ue" else "worst-UE"
    )
    mcs_label = (
        "authored MCS"
        if args.snr_search_mcs is None
        else f"table-2 MCS {args.snr_search_mcs}"
    )
    print(
        f"Group 2 required-SNR search: {len(calls)} cases, "
        f"steps={GROUP2_REQUIRED_SNR_STEPS_DB} dB, "
        f"{GROUP2_QUALIFICATION_FRAMES} frames per point, "
        f"{mcs_label}, strict {reduction_label} TBER < {TBER_TARGET}, "
        "fast/fp32/torch, "
        f"backend={backend}, estimator={args.srs_channel_estimator or 'mmse'}, "
        f"workers={args.workers}, GPUs={gpu_ids}.",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n")
            results.append(result)
            required = result["required_snr_db"]
            print(
                f"{str(result['channel']).upper()} TC{result['case_id']} "
                f"complete on {result['device']} in "
                f"{float(result['runtime_seconds']):.3f} seconds: "
                f"required SNR="
                f"{'unbounded' if required is None else f'{float(required):.2f} dB'}, "
                f"status={result['status']}.",
                flush=True,
            )
    results.sort(key=lambda value: (str(value["channel"]), int(value["case_id"])))

    print("\nChannel TC   MCS Frames Authored Required Failed  PassTBER FailTBER")
    print("-" * 72)
    for result in results:
        required = result["required_snr_db"]
        failed = result["adjacent_failed_snr_db"]
        pass_tber = result["required_snr_acceptance_tber"]
        fail_tber = result["adjacent_failed_acceptance_tber"]
        print(
            f"{str(result['channel']).upper():7s} {int(result['case_id']):4d} "
            f"{int(result['mcs']):3d} {int(result['frames']):6d} "
            f"{float(result['authored_snr_db']):8.2f} "
            f"{'n/a' if required is None else f'{float(required):8.2f}'} "
            f"{'n/a' if failed is None else f'{float(failed):6.2f}'} "
            f"{'n/a' if pass_tber is None else f'{float(pass_tber):8.4f}'} "
            f"{'n/a' if fail_tber is None else f'{float(fail_tber):8.4f}'}"
        )
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group2-required-snr-search.v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 2,
            "mcs": ("authored" if args.snr_search_mcs is None else args.snr_search_mcs),
            "tber_reduction": args.snr_search_tber_reduction,
            "acceptance": f"strict {reduction_label} TBER < 0.3",
            "tber_target": TBER_TARGET,
            "search_steps_db": list(GROUP2_REQUIRED_SNR_STEPS_DB),
            "search_limit_db": args.snr_margin_limit,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": backend,
            "srs_channel_estimator": args.srs_channel_estimator or "mmse",
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _execute_group2_post_snr(
    plan: tuple[PerformanceTask, ...], args: argparse.Namespace
) -> int:
    """Measure three UE-mean post-SNR definitions at fixed table-2 MCS 0."""

    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_DEFAULT_SNR_DB,
    )

    selected = plan
    snr_db_values = _mcs_search_snr_values(args, GROUP2_DEFAULT_SNR_DB)
    frames = args.frames or 2
    fixed_mcs = 0
    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    runtime = {
        "device": device,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "srs_channel_estimator": (
            SRS_ESTIMATOR_SELECTORS.get(args.srs_channel_estimator)
        ),
    }
    calls = [
        (
            "aerial_lls.regression.applications.performance.group2_mcs_search",
            "run_group2_case_post_snr",
            (
                task.channel,
                task.case_id,
                snr_db_values,
                frames,
                runtime,
                fixed_mcs,
            ),
            {},
        )
        for task in selected
    ]
    frame_label = "frame" if frames == 1 else "frames"
    print(
        "Group 2 fixed-MCS post-SNR sweep: "
        f"{len(calls)} cases, SNR={snr_db_values}, {frames} {frame_label}, "
        f"table-2 MCS {fixed_mcs}, UE-mean reporting, fast/fp32/torch, "
        f"backend={args.backend}, SRS estimator={args.srs_channel_estimator or 'mmse'}, "
        f"workers={args.workers}.",
        flush=True,
    )
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=args.report_backend_decisions,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(args.workers, native_threads=args.torch_threads),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls, args.workers, native_threads=args.torch_threads
        ):
            if output:
                print(
                    output,
                    end="" if output.endswith("\n") else "\n",
                    flush=True,
                )
            results.append(result)
            print(_format_group2_post_snr_case_log(result), flush=True)
    results.sort(key=lambda value: (str(value["channel"]), int(value["case_id"])))
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group2-post-snr.v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 2,
            "cases": sorted(task.case_id for task in selected),
            "snr_db": list(snr_db_values),
            "frames": frames,
            "mcs_table": 2,
            "mcs": fixed_mcs,
            "ue_reduction": "arithmetic mean of per-UE dB reports",
            "per_user_metrics_retained": True,
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": args.backend,
            "srs_channel_estimator": args.srs_channel_estimator or "mmse",
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _execute_group2_srs_nmse(
    plan: tuple[PerformanceTask, ...],
    args: argparse.Namespace,
) -> int:
    """Measure noisy and clean SRS estimates against the true sounding CFR."""

    from aerial_lls.regression.applications.group2_srs_nmse import GROUP2_SRS_NMSE_CASES
    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_DEFAULT_SNR_DB,
    )

    selected = tuple(
        task
        for task in plan
        if task.channel == "pdsch" and task.case_id in GROUP2_SRS_NMSE_CASES
    )
    if not selected:
        raise ValueError("SRS NMSE selection contains no Section 5.2 PDSCH cases")
    snr_values = _mcs_search_snr_values(args, GROUP2_DEFAULT_SNR_DB)
    validate_workers(args.workers)
    device, gpu_ids = _resolve_runtime_device(args)
    estimator = args.srs_channel_estimator or "mmse"
    runtime = {
        "device": device,
        "backend": args.backend,
        "torch_threads": args.torch_threads,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        "srs_channel_estimator": estimator,
    }
    calls = [
        (
            "aerial_lls.regression.applications.group2_srs_nmse",
            "run_group2_case_srs_nmse",
            (task.case_id, snr_values, runtime),
            {},
        )
        for task in selected
    ]
    print(
        f"Group 2 SRS NMSE: {len(calls)} PDSCH cases, SNR={snr_values}, "
        f"{estimator.upper()} SRS, one sounding slot per point, "
        f"backend={args.backend}, workers={args.workers}.",
        flush=True,
    )
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=bool(runtime["require_graph"]),
        report_backend_decisions=args.report_backend_decisions,
    )
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    with (
        runtime_config.activated(),
        persistent_case_pool(
            args.workers,
            native_threads=args.torch_threads,
        ),
    ):
        for _index, (result, output) in iter_indexed_case_calls(
            calls,
            args.workers,
            native_threads=args.torch_threads,
        ):
            if output:
                print(output, end="" if output.endswith("\n") else "\n", flush=True)
            results.append(result)
            for point in result["snr_results"]:
                print(
                    f"PDSCH {result['case_id']:4d} {point['snr_db']:6.1f} dB "
                    f"NMSE {point['nmse_db']:7.2f} dB "
                    f"clean {point['clean_nmse_db']:7.2f} dB "
                    f"({result['users']} UEs)",
                    flush=True,
                )
    results.sort(key=lambda value: int(value["case_id"]))
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group2-srs-nmse.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "test_group": 2,
            "cases": [int(result["case_id"]) for result in results],
            "snr_db": list(snr_values),
            "slots_per_point": 1,
            "channel_estimator": estimator,
            "metric": "sum(|HestPhysical-Htrue|^2)/sum(|Htrue|^2) over sounding PRGs, receive antennas, and SRS ports",
            "true_channel": "post-slot physical CDL CFR at the SRS symbol and comb REs, averaged within each PRG",
            "estimate": "physical-phase PRG-average diagnostic HestPhysical for all SRS estimators",
            "execution": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "backend": args.backend,
            "workers": args.workers,
            "gpu_ids": list(gpu_ids),
        },
        "cases": results,
        "elapsed_seconds": elapsed,
    }
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nStructured results: {args.result_json}")
    print(f"Elapsed time is {elapsed:.3f} seconds.")
    return 0


def _execute_margin_regression(
    args: argparse.Namespace,
    *,
    channels: tuple[Channel, ...],
    cases: frozenset[int] | None,
    families: frozenset[int] | None,
) -> int:
    """Run the fixed-grid regression campaign through the shared reporter."""
    import aerial_lls.regression.applications.reporting.generate_group2_perfsim_report as generate_group2_perfsim_report

    report_args = argparse.Namespace(
        test_group=args.test_group,
        channels=channels,
        confidence=args.confidence,
        relative_half_width=args.relative_half_width,
        frame_plan=args.frame_plan,
        output_log=args.output or Path("stdout"),
        result_json=args.result_json,
        doc=args.update_doc,
        snr_step=args.snr_step,
        snr_margin_limit=args.snr_margin_limit,
        frames=args.frames,
        family_id=None if families is None else sorted(families),
        case_id=None if cases is None else sorted(cases),
        family_frames=args.family_frames,
        skip_margin_family=args.skip_margin_family,
        workers=args.workers,
        gpu_ids=args.gpu_ids,
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        backend=args.backend,
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph,
        required_only=False,
        report_backend_decisions=args.report_backend_decisions,
        test_version=args.test_version,
        dry_run=args.dry_run,
    )
    return generate_group2_perfsim_report.execute(report_args)


# Keep parser-error fallthrough distinct from an executor's explicit return,
# including None, when a custom parser reports errors without exiting.
_PERFSIM_CAMPAIGN_FALLTHROUGH = object()


def _apply_perfsim_group2_required_boundaries(args, parser, plan):
    """Apply stored or qualified estimator SNRs to the selected Group 2 plan."""
    if args.group2_boundaries_json is not None:
        try:
            boundaries = _load_group2_dft_boundaries(
                args.group2_boundaries_json,
                {task.case_id for task in plan},
                estimator=args.srs_channel_estimator or "mmse",
                mcs=args.required_snr_mcs,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        plan = tuple(
            (replace(task, required_snr_db=boundaries[task.case_id]) for task in plan)
        )
    elif args.required_snr_mcs is not None and args.required_snr_mcs != 10:
        parser.error(
            "Group 2 qualification at MCS other than 10 requires --group2-boundaries-json"
        )
    elif args.srs_channel_estimator == "rkhs":
        plan = tuple(
            (
                replace(task, required_snr_db=GROUP2_REQUIRED_RKHS_SNR_DB[task.case_id])
                for task in plan
            )
        )
    elif args.srs_channel_estimator == "dft":
        plan = tuple(
            (
                replace(task, required_snr_db=GROUP2_REQUIRED_DFT_SNR_DB[task.case_id])
                for task in plan
            )
        )
    return plan


def _resolve_perfsim_command_selection(args, parser):
    """Resolve implicit adaptive-margin selection, case filters, and the initial command plan."""
    if args.snr_margin_from_log is not None and args.campaign in {
        "required",
        "required-snr",
    }:
        args.campaign = "adaptive-margin"
    try:
        cases = _parse_integer_selection(args.case)
        families = _parse_integer_selection(args.family)
        family_frame_overrides = _parse_family_frame_overrides(args.family_frames)
        channels = tuple(args.channel or ("pusch", "pucch", "prach", "pdsch"))
        plan = build_plan(
            test_group=args.test_group,
            channels=channels,
            cases=cases,
            families=families,
            version=args.test_version,
            confidence=args.confidence,
            relative_half_width=args.relative_half_width,
            frame_plan=args.frame_plan,
            frame_override=args.frames,
            family_frame_overrides=family_frame_overrides,
        )
        if args.pusch_allocation_prbs is not None:
            plan = tuple(
                replace(task, pusch_allocation_blocks=args.pusch_allocation_prbs)
                for task in plan
            )
        if args.test_group == 2 and args.campaign == "required-snr":
            plan = tuple(
                (
                    task
                    for task in plan
                    if task.case_id
                    in GROUP2_REQUIRED_ESTIMATED_SRS20_CASES.get(
                        task.channel, frozenset()
                    )
                )
            )
            plan = _apply_perfsim_group2_required_boundaries(args, parser, plan)
    except ValueError as error:
        parser.error(str(error))
    if not plan:
        parser.error("selection contains no configured 3GPP performance cases")
    return (plan, cases, families, family_frame_overrides, channels)


def _validate_pusch_allocation_option(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Validate before early campaign dispatch can bypass selection."""
    if args.pusch_allocation_prbs is None:
        return
    if args.test_group != 3 or args.campaign not in {
        "estimation-error",
        "post-sinr",
    }:
        parser.error(
            "--pusch-allocation-prbs requires Group 3 estimation-error or post-sinr"
        )
    if not 1 <= args.pusch_allocation_prbs <= 273:
        parser.error("--pusch-allocation-prbs must be in [1, 273]")


def _validate_perfsim_estimation_error_command(args, parser) -> None:
    """Validate the Group 3 absolute-SNR estimation-error command options."""
    if args.test_group != 3:
        parser.error("--campaign estimation-error requires --test-group 3")
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "--campaign estimation-error uses the absolute SNR range -6:6:30 dB and does not accept offset or margin options"
        )


def _print_perfsim_group3_required_plan(
    args,
    plan,
    boundaries,
    GROUP3_REQUIRED_MCS,
    REQUIRED_FRAMES,
    REQUIRED_SNR_DELTA_DB,
    TBER_TARGET,
):
    """Print the Group 3 boundary replay plan and its simulation count."""
    selected_cases = tuple(sorted((task.case_id for task in plan)))
    print(
        f"Group 3 required boundary qualification: table-2 MCS {'/'.join(map(str, GROUP3_REQUIRED_MCS))}, estimator={('perfect' if args.perfect_channel else args.pusch_channel_estimator or 'mmse')}, {REQUIRED_FRAMES} frames at required SNR and required SNR - {REQUIRED_SNR_DELTA_DB:g} dB; PASS requires required TBER < {TBER_TARGET} and lower TBER > {TBER_TARGET}; fast/fp32/torch, {args.backend} execution."
    )
    print("TC   MCS Required SNR Lower SNR")
    print("-" * 35)
    total = 0
    for case_id in selected_cases:
        for mcs, required_snr_db in boundaries[case_id]:
            total += 1
            print(
                f"{case_id:4d} {mcs:3d} {required_snr_db:12.2f} {required_snr_db - REQUIRED_SNR_DELTA_DB:9.2f}"
            )
    print(f"Planned simulations: {total * 2} ({total} boundaries)")
    return 0


def _is_perfsim_dft_cpu_prepared(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> bool:
    """Recognize DFT's CPU exception using the command's resolved device."""
    if (
        args.test_group != 3
        or args.pusch_channel_estimator != "dft"
        or args.backend != "prepared"
    ):
        return False
    try:
        device, _ = resolve_cli_device(args.device, args.gpu_ids, workers=args.workers)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    return torch.device(device).type == "cpu"


def _validate_perfsim_group3_required_execution(
    args, parser, family_frame_overrides, REQUIRED_FRAMES
):
    """Validate frame, backend and search controls for Group 3 boundary replay."""
    if args.frames is not None or family_frame_overrides:
        parser.error(f"Group 3 required fixes every point at {REQUIRED_FRAMES} frames")
    if (args.fidelity, args.precision, args.noise_backend) != ("fast", "fp32", "torch"):
        parser.error(
            "Group 3 required requires --execution fast --precision fp32 --noise-backend torch"
        )
    if args.backend != "graph" and not _is_perfsim_dft_cpu_prepared(args, parser):
        parser.error("Group 3 required requires --backend graph (or DFT CPU prepared)")
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "Group 3 required uses characterized absolute SNR values and does not accept offset or margin options"
        )
    if args.mcs_snr_db is not None:
        parser.error("Group 3 required does not accept MCS-search options")
    if args.snr_search_mcs is not None or args.snr_search_tber_reduction != "worst-ue":
        parser.error("Group 3 required does not accept SNR-search options")


def _run_perfsim_group3_required_command(args, parser, family_frame_overrides, plan):
    """Validate and run the Group 3 required-boundary command."""
    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        GROUP3_REQUIRED_MCS,
        REQUIRED_FRAMES,
        REQUIRED_SNR_DELTA_DB,
        TBER_TARGET,
        group3_required_boundaries,
    )

    if args.perfect_channel and args.pusch_channel_estimator is not None:
        parser.error("--perfect-channel cannot use --pusch-channel-estimator")
    if args.group3_boundaries_json is not None:
        try:
            boundaries = _load_group3_dft_boundaries(
                args.group3_boundaries_json,
                {task.case_id for task in plan},
                channel_knowledge="perfect" if args.perfect_channel else "dft",
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    else:
        boundaries = group3_required_boundaries(
            "perfect" if args.perfect_channel else args.pusch_channel_estimator
        )
    args.group3_selected_boundaries = boundaries
    _validate_perfsim_group3_required_execution(
        args, parser, family_frame_overrides, REQUIRED_FRAMES
    )
    args.require_graph = args.backend == "graph"
    if args.dry_run:
        return _print_perfsim_group3_required_plan(
            args,
            plan,
            boundaries,
            GROUP3_REQUIRED_MCS,
            REQUIRED_FRAMES,
            REQUIRED_SNR_DELTA_DB,
            TBER_TARGET,
        )
    try:
        return _execute_group3_required(plan, args)
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _apply_perfsim_command_plan_controls(args, parser, family_frame_overrides, plan):
    """Enforce qualification frames, selected family overrides, and SNR-search option scope."""
    if args.test_group == 2 and args.campaign in {"required-snr", "snr-search"}:
        if args.frames not in (None, GROUP2_QUALIFICATION_FRAMES):
            parser.error(
                f"Group 2 required and SNR-search campaigns fix every case at {GROUP2_QUALIFICATION_FRAMES} frames"
            )
        if any(
            (
                frames != GROUP2_QUALIFICATION_FRAMES
                for frames in family_frame_overrides.values()
            )
        ):
            parser.error(
                f"Group 2 required and SNR-search family overrides must be {GROUP2_QUALIFICATION_FRAMES} frames"
            )
        plan = tuple(
            (replace(task, frames=GROUP2_QUALIFICATION_FRAMES) for task in plan)
        )
    unused_overrides = set(family_frame_overrides) - {task.family_id for task in plan}
    if unused_overrides:
        parser.error(
            "frame overrides do not match the selected plan: "
            + ", ".join((str(value) for value in sorted(unused_overrides)))
        )
    if (
        args.snr_search_mcs is not None or args.snr_search_tber_reduction != "worst-ue"
    ) and (not (args.test_group == 2 and args.campaign == "snr-search")):
        parser.error(
            "--snr-search-mcs and --snr-search-tber-reduction require --test-group 2 --campaign snr-search"
        )
    return plan


def _print_perfsim_snr_search_plan(args, plan):
    """Print the selected group-specific required-SNR search plan."""
    _print_plan(plan)
    if args.test_group == 2:
        from aerial_lls.regression.applications.performance.group2_mcs_search import (
            GROUP2_REQUIRED_SNR_STEPS_DB,
        )

        reduction_label = (
            "mean-UE" if args.snr_search_tber_reduction == "mean-ue" else "worst-UE"
        )
        mcs_label = (
            "authored MCS"
            if args.snr_search_mcs is None
            else f"table-2 MCS {args.snr_search_mcs}"
        )
        print(
            f"\nGroup 2 required-SNR search: authored-SNR baseline, {'/'.join((f'{step:g}' for step in GROUP2_REQUIRED_SNR_STEPS_DB))} dB bracketing/refinement, {GROUP2_QUALIFICATION_FRAMES} frames per point, {mcs_label}, strict {reduction_label} TBER < 0.3, {args.srs_channel_estimator or 'mmse'} SRS, {args.backend} execution."
        )
    elif args.test_group == 3:
        from aerial_lls.regression.applications.performance.group3_mcs_search import (
            GROUP3_REQUIRED_BOUNDARIES,
        )

        count = sum((len(GROUP3_REQUIRED_BOUNDARIES[task.case_id]) for task in plan))
        starting_label = "qualified RKHS" if args.perfect_channel else "documented MMSE"
        print(
            f"\nGroup 3 {('perfect' if args.perfect_channel else args.pusch_channel_estimator or 'mmse')} SNR search: start at {starting_label} SNR, bracket in the needed direction by {4 * args.snr_step:g} dB, refine by {2 * args.snr_step:g}/{args.snr_step:g} dB until TBER >= 0.3; {count} boundaries, five frames per point, graph mode."
        )
    else:
        print(
            f"\nGroup 4 SNR search: authored-SNR baseline, {args.snr_margin_coarse_step:g} dB coarse bracketing, {GROUP4_SNR_STEP_DB:g} dB fine grid, strict TBER < 0.3, forced graph execution."
        )
    return 0


def _validate_perfsim_snr_search_controls(args, parser, family_frame_overrides):
    """Validate offset, estimator and group-specific SNR-search controls."""
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "SNR search starts from each authored SNR and does not accept --snr-offset or --snr-margin-from-log"
        )
    if args.mcs_snr_db is not None:
        parser.error("SNR search does not accept MCS-search options")
    if args.perfect_channel and (
        args.test_group != 3 or args.pusch_channel_estimator is not None
    ):
        parser.error(
            "--perfect-channel SNR search requires Group 3 without an estimated-channel estimator"
        )
    if args.test_group == 2 and (args.fidelity, args.precision, args.noise_backend) != (
        "fast",
        "fp32",
        "torch",
    ):
        parser.error(
            "Group 2 SNR search requires --execution fast --precision fp32 --noise-backend torch"
        )
    if args.test_group == 3:
        if (args.fidelity, args.precision, args.noise_backend) != (
            "fast",
            "fp32",
            "torch",
        ):
            parser.error("Group 3 SNR search requires fast/fp32/torch")
        if args.frames is not None or family_frame_overrides:
            parser.error("Group 3 SNR search fixes five frames per point")
        if args.snr_step <= 0:
            parser.error("Group 3 SNR search requires --snr-step > 0")
        if args.result_json is None:
            parser.error("Group 3 SNR search requires --result-json")


def _validate_perfsim_snr_search_backend(args, parser):
    """Validate the group and permitted backend for an SNR search."""
    if args.test_group not in {2, 3, 4}:
        parser.error("--campaign snr-search requires --test-group 2, 3, or 4")
    rkhs_group2 = args.test_group == 2 and args.srs_channel_estimator == "rkhs"
    dft_cpu_prepared = _is_perfsim_dft_cpu_prepared(args, parser)
    if (
        args.backend != "graph"
        and (not dft_cpu_prepared)
        and (not (rkhs_group2 and args.backend == "original"))
    ):
        parser.error(
            "SNR search requires --backend graph, except Group 2 RKHS which requires --backend original or Group 3 DFT CPU prepared"
        )


def _run_perfsim_snr_search_command(args, parser, plan, family_frame_overrides):
    """Validate and run the Group 2 or Group 4 required-SNR search command."""
    _validate_perfsim_snr_search_backend(args, parser)
    _validate_perfsim_snr_search_controls(args, parser, family_frame_overrides)
    args.require_graph = args.backend == "graph"
    if args.dry_run:
        return _print_perfsim_snr_search_plan(args, plan)
    try:
        if args.test_group == 2:
            return _execute_group2_required_snr_search(plan, args)
        if args.test_group == 3:
            return _execute_group3_snr_search(plan, args)
        return _execute_group4_snr_search(plan, args)
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _run_perfsim_mcs_search_command(args, parser, plan):
    """Validate and run the Group 2 or Group 3 MCS-search command."""
    if args.test_group not in {2, 3}:
        parser.error("--campaign mcs-search requires --test-group 2 or 3")
    if (args.fidelity, args.precision, args.noise_backend) != ("fast", "fp32", "torch"):
        parser.error(
            "--campaign mcs-search requires --execution fast --precision fp32 --noise-backend torch"
        )
    if args.frames is not None or args.family_frames:
        parser.error(
            "--campaign mcs-search fixes screening at 1 frame and confirmation at 5 frames"
        )
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "--campaign mcs-search uses the fixed absolute SNR grid -6:6:30 dB"
        )
    if args.perfect_channel and args.test_group != 3:
        parser.error("--perfect-channel is supported only by Group 3 MCS search")
    if args.perfect_channel and args.pusch_channel_estimator is not None:
        parser.error(
            "--pusch-channel-estimator applies only to estimated-channel search"
        )
    try:
        mcs_snr_db = _mcs_search_snr_values(args, GROUP3_DEFAULT_SNR_DB)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        _print_plan(plan)
        search_description = (
            f"1-frame {args.mcs_scope} binary screening from MCS 13 and 5-frame boundary confirmation"
            if args.test_group == 2
            else "1-frame +8,+/-4,+/-2,+/-1 screening and 5-frame boundary confirmation"
        )
        print(
            f"\nMCS search: table 2, indices 0-27, SNR {mcs_snr_db}; {search_description}; {('every-UE TBER' if args.test_group == 2 else 'TBER')} < 0.3; channel={('perfect (TC7992 profile)' if args.perfect_channel else 'estimated')}; estimator={(args.pusch_channel_estimator or 'mmse').upper()}; fast/fp32/torch."
        )
        return 0
    try:
        return (
            _execute_group2_mcs_search(plan, args)
            if args.test_group == 2
            else _execute_group3_mcs_search(plan, args)
        )
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _run_perfsim_post_sinr_command(args, parser, plan):
    """Validate and run the Group 3 post-SINR measurement command."""
    if args.test_group != 3:
        parser.error("--campaign post-sinr requires --test-group 3")
    if (args.fidelity, args.precision, args.noise_backend) != ("fast", "fp32", "torch"):
        parser.error(
            "--campaign post-sinr requires --execution fast --precision fp32 --noise-backend torch"
        )
    if args.family_frames:
        parser.error("--campaign post-sinr does not accept --family-frames")
    if args.perfect_channel:
        parser.error("--campaign post-sinr uses --post-sinr-channel perfect")
    if args.post_sinr_channel == "perfect" and args.pusch_channel_estimator is not None:
        parser.error(
            "--post-sinr-channel perfect does not use --pusch-channel-estimator"
        )
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "--campaign post-sinr uses absolute SNR values and does not accept offset or margin options"
        )
    try:
        post_sinr_values = _mcs_search_snr_values(args, GROUP3_DEFAULT_SNR_DB)
    except ValueError as error:
        parser.error(str(error))
    post_sinr_frames = args.frames or 2
    if args.dry_run:
        _print_plan(tuple((replace(task, frames=post_sinr_frames) for task in plan)))
        frame_label = "frame" if post_sinr_frames == 1 else "frames"
        print(
            f"\nGroup 3 post-SINR measurement: {('estimated and perfect channels' if args.post_sinr_channel == 'both' else args.post_sinr_channel + ' channel')}, {post_sinr_frames} {frame_label} at SNR {post_sinr_values}, table-2 MCS 0, reporting pre-EQ, equation-post-EQ, DMRS-EVM-post-EQ, and data-EVM-post-EQ SNR; estimated-channel estimator {((args.pusch_channel_estimator or 'mmse').upper() if args.post_sinr_channel != 'perfect' else 'none')}; fast/fp32/torch."
        )
        return 0
    try:
        return _execute_group3_post_sinr(plan, args)
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _run_perfsim_srs_nmse_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    plan: tuple[PerformanceTask, ...],
) -> int:
    """Validate and run the four Group 2 PDSCH SRS NMSE diagnostics."""
    if args.test_group != 2:
        parser.error("--campaign srs-nmse requires --test-group 2")
    if args.channel and set(args.channel) != {"pdsch"}:
        parser.error("--campaign srs-nmse supports PDSCH only")
    if (args.fidelity, args.precision, args.noise_backend) != ("fast", "fp32", "torch"):
        parser.error("--campaign srs-nmse requires fast/fp32/torch")
    if args.frames is not None or args.family_frames:
        parser.error("--campaign srs-nmse measures one sounding slot per SNR point")
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error("--campaign srs-nmse uses absolute SNR values")
    if args.perfect_channel:
        parser.error("--campaign srs-nmse requires an estimated SRS channel")
    from aerial_lls.regression.applications.group2_srs_nmse import GROUP2_SRS_NMSE_CASES
    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_DEFAULT_SNR_DB,
    )

    selected = tuple(
        task
        for task in plan
        if task.channel == "pdsch" and task.case_id in GROUP2_SRS_NMSE_CASES
    )
    if not selected:
        parser.error("SRS NMSE selection contains no Section 5.2 PDSCH cases")
    try:
        snr_values = _mcs_search_snr_values(args, GROUP2_DEFAULT_SNR_DB)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(
            "Group 2 SRS NMSE: cases "
            f"{tuple(task.case_id for task in selected)}, SNR={snr_values}, "
            f"estimator={args.srs_channel_estimator or 'mmse'}, "
            "one sounding slot per point."
        )
        return 0
    try:
        return _execute_group2_srs_nmse(selected, args)
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _run_perfsim_post_snr_command(args, parser, plan):
    """Validate and run the Group 2 post-SNR measurement command."""
    if args.test_group != 2:
        parser.error("--campaign post-snr requires --test-group 2")
    if (args.fidelity, args.precision, args.noise_backend) != ("fast", "fp32", "torch"):
        parser.error(
            "--campaign post-snr requires --execution fast --precision fp32 --noise-backend torch"
        )
    if args.family_frames:
        parser.error("--campaign post-snr does not accept --family-frames")
    if args.perfect_channel:
        parser.error("--campaign post-snr does not accept --perfect-channel")
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error(
            "--campaign post-snr uses absolute SNR values and does not accept offset or margin options"
        )
    from aerial_lls.regression.applications.performance.group2_mcs_search import (
        GROUP2_DEFAULT_SNR_DB,
    )

    try:
        post_snr_values = _mcs_search_snr_values(args, GROUP2_DEFAULT_SNR_DB)
    except ValueError as error:
        parser.error(str(error))
    post_snr_frames = args.frames or 2
    if args.dry_run:
        _print_plan(tuple((replace(task, frames=post_snr_frames) for task in plan)))
        frame_label = "frame" if post_snr_frames == 1 else "frames"
        print(
            f"\nPost-SNR measurement: {post_snr_frames} {frame_label} at SNR {post_snr_values}, table-2 MCS 0, {args.srs_channel_estimator or 'mmse'} SRS, reporting UE-mean equation-, DMRS-EVM-, and data-EVM-based post-SNR with per-UE values retained; fast/fp32/torch."
        )
        return 0
    try:
        return _execute_group2_post_snr(plan, args)
    except ValueError as error:
        parser.error(str(error))
    return _PERFSIM_CAMPAIGN_FALLTHROUGH


def _print_perfsim_fallback_plan(args, plan):
    """Print the remaining campaign plan and qualified SNR boundaries."""
    _print_plan(plan)
    if args.test_group == 2 and args.campaign == "required-snr":
        print(
            f"\n{(args.srs_channel_estimator or 'mmse').upper()} required-SNR boundaries at table-2 MCS {(args.required_snr_mcs if args.required_snr_mcs is not None else 10)} (dB):"
        )
        for task in plan:
            print(
                f"  TC{task.case_id}: {task.required_snr_db:.2f}, {task.required_snr_db - 0.25:.2f}"
            )
    elif args.test_group == 4 and args.campaign == "required-snr":
        kind = "searched" if args.result_json is not None else "authored"
        print(f"\nGroup 4 {kind} required-SNR boundaries (dB):")
        for task in plan:
            print(
                f"  TC{task.case_id}: {task.required_snr_db:.2f}, {task.required_snr_db - GROUP4_SNR_STEP_DB:.2f}"
            )
    return 0


def _validate_perfsim_fallback_controls(args, parser):
    """Validate MCS, channel and offset controls for a remaining campaign."""
    if args.mcs_snr_db is not None:
        parser.error("--mcs-snr-db requires --campaign mcs-search")
    if args.perfect_channel:
        parser.error(
            "--perfect-channel requires --test-group 3 --campaign mcs-search, snr-search, or required-snr"
        )
    if args.campaign in {"required", "required-snr"} and args.snr_offset != 0.0:
        parser.error(f"--campaign {args.campaign} requires --snr-offset 0")
    if args.campaign == "fixed-offset" and args.snr_margin_from_log is not None:
        parser.error("--campaign fixed-offset cannot use --snr-margin-from-log")


def _run_perfsim_fallback_campaign(args, parser, channels, cases, families, plan):
    """Validate and run the remaining required, offset, regression, or adaptive campaign."""
    _validate_perfsim_fallback_controls(args, parser)
    if args.campaign == "margin-regression":
        if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
            parser.error(
                "--campaign margin-regression cannot use --snr-offset or --snr-margin-from-log"
            )
        try:
            return _execute_margin_regression(
                args, channels=channels, cases=cases, families=families
            )
        except ValueError as error:
            parser.error(str(error))
    if args.campaign == "adaptive-margin" and args.snr_margin_from_log is None:
        parser.error("--campaign adaptive-margin requires --snr-margin-from-log")
    if args.campaign != "adaptive-margin" and args.snr_margin_from_log is not None:
        parser.error("--snr-margin-from-log requires --campaign adaptive-margin")
    if args.dry_run:
        return _print_perfsim_fallback_plan(args, plan)
    try:
        if args.snr_margin_from_log is not None:
            return _execute_snr_margin(plan, args)
        return _execute(plan, args)
    except ValueError as error:
        parser.error(str(error))
    return 2


def _normalize_perfsim_perfect_estimator(args, parser):
    """Normalize the perfect-estimator alias without changing campaign validation."""
    if args.test_group != 3 or args.campaign not in {
        "required-snr",
        "mcs-search",
        "required-mcs",
        "snr-search",
        "post-sinr",
    }:
        parser.error(
            "--pusch-channel-estimator perfect requires Group 3 required-SNR, MCS search, required-MCS, SNR search, or post-SINR"
        )
    if args.perfect_channel:
        parser.error(
            "--pusch-channel-estimator perfect and --perfect-channel select the same profile; use one"
        )
    if args.campaign == "post-sinr":
        if args.post_sinr_channel == "both":
            parser.error(
                "--pusch-channel-estimator perfect cannot combine with --post-sinr-channel both"
            )
        args.post_sinr_channel = "perfect"
    else:
        args.perfect_channel = True
    args.pusch_channel_estimator = None


def _execute_perfsim_required_mcs_command(args, parser, verify_group3_mcs):
    """Resolve CUDA workers and invoke the stored Group 3 MCS verifier."""
    mode = "perfect" if args.perfect_channel else args.pusch_channel_estimator or "mmse"
    try:
        validate_workers(args.workers)
        (device, gpu_ids) = resolve_cli_device(
            args.device, args.gpu_ids, workers=args.workers
        )
    except ValueError as error:
        parser.error(str(error))
    if device == "cpu" or len(gpu_ids) != args.workers:
        parser.error("--campaign required-mcs requires one CUDA GPU per worker")
    output = args.qualification_json or (
        args.result_json.with_name(f"{args.result_json.stem}-qualified.json")
        if args.result_json is not None
        else Path(tempfile.gettempdir())
        / f"group3-fixed-mcs-{mode}-{secrets.token_hex(16)}.json"
    )
    if args.result_json is not None and output.resolve() == args.result_json.resolve():
        parser.error("qualification output must differ from the MCS search JSON")
    verifier_args = [
        "--mode",
        mode,
        "--gpu-ids",
        ",".join(map(str, gpu_ids)),
        "--output",
        str(output),
    ]
    if args.result_json is not None:
        verifier_args.extend(("--search-json", str(args.result_json)))
    if args.dry_run:
        verifier_args.append("--dry-run")
    return verify_group3_mcs(verifier_args)


def _validate_perfsim_required_mcs_command(args, parser):
    """Validate fixed-table Group 3 MCS replay controls."""
    if args.test_group != 3:
        parser.error("--campaign required-mcs requires --test-group 3")
    if args.case or args.family or args.channel or args.frames or args.family_frames:
        parser.error(
            "--campaign required-mcs replays the complete stored Section 6.4 table with five frames"
        )
    if args.snr_offset != 0.0 or args.snr_margin_from_log is not None:
        parser.error("--campaign required-mcs uses the stored absolute SNR grid")
    if args.mcs_snr_db is not None:
        parser.error("--campaign required-mcs uses the stored -6:6:30 dB SNR grid")
    if (
        args.group3_boundaries_json is not None
        or args.group2_boundaries_json is not None
    ):
        parser.error(
            "--campaign required-mcs uses stored MCS values, not SNR boundaries"
        )
    if args.srs_channel_estimator is not None or args.required_snr_mcs is not None:
        parser.error("--campaign required-mcs accepts only a PUSCH channel estimator")
    if (args.fidelity, args.precision, args.noise_backend, args.backend) != (
        "fast",
        "fp32",
        "torch",
        "graph",
    ):
        parser.error(
            "--campaign required-mcs requires fast/fp32/torch and --backend graph"
        )
    if args.device == "cpu":
        parser.error("--campaign required-mcs requires CUDA GPUs")


def _validate_perfsim_estimator_option_scope(args, parser):
    """Validate the campaign scope of PUSCH and SRS estimator options."""
    if args.pusch_channel_estimator is not None and (
        not (
            args.test_group == 3
            and args.campaign
            in {
                "required-snr",
                "estimation-error",
                "post-sinr",
                "mcs-search",
                "snr-search",
            }
        )
    ):
        parser.error(
            "--pusch-channel-estimator requires --test-group 3 --campaign required-snr, estimation-error, post-sinr, mcs-search, or snr-search"
        )
    if args.srs_channel_estimator is not None and (
        not (
            args.test_group == 2
            and args.campaign in {"required-snr", "post-snr", "snr-search", "srs-nmse"}
        )
    ):
        parser.error(
            "--srs-channel-estimator requires --test-group 2 --campaign required-snr, post-snr, snr-search, or srs-nmse"
        )


def _validate_perfsim_boundary_option_scope(args, parser):
    """Validate the campaign scope of stored boundaries and required-SNR MCS."""
    if args.group3_boundaries_json is not None and (
        not (
            args.test_group == 3
            and args.campaign == "required-snr"
            and (args.pusch_channel_estimator == "dft" or args.perfect_channel)
        )
    ):
        parser.error(
            "--group3-boundaries-json requires Group 3 DFT or perfect-channel required-SNR"
        )
    if args.group2_boundaries_json is not None and (
        not (args.test_group == 2 and args.campaign == "required-snr")
    ):
        parser.error("--group2-boundaries-json requires Group 2 required-SNR")
    if args.required_snr_mcs is not None and (
        not (args.test_group == 2 and args.campaign == "required-snr")
    ):
        parser.error("--required-snr-mcs requires Group 2 required-SNR")


def _normalize_perfsim_initial_command(args, parser):
    """Select the default campaign and normalize initial profile options."""
    if args.campaign is None:
        args.campaign = "required" if args.test_group == 1 else "required-snr"
    if args.qualification_json is not None and args.campaign != "required-mcs":
        parser.error("--qualification-json requires --campaign required-mcs")
    if args.pusch_channel_estimator == "perfect":
        _normalize_perfsim_perfect_estimator(args, parser)
    if args.post_sinr_channel != "estimated" and (
        args.test_group != 3 or args.campaign != "post-sinr"
    ):
        parser.error("--post-sinr-channel requires Group 3 post-sinr")


def _dispatch_perfsim_remaining_campaign(
    args, parser, plan, family_frame_overrides, channels, cases, families
):
    """Dispatch the remaining campaigns while preserving parser-error fallthrough."""
    if args.campaign == "snr-search":
        campaign_result = _run_perfsim_snr_search_command(
            args, parser, plan, family_frame_overrides
        )
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    if args.campaign == "mcs-search":
        campaign_result = _run_perfsim_mcs_search_command(args, parser, plan)
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    if args.campaign == "post-sinr":
        campaign_result = _run_perfsim_post_sinr_command(args, parser, plan)
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    if args.campaign == "srs-nmse":
        campaign_result = _run_perfsim_srs_nmse_command(args, parser, plan)
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    if args.campaign == "post-snr":
        campaign_result = _run_perfsim_post_snr_command(args, parser, plan)
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    return _run_perfsim_fallback_campaign(
        args=args,
        parser=parser,
        channels=channels,
        cases=cases,
        families=families,
        plan=plan,
    )


def _main(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    required_mcs_verifier=None,
) -> int:
    _normalize_perfsim_initial_command(args, parser)
    _validate_pusch_allocation_option(args, parser)
    if args.campaign == "required-mcs":
        _validate_perfsim_required_mcs_command(args, parser)
        if required_mcs_verifier is None:
            raise ValueError("required-mcs needs a verifier callback")
        return _execute_perfsim_required_mcs_command(
            args, parser, required_mcs_verifier
        )
    if args.campaign == "required" and args.test_group != 1:
        parser.error(
            "--campaign required is only available for Group 1; use required-snr"
        )
    if args.campaign == "required-snr" and args.test_group == 1:
        parser.error("--campaign required-snr is only available for Groups 2-4")
    (plan, cases, families, family_frame_overrides, channels) = (
        _resolve_perfsim_command_selection(args, parser)
    )
    if (
        args.test_group == 4
        and args.campaign == "required-snr"
        and (args.result_json is not None)
    ):
        try:
            boundaries = _load_group4_snr_boundaries(args.result_json, plan)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        plan = tuple(
            (replace(task, required_snr_db=boundaries[task.case_id]) for task in plan)
        )
    _validate_perfsim_boundary_option_scope(args, parser)
    _validate_perfsim_estimator_option_scope(args, parser)
    if args.campaign == "estimation-error":
        _validate_perfsim_estimation_error_command(args, parser)
    elif args.test_group == 3 and args.campaign == "required-snr":
        campaign_result = _run_perfsim_group3_required_command(
            args=args,
            parser=parser,
            family_frame_overrides=family_frame_overrides,
            plan=plan,
        )
        if campaign_result is not _PERFSIM_CAMPAIGN_FALLTHROUGH:
            return campaign_result
    plan = _apply_perfsim_command_plan_controls(
        args=args,
        parser=parser,
        family_frame_overrides=family_frame_overrides,
        plan=plan,
    )
    return _dispatch_perfsim_remaining_campaign(
        args, parser, plan, family_frame_overrides, channels, cases, families
    )


def _level_command(
    stage: LevelStage,
    output_dir: Path,
    args: argparse.Namespace,
    gpu_ids: str,
) -> list[str]:
    if stage.verifier_mode is not None:
        command = [
            sys.executable,
            "-m",
            "aerial_lls.test.verify_group3_mcs",
            "--mode",
            stage.verifier_mode,
            "--gpu-ids",
            gpu_ids,
            "--output",
            str(output_dir / f"{stage.name}.json"),
        ]
        return command
    assert stage.group is not None and stage.campaign is not None
    command = [
        sys.executable,
        "-m",
        "aerial_lls.test.run_perfsim",
        "--test-group",
        str(stage.group),
        "--campaign",
        stage.campaign,
        *stage.options,
        "--workers",
        str(args.workers),
        "--gpu-ids",
        gpu_ids,
        "--execution",
        args.fidelity,
        "--precision",
        args.precision,
        "--noise-backend",
        args.noise_backend,
        "--torch-threads",
        str(args.torch_threads),
        "--backend",
        args.backend,
        "--require-graph",
        "--graph-warmup",
        str(args.graph_warmup),
        "--plan-cache-mib",
        str(args.plan_cache_mib),
        "--test-version",
        args.test_version,
        "--output",
        str(output_dir / f"{stage.name}.log"),
    ]
    if not (stage.group == 4 and stage.campaign == "required-snr"):
        command.extend(("--result-json", str(output_dir / f"{stage.name}.json")))
    if args.report_backend_decisions:
        command.append("--report-backend-decisions")
    return command


def _level_summary(
    level: int,
    stages: tuple[LevelStage, ...],
    outcomes: list[tuple[int, float]],
    elapsed_seconds: float,
) -> str:
    lines = [
        f"Level {level} test summary",
        "Section  Campaign                       Result   Runtime (s)",
    ]
    for stage, outcome in zip(stages, outcomes, strict=False):
        exit_code, duration = outcome
        status = "PASS" if exit_code == 0 else f"FAIL ({exit_code})"
        lines.append(
            f"{stage.section:<8} {stage.name:<30} {status:<8} {duration:11.3f}"
        )
    for stage in stages[len(outcomes) :]:
        lines.append(f"{stage.section:<8} {stage.name:<30} SKIPPED")
    passed = sum(exit_code == 0 for exit_code, _ in outcomes)
    failed = len(outcomes) - passed
    lines.append(
        f"Total: {len(stages)}; passed: {passed}; failed: {failed}; "
        f"skipped: {len(stages) - len(outcomes)}; elapsed: {elapsed_seconds:.3f} s"
    )
    return "\n".join(lines) + "\n"


def _run_level(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    incompatible = {
        "--test-group",
        "--testGroup",
        "--campaign",
        "--channel",
        "--case",
        "--family",
        "--frames",
        "--family-frames",
        "--srs-channel-estimator",
        "--pusch-channel-estimator",
        "--perfect-channel",
        "--post-sinr-channel",
        "--group2-boundaries-json",
        "--group3-boundaries-json",
        "--result-json",
        "--qualification-json",
        "--mcs-snr-db",
        "--pusch-allocation-prbs",
        "--update-doc",
    }
    if any(token.split("=", 1)[0] in incompatible for token in args._raw_argv):
        parser.error("--level selects complete campaigns; remove per-campaign options")
    if (args.fidelity, args.precision, args.noise_backend, args.backend) != (
        "fast",
        "fp32",
        "torch",
        "graph",
    ):
        parser.error("--level requires fast/fp32/torch and --backend graph")
    try:
        validate_workers(args.workers)
    except ValueError as error:
        parser.error(str(error))
    stages = level_stages(args.level)
    print(f"Level {args.level}: {len(stages)} Table 2 campaigns")
    for stage in stages:
        print(f"  Section {stage.section}: {stage.name}")
    if args.dry_run:
        return 0
    output_dir = args.level_output_dir or Path(
        tempfile.mkdtemp(prefix=f"aerial_lls-perfsim-level{args.level}-")
    )
    print(f"Level {args.level} output: {output_dir}")
    try:
        device, selected_ids = resolve_cli_device(
            args.device, args.gpu_ids, workers=args.workers
        )
    except ValueError as error:
        parser.error(str(error))
    if device == "cpu" or not selected_ids:
        parser.error("--level requires CUDA GPUs for the fixed-MCS replay")
    gpu_ids = ",".join(map(str, selected_ids))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    outcomes: list[tuple[int, float]] = []
    for index, stage in enumerate(stages, 1):
        print(f"[{index}/{len(stages)}] {stage.name}", flush=True)
        stage_started = time.perf_counter()
        try:
            completed = subprocess.run(
                _level_command(stage, output_dir, args, gpu_ids), check=False
            )
            exit_code = completed.returncode
        except OSError as error:
            print(f"{stage.name}: {error}", file=sys.stderr)
            exit_code = 1
        outcomes.append((exit_code, time.perf_counter() - stage_started))
        if exit_code:
            print(
                f"Level {args.level} stopped at {stage.name} (exit {exit_code}).",
                file=sys.stderr,
            )
            break
    summary = _level_summary(
        args.level, stages, outcomes, time.perf_counter() - started
    )
    (output_dir / "level_summary.log").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return outcomes[-1][0]


__all__ = [
    "PerformanceResult",
    "PerformanceTask",
    "PerformanceWaveOutcome",
    "SnrMarginResult",
    "TEST_GROUP_CASES",
    "build_plan",
    "read_baseline_results",
    "recommended_frames",
    "required_trials",
]
