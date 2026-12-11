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

"""Exact shadow-parity contracts for the staged DL-spine migration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import torch

from aerial_lls.sim.slots.stages import DownlinkSlotStages


@dataclass(frozen=True, slots=True)
class DownlinkShadowCase:
    """One representative exact-mode migration gate."""

    name: str
    channel: str
    case_id: int
    runner: str = "case-plan"


REPRESENTATIVE_DOWNLINK_SHADOW_CASES = (
    DownlinkShadowCase("ssb", "ssb", 1001),
    DownlinkShadowCase("pdcch", "pdcch", 2001),
    DownlinkShadowCase("csirs", "csirs", 4001),
    DownlinkShadowCase("pdsch-single", "pdsch", 3201),
    DownlinkShadowCase("pdsch-mmimo", "pdsch", 3702, runner="performance"),
    DownlinkShadowCase("dlmix", "dlmix", 106),
)


@dataclass(frozen=True, slots=True)
class DownlinkParitySnapshot:
    """Device-resident exact witness for one accepted DL execution."""

    case: DownlinkShadowCase
    passed: bool
    detected: bool
    detection_error_count: int
    rng_final_offset: int
    gnb_pdus: object
    ue_pdus: object
    tensors: tuple[tuple[str, torch.Tensor], ...]
    artifact_digests: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DownlinkParityReport:
    case: DownlinkShadowCase
    differences: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.differences


def representative_downlink_shadow_case(name: str) -> DownlinkShadowCase:
    try:
        return next(
            case for case in REPRESENTATIVE_DOWNLINK_SHADOW_CASES if case.name == name
        )
    except StopIteration as error:
        raise KeyError(f"unknown DL shadow case {name!r}") from error


def _clone_exact(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return tuple((key, _clone_exact(item)) for key, item in value.items())
    if isinstance(value, list):
        return ("list", tuple(_clone_exact(item) for item in value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_clone_exact(item) for item in value))
    return value


def _compatibility_result(accepted: object) -> object:
    return getattr(accepted, "simulator_result", accepted)


def _rng_final_offset(accepted: object, compatibility: object) -> int:
    value = getattr(accepted, "rng_final_offset", None)
    if value is not None:
        return int(value)
    system = getattr(compatibility, "SysPar", None)
    control = getattr(system, "SimCtrl", None)
    stream = getattr(control, "matlabRngStream", None)
    return int(getattr(stream, "offset", 0))


def _named_stage_tensors(
    stages: DownlinkSlotStages,
) -> tuple[tuple[str, torch.Tensor], ...]:
    values: list[tuple[str, torch.Tensor]] = [
        ("du.frequency_grid", stages.du_transmit.frequency_grid),
        ("ru.frequency_grid", stages.ru_transmit.frequency_grid),
    ]
    if stages.ru_transmit.time_waveform is not None:
        values.append(("ru.time_waveform", stages.ru_transmit.time_waveform))
    for link in stages.link_outputs:
        if link.clean_signal is not None:
            values.append((f"link.{link.ue_index}.clean", link.clean_signal))
        if link.received_signal is not None:
            values.append((f"link.{link.ue_index}.received", link.received_signal))
    for ue in stages.ue_rx_inputs:
        if ue.clean_signal is not None:
            values.append((f"ue.{ue.ue_index}.clean_input", ue.clean_signal))
        if ue.received_signal is not None:
            values.append((f"ue.{ue.ue_index}.rx_input", ue.received_signal))
    return tuple(values)


def _fallback_tensors(compatibility: object) -> tuple[tuple[str, torch.Tensor], ...]:
    gnb = getattr(compatibility, "gNB", None)
    phy = getattr(gnb, "Phy", None)
    tx = getattr(phy, "tx", None)
    values: list[tuple[str, torch.Tensor]] = []
    for label, name in (
        ("du.frequency_grid", "Xtf"),
        ("ru.time_waveform", "Xt"),
    ):
        value = getattr(tx, name, None)
        if isinstance(value, torch.Tensor):
            values.append((label, value))
    return tuple(values)


def _artifact_digests(paths: Iterable[str | Path]) -> tuple[tuple[str, str], ...]:
    values = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(path)
        values.append((path.name, sha256(path.read_bytes()).hexdigest()))
    return tuple(sorted(values))


def capture_downlink_parity(
    case: DownlinkShadowCase,
    accepted: object,
    *,
    artifacts: Iterable[str | Path] = (),
) -> DownlinkParitySnapshot:
    """Capture an exact oracle/candidate witness without host tensor conversion."""

    compatibility = _compatibility_result(accepted)
    gnb = getattr(compatibility, "gNB", None)
    users = tuple(getattr(compatibility, "UE", ()))
    stages = getattr(accepted, "stages", None)
    tensors = (
        _named_stage_tensors(stages)
        if isinstance(stages, DownlinkSlotStages)
        else _fallback_tensors(compatibility)
    )
    return DownlinkParitySnapshot(
        case=case,
        passed=bool(getattr(accepted, "passed", getattr(compatibility, "passFlag", 0))),
        detected=bool(
            getattr(accepted, "detected", getattr(compatibility, "detErr", 0))
        ),
        detection_error_count=int(
            getattr(
                accepted,
                "detection_error_count",
                getattr(compatibility, "detectionErrorCount", 0),
            )
        ),
        rng_final_offset=_rng_final_offset(accepted, compatibility),
        gnb_pdus=_clone_exact(tuple(getattr(gnb, "FAPIpdu", ()))),
        ue_pdus=_clone_exact(
            tuple(tuple(getattr(user, "FAPIpdu", ())) for user in users)
        ),
        tensors=tuple((name, value.detach().clone()) for name, value in tensors),
        artifact_digests=_artifact_digests(artifacts),
    )


def _compare_exact_tensors(
    expected: object, actual: object, path: str, differences: list[str]
) -> None:
    """Compare Torch tensor types, metadata and values at one diagnostic path."""
    if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
        differences.append(f"{path}: tensor/type mismatch")
    elif (
        expected.shape != actual.shape
        or expected.dtype != actual.dtype
        or expected.device != actual.device
    ):
        differences.append(
            f"{path}: tensor metadata {tuple(expected.shape)}/{expected.dtype} on {expected.device} != {tuple(actual.shape)}/{actual.dtype} on {actual.device}"
        )
    elif not torch.equal(expected, actual):
        differences.append(f"{path}: tensor values differ")


def _compare_exact_ndarrays(
    expected: object, actual: object, path: str, differences: list[str]
) -> None:
    """Compare NumPy array types, metadata and values at one diagnostic path."""
    if not isinstance(expected, np.ndarray) or not isinstance(actual, np.ndarray):
        differences.append(f"{path}: ndarray/type mismatch")
    elif (
        expected.shape != actual.shape
        or expected.dtype != actual.dtype
        or (not np.array_equal(expected, actual, equal_nan=True))
    ):
        differences.append(f"{path}: ndarray differs")


def _compare_exact_tuples(
    expected: object, actual: object, path: str, differences: list[str]
) -> None:
    """Compare tuple structure and recursively report element differences."""
    if not isinstance(expected, tuple) or not isinstance(actual, tuple):
        differences.append(f"{path}: sequence/type mismatch")
        return
    if len(expected) != len(actual):
        differences.append(f"{path}: length {len(expected)} != {len(actual)}")
        return
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        _compare_exact(
            expected=left,
            actual=right,
            path=f"{path}[{index}]",
            differences=differences,
        )


def _compare_exact(
    expected: object,
    actual: object,
    path: str,
    differences: list[str],
) -> None:
    if isinstance(expected, torch.Tensor) or isinstance(actual, torch.Tensor):
        _compare_exact_tensors(
            expected=expected, actual=actual, path=path, differences=differences
        )
        return
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        _compare_exact_ndarrays(
            expected=expected, actual=actual, path=path, differences=differences
        )
        return
    if isinstance(expected, tuple) or isinstance(actual, tuple):
        _compare_exact_tuples(
            expected=expected, actual=actual, path=path, differences=differences
        )
        return
    if isinstance(expected, float) and isinstance(actual, float):
        if expected == actual or (math.isnan(expected) and math.isnan(actual)):
            return
    if type(expected) is not type(actual) or expected != actual:
        differences.append(f"{path}: {expected!r} != {actual!r}")


def compare_downlink_parity(
    oracle: DownlinkParitySnapshot,
    candidate: DownlinkParitySnapshot,
) -> DownlinkParityReport:
    """Compare all observable shadow boundaries with exact tensor equality."""

    differences: list[str] = []
    if oracle.case != candidate.case:
        differences.append(f"case: {oracle.case!r} != {candidate.case!r}")
    for name in (
        "passed",
        "detected",
        "detection_error_count",
        "rng_final_offset",
        "gnb_pdus",
        "ue_pdus",
        "tensors",
        "artifact_digests",
    ):
        _compare_exact(
            expected=getattr(oracle, name),
            actual=getattr(candidate, name),
            path=name,
            differences=differences,
        )
    return DownlinkParityReport(oracle.case, tuple(differences))


def assert_downlink_parity(
    oracle: DownlinkParitySnapshot,
    candidate: DownlinkParitySnapshot,
) -> None:
    report = compare_downlink_parity(oracle, candidate)
    if not report.passed:
        raise AssertionError(
            f"DL shadow parity failed for {report.case.name}:\n"
            + "\n".join(report.differences)
        )


def assert_typed_projection_matches_compatibility(accepted: object) -> None:
    """Verify the zero-copy typed view still exposes the accepted composite."""

    stages = getattr(accepted, "stages", None)
    if not isinstance(stages, DownlinkSlotStages):
        raise TypeError("accepted DL result has no typed stages")
    compatibility = _compatibility_result(accepted)
    grid = compatibility.gNB.Phy.tx.Xtf
    if stages.ru_transmit.frequency_grid is not grid:
        raise AssertionError("typed RU grid is not the accepted compatibility grid")
    compatibility_pdus = tuple(getattr(compatibility.gNB, "FAPIpdu", ()))
    projected_pdus = tuple(value.compatibility_pdu for value in stages.du_transmit.pdus)
    if len(projected_pdus) != len(compatibility_pdus) or any(
        left is not right
        for left, right in zip(projected_pdus, compatibility_pdus, strict=True)
    ):
        raise AssertionError("typed DU PDU order does not match compatibility")
    users = tuple(getattr(compatibility, "UE", ()))
    if len(stages.ue_rx_inputs) != len(users):
        raise AssertionError("typed UE inventory does not match compatibility")
    for projected, user in zip(stages.ue_rx_inputs, users, strict=True):
        expected_pdus = tuple(getattr(user, "FAPIpdu", ()))
        if len(projected.pdus) != len(expected_pdus) or any(
            left is not right
            for left, right in zip(projected.pdus, expected_pdus, strict=True)
        ):
            raise AssertionError(f"typed UE {projected.ue_index} PDU order differs")


DownlinkShadowRunner = Callable[[DownlinkShadowCase], object]


def compare_downlink_shadow_runners(
    case: DownlinkShadowCase,
    oracle_runner: DownlinkShadowRunner,
    candidate_runner: DownlinkShadowRunner,
) -> DownlinkParityReport:
    """Execute independent oracle/candidate paths and compare exact witnesses."""

    oracle = capture_downlink_parity(case, oracle_runner(case))
    candidate = capture_downlink_parity(case, candidate_runner(case))
    return compare_downlink_parity(oracle, candidate)


def execute_representative_downlink_shadow_case(
    case: DownlinkShadowCase,
    *,
    device: str = "cuda:0",
) -> tuple[object, DownlinkParitySnapshot]:
    """Run one registered current-spine oracle under exact fp64/Threefry."""

    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    policy = ExecutionPolicy(
        device=device,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    runtime = RuntimeConfig.create(
        device=device,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        workload=("performance" if case.runner == "performance" else "gentv"),
    )

    if case.runner == "performance":
        from aerial_lls.pdsch.performance import (
            build_performance_system,
            execute_performance_system,
            performance_row,
        )

        row = performance_row(case.case_id)
        with runtime.activated():
            accepted = execute_performance_system(
                build_performance_system(row.as_sequence(), frames=1)
            )
    else:
        if case.channel == "ssb":
            from aerial_lls.ssb import SsbCasePlan

            plan = SsbCasePlan(case.case_id, policy)
        elif case.channel == "pdcch":
            from aerial_lls.pdcch import PdcchCasePlan

            plan = PdcchCasePlan(case.case_id, policy)
        elif case.channel == "csirs":
            from aerial_lls.csirs import CsirsCasePlan

            plan = CsirsCasePlan(case.case_id, policy)
        elif case.channel == "pdsch":
            from aerial_lls.pdsch import PdschCasePlan

            plan = PdschCasePlan(case.case_id, policy)
        elif case.channel == "dlmix":
            from aerial_lls.catalogs.mixed_downlink.config import resolve_dlmix_case
            from aerial_lls.sim.slots.downlink import DlMixCasePlan

            plan = DlMixCasePlan(
                case.case_id, policy, resolved_case=resolve_dlmix_case(case.case_id)
            )
        else:
            raise ValueError(f"unsupported DL shadow channel {case.channel!r}")
        plan.prepare()
        accepted = plan.run(None)
        assert_typed_projection_matches_compatibility(accepted)

    snapshot = capture_downlink_parity(case, accepted)
    if not snapshot.tensors:
        raise AssertionError(f"DL shadow case {case.name} exposed no tensors")
    return accepted, snapshot


__all__ = [
    "DownlinkParityReport",
    "DownlinkParitySnapshot",
    "DownlinkShadowCase",
    "DownlinkShadowRunner",
    "REPRESENTATIVE_DOWNLINK_SHADOW_CASES",
    "assert_downlink_parity",
    "assert_typed_projection_matches_compatibility",
    "capture_downlink_parity",
    "compare_downlink_parity",
    "compare_downlink_shadow_runners",
    "execute_representative_downlink_shadow_case",
    "representative_downlink_shadow_case",
]
