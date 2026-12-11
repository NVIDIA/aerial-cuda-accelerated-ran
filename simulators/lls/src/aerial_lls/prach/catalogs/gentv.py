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

"""Typed PRACH GenTV catalog backed by real-time table resolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Callable

import torch

from aerial_lls.artifacts import (
    write_prach_fapi,
    write_prach_gnb_cuphy,
    write_prach_ue_cuphy,
)
from aerial_lls.catalogs.model import CaseProvenance, CaseStatus
from aerial_lls.prach import (
    DISABLED_CASES,
    PrachCaseConfig,
    PrachCaseResult,
    derive_prach_config,
    gentv_case_ids,
    load_prach_tables,
    prach_occasion_start_slot,
    prach_slot_span,
    resolve_gentv_case,
)
from aerial_lls.prach import (
    PrachOccasionConfig as _PrachOccasionConfig,
)
from aerial_lls.prach import (
    PrachOccasionResult as _PrachOccasionResult,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    ExecutionPolicy,
    ResolvedGentvConfiguration,
    ResolvedTestCase,
)
from aerial_lls.sim import PrachWorkflowDriver, SimulationSession
from aerial_lls.sim.topology.mapping import scenario_from_prach_config

PRACH_GENTV_SOURCE_SHA256 = (
    "d0b5132d7861d92bab23b9f31fb25fd0a496e21a9321ffb125822f8a0b9d99c9"
)
PRACH_GENTV_CATALOG_SHA256 = (
    "7f07d8f5b3200a9f6f46eed383b16870cfeceb597d07c294fbab304d49a363b3"
)


@dataclass(frozen=True, slots=True)
class PrachTvArtifacts:
    config_yaml: Path | None
    ue_cuphy: Path
    gnb_cuphy: Path
    gnb_fapi: Path

    @property
    def paths(self) -> tuple[Path, ...]:
        return (
            *((self.config_yaml,) if self.config_yaml is not None else ()),
            self.ue_cuphy,
            self.gnb_cuphy,
            self.gnb_fapi,
        )


@dataclass(frozen=True, slots=True)
class PrachGentvExecution:
    case: "PrachGentvCase"
    accepted: PrachCaseResult
    detected: bool


def _prach_occasion_timing_passed(
    result: PrachCaseResult,
    occasion_config: _PrachOccasionConfig,
    occasion_result: _PrachOccasionResult,
    expected_preamble_indices: list[int],
    detection_indices_by_preamble: dict[int, int | None],
) -> bool:
    """Check detected PRACH occasion delays against the existing preamble timing bound."""
    if occasion_result.derived.l_ra == 839:
        timing_threshold_seconds = 1.04e-06
    elif result.config.carrier.subcarrier_spacing_hz == 15000:
        timing_threshold_seconds = 5.2e-07
    else:
        timing_threshold_seconds = 2.6e-07
    for ue_index, preamble_index in zip(
        occasion_config.ue_indices, expected_preamble_indices, strict=True
    ):
        detected_position = detection_indices_by_preamble[preamble_index]
        assert detected_position is not None
        detected_delay_seconds = float(
            occasion_result.detection.delay_seconds[detected_position].detach().cpu()
        )
        if (
            abs(detected_delay_seconds - result.config.channels[ue_index].delay_seconds)
            > timing_threshold_seconds
        ):
            return False
    return True


def prach_detection_passed(result: PrachCaseResult) -> bool:
    """Apply LLS's ordinary PRACH detection/timing acceptance rule."""

    if result.config.force_receive_zero:
        return True
    for config, accepted in zip(
        result.config.scheduled_occasions, result.occasions, strict=True
    ):
        actual = accepted.detection.detected_indices.detach().cpu().tolist()
        expected = [
            (config.preamble_index + ue_index * 3) % 64
            for ue_index in config.ue_indices
        ]
        matching = {
            expected_index: next(
                (
                    index
                    for index, value in enumerate(actual)
                    if int(value) == expected_index
                ),
                None,
            )
            for expected_index in expected
        }
        # LLS treats additional detections as diagnostics in ordinary mode.
        # False-alarm counting belongs to the dedicated performance workflow.
        if any(index is None for index in matching.values()):
            return False
        if not _prach_occasion_timing_passed(
            result=result,
            occasion_config=config,
            occasion_result=accepted,
            expected_preamble_indices=expected,
            detection_indices_by_preamble=matching,
        ):
            return False
    return True


def emit_prach_gentv(
    execution: PrachGentvExecution,
    output_root: Path | str,
) -> PrachTvArtifacts:
    """Write LLS PRACH YAML/cuPHY/FAPI artifacts."""

    result = execution.accepted
    config = result.config
    if execution.case.case_id != config.case_id:
        raise ValueError("PRACH execution belongs to a different test case")
    output = Path(output_root) / "GPU_test_input"
    prefix = "disabled_" if config.disabled else ""
    tv_name = f"{prefix}TVnr_{config.case_id:04d}"
    yaml_path = None

    # LLS assigns prachPduIdx=1 to every UE PRACH PDU, so multi-UE and
    # multi-occasion writes leave the final scheduled transmitter in p0.
    transmitter_index = len(result.transmitters) - 1
    transmitter = result.transmitters[transmitter_index]
    accepted = result.occasions[transmitter.occasion_index]
    ue_path = write_prach_ue_cuphy(
        output / f"{tv_name}_PRACH_UE_CUPHY_s{accepted.start_slot}p0.h5",
        result,
        transmitter_index,
    )

    last = result.occasions[-1]
    last_slot = (
        last.start_slot
        + prach_slot_span(last.derived.preamble_format, config.carrier.numerology)
        - 1
    )
    gnb_path = write_prach_gnb_cuphy(
        output
        / (f"{tv_name}_PRACH_gNB_CUPHY_s{last_slot}p{len(result.occasions) - 1}.h5"),
        result,
    )
    fapi_path = write_prach_fapi(output / f"{tv_name}_gNB_FAPI_s{last_slot}.h5", result)
    return PrachTvArtifacts(
        config_yaml=yaml_path, ue_cuphy=ue_path, gnb_cuphy=gnb_path, gnb_fapi=fapi_path
    )


@dataclass(frozen=True)
class PrachGentvCase:
    case_id: int

    def __post_init__(self) -> None:
        if self.case_id not in set(gentv_case_ids()):
            raise ValueError(f"PRACH GenTV case {self.case_id} is not in the catalog")

    @cached_property
    def config(self) -> PrachCaseConfig:
        return resolve_gentv_case(self.case_id)

    @cached_property
    def scenario(self) -> object:
        return scenario_from_prach_config(self.config)

    @property
    def provenance(self) -> CaseProvenance:
        return CaseProvenance(
            source_model="LLS",
            source_revision=PRACH_GENTV_SOURCE_SHA256,
            catalog_sha256=PRACH_GENTV_CATALOG_SHA256,
            builder="resolve_gentv_case",
        )

    @cached_property
    def resolved_configuration(self) -> ResolvedGentvConfiguration[PrachCaseConfig]:
        resolved = self.resolved_test_case
        return ResolvedGentvConfiguration(
            resolved.value,
            resolved.provenance,
        )

    @cached_property
    def resolved_test_case(self) -> ResolvedTestCase[PrachCaseConfig]:
        """Workload-neutral case shared by GenTV and compliance."""

        from .cases import PRACH_TEST_FAMILY

        return PRACH_TEST_FAMILY.resolve(self.case_id)

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory:
        output = Path(output_root) / "GPU_test_input"
        prefix = "disabled_" if self.config.disabled else ""
        tv_name = f"{prefix}TVnr_{self.case_id:04d}"
        scheduled = self.config.scheduled_occasions
        if not scheduled:
            raise ValueError("PRACH GenTV artifact plan has no scheduled occasion")
        last = scheduled[-1]
        derived = derive_prach_config(last, self.config.carrier, load_prach_tables())
        ue_slot = prach_occasion_start_slot(self.config, derived)
        last_slot = (
            ue_slot
            + prach_slot_span(derived.preamble_format, self.config.carrier.numerology)
            - 1
        )
        return ArtifactInventory(
            "prach",
            self.case_id,
            (
                ArtifactDeclaration(
                    ArtifactKind.UE_CUPHY,
                    output / f"{tv_name}_PRACH_UE_CUPHY_s{ue_slot}p0.h5",
                ),
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    output
                    / (
                        f"{tv_name}_PRACH_gNB_CUPHY_s{last_slot}"
                        f"p{len(self.config.scheduled_occasions) - 1}.h5"
                    ),
                ),
                ArtifactDeclaration(
                    ArtifactKind.FAPI,
                    output / f"{tv_name}_gNB_FAPI_s{last_slot}.h5",
                ),
            ),
            (
                ArtifactOmission(
                    ArtifactKind.CONFIGURATION, "configuration YAML is disabled"
                ),
            ),
        )

    @property
    def status(self) -> CaseStatus:
        if self.case_id in DISABLED_CASES:
            return CaseStatus(
                "disabled", reason="disabled by the donor selection policy"
            )
        return CaseStatus("accepted")

    def run(
        self,
        *,
        policy: ExecutionPolicy | None = None,
        device: str = "cuda:0",
        session_factory: Callable[..., object] = SimulationSession,
    ) -> PrachGentvExecution:
        selected = policy or ExecutionPolicy(
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
        torch.set_num_threads(selected.torch_threads)
        session = session_factory(
            selected,
            ue_count=self.config.ue_count,
            channel_drivers=(PrachWorkflowDriver(),),
        )
        try:
            accepted = session.run_channel("prach", self.config).accepted
        finally:
            session.close()
        if not isinstance(accepted, PrachCaseResult):
            raise TypeError("PRACH session returned an invalid result")
        return PrachGentvExecution(self, accepted, prach_detection_passed(accepted))

    def emit_tv(
        self,
        execution: PrachGentvExecution,
        output_root: Path | str,
    ) -> PrachTvArtifacts:
        if execution.case.case_id != self.case_id:
            raise ValueError("PRACH execution belongs to a different test case")
        return emit_prach_gentv(execution, output_root)


@lru_cache(maxsize=None)
def prach_gentv_case(case_id: int) -> PrachGentvCase:
    return PrachGentvCase(int(case_id))


def prach_gentv_cases() -> tuple[PrachGentvCase, ...]:
    return tuple(prach_gentv_case(case_id) for case_id in gentv_case_ids())


__all__ = [
    "PrachGentvCase",
    "PrachGentvExecution",
    "PrachTvArtifacts",
    "emit_prach_gentv",
    "prach_detection_passed",
    "prach_gentv_case",
    "prach_gentv_cases",
]
