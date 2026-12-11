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

"""Case-aware PUSCH test-vector emission outside the numerical hot path."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any as _Any

from aerial_lls.artifacts import (
    write_pusch_fapi_core,
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core,
    write_pusch_gnb_core_multi,
    write_pusch_ue_cuphy,
    write_pusch_ue_cuphy_multi,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
)

from ..config import PuschCaseConfig as _PuschCaseConfig
from .gentv import PuschGentvCase as _PuschGentvCase
from .gentv import PuschGentvExecution


@dataclass(frozen=True, slots=True)
class PuschTvArtifacts:
    config_yaml: Path | None
    ue_cuphy: tuple[Path, ...]
    gnb_cuphy: tuple[Path, ...]
    gnb_fapi: tuple[Path, ...]

    @property
    def paths(self) -> tuple[Path, ...]:
        return (
            *((self.config_yaml,) if self.config_yaml is not None else ()),
            *self.ue_cuphy,
            *self.gnb_cuphy,
            *self.gnb_fapi,
        )


def pusch_artifact_inventory(
    case: "_PuschGentvCase",
    output_root: Path | str,
) -> ArtifactInventory:
    """Declare every PUSCH artifact before numerical result materialization."""

    output = Path(output_root) / "GPU_test_input"
    case_id = case.case_id
    configs = case.configs
    config = configs[0]
    kind = case.workflow.kind
    declarations = []
    slots: tuple[tuple[int, str, int], ...]
    if kind == "persistent":
        tv_name = f"TVnrPUSCH_HARQ{case.policy.tv_width}_{case_id}"
        slots = tuple((slot, tv_name, 1) for slot in range(case.workflow.slots))
    elif kind == "multi_ue_harq":
        tv_name = f"TVnrPUSCH_HARQ{case.policy.tv_width}_{case_id}"
        slots = tuple(
            (slot, tv_name, len(configs) - 1)
            for slot in range(case.workflow.transmissions)
        )
    elif kind == "multi_ue":
        tv_name = (
            f"disabled_TVnr_{case_id}"
            if case.status.state == "disabled"
            else f"TVnr_{case_id}"
        )
        slots = ((config.carrier.slot_index, tv_name, len(configs) - 1),)
    elif kind == "harq":
        tv_name = f"TVnrPUSCH_HARQ{case.policy.tv_width}_{case_id}"
        slots = tuple((slot, tv_name, 0) for slot in range(case.workflow.transmissions))
    else:
        tv_name = (
            f"disabled_TVnr_{case_id}"
            if case.status.state == "disabled"
            else f"TVnr_{case_id}"
        )
        slots = ((config.carrier.slot_index, tv_name, 0),)
    aggregate_ue = len({item.ue_index for item in configs}) == 1
    for slot, tv_name, gnb_pdu_index in slots:
        ue_pdu_index = len(configs) - 1 if kind == "multi_ue" and aggregate_ue else 0
        declarations.extend(
            (
                ArtifactDeclaration(
                    ArtifactKind.UE_CUPHY,
                    output / f"{tv_name}_PUSCH_UE_CUPHY_s{slot}p{ue_pdu_index}.h5",
                ),
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    output / f"{tv_name}_PUSCH_gNB_CUPHY_s{slot}p{gnb_pdu_index}.h5",
                ),
                ArtifactDeclaration(
                    ArtifactKind.FAPI,
                    output / f"{tv_name}_gNB_FAPI_s{slot}.h5",
                ),
            )
        )
    return ArtifactInventory(
        "pusch",
        case_id,
        tuple(declarations),
        (
            ArtifactOmission(
                ArtifactKind.CONFIGURATION, "configuration YAML is disabled"
            ),
        ),
    )


def _resolve_single_ue_pusch_artifact_slots(
    catalog_case: _PuschGentvCase,
    case_id: int,
    initial_config: _PuschCaseConfig,
    accepted_result: _Any,
    workflow_kind: str,
) -> tuple[str, tuple[tuple[int, _PuschCaseConfig, _Any, int], ...]]:
    """Resolve the existing TV name and single-UE or HARQ slot/configuration/result descriptors."""
    if workflow_kind == "harq":
        tv_name = f"TVnrPUSCH_HARQ{catalog_case.policy.tv_width}_{case_id}"
        artifact_slots = tuple(
            (
                (
                    slot_index,
                    replace(
                        transmission_config,
                        channel=replace(
                            transmission_config.channel,
                            rng_seed=transmission_config.channel.rng_seed + slot_index,
                        ),
                    ),
                    transmission_result,
                    new_data_indicator,
                )
                for slot_index, (
                    transmission_config,
                    transmission_result,
                    new_data_indicator,
                ) in enumerate(
                    zip(
                        accepted_result.configs,
                        accepted_result.slots,
                        accepted_result.new_data_indicators,
                        strict=True,
                    )
                )
            )
        )
    else:
        tv_name = (
            f"disabled_TVnr_{case_id}"
            if catalog_case.status.state == "disabled"
            else f"TVnr_{case_id}"
        )
        artifact_slots = (
            (initial_config.carrier.slot_index, initial_config, accepted_result, 1),
        )
    return (tv_name, artifact_slots)


def emit_pusch_gentv(
    execution: PuschGentvExecution,
    output_root: Path | str,
) -> PuschTvArtifacts:
    case = execution.case
    case_id = case.case_id
    configs = case.configs
    config = configs[0]
    accepted = execution.accepted
    output = Path(output_root) / "GPU_test_input"
    yaml_path = None
    ue_paths: list[Path] = []
    gnb_paths: list[Path] = []
    fapi_paths: list[Path] = []
    kind = case.workflow.kind

    if kind == "persistent":
        tv_name = f"TVnrPUSCH_HARQ{case.policy.tv_width}_{case_id}"
        for slot, (slot_configs, slot_result, ndis) in enumerate(
            zip(
                accepted.configs,
                accepted.slots,
                accepted.new_data_indicators,
                strict=True,
            )
        ):
            ue_paths.append(
                write_pusch_ue_cuphy_multi(
                    output / f"{tv_name}_PUSCH_UE_CUPHY_s{slot}p0.h5",
                    slot_configs,
                    slot_result,
                )
            )
            gnb_paths.append(
                write_pusch_gnb_core_multi(
                    output / f"{tv_name}_PUSCH_gNB_CUPHY_s{slot}p1.h5",
                    slot_configs,
                    slot_result,
                    new_data_indicators=ndis,
                )
            )
            fapi_paths.append(
                write_pusch_fapi_core_multi(
                    output / f"{tv_name}_gNB_FAPI_s{slot}.h5",
                    slot_configs,
                    slot_result,
                    new_data_indicators=ndis,
                )
            )
    elif kind == "multi_ue_harq":
        tv_name = f"TVnrPUSCH_HARQ{case.policy.tv_width}_{case_id}"
        for slot, (slot_configs, slot_result, ndis) in enumerate(
            zip(
                accepted.configs,
                accepted.slots,
                accepted.new_data_indicators,
                strict=True,
            )
        ):
            artifact_configs = tuple(
                replace(
                    value,
                    channel=replace(
                        value.channel, rng_seed=value.channel.rng_seed + slot
                    ),
                )
                for value in slot_configs
            )
            ue_paths.append(
                write_pusch_ue_cuphy_multi(
                    output / f"{tv_name}_PUSCH_UE_CUPHY_s{slot}p0.h5",
                    artifact_configs,
                    slot_result,
                )
            )
            gnb_paths.append(
                write_pusch_gnb_core_multi(
                    output
                    / f"{tv_name}_PUSCH_gNB_CUPHY_s{slot}p{len(slot_configs) - 1}.h5",
                    artifact_configs,
                    slot_result,
                    new_data_indicators=ndis,
                )
            )
            fapi_paths.append(
                write_pusch_fapi_core_multi(
                    output / f"{tv_name}_gNB_FAPI_s{slot}.h5",
                    artifact_configs,
                    slot_result,
                    new_data_indicators=ndis,
                )
            )
    elif kind == "multi_ue":
        tv_name = (
            f"disabled_TVnr_{case_id}"
            if case.status.state == "disabled"
            else f"TVnr_{case_id}"
        )
        slot = config.carrier.slot_index
        aggregate_ue = len({item.ue_index for item in configs}) == 1
        ue_pdu_index = len(configs) - 1 if aggregate_ue else 0
        ue_paths.append(
            write_pusch_ue_cuphy_multi(
                output / f"{tv_name}_PUSCH_UE_CUPHY_s{slot}p{ue_pdu_index}.h5",
                configs,
                accepted,
            )
        )
        gnb_paths.append(
            write_pusch_gnb_core_multi(
                output / f"{tv_name}_PUSCH_gNB_CUPHY_s{slot}p{len(configs) - 1}.h5",
                configs,
                accepted,
            )
        )
        fapi_paths.append(
            write_pusch_fapi_core_multi(
                output / f"{tv_name}_gNB_FAPI_s{slot}.h5",
                configs,
                accepted,
            )
        )
    else:
        tv_name, slots = _resolve_single_ue_pusch_artifact_slots(
            catalog_case=case,
            case_id=case_id,
            initial_config=config,
            accepted_result=accepted,
            workflow_kind=kind,
        )
        for slot, slot_config, slot_result, ndi in slots:
            ue_paths.append(
                write_pusch_ue_cuphy(
                    destination=output / f"{tv_name}_PUSCH_UE_CUPHY_s{slot}p0.h5",
                    config=slot_config,
                    payload=slot_result.payload,
                    result=slot_result.transmit,
                )
            )
            gnb_paths.append(
                write_pusch_gnb_core(
                    output / f"{tv_name}_PUSCH_gNB_CUPHY_s{slot}p0.h5",
                    slot_config,
                    slot_result,
                    new_data_indicator=ndi,
                )
            )
            fapi_paths.append(
                write_pusch_fapi_core(
                    output / f"{tv_name}_gNB_FAPI_s{slot}.h5",
                    slot_config,
                    slot_result,
                    new_data_indicator=ndi,
                    harq_process_id=case.policy.harq_process_id,
                    include_prach=(
                        kind != "harq" and not slot_config.channel.time_domain
                    ),
                )
            )
    return PuschTvArtifacts(
        config_yaml=yaml_path,
        ue_cuphy=tuple(ue_paths),
        gnb_cuphy=tuple(gnb_paths),
        gnb_fapi=tuple(fapi_paths),
    )


__all__ = [
    "PuschTvArtifacts",
    "emit_pusch_gentv",
    "pusch_artifact_inventory",
]
