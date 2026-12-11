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

"""Export LLS special HARQ YAMLs for RUNSIM."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view
from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag

_FAMILIES = {
    "dlmix": (
        150,
        (
            150,
            151,
            160,
            161,
            162,
            163,
            166,
            167,
            168,
            169,
            152,
            170,
            171,
            172,
            173,
            176,
            177,
            178,
            179,
            153,
            180,
            181,
            182,
            183,
            186,
            187,
            188,
            189,
            156,
            157,
            158,
            159,
        ),
    ),
    "ulmix": (550, (563, 564, 565, 573, 574, 575, 553, 583, 584, 585, 554, 555)),
}


def _build_config(family: str, case_id: int) -> Any:
    if family == "dlmix":
        from aerial_lls.catalogs.mixed_downlink._generated_compatibility_builder import (
            buildHarqSysParForDlmixCaseLive,
        )

        return buildHarqSysParForDlmixCaseLive(case_id)
    if family == "ulmix":
        from aerial_lls.catalogs.mixed_uplink._generated_compatibility_builder import (
            buildHarqSysParForUlmixCaseLive,
        )

        return buildHarqSysParForUlmixCaseLive(case_id)
    raise ValueError(f"unsupported HARQ family {family!r}")


def _normalize_integral_doubles(value: Any) -> Any:
    """Apply LLS's index normalization to captured MATLAB states."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            value[key] = _normalize_integral_doubles(item)
        return value
    if isinstance(value, list):
        return [_normalize_integral_doubles(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_integral_doubles(item) for item in value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def _flatten_singleton_columns(owner: Any, names: tuple[str, ...]) -> None:
    """Restore MATLAB column-vector snapshots as flat parameter vectors."""

    for name in names:
        values = getattr(owner, name, [])
        if isinstance(values, list):
            setattr(
                owner,
                name,
                [
                    value[0] if isinstance(value, list) and len(value) == 1 else value
                    for value in values
                ],
            )


def _normalize_ulmix_state(system: Any) -> Any:
    """Reproduce LLS's specialized ULMIX HARQ snapshot adapter."""

    for pdu in getattr(system, "pusch", []):
        _flatten_singleton_columns(
            pdu,
            (
                "calcCsi2Size_csi2MapIdx",
                "calcCsi2Size_nPart1Prms",
                "calcCsi2Size_prmOffsets",
                "calcCsi2Size_prmSizes",
                "calcCsi2Size_prmValues",
            ),
        )
    _flatten_singleton_columns(
        system.SimCtrl,
        (
            "csi2Maps_bufferStartIdxs",
            "csi2Maps_nPart1Prms",
            "csi2Maps_sumOfPrmSizes",
            "csi2Maps_part1PrmSizes",
        ),
    )
    if not isinstance(system.SimCtrl.genTV.slotIdx, (list, tuple)):
        system.SimCtrl.genTV.slotIdx = [int(system.SimCtrl.genTV.slotIdx)]
    system.SimCtrl.relNum = 10000
    return updateAlgFlag(system)


def export_harq_configs(
    output_root: str | Path = ".",
) -> tuple[Path, ...]:
    """Export all 32 DL and 12 UL states required by the 40-slot fixture."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for family, (offset, case_ids) in _FAMILIES.items():
        label = family.upper()
        for case_id in case_ids:
            destination = root / f"cfg_HARQ_{label}_s{case_id - offset}.yaml"
            system = _normalize_integral_doubles(_build_config(family, case_id))
            if family == "ulmix":
                system = _normalize_ulmix_state(system)
            WriteYaml(destination, syspar_yaml_view(system))
            generated.append(destination)
    return tuple(generated)


__all__ = ["export_harq_configs"]
