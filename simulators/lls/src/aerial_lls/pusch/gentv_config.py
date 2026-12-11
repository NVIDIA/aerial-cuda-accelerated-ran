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

"""Table-driven PUSCH GenTV configuration authoring.

The donor ``testCompGenTV_pusch`` flow starts from one compact CFG row,
initializes common defaults, and then applies ordered case-specific overrides.
This module provides the same authoring boundary without importing LLS or
coupling numerical PUSCH components to regression case identifiers.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterable, Mapping, Sequence

from .config import PuschCaseConfig, PuschConfigResolver, PuschScenarioSpec

CFG_FIELD_NAMES = (
    "caseNum",
    "mcsTable",
    "mcs",
    "nl",
    "rb0",
    "Nrb",
    "sym0",
    "Nsym",
    "SCID",
    "BWP0",
    "nBWP",
    "RNTI",
    "rvIdx",
    "dataScId",
    "dmrs0",
    "maxLen",
    "addPos",
    "dmrsScId",
    "nCdm",
    "port0",
    "nAnt",
    "slotIdx",
)


@dataclass(frozen=True, slots=True)
class PuschCfgRow:
    """One typed row from LLS's compact PUSCH ``CFG`` table."""

    caseNum: int
    mcsTable: int
    mcs: int
    nl: int
    rb0: int
    Nrb: int
    sym0: int
    Nsym: int
    SCID: int
    BWP0: int
    nBWP: int
    RNTI: int
    rvIdx: int
    dataScId: int
    dmrs0: int
    maxLen: int
    addPos: int
    dmrsScId: int
    nCdm: int
    port0: int
    nAnt: int
    slotIdx: int

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> PuschCfgRow:
        if len(values) != len(CFG_FIELD_NAMES):
            raise ValueError(
                f"PUSCH CFG row has {len(values)} fields; "
                f"expected {len(CFG_FIELD_NAMES)}"
            )
        return cls(**dict(zip(CFG_FIELD_NAMES, map(int, values), strict=True)))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> PuschCfgRow:
        missing = tuple(name for name in CFG_FIELD_NAMES if name not in values)
        extra = tuple(name for name in values if name not in CFG_FIELD_NAMES)
        if missing or extra:
            raise ValueError(
                f"invalid PUSCH CFG fields: missing={missing}, extra={extra}"
            )
        return cls.from_sequence([values[name] for name in CFG_FIELD_NAMES])

    def as_mapping(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in CFG_FIELD_NAMES}

    def as_sequence(self) -> tuple[int, ...]:
        return tuple(self.as_mapping().values())


@dataclass(frozen=True, slots=True)
class PuschConfigOverride:
    """An immutable named semantic merge patch applied in author order."""

    name: str
    _patch_json: str = field(repr=False)

    @classmethod
    def from_mapping(cls, name: str, patch: Mapping[str, Any]) -> PuschConfigOverride:
        if not name:
            raise ValueError("PUSCH configuration override name must not be empty")
        if not isinstance(patch, Mapping):
            raise TypeError("PUSCH configuration override must be a mapping")
        return cls(
            str(name),
            json.dumps(
                patch,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
        )

    @property
    def patch(self) -> dict[str, Any]:
        return json.loads(self._patch_json)

    def apply_to(self, target: dict[str, Any]) -> None:
        """Apply this override to a mutable semantic-manifest snapshot."""

        if not isinstance(target, dict):
            raise TypeError("PUSCH configuration override target must be a dict")
        _merge_mapping(target, self.patch)


def _dmrs_symbol_positions(
    row: PuschCfgRow, *, mapping_type: str = "typeA"
) -> list[int]:
    """Return the LLS/MATLAB-style 14-entry UL DMRS bitmap."""

    dmrs0 = row.dmrs0
    if mapping_type == "typeA":
        ld = row.sym0 + row.Nsym
        single = {
            1: [[], [], [], []],
            2: [[], [], [], []],
            3: [[], [], [], []],
            4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
            9: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
            10: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
            11: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
            12: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 5, 8, 11]],
            13: [[dmrs0], [dmrs0, 11], [dmrs0, 7, 11], [dmrs0, 5, 8, 11]],
            14: [[dmrs0], [dmrs0, 11], [dmrs0, 7, 11], [dmrs0, 5, 8, 11]],
        }
        double = {
            1: [[], []],
            2: [[], []],
            3: [[], []],
            4: [[dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0]],
            9: [[dmrs0], [dmrs0]],
            10: [[dmrs0], [dmrs0, 8]],
            11: [[dmrs0], [dmrs0, 8]],
            12: [[dmrs0], [dmrs0, 8]],
            13: [[dmrs0], [dmrs0, 10]],
            14: [[dmrs0], [dmrs0, 10]],
        }
    elif mapping_type == "typeB":
        dmrs0 = row.sym0
        ld = row.Nsym
        single = {
            1: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            2: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            3: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            6: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            7: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            8: [
                [dmrs0],
                [dmrs0, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
            ],
            9: [
                [dmrs0],
                [dmrs0, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
            ],
            10: [
                [dmrs0],
                [dmrs0, dmrs0 + 8],
                [dmrs0, dmrs0 + 4, dmrs0 + 8],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            11: [
                [dmrs0],
                [dmrs0, dmrs0 + 8],
                [dmrs0, dmrs0 + 4, dmrs0 + 8],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            12: [
                [dmrs0],
                [dmrs0, dmrs0 + 10],
                [dmrs0, dmrs0 + 5, dmrs0 + 10],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            13: [
                [dmrs0],
                [dmrs0, dmrs0 + 10],
                [dmrs0, dmrs0 + 5, dmrs0 + 10],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            14: [
                [dmrs0],
                [dmrs0, dmrs0 + 10],
                [dmrs0, dmrs0 + 5, dmrs0 + 10],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
        }
        double = {
            1: [[], []],
            2: [[], []],
            3: [[], []],
            4: [[], []],
            5: [[dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0, dmrs0 + 5]],
            9: [[dmrs0], [dmrs0, dmrs0 + 5]],
            10: [[dmrs0], [dmrs0, dmrs0 + 7]],
            11: [[dmrs0], [dmrs0, dmrs0 + 7]],
            12: [[dmrs0], [dmrs0, dmrs0 + 9]],
            13: [[dmrs0], [dmrs0, dmrs0 + 9]],
            14: [[dmrs0], [dmrs0, dmrs0 + 9]],
        }
    else:
        raise ValueError(f"unsupported PUSCH DMRS mapping type {mapping_type!r}")

    table = single if row.maxLen == 1 else double
    try:
        positions = table[ld][row.addPos]
    except (KeyError, IndexError) as error:
        raise ValueError(
            "unsupported PUSCH DMRS allocation: "
            f"mapping={mapping_type}, ld={ld}, maxLen={row.maxLen}, "
            f"addPos={row.addPos}"
        ) from error
    if row.maxLen == 2:
        positions = [*positions, *(position + 1 for position in positions)]
    bitmap = [0] * 14
    for position in positions:
        if 0 <= position < len(bitmap):
            bitmap[position] = 1
    return bitmap


def dmrs_symbol_positions(
    row: PuschCfgRow, *, mapping_type: str = "typeA"
) -> tuple[int, ...]:
    """Return the public immutable DMRS bitmap for one authored CFG row."""

    return tuple(_dmrs_symbol_positions(row, mapping_type=mapping_type))


def _merge_mapping(target: dict[str, Any], patch: Mapping[str, Any]) -> None:
    for key, value in patch.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            _merge_mapping(current, value)
        else:
            target[key] = deepcopy(value)


class PuschConfigBuilder:
    """Build semantic PUSCH manifests from CFG rows and ordered overrides."""

    stages: ClassVar[tuple[str, ...]] = (
        "base_defaults",
        "cfg_table_row",
        "case_overrides",
        "finalize",
    )

    def __init__(self, base_manifest: Mapping[str, Any]) -> None:
        if not isinstance(base_manifest, Mapping):
            raise TypeError("PUSCH base manifest must be a mapping")
        self._base_json = json.dumps(
            base_manifest,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def base_manifest(self) -> dict[str, Any]:
        return json.loads(self._base_json)

    def build(
        self,
        row: PuschCfgRow,
        *,
        overrides: Iterable[PuschConfigOverride] = (),
        disabled: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(row, PuschCfgRow):
            raise TypeError("PUSCH configuration builder requires PuschCfgRow")
        manifest = self.base_manifest
        self._apply_cfg_row(manifest, row)
        explicit_pusch_all = False
        for override in overrides:
            if not isinstance(override, PuschConfigOverride):
                raise TypeError(
                    "PUSCH configuration overrides must be PuschConfigOverride"
                )
            patch = override.patch
            configuration = patch.get("configuration", {})
            explicit_pusch_all |= (
                isinstance(configuration, Mapping) and "pusch_all" in configuration
            )
            override.apply_to(manifest)
        manifest["disabled"] = bool(disabled)
        configuration = manifest["configuration"]
        if not explicit_pusch_all:
            configuration["pusch_all"] = [deepcopy(configuration["pusch"])]
        return manifest

    def build_spec(
        self,
        row: PuschCfgRow,
        *,
        overrides: Iterable[PuschConfigOverride] = (),
        disabled: bool = False,
    ) -> PuschScenarioSpec:
        return PuschScenarioSpec.from_semantic_manifest(
            self.build(row, overrides=overrides, disabled=disabled)
        )

    def resolve(
        self,
        row: PuschCfgRow,
        *,
        overrides: Iterable[PuschConfigOverride] = (),
        disabled: bool = False,
    ) -> PuschCaseConfig:
        return PuschConfigResolver().resolve(
            self.build_spec(row, overrides=overrides, disabled=disabled)
        )

    @staticmethod
    def _apply_cfg_row(manifest: dict[str, Any], row: PuschCfgRow) -> None:
        configuration = manifest["configuration"]
        carrier = configuration["carrier"]
        pusch = configuration["pusch"]
        simulation = configuration["simulation"]
        case_id = row.caseNum

        configuration["case_table_row"] = row.as_mapping()
        for source, target in (
            ("mcsTable", "mcsTable"),
            ("mcs", "mcsIndex"),
            ("nl", "nrOfLayers"),
            ("rb0", "rbStart"),
            ("Nrb", "rbSize"),
            ("sym0", "StartSymbolIndex"),
            ("Nsym", "NrOfSymbols"),
            ("SCID", "SCID"),
            ("BWP0", "BWPStart"),
            ("nBWP", "BWPSize"),
            ("RNTI", "RNTI"),
            ("rvIdx", "rvIndex"),
            ("dataScId", "dataScramblingId"),
            ("dmrsScId", "DmrsScramblingId"),
            ("nCdm", "numDmrsCdmGrpsNoData"),
        ):
            pusch[target] = int(getattr(row, source))
        pusch["DmrsSymbPos"] = _dmrs_symbol_positions(row)
        pusch["portIdx"] = row.port0
        pusch["_yaml_portIdx"] = list(range(row.port0, row.port0 + row.nl))
        pusch["seed"] = case_id

        carrier["dmrsTypeAPos"] = row.dmrs0
        carrier["Nant_gNB"] = row.nAnt
        carrier["N_FhPort_UL"] = row.nAnt
        carrier["Nant_UE"] = max(int(carrier["Nant_UE"]), row.nl)

        configuration["rng"]["seed"] = case_id
        configuration["rng"]["matrix_seed"] = case_id
        simulation["N_slot_run"] = row.slotIdx + 1
        simulation["genTV"]["slotIdx"] = [row.slotIdx]
        simulation["genTV"]["TVname"] = f"TVnr_{case_id:04d}"


__all__ = [
    "CFG_FIELD_NAMES",
    "PuschCfgRow",
    "PuschConfigBuilder",
    "PuschConfigOverride",
    "dmrs_symbol_positions",
]
