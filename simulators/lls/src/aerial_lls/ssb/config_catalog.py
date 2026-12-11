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

"""Human-authored SSB Level-1 configuration and case customization.

The layout intentionally follows ``nr_matlab/test/testCompGenTV_ssb.m``:
first an explicit, commented CFG table, then straightforward case-specific
customization in :func:`build_system`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from aerial_lls.interop.matlab.structure import struct, to_plain
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view


@dataclass(frozen=True, slots=True)
class SsbCfgRow:
    """One authored row from LLS's SSB configuration table."""

    case_num: int
    numerology: int
    cell_id: int
    half_frame: int
    max_blocks: int
    subcarrier_offset: int
    offset_point_a: int
    sfn: int
    blocks: tuple[int, ...]

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "SsbCfgRow":
        if len(values) != 9:
            raise ValueError(f"SSB row has {len(values)} fields; expected 9")
        blocks = values[8]
        if isinstance(blocks, int):
            blocks = (blocks,)
        return cls(*(int(value) for value in values[:8]), tuple(map(int, blocks)))

    def as_sequence(self) -> tuple[Any, ...]:
        blocks: int | tuple[int, ...] = (
            self.blocks[0] if len(self.blocks) == 1 else self.blocks
        )
        return (
            self.case_num,
            self.numerology,
            self.cell_id,
            self.half_frame,
            self.max_blocks,
            self.subcarrier_offset,
            self.offset_point_a,
            self.sfn,
            blocks,
        )


#                        TC     mu  Nid   n_hf L_max k_SSB offsetPA SFN blockIdx
CFG = (
    # Change only one parameter from the base case.
    (1001, 1, 0, 0, 8, 0, 0, 0, 0),  # Base case.
    (1002, 0, 0, 0, 8, 0, 0, 0, 0),  # mu = 0.
    (1003, 1, 1007, 0, 8, 0, 0, 0, 0),  # Nid > 0.
    (1004, 1, 0, 1, 8, 0, 0, 0, 0),  # n_hf = 1.
    (1005, 1, 0, 0, 4, 0, 0, 0, 0),  # L_max = 4.
    (1006, 1, 0, 0, 8, 22, 0, 0, 0),  # k_SSB > 0.
    (1007, 1, 0, 0, 8, 0, 263, 0, 0),  # offsetPA > 0.
    (1008, 1, 0, 0, 8, 0, 0, 1023, 0),  # SFN > 0.
    (1009, 1, 0, 0, 8, 0, 0, 0, 7),  # blockIdx > 0.
    (1010, 1, 0, 0, 8, 0, 0, 0, 0),  # Precoding.
    (1011, 1, 0, 0, 8, 0, 0, 0, 0),  # betaPss.
    (1012, 1, 41, 0, 8, 22, 248, 0, 0),  # modComp.
    # Change multiple parameters from the base case.
    (1101, 0, 40, 1, 4, 3, 15, 10, 2),
    (1102, 1, 100, 0, 8, 18, 80, 20, 5),
    (1103, 0, 40, 1, 4, 3, 15, 10, (0, 1)),  # 2 SSBs in first slot.
    (1104, 1, 100, 0, 8, 18, 80, 20, (6, 7)),  # 2 SSBs in last slot.
    (1105, 0, 40, 1, 4, 3, 15, 10, (0, 1)),  # First slot, precoding.
    (1106, 1, 100, 0, 8, 18, 80, 20, (6, 7)),  # Last slot, precoding.
    (1107, 0, 40, 1, 4, 3, 15, 10, (0, 1)),  # First slot, precoding.
    (1108, 1, 100, 0, 8, 18, 80, 20, (6, 7)),  # Last slot, precoding.
    # Different bandwidths, mu = 1. Case 1201 (5 MHz) is disabled in MATLAB.
    (1202, 1, 0, 0, 8, 0, 0, 0, 0),  # 10 MHz.
    (1203, 1, 0, 0, 8, 0, 0, 0, 0),  # 15 MHz.
    (1204, 1, 0, 0, 8, 0, 0, 0, 0),  # 20 MHz.
    (1205, 1, 0, 0, 8, 0, 0, 0, 0),  # 25 MHz.
    (1206, 1, 0, 0, 8, 0, 0, 0, 0),  # 30 MHz.
    (1207, 1, 0, 0, 8, 0, 0, 0, 0),  # 40 MHz.
    (1208, 1, 0, 0, 8, 0, 0, 0, 0),  # 50 MHz.
    (1209, 1, 0, 0, 8, 0, 0, 0, 0),  # 60 MHz.
    (1210, 1, 0, 0, 8, 0, 0, 0, 0),  # 70 MHz.
    (1211, 1, 0, 0, 8, 0, 0, 0, 0),  # 80 MHz.
    (1212, 1, 0, 0, 8, 0, 0, 0, 0),  # 90 MHz.
    (1213, 1, 0, 0, 8, 0, 0, 0, 0),  # 100 MHz.
    # Different bandwidths, mu = 0.
    (1214, 0, 0, 0, 8, 0, 0, 0, 0),  # 5 MHz.
    (1215, 0, 0, 0, 8, 0, 0, 0, 0),  # 10 MHz.
    (1216, 0, 0, 0, 8, 0, 0, 0, 0),  # 15 MHz.
    (1217, 0, 0, 0, 8, 0, 0, 0, 0),  # 20 MHz.
    (1218, 0, 0, 0, 8, 0, 0, 0, 0),  # 25 MHz.
    (1219, 0, 0, 0, 8, 0, 0, 0, 0),  # 30 MHz.
    (1220, 0, 0, 0, 8, 0, 0, 0, 0),  # 40 MHz.
    (1221, 0, 0, 0, 8, 0, 0, 0, 0),  # 50 MHz.
    (1222, 1, 0, 0, 8, 0, 0, 0, 0),  # Additional 40 MHz case.
    # Performance test vectors.
    (1801, 1, 0, 0, 8, 0, 0, 0, (0,)),  # Base case.
    (1802, 1, 0, 0, 8, 0, 0, 0, (0,)),  # FDD, 106 PRB.
    (1803, 1, 0, 0, 8, 0, 0, 0, (0, 1)),
    # Specific configurations for TV generation.
    (1901, 1, 41, 0, 8, 22, 248, 0, 1),  # demo_ssb.
    (1902, 1, 41, 0, 8, 0, 263, 0, 0),  # From 1007 for CP pipeline.
    (1903, 1, 41, 0, 8, 22, 0, 0, 2),  # ssbIdx = 2.
    (1904, 1, 41, 0, 8, 22, 0, 0, 3),  # ssbIdx = 3.
    (1905, 1, 41, 0, 8, 22, 0, 0, 4),  # ssbIdx = 4.
)

_TYPED_ROWS = tuple(SsbCfgRow.from_sequence(row) for row in CFG)
_INDEX = {row.case_num: row for row in _TYPED_ROWS}


def config_case_ids() -> tuple[int, ...]:
    """Return every SSB case defined by LLS."""

    return tuple(row.case_num for row in _TYPED_ROWS)


def config_row(case_id: int) -> SsbCfgRow:
    try:
        return _INDEX[int(case_id)]
    except KeyError as error:
        raise ValueError(f"SSB case {case_id} is not defined") from error


# Bandwidth sweep. Case 1201 (5 MHz, mu=1) is disabled in MATLAB.
_SSB_CATALOG_GRID_WIDTHS = (
    (1202, 24),
    (1203, 38),
    (1204, 51),
    (1205, 65),
    (1206, 78),
    (1207, 106),
    (1208, 133),
    (1209, 162),
    (1210, 189),
    (1211, 217),
    (1212, 245),
    (1213, 273),
    (1214, 25),
    (1215, 52),
    (1216, 79),
    (1217, 106),
    (1218, 133),
    (1219, 160),
    (1220, 216),
    (1221, 270),
    (1222, 100),
)


def _ssb_grid_width(case_num) -> int | None:
    """Resolve the bandwidth sweep independently of special-case mutations."""
    return next(
        (width for case, width in _SSB_CATALOG_GRID_WIDTHS if case == case_num), None
    )


def _apply_ssb_catalog_customization(row, system) -> None:
    """Select the first authored precoding, bandwidth, MIB or coexistence case."""
    carrier = system.carrier
    ssb = system.ssb
    width = _ssb_grid_width(row.case_num)
    if row.case_num in {1010, 1011, 1012, 1903, 1904, 1905, *range(1102, 1109)}:
        _apply_ssb_precoding_catalog_cases(row, ssb, system.SimCtrl)
    elif width is not None:
        carrier.N_grid_size_mu = width
    elif row.case_num == 1901:
        ssb.mib = [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            1,
            1,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            0,
        ]
    elif row.case_num == 1802:
        carrier.N_grid_size_mu = 106
        carrier.duplex = 0
        system.prach[0].configurationIndex = 198
        system.testAlloc.prach = 0


def _apply_ssb_precoding_catalog_cases(row, ssb, sim_ctrl) -> None:
    """Apply authored SSB precoding, beta-PSS and digital beam selections."""
    if row.case_num == 1010:
        ssb.prcdBf_vec[0] = 4
    elif row.case_num in {1011, 1012, 1903, 1904, 1905}:
        ssb.betaPss = 1
        if row.case_num == 1012:
            sim_ctrl.genTV.fhMsgMode = 2
    # Digital-beam-interface and beam-index combinations.
    elif row.case_num == 1102:
        ssb.beamIdx_0 = 2
    elif row.case_num == 1103:
        ssb.beamIdx_0 = 1
        ssb.beamIdx_1 = 2
    elif row.case_num == 1104:
        ssb.beamIdx_0 = 1
        ssb.beamIdx_1 = 2
    elif row.case_num == 1105:
        ssb.prcdBf_vec[0] = 3
        ssb.prcdBf_vec[1] = 4
    elif row.case_num == 1106:
        ssb.prcdBf_vec[0] = 4
        ssb.prcdBf_vec[1] = 3
    elif row.case_num == 1107:
        ssb.prcdBf_vec[0] = 2
        ssb.prcdBf_vec[1] = 4
    elif row.case_num == 1108:
        ssb.prcdBf_vec[0] = 3
        ssb.prcdBf_vec[1] = 1


def _configure_ssb_beam_interfaces(ssb) -> None:
    """Resolve the digital beam interface count and beam list for each SSB."""
    for index, value in enumerate(ssb.prcdBf_vec):
        interfaces = (
            1
            if value == 0
            else 2
            if value in (1, 2, 5, 6)
            else 4
            if value in range(3, 13)
            else None
        )
        if interfaces is None:
            raise ValueError("prcdBf is not supported")
        beams = list(range(1, interfaces + 1))
        setattr(ssb, f"digBFInterfaces_{index}", interfaces)
        setattr(ssb, f"beamIdx_{index}", beams[0] if interfaces == 1 else beams)


def build_system(
    case_id: int,
    *,
    gen_tv: bool = True,
    rel_num: int = 10000,
) -> Any:
    """Resolve one complete SSB system configuration in real time."""

    row = config_row(case_id)
    system = initSysPar(
        struct(
            dl=1,
            ul=0,
            ssb=1,
            pdcch=0,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=0,
        ),
        rng_seed=row.case_num,
        rng_generator="threefry",
    )
    system.SimCtrl.relNum = int(rel_num)
    system.SimCtrl.N_frame = 1
    system.SimCtrl.N_slot_run = 0
    if gen_tv:
        system.SimCtrl.genTV.enable = 1
        system.SimCtrl.genTV.enableUE = 0
        system.SimCtrl.genTV.genYamlCfg = 0
        system.SimCtrl.genTV.TVname = f"TVnr_{row.case_num:04d}"

    carrier = system.carrier
    carrier.mu = row.numerology
    if row.numerology == 0:
        carrier.N_grid_size_mu = 106
    carrier.N_ID_CELL = row.cell_id
    carrier.SFN_start = row.sfn
    ssb = system.ssb
    ssb.n_hf = row.half_frame
    ssb.L_max = row.max_blocks
    ssb.ssbSubcarrierOffset = row.subcarrier_offset
    ssb.SsbOffsetPointA = row.offset_point_a
    ssb.symIdxInFrame = [2, 8, 16, 22, 30, 36, 44, 50][: row.max_blocks]
    ssb.ssbBitMap = [int(index in row.blocks) for index in range(8)]
    slots = [ssb.symIdxInFrame[index] // 14 for index in row.blocks]
    system.SimCtrl.genTV.slotIdx = slots[0] if len(slots) == 1 else slots
    if row.half_frame:
        shift = 5 * 2**row.numerology
        ssb.symIdxInFrame = [value + 14 * shift for value in ssb.symIdxInFrame]
        current = system.SimCtrl.genTV.slotIdx
        system.SimCtrl.genTV.slotIdx = (
            current + shift
            if isinstance(current, int)
            else [value + shift for value in current]
        )

    # Case-specific customization follows testCompGenTV_ssb.m in case order.
    # Precoding, beta-PSS, and fronthaul-message cases.
    _apply_ssb_catalog_customization(row, system)

    _configure_ssb_beam_interfaces(ssb)
    system.SimCtrl.oranComp.Nre_max = carrier.N_grid_size_mu * 12
    if row.case_num in (1010, 1105, 1106, 1107, 1108):  # Precoding TCs.
        system.SimCtrl.alg.enablePrcdBf = 1
    return system


def config_manifest(case_id: int) -> dict[str, Any]:
    """Return the YAML-visible configuration plus deterministic RNG metadata."""

    system = build_system(case_id, gen_tv=True)
    return {
        "configuration": to_plain(syspar_yaml_view(system)),
        "case_table_row": {
            "caseNum": config_row(case_id).case_num,
            "mu": config_row(case_id).numerology,
            "Nid": config_row(case_id).cell_id,
            "n_hf": config_row(case_id).half_frame,
            "L_max": config_row(case_id).max_blocks,
            "k_SSB": config_row(case_id).subcarrier_offset,
            "offsetPA": config_row(case_id).offset_point_a,
            "SFN": config_row(case_id).sfn,
            "blockIdx": list(config_row(case_id).blocks),
        },
        "rng": {
            "family": "threefry",
            "seed": int(case_id),
            "configuration_offset": int(system.SimCtrl.matlabRngStream.offset),
        },
    }


def compliance_bypassed(case_id: int) -> bool:
    # MATLAB bypasses compliance for the precoding test cases.
    return int(case_id) in (1010, 1105, 1106, 1107, 1108)


__all__ = [
    "SsbCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
]
