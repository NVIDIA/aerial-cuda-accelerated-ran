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

"""SRS performance CFG table and performance-case resolution."""

from __future__ import annotations

from dataclasses import dataclass

from .config_catalog import (
    LLS_SRS_INITIAL_RNG_OFFSET,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsChannelConfig,
    SrsPduConfig,
)


@dataclass(frozen=True, slots=True)
class SrsPerformanceRow:
    """One authored row from ``testPerformance_srs.m``."""

    case_id: int
    rnti: int
    antenna_ports: int
    symbols: int
    repetitions: int
    start_symbol: int
    configuration_index: int
    sequence_id: int
    bandwidth_index: int
    comb_size: int
    comb_offset: int
    cyclic_shift: int
    frequency_position: int
    frequency_shift: int
    frequency_hopping: int
    group_or_sequence_hopping: int
    resource_type: int
    periodicity: int
    offset: int
    slot_index: int
    required_snr_db: float


@dataclass(frozen=True, slots=True)
class SrsPerformanceConfig:
    row: SrsPerformanceRow
    case: SrsCaseConfig
    frames: int

    @property
    def case_id(self) -> int:
        return self.row.case_id


# TC, RNTI, ports, symbols, repetitions, start symbol, config index, sequence ID,
# bandwidth index, comb size, comb offset, cyclic shift, frequency position,
# frequency shift, frequency hopping, group hopping, resource type, periodicity,
# offset, slot, required SNR
SRS_PERFORMANCE_CFG = (
    # 272 PRBs; bandwidth index 0, comb size 4.
    (8001, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8002, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8003, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8004, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8005, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8006, 17, 1, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8007, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8008, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8009, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8010, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8011, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8012, 17, 2, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8013, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8014, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8015, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8016, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8017, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8018, 17, 4, 1, 1, 13, 63, 3, 0, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    # 16 PRBs; bandwidth index 1, comb size 4.
    (8101, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8102, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8103, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8104, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8105, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8106, 17, 1, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8107, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8108, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8109, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8110, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8111, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8112, 17, 2, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8113, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8114, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8115, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8116, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8117, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8118, 17, 4, 1, 1, 13, 63, 3, 1, 4, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    # 4 PRBs; bandwidth index 3, comb size 2.
    (8201, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8202, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8203, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8204, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8205, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8206, 17, 1, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8207, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8208, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8209, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8210, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8211, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8212, 17, 2, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
    (8213, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 0.0),
    (8214, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 6.0),
    (8215, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 12.0),
    (8216, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 18.0),
    (8217, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 24.0),
    (8218, 17, 4, 1, 1, 13, 63, 3, 3, 2, 1, 3, 2, 1, 3, 1, 0, 1, 0, 0, 30.0),
)


_SRS_PERFORMANCE_ROWS = tuple(SrsPerformanceRow(*row) for row in SRS_PERFORMANCE_CFG)
_SRS_PERFORMANCE_INDEX = {row.case_id: row for row in _SRS_PERFORMANCE_ROWS}


def performance_rows() -> tuple[SrsPerformanceRow, ...]:
    return _SRS_PERFORMANCE_ROWS


def performance_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in _SRS_PERFORMANCE_ROWS)


def resolve_performance_case(
    case_id: int,
    *,
    frames: int = 1,
    snr_offset: float = 0.0,
    channel_type: str = "AWGN",
) -> SrsPerformanceConfig:
    """Resolve one SRS performance row using the MATLAB assignment order."""

    if frames < 1:
        raise ValueError("SRS performance frames must be positive")
    try:
        row = _SRS_PERFORMANCE_INDEX[int(case_id)]
    except KeyError as error:
        raise ValueError(f"unknown SRS performance case {case_id}") from error

    carrier = SrsCarrierConfig()
    pdu = SrsPduConfig(
        rnti=row.rnti,
        antenna_ports=row.antenna_ports,
        symbols=row.symbols,
        repetitions=row.repetitions,
        start_symbol=row.start_symbol,
        configuration_index=row.configuration_index,
        sequence_id=row.sequence_id,
        bandwidth_index=row.bandwidth_index,
        comb_size=row.comb_size,
        comb_offset=row.comb_offset,
        cyclic_shift=row.cyclic_shift,
        frequency_position=row.frequency_position,
        frequency_shift=row.frequency_shift,
        frequency_hopping=row.frequency_hopping,
        group_or_sequence_hopping=row.group_or_sequence_hopping,
        resource_type=row.resource_type,
        periodicity=row.periodicity,
        offset=row.offset,
        ue_index=0,
        estimate_buffer_index=row.rnti - 1,
    )
    channel = SrsChannelConfig(
        snr_db=row.required_snr_db + float(snr_offset),
        delay_seconds=0.5e-6,
        cfo_hz=0.0,
        gain=1.0,
        rng_seed=row.case_id,
        matrix_rng_offset=LLS_SRS_INITIAL_RNG_OFFSET,
        input_antennas=carrier.ue_antennas,
        output_antennas=carrier.gnb_antennas,
        channel_type=channel_type,
    )
    case = SrsCaseConfig(
        case_id=row.case_id,
        carrier=carrier,
        pdus=(pdu,),
        channels=(channel,),
        slot_index=row.slot_index,
        time_domain_simulation=True,
        generate_ue_tv=False,
        generate_yaml=False,
        rng_seed=row.case_id,
        scheduled_ue_count=1,
    )
    return SrsPerformanceConfig(row=row, case=case, frames=int(frames))


__all__ = [
    "SRS_PERFORMANCE_CFG",
    "SrsPerformanceConfig",
    "SrsPerformanceRow",
    "performance_case_ids",
    "performance_rows",
    "resolve_performance_case",
]
