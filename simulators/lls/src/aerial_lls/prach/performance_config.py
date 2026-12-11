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

"""PRACH performance CFG table and performance-case resolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from .config_catalog import (
    LLS_PRACH_INITIAL_RNG_OFFSET,
    PrachCarrierConfig,
    PrachChannelConfig,
    PrachOccasionConfig,
)


@dataclass(frozen=True, slots=True)
class PrachPerformanceRow:
    """One immutable row from LLS ``testPerformance_prach``."""

    case_id: int
    numerology: int
    configuration_index: int
    root_sequence_index: int
    zero_correlation_zone: int
    preamble_index: int
    gnb_antennas: int
    grid_resource_blocks: int
    channel_type: str
    cfo_hz: float
    noncoherent_accumulations: int
    required_snr_db: float

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "PrachPerformanceRow":
        if len(values) != 12:
            raise ValueError(
                f"PRACH performance row has {len(values)} fields; expected 12"
            )
        return cls(
            *(int(value) for value in values[:8]),
            str(values[8]),
            float(values[9]),
            int(values[10]),
            float(values[11]),
        )


@dataclass(frozen=True, slots=True)
class PrachPerformanceConfig:
    """Resolved real-time PRACH performance configuration."""

    row: PrachPerformanceRow
    carrier: PrachCarrierConfig
    occasion: PrachOccasionConfig
    channel: PrachChannelConfig
    frames: int
    false_detection: bool

    @property
    def case_id(self) -> int:
        return self.row.case_id


# Test cases based on TS 38.104 V16.4 Tables 8.4.2.2-1/2/3.
# TC, mu, cfg, root, zero-correlation zone, preamble, RX antennas, grid PRBs,
# channel, CFO (Hz), N_nc, required SNR
PRACH_PERFORMANCE_CFG = (
    (5001, 1, 217, 0, 14, 0, 2, 273, "AWGN", 0, 1, -16.5),
    (5002, 1, 217, 0, 14, 0, 2, 273, "TDLC300-100-Low", 400, 1, -9.9),
    (5003, 1, 217, 0, 14, 0, 4, 273, "AWGN", 0, 1, -19),
    (5004, 1, 217, 0, 14, 0, 4, 273, "TDLC300-100-Low", 400, 1, -14.5),
    (5005, 1, 217, 0, 14, 0, 8, 273, "AWGN", 0, 1, -21.1),
    (5006, 1, 217, 0, 14, 0, 8, 273, "TDLC300-100-Low", 400, 1, -17.6),
    (5007, 1, 27, 22, 1, 32, 2, 273, "AWGN", 0, 1, -14.5),
    (5008, 1, 27, 22, 1, 32, 2, 273, "TDLC300-100-Low", 400, 1, -6.6),
    (5009, 1, 27, 22, 1, 32, 4, 273, "AWGN", 0, 1, -16.7),
    (5010, 1, 27, 22, 1, 32, 4, 273, "TDLC300-100-Low", 400, 1, -11.9),
    (5011, 1, 27, 22, 1, 32, 8, 273, "AWGN", 0, 1, -18.9),
    (5012, 1, 27, 22, 1, 32, 8, 273, "TDLC300-100-Low", 400, 1, -15.8),
    (5013, 0, 217, 0, 11, 0, 2, 106, "AWGN", 0, 1, -16.8),
    (5014, 0, 217, 0, 11, 0, 2, 106, "TDLC300-100-Low", 400, 1, -8.8),
    (5015, 0, 217, 0, 11, 0, 4, 106, "AWGN", 0, 1, -19),
    (5016, 0, 217, 0, 11, 0, 4, 106, "TDLC300-100-Low", 400, 1, -13.8),
    (5017, 0, 217, 0, 11, 0, 8, 106, "AWGN", 0, 1, -21.2),
    (5018, 0, 217, 0, 11, 0, 8, 106, "TDLC300-100-Low", 400, 1, -17.3),
    (5019, 0, 27, 22, 1, 32, 2, 106, "AWGN", 0, 1, -14.5),
    (5020, 0, 27, 22, 1, 32, 2, 106, "TDLC300-100-Low", 400, 1, -6.6),
    (5021, 0, 27, 22, 1, 32, 4, 106, "AWGN", 0, 1, -16.7),
    (5022, 0, 27, 22, 1, 32, 4, 106, "TDLC300-100-Low", 400, 1, -11.9),
    (5023, 0, 27, 22, 1, 32, 8, 106, "AWGN", 0, 1, -18.9),
    (5024, 0, 27, 22, 1, 32, 8, 106, "TDLC300-100-Low", 400, 1, -15.8),
)


@lru_cache(maxsize=1)
def _performance_rows() -> tuple[
    tuple[PrachPerformanceRow, ...], dict[int, PrachPerformanceRow]
]:
    ordered = tuple(
        PrachPerformanceRow.from_sequence(row) for row in PRACH_PERFORMANCE_CFG
    )
    indexed = {row.case_id: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("PRACH performance table contains duplicate case IDs")
    return ordered, indexed


def performance_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in _performance_rows()[0])


def performance_cfg_row(case_id: int) -> PrachPerformanceRow:
    try:
        return _performance_rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(
            f"PRACH performance case {int(case_id)} is not configured"
        ) from error


def resolve_performance_case(
    case_id: int,
    *,
    frames: int = 1,
    snr_offset_db: float = 0.0,
    false_detection: bool = False,
) -> PrachPerformanceConfig:
    """Resolve LLS's compact performance row in real time."""

    if int(frames) < 1:
        raise ValueError("PRACH performance frames must be positive")
    row = performance_cfg_row(case_id)
    carrier = PrachCarrierConfig(
        numerology=row.numerology,
        duplex=0,
        grid_resource_blocks=row.grid_resource_blocks,
        gnb_antennas=row.gnb_antennas,
    )
    occasion = PrachOccasionConfig(
        configuration_index=row.configuration_index,
        restricted_set=0,
        root_sequence_index=row.root_sequence_index,
        zero_correlation_zone=row.zero_correlation_zone,
        preamble_index=row.preamble_index,
        noncoherent_accumulations=row.noncoherent_accumulations,
        all_subframes=False,
    )
    # Import locally to keep the configuration layer independent of the table
    # implementation while deriving the 38.211 zero-correlation-zone delay.
    from aerial_lls.prach.tables import derive_prach_config

    derived = derive_prach_config(occasion, carrier)
    maximum_delay = derived.n_cs / (derived.delta_f_ra_hz * derived.l_ra)
    offset = float(snr_offset_db)
    channel = PrachChannelConfig(
        snr_db=offset if offset == 1000.0 else row.required_snr_db + offset,
        delay_seconds=0.5 * maximum_delay,
        cfo_hz=row.cfo_hz,
        gain=1.0,
        rng_seed=row.case_id,
        matrix_rng_offset=LLS_PRACH_INITIAL_RNG_OFFSET,
        input_antennas=1,
        output_antennas=row.gnb_antennas,
    )
    return PrachPerformanceConfig(
        row=row,
        carrier=carrier,
        occasion=occasion,
        channel=channel,
        frames=int(frames),
        false_detection=bool(false_detection),
    )


__all__ = [
    "PRACH_PERFORMANCE_CFG",
    "PrachPerformanceConfig",
    "PrachPerformanceRow",
    "performance_case_ids",
    "performance_cfg_row",
    "resolve_performance_case",
]
