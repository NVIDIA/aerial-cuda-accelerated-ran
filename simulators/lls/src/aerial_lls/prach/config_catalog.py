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

"""Human-readable PRACH CFG table and ordered configuration.

This follows ``testCompGenTV_prach.m``: the authored CFG appears first,
followed by the channel configuration and case-specific customization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Sequence

# Based on TS 38.141 section 8.4 (V15.4), matching testCompGenTV_prach.m.
CFG = (
    # change only one parameter from the base case
    # TC#   duplex  mu  cfg restrictSet root  zone  prmbIdx  Nant  N_nc delay   SNR    CFO
    [5001, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # format B4
    [5002, 0, 0, 16, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # format 0
    [5003, 1, 1, 155, 0, 137, 5, 2, 2, 1, 0, 100, 0],  # root
    [5004, 1, 1, 155, 0, 0, 15, 2, 2, 1, 0, 100, 0],  # zone
    [5005, 1, 1, 155, 0, 0, 5, 63, 2, 1, 0, 100, 0],  # prmbIdx
    [5006, 1, 1, 155, 0, 0, 5, 2, 16, 1, 0, 100, 0],  # Nant
    [5007, 1, 1, 155, 0, 0, 5, 2, 2, 4, 0, 100, 0],  # N_nc
    [5008, 1, 1, 155, 0, 0, 5, 2, 2, 1, 1e-06, 100, 0],  # delay
    [5009, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 0, 0],  # SNR
    [5010, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 500],  # CFO
    [5011, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 2-UE
    [5012, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 4-UE
    [5013, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 16-UE
    [5014, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # rx power +10dB
    [5015, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # rx power -10dB
    [5016, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # very small signal
    [5017, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # very big signal
    [5018, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # forceRxZero
    [5019, 1, 1, 155, 0, 0, 5, 2, 2, 1, 1e-06, 0, 500],  # BFP-16
    [5020, 1, 1, 155, 0, 0, 5, 2, 2, 1, 1e-06, 0, 500],  # BFP-14
    [5021, 1, 1, 155, 0, 0, 5, 2, 2, 1, 1e-06, 0, 500],  # BFP-9
    [5022, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # BFP-9 16-UE
    [5023, 1, 1, 33, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # format 1
    [5024, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # n_RA_start
    [5025, 1, 1, 155, 0, 0, 5, 2, 2, 1, 1e-06, 0, 500],  # FixedPoint-16
    # change multiple parameters from the base case
    # TC#   duplex  mu  cfg restrictSet root  zone  prmbIdx  Nant  N_nc delay   SNR
    [5101, 0, 0, 209, 0, 27, 6, 13, 2, 2, 2e-06, -10, 100],  # format B4
    [5102, 0, 1, 217, 0, 15, 5, 9, 4, 4, 1e-06, 0, -200],  # format B4
    [5103, 1, 0, 155, 0, 39, 12, 0, 8, 1, 3e-06, 15, 300],  # format B4
    [5104, 1, 1, 168, 0, 101, 7, 32, 1, 2, 1e-06, 30, -400],  # format B4
    [5105, 0, 0, 16, 0, 27, 12, 13, 1, 1, 2e-06, 0, -200],  # format 0
    [5106, 0, 1, 27, 0, 15, 3, 9, 8, 1, 1e-06, -5, 100],  # format 0
    [5107, 1, 0, 7, 0, 39, 12, 0, 4, 1, 2e-06, 15, -100],  # format 0
    [5108, 1, 1, 27, 0, 101, 12, 32, 2, 1, 1e-06, 30, 100],  # format 0
    [5109, 0, 0, 44, 0, 27, 12, 13, 1, 1, 2e-06, 10, -100],  # format 1
    [5110, 0, 1, 46, 0, 15, 3, 9, 8, 1, 1e-06, -5, 100],  # format 1
    [5111, 1, 0, 33, 0, 39, 12, 0, 4, 1, 2e-06, 15, -100],  # format 1
    [5112, 1, 1, 33, 0, 101, 7, 32, 2, 1, 1e-06, 30, 400],  # format 1
    # different BW
    # mu = 1
    [5201, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 5 MHz
    [5202, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 10 MHz
    [5203, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 15 MHz
    [5204, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 20 MHz
    [5205, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 25 MHz
    [5206, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 30 MHz
    [5207, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 40 MHz
    [5208, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 50 MHz
    [5209, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 60 MHz
    [5210, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 70 MHz
    [5211, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 80 MHz
    [5212, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 90 MHz
    [5213, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 100 MHz
    # mu = 0
    [5214, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 5 MHz
    [5215, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 10 MHz
    [5216, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 15 MHz
    [5217, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 20 MHz
    [5218, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 25 MHz
    [5219, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 30 MHz
    [5220, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 40 MHz
    [5221, 1, 0, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 50 MHz
    # additional BW test cases
    [5222, 1, 1, 155, 0, 0, 5, 2, 2, 1, 0, 100, 0],  # 40 MHz
    # Perf test vectors
    # TC#   duplex  mu  cfg restrictSet root  zone  prmbIdx  Nant  N_nc delay   SNR  CFO
    # F08 full cell
    [5801, 1, 1, 158, 0, 0, 5, 2, 4, 1, 2e-06, 20, 0],
    # F08 ave cell
    [5802, 1, 1, 158, 0, 0, 5, 2, 4, 1, 2e-06, 20, 0],
    # F14 full cell
    [5803, 1, 1, 158, 0, 0, 5, 2, 16, 1, 2e-06, 20, 0],
    # F14 ave cell
    [5804, 1, 1, 158, 0, 0, 5, 2, 16, 1, 2e-06, 20, 0],
    # F09
    [5805, 1, 1, 158, 0, 0, 5, 2, 8, 1, 2e-06, 20, 0],
    # FDD 4T4R
    [5806, 0, 1, 16, 0, 0, 5, 2, 4, 1, 0, 100, 0],  # format 0
    # F14 8 PRACH
    [5807, 1, 1, 158, 0, 0, 5, 2, 16, 1, 2e-06, 20, 0],
    # specific configuration for TV generation
    # TC#   duplex  mu  cfg restrictSet root  zone  prmbIdx  Nant  N_nc delay   SNR
    [5901, 1, 1, 158, 0, 137, 5, 3, 1, 1, 2e-06, -10, 500],  # demo_msg1
    # TVs for prach_test
    [5911, 0, 0, 27, 0, 22, 1, 32, 4, 1, 0, 100, 0],  # F0, mu = 0
    [5912, 0, 1, 27, 0, 22, 1, 32, 8, 1, 0, 100, 0],  # F0, mu = 1
    [5913, 0, 0, 217, 0, 0, 11, 0, 4, 1, 0, 100, 0],  # B4, mu = 0
    [5914, 0, 1, 217, 0, 0, 11, 0, 8, 1, 0, 100, 0],  # B4, mu = 1
)


CFG_FIELD_NAMES = (
    "case_id",
    "duplex",
    "numerology",
    "configuration_index",
    "restricted_set",
    "root_sequence_index",
    "zero_correlation_zone",
    "preamble_index",
    "gnb_antennas",
    "noncoherent_accumulations",
    "delay_seconds",
    "snr_db",
    "cfo_hz",
)

DISABLED_CASES = frozenset({5023, 5109, 5110, 5111, 5112})
LLS_PRACH_INITIAL_RNG_OFFSET = 69


@dataclass(frozen=True, slots=True)
class PrachCfgRow:
    case_id: int
    duplex: int
    numerology: int
    configuration_index: int
    restricted_set: int
    root_sequence_index: int
    zero_correlation_zone: int
    preamble_index: int
    gnb_antennas: int
    noncoherent_accumulations: int
    delay_seconds: float
    snr_db: float
    cfo_hz: float

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "PrachCfgRow":
        if len(values) != len(CFG_FIELD_NAMES):
            raise ValueError(
                f"PRACH CFG row has {len(values)} fields; "
                f"expected {len(CFG_FIELD_NAMES)}"
            )
        integers = [int(value) for value in values[:10]]
        floats = [float(value) for value in values[10:]]
        return cls(*integers, *floats)

    def as_sequence(self) -> tuple[int | float, ...]:
        return tuple(getattr(self, name) for name in CFG_FIELD_NAMES)


@dataclass(frozen=True, slots=True)
class PrachCarrierConfig:
    numerology: int
    duplex: int
    grid_resource_blocks: int
    gnb_antennas: int
    ue_antennas: int = 1
    cell_identity: int = 41
    grid_start: int = 0
    bwp_start: int = 0
    carrier_frequency_ghz: float = 3.5

    @property
    def subcarriers(self) -> int:
        return 12 * self.grid_resource_blocks

    @property
    def fft_size(self) -> int:
        return 1 << (self.subcarriers - 1).bit_length()

    @property
    def subcarrier_spacing_hz(self) -> float:
        return 15_000.0 * 2**self.numerology

    @property
    def sample_rate_hz(self) -> float:
        return self.subcarrier_spacing_hz * self.fft_size

    @property
    def sample_period_seconds(self) -> float:
        return 1.0 / self.sample_rate_hz

    @property
    def samples_per_slot(self) -> int:
        return int(round(self.sample_rate_hz * 1e-3 / 2**self.numerology))

    @property
    def cp_long(self) -> int:
        return round(
            (144 * 2 ** (-self.numerology) + 16)
            * 64
            * self.tc_seconds
            / self.sample_period_seconds
        )

    @property
    def cp_short(self) -> int:
        return round(
            (144 * 2 ** (-self.numerology))
            * 64
            * self.tc_seconds
            / self.sample_period_seconds
        )

    @property
    def slots_per_frame(self) -> int:
        return 10 * 2**self.numerology

    @property
    def tc_seconds(self) -> float:
        return 1.0 / (480_000.0 * 4096.0)

    @property
    def useful_symbol_tc(self) -> float:
        return 2048.0 * 64.0 * 2 ** (-self.numerology)


@dataclass(frozen=True, slots=True)
class PrachOccasionConfig:
    configuration_index: int
    restricted_set: int
    root_sequence_index: int
    zero_correlation_zone: int
    preamble_index: int
    n_ra_start: int = 0
    msg1_fdm: int = 1
    noncoherent_accumulations: int = 1
    ssb_index: int = 0
    ue_indices: tuple[int, ...] = (0,)
    beam_indices: tuple[int, ...] = (1,)
    digital_bf_interfaces: int | None = None
    force_threshold: float = 0.0
    all_subframes: bool = True


@dataclass(frozen=True, slots=True)
class PrachChannelConfig:
    snr_db: float
    delay_seconds: float
    cfo_hz: float
    gain: float
    rng_seed: int
    matrix_rng_offset: int
    input_antennas: int
    output_antennas: int


@dataclass(frozen=True, slots=True)
class PrachCaseConfig:
    case_id: int
    carrier: PrachCarrierConfig
    occasions: tuple[PrachOccasionConfig, ...]
    channels: tuple[PrachChannelConfig, ...]
    slot_indices: tuple[int, ...]
    disabled: bool = False
    force_receive_zero: bool = False
    bfp_width: int = 14
    fixed_point_width: int = 0
    generate_ue_tv: bool = True
    generate_yaml: bool = False
    scheduled_occasion_count: int | None = None
    source_row: PrachCfgRow | None = None

    @property
    def scheduled_occasions(self) -> tuple[PrachOccasionConfig, ...]:
        count = (
            len(self.occasions)
            if self.scheduled_occasion_count is None
            else self.scheduled_occasion_count
        )
        if count < 0 or count > len(self.occasions):
            raise ValueError("scheduled PRACH occasion count is out of range")
        return self.occasions[:count]

    @property
    def ue_count(self) -> int:
        return len(self.channels)

    @property
    def logical_slot_count(self) -> int:
        return max(1, len(self.slot_indices))


@lru_cache(maxsize=1)
def _rows() -> tuple[tuple[PrachCfgRow, ...], dict[int, PrachCfgRow]]:
    ordered = tuple(PrachCfgRow.from_sequence(row) for row in CFG)
    indexed = {row.case_id: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("PRACH Level-1 table contains duplicate case IDs")
    return ordered, indexed


def gentv_case_ids() -> tuple[int, ...]:
    return tuple(row.case_id for row in _rows()[0])


def gentv_cfg_row(case_id: int) -> PrachCfgRow:
    try:
        return _rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(
            f"PRACH GenTV case {int(case_id)} is not configured"
        ) from error


# TC, mu, cfg index, root, ZCZ, preamble, RX antennas, grid PRBs, channel, CFO, N_nc, SNR


def _occasion(
    row: PrachCfgRow,
    *,
    ue_indices: tuple[int, ...],
    n_ra_start: int = 0,
    msg1_fdm: int = 1,
) -> PrachOccasionConfig:
    return PrachOccasionConfig(
        configuration_index=row.configuration_index,
        restricted_set=row.restricted_set,
        root_sequence_index=row.root_sequence_index,
        zero_correlation_zone=row.zero_correlation_zone,
        preamble_index=row.preamble_index,
        n_ra_start=n_ra_start,
        msg1_fdm=msg1_fdm,
        noncoherent_accumulations=row.noncoherent_accumulations,
        ue_indices=ue_indices,
        beam_indices=tuple(range(1, row.gnb_antennas + 1)),
    )


_PRACH_CATALOG_GRID_WIDTHS = (
    (5201, 11),
    (5202, 24),
    (5203, 38),
    (5204, 51),
    (5205, 65),
    (5206, 78),
    (5207, 106),
    (5208, 133),
    (5209, 162),
    (5210, 189),
    (5211, 217),
    (5212, 245),
    (5213, 273),
    (5214, 25),
    (5215, 52),
    (5216, 79),
    (5217, 106),
    (5218, 133),
    (5219, 160),
    (5220, 216),
    (5221, 270),
    (5222, 100),
)


def _configure_prach_grid_and_pattern_cases(
    case, row, grid, ue_count, occasions, scheduled_occasion_count
):
    """Resolve authored PRACH bandwidth and integration/performance occasion layout."""
    for authored_case, width in _PRACH_CATALOG_GRID_WIDTHS:
        if case == authored_case:
            grid = width
            return (grid, ue_count, occasions, scheduled_occasion_count)
    if case == 5803:
        ue_count = 2
        occasions = [_occasion(row, ue_indices=(0, 1))]
    elif case == 5806:
        grid = 106
    elif case == 5807:
        ue_count = 8
        occasions = [
            _occasion(row, ue_indices=(ue,), n_ra_start=12 * ue) for ue in range(8)
        ]
        # MATLAB authors eight PRACH configurations but leaves testAlloc.prach
        # at one, so only the first occasion is scheduled.
        scheduled_occasion_count = 1
    return (grid, ue_count, occasions, scheduled_occasion_count)


def _resolve_prach_catalog_layout_and_power(row, case):
    """Resolve authored UE counts, occasions, bandwidth, gain and receive controls."""
    grid = 106 if row.numerology == 0 else 273
    ue_count = 1
    occasions = [_occasion(row, ue_indices=(0,))]
    gain = 1.0
    force_receive_zero = False
    scheduled_occasion_count = None
    if case == 5011:
        ue_count = 2
        occasions = [_occasion(row, ue_indices=(0, 1))]
    elif case == 5012:
        ue_count = 4
        occasions = [_occasion(row, ue_indices=(0, 1, 2, 3))]
    elif case in (5013, 5020):
        ue_count = 16
        occasions = []
        for ro in range(4):
            users = tuple(range(4 * ro, 4 * (ro + 1)))
            occasions.append(
                _occasion(row, ue_indices=users, n_ra_start=12 * ro, msg1_fdm=4)
            )
    elif case == 5014:
        gain = math.sqrt(10.0)
    elif case == 5015:
        gain = math.sqrt(0.1)
    elif case == 5016:
        gain = 0.01
    elif case == 5017:
        gain = 100.0
    elif case == 5018:
        force_receive_zero = True
    elif case == 5024:
        ue_count = 4
        occasions = []
        for ro in range(4):
            start = 0 if ro == 0 else 24 * ro + 30 + ro
            occasions.append(
                _occasion(row, ue_indices=(ro,), n_ra_start=start, msg1_fdm=4)
            )
    else:
        (grid, ue_count, occasions, scheduled_occasion_count) = (
            _configure_prach_grid_and_pattern_cases(
                case=case,
                row=row,
                grid=grid,
                ue_count=ue_count,
                occasions=occasions,
                scheduled_occasion_count=scheduled_occasion_count,
            )
        )
    return (
        grid,
        ue_count,
        occasions,
        gain,
        force_receive_zero,
        scheduled_occasion_count,
    )


def resolve_gentv_case(case_id: int) -> PrachCaseConfig:
    """Resolve one explicit CFG row plus MATLAB-ordered customization."""

    row = gentv_cfg_row(case_id)
    case = row.case_id
    grid, ue_count, occasions, gain, force_receive_zero, scheduled_occasion_count = (
        _resolve_prach_catalog_layout_and_power(row, case)
    )

    carrier = PrachCarrierConfig(
        numerology=row.numerology,
        duplex=row.duplex,
        grid_resource_blocks=grid,
        gnb_antennas=row.gnb_antennas,
    )
    if case in DISABLED_CASES:
        occasions = [replace(value, all_subframes=False) for value in occasions]

    matrix_stride = carrier.ue_antennas * carrier.gnb_antennas
    channels = tuple(
        PrachChannelConfig(
            snr_db=row.snr_db,
            delay_seconds=row.delay_seconds,
            cfo_hz=row.cfo_hz,
            gain=gain,
            rng_seed=case,
            # nrSimulator initializes one UL and one DL flat matrix per UE.
            # PRACH uses only UL, but the unused DL draw remains observable in
            # the shared Threefry offset before AWGN generation.
            matrix_rng_offset=(LLS_PRACH_INITIAL_RNG_OFFSET + ue * 2 * matrix_stride),
            input_antennas=carrier.ue_antennas,
            output_antennas=carrier.gnb_antennas,
        )
        for ue in range(ue_count)
    )
    if case in DISABLED_CASES:
        # LLS sets this list before applying the row numerology, so the
        # disabled format-1 family always retains the default 20-slot vector.
        slot_indices = tuple(range(20))
    elif row.numerology == 1:
        slot_indices = (0, 1)
    else:
        slot_indices = (0,)

    bfp_width = 14
    fixed_point_width = 0
    if case == 5019:
        bfp_width = 16
    elif case == 5020:
        bfp_width = 14
    elif case in (5021, 5022):
        bfp_width = 9
    elif case == 5025:
        fixed_point_width = 16

    return PrachCaseConfig(
        case_id=case,
        carrier=carrier,
        occasions=tuple(occasions),
        channels=channels,
        slot_indices=slot_indices,
        disabled=case in DISABLED_CASES,
        force_receive_zero=force_receive_zero,
        bfp_width=bfp_width,
        fixed_point_width=fixed_point_width,
        scheduled_occasion_count=scheduled_occasion_count,
        source_row=row,
    )


def with_snr(config: PrachCaseConfig, snr_db: float) -> PrachCaseConfig:
    return replace(
        config,
        channels=tuple(
            replace(channel, snr_db=float(snr_db)) for channel in config.channels
        ),
    )


__all__ = [
    "CFG",
    "CFG_FIELD_NAMES",
    "DISABLED_CASES",
    "LLS_PRACH_INITIAL_RNG_OFFSET",
    "PrachCarrierConfig",
    "PrachCaseConfig",
    "PrachCfgRow",
    "PrachChannelConfig",
    "PrachOccasionConfig",
    "gentv_case_ids",
    "gentv_cfg_row",
    "resolve_gentv_case",
    "with_snr",
]
