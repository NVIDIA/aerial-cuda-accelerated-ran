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

"""Pinned 38.211 PRACH tables and timing derivation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from aerial_lls.package_data import resource_path

from .config import PrachCarrierConfig, PrachOccasionConfig


@dataclass(frozen=True, slots=True)
class PrachTables:
    fr1_tdd: tuple[dict[str, Any], ...]
    fr1_fdd: tuple[dict[str, Any], ...]
    fr2: tuple[dict[str, Any], ...]
    ncs_1p25k: np.ndarray
    ncs_5k: np.ndarray
    ncs_15kplus: np.ndarray
    kbar: np.ndarray
    roots_839: np.ndarray
    roots_139: np.ndarray


@dataclass(frozen=True, slots=True)
class PrachDerivedConfig:
    preamble_format: str
    sfn_x: int
    sfn_y: int
    subframe_numbers: tuple[int, ...]
    starting_symbol: int
    slots_per_subframe: int
    time_occasions: int
    occasion_duration: int
    delta_f_ra_hz: float
    l_ra: int
    n_u_tc: float
    n_cp_ra_tc: float
    n_rep: int
    n_cs: int
    frequency_occasion: int
    time_occasion: int
    selected_slot: int
    start_ra_symbol: int
    n_rb_ra: int
    k_bar: int
    k: float
    k1: float
    interpolation_rates: tuple[int, ...] = ()
    interpolation_coefficients: tuple[tuple[float, ...], ...] = ()

    @property
    def grid_length(self) -> int:
        return self.l_ra * self.occasion_duration


@lru_cache(maxsize=1)
def load_prach_tables() -> PrachTables:
    document = json.loads(
        resource_path("prach_tables.json").read_text(encoding="utf-8")
    )
    with resource_path("prach_logical_roots_839.txt").open(
        "r", encoding="utf-8"
    ) as source:
        roots_839 = np.loadtxt(source, dtype=np.int64)
    with resource_path("prach_logical_roots_139.txt").open(
        "r", encoding="utf-8"
    ) as source:
        roots_139 = np.loadtxt(source, dtype=np.int64)
    return PrachTables(
        fr1_tdd=tuple(document["prachCfg_FR1TDD"]),
        fr1_fdd=tuple(document["prachCfg_FR1FDD"]),
        fr2=tuple(document["prachCfg_FR2"]),
        ncs_1p25k=np.asarray(document["table_NCS_1p25k"], dtype=np.int64),
        ncs_5k=np.asarray(document["table_NCS_5k"], dtype=np.int64),
        ncs_15kplus=np.asarray(document["table_NCS_15kplus"], dtype=np.int64),
        kbar=np.asarray(document["kBar_table"], dtype=np.float64),
        roots_839=roots_839.reshape(-1, order="F"),
        roots_139=roots_139.reshape(-1, order="F"),
    )


def _tuple(value: Any) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return (int(value),)


def read_configuration(
    index: int,
    *,
    frequency_range: int,
    duplex: int,
    tables: PrachTables | None = None,
) -> dict[str, Any]:
    source = tables or load_prach_tables()
    rows = (
        source.fr1_tdd
        if frequency_range == 1 and duplex == 1
        else (source.fr1_fdd if frequency_range == 1 else source.fr2)
    )
    return rows[int(index)]


def read_preamble_format(
    preamble_format: str, numerology: int, last_ra_slot: bool
) -> tuple[int, float, float, float]:
    combined = {
        "A1/B1": ("A1", "B1"),
        "A2/B2": ("A2", "B2"),
        "A3/B3": ("A3", "B3"),
    }
    source_format = str(preamble_format)
    fmt = (
        combined[source_format][int(last_ra_slot)]
        if source_format in combined
        else source_format
    )
    k_const = 64.0
    long_formats = {
        "0": (839, 1250.0, 24576 * k_const, 3168 * k_const),
        "1": (839, 1250.0, 2 * 24576 * k_const, 21024 * k_const),
        "2": (839, 1250.0, 4 * 24576 * k_const, 4688 * k_const),
        "3": (839, 5000.0, 4 * 6144 * k_const, 3168 * k_const),
    }
    if fmt in long_formats:
        return long_formats[fmt]
    scale = 2.0 ** (-int(numerology))
    short = {
        "A1": (2 * 2048, 288),
        "A2": (4 * 2048, 576),
        "A3": (6 * 2048, 864),
        "B1": (2 * 2048, 216),
        "B2": (4 * 2048, 360),
        "B3": (6 * 2048, 504),
        "B4": (12 * 2048, 936),
        "C0": (2048, 1240),
        "C2": (4 * 2048, 2048),
    }
    try:
        n_u, n_cp = short[fmt]
    except KeyError as error:
        raise ValueError(f"unsupported PRACH preamble format {fmt!r}") from error
    return (
        139,
        15_000.0 * 2 ** int(numerology),
        n_u * k_const * scale,
        n_cp * k_const * scale,
    )


_FIR_X2 = (
    -0.0010011635433759,
    -0.0506246573359155,
    0.00200232708675198,
    0.295062125997631,
    0.497497757773131,
    0.295062125997631,
    0.00200232708675198,
    -0.0506246573359155,
    -0.0010011635433759,
)
_FIR_X3 = (
    -0.0107246218513781,
    0.0386624139271393,
    0.172934648379258,
    0.306112468626566,
    0.306112468626566,
    0.172934648379258,
    0.0386624139271393,
    -0.0107246218513781,
)


def _derive_prach_occasion_indices(
    occasion: PrachOccasionConfig,
    preamble_spacing_hz: float,
    slots_per_subframe: int,
    time_occasions: int,
    starting_symbol: int,
    occasion_duration: int,
    preamble_length: int,
) -> tuple[int, int, int, int]:
    """Resolve frequency/time occasion indices and the authored RA start symbol."""
    if preamble_spacing_hz in {1250, 5000, 15000, 60000}:
        random_access_slots = (0,)
    elif preamble_spacing_hz in {30000, 120000}:
        random_access_slots = (1,) if slots_per_subframe == 1 else (0, 1)
    else:
        raise ValueError(f"unsupported PRACH spacing {preamble_spacing_hz}")
    frequency_occasion = occasion.ssb_index % occasion.msg1_fdm
    time_occasion = (
        (occasion.ssb_index - frequency_occasion) // occasion.msg1_fdm % time_occasions
    )
    if len(random_access_slots) == 1:
        selected_slot = random_access_slots[0]
    else:
        selected_slot = (
            (
                (occasion.ssb_index - frequency_occasion) // occasion.msg1_fdm
                - time_occasion
            )
            // time_occasions
            % max(random_access_slots)
        )
    start_ra_symbol = (
        starting_symbol + time_occasion * occasion_duration
        if preamble_length == 139
        else starting_symbol
    ) + selected_slot * 14
    return (frequency_occasion, time_occasion, selected_slot, start_ra_symbol)


def _select_prach_interpolation_filters(
    preamble_length: int, preamble_spacing_hz: float, carrier: PrachCarrierConfig
) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...]]:
    """Select the authored interpolation stages for the PRACH and carrier spacing."""
    interpolation_rates: tuple[int, ...] = ()
    interpolation_coefficients: tuple[tuple[float, ...], ...] = ()
    if preamble_length == 839:
        if preamble_spacing_hz == 1250 and carrier.subcarrier_spacing_hz == 15000:
            (interpolation_rates, interpolation_coefficients) = (
                (3, 2, 2),
                (_FIR_X3, _FIR_X2, _FIR_X2),
            )
        elif preamble_spacing_hz == 1250 and carrier.subcarrier_spacing_hz == 30000:
            (interpolation_rates, interpolation_coefficients) = (
                (3, 2, 2, 2),
                (_FIR_X3, _FIR_X2, _FIR_X2, _FIR_X2),
            )
        else:
            raise ValueError("unsupported long-PRACH/carrier spacing combination")
    return (interpolation_rates, interpolation_coefficients)


def derive_prach_config(
    occasion: PrachOccasionConfig,
    carrier: PrachCarrierConfig,
    tables: PrachTables | None = None,
) -> PrachDerivedConfig:
    source = tables or load_prach_tables()
    row = read_configuration(
        occasion.configuration_index,
        frequency_range=1 if carrier.carrier_frequency_ghz <= 6 else 2,
        duplex=carrier.duplex,
        tables=source,
    )
    fmt = str(row["PreambleFormat"])
    sfn_x, sfn_y = int(row["x"]), int(row["y"])
    timing_key = (
        "SubframeNumber" if carrier.carrier_frequency_ghz <= 6 else "SlotNumber"
    )
    subframes = _tuple(row[timing_key])
    starting_symbol = int(row["StartingSymbol"])
    slots = row.get("PRACHSlotsPerSubframe", row.get("PRACHSlotsPer60kHzSlot"))
    slots = 1 if slots is None else int(slots)
    time_occasions = (
        1 if row["NumTimeOccasions"] is None else int(row["NumTimeOccasions"])
    )
    duration = 1 if row["PRACHDuration"] is None else int(row["PRACHDuration"])
    if duration == 0 and fmt in {"0", "1", "2", "3"}:
        duration = {"0": 1, "1": 2, "2": 4, "3": 4}[fmt]

    if fmt in {"0", "1", "2"}:
        spacing, length = 1250.0, 839
    elif fmt == "3":
        spacing, length = 5000.0, 839
    else:
        spacing, length = 15_000.0 * 2**carrier.numerology, 139
    repetitions = {"0": 1, "1": 2, "B4": 12}.get(fmt)
    if repetitions is None:
        # The complete tables are retained up front. Current Level-1 rows use
        # 0, 1, and B4, matching LLS's accepted generator envelope.
        raise ValueError(f"PRACH format {fmt!r} is outside LLS's GenTV envelope")

    if spacing == 1250:
        n_cs = int(
            source.ncs_1p25k[occasion.zero_correlation_zone, occasion.restricted_set]
        )
    elif spacing == 5000:
        n_cs = int(
            source.ncs_5k[occasion.zero_correlation_zone, occasion.restricted_set]
        )
    else:
        n_cs = int(source.ncs_15kplus[occasion.zero_correlation_zone])
    freq_occasion, time_occasion, selected_slot, start_ra_symbol = (
        _derive_prach_occasion_indices(
            occasion=occasion,
            preamble_spacing_hz=spacing,
            slots_per_subframe=slots,
            time_occasions=time_occasions,
            starting_symbol=starting_symbol,
            occasion_duration=duration,
            preamble_length=length,
        )
    )
    length, spacing, n_u, n_cp = read_preamble_format(
        fmt, carrier.numerology, time_occasion == time_occasions - 1
    )
    match = next(
        (
            table_row
            for table_row in source.kbar
            if int(table_row[0]) == length
            and float(table_row[1]) * 1000 == spacing
            and float(table_row[2]) * 1000 == carrier.subcarrier_spacing_hz
        ),
        None,
    )
    if match is None:
        raise ValueError("PRACH kBar table has no matching row")
    n_rb_ra, k_bar = int(match[3]), int(match[4])
    k1 = (
        (carrier.bwp_start - carrier.grid_start) * 12
        + occasion.n_ra_start * 12
        + freq_occasion * n_rb_ra * 12
        - carrier.grid_resource_blocks * 12 / 2
    )
    rates, coefficients = _select_prach_interpolation_filters(length, spacing, carrier)
    return PrachDerivedConfig(
        preamble_format=fmt,
        sfn_x=sfn_x,
        sfn_y=sfn_y,
        subframe_numbers=subframes,
        starting_symbol=starting_symbol,
        slots_per_subframe=slots,
        time_occasions=time_occasions,
        occasion_duration=duration,
        delta_f_ra_hz=spacing,
        l_ra=length,
        n_u_tc=n_u,
        n_cp_ra_tc=n_cp,
        n_rep=repetitions,
        n_cs=n_cs,
        frequency_occasion=freq_occasion,
        time_occasion=time_occasion,
        selected_slot=selected_slot,
        start_ra_symbol=start_ra_symbol,
        n_rb_ra=n_rb_ra,
        k_bar=k_bar,
        k=carrier.subcarrier_spacing_hz / spacing,
        k1=k1,
        interpolation_rates=rates,
        interpolation_coefficients=coefficients,
    )


__all__ = [
    "PrachDerivedConfig",
    "PrachTables",
    "derive_prach_config",
    "load_prach_tables",
    "read_configuration",
    "read_preamble_format",
]
