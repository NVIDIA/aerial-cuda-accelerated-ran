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

"""Complete translation of ``prach/findPreambleTfLoc.m``."""

from __future__ import annotations

import importlib
from pathlib import Path as Path
from typing import Any as _Any

import numpy as np


def _derive_legacy_prach_occasion_indices(
    prach_config: _Any,
    slots_per_subframe: _Any,
    time_occasions: _Any,
    ra_spacing: _Any,
    starting_symbol: _Any,
    occasion_duration: _Any,
    ra_length: _Any,
) -> tuple[_Any, _Any, _Any, bool]:
    """Derive the legacy frequency occasion, PRACH slot and symbol timing."""
    if ra_spacing in (1250, 5000, 15000, 60000):
        prach_slot_indices = [0]
    elif ra_spacing in (30000, 120000):
        prach_slot_indices = [1] if slots_per_subframe == 1 else [0, 1]
    else:
        raise ValueError("delta_f_RA is not supported ...")
    frequency_occasion = prach_config.ssbIdx % prach_config.msg1_FDM
    time_occasion = (
        (prach_config.ssbIdx - frequency_occasion)
        // prach_config.msg1_FDM
        % time_occasions
    )
    if len(prach_slot_indices) == 1:
        selected_slot_index = prach_slot_indices[0]
    else:
        selected_slot_index = (
            (
                (prach_config.ssbIdx - frequency_occasion) // prach_config.msg1_FDM
                - time_occasion
            )
            // time_occasions
            % max(prach_slot_indices)
        )
    start_ra_symbol = (
        starting_symbol + time_occasion * occasion_duration
        if ra_length == 139
        else starting_symbol
    ) + selected_slot_index * 14
    last_occasion = time_occasion == time_occasions - 1
    return (frequency_occasion, selected_slot_index, start_ra_symbol, last_occasion)


def _configure_legacy_prach_resampling_filters(
    prach_config: _Any, ra_length: _Any, ra_spacing: _Any, carrier_config: _Any
) -> None:
    """Configure the mutable legacy PRACH interpolation filters for long preambles."""
    if ra_length == 839:
        (factor_two_filter, factor_three_filter) = _load_prach_firs()
        if ra_spacing == 1250 and carrier_config.delta_f == 15000.0:
            resampling_rates = [3, 2, 2]
            resampling_coefficients = [
                factor_three_filter,
                factor_two_filter,
                factor_two_filter,
            ]
        elif ra_spacing == 1250 and carrier_config.delta_f == 30000.0:
            resampling_rates = [3, 2, 2, 2]
            resampling_coefficients = [
                factor_three_filter,
                factor_two_filter,
                factor_two_filter,
                factor_two_filter,
            ]
        else:
            raise ValueError("delta_f and delta_f_RA combination is not supported ...")
        prach_config.NfirStage = len(resampling_rates)
        prach_config.fir = [
            {"coef": filter_coefficients}
            for filter_coefficients in resampling_coefficients
        ]
        prach_config.sampRate = resampling_rates


def findPreambleTfLoc(prach, carrier, table):
    read_config = _required("aerial_lls.prach.readPrachCfgTable", "readPrachCfgTable")
    read_format = _required(
        "aerial_lls.prach.readPreambleFormatTable", "readPreambleFormatTable"
    )
    (
        preamble_format,
        sfn_x,
        sfn_y,
        subframe_number,
        starting_symbol,
        slots_per_subframe,
        time_occasions,
        occasion_duration,
    ) = read_config(prach.configurationIndex, carrier.FR, carrier.duplex, table)
    # The imported 38.211 rows leave the short-preamble-only timing columns
    # empty for long formats.  MATLAB treats the long-format occasion as one
    # slot/one time occasion at symbol zero.
    if slots_per_subframe == []:
        slots_per_subframe = 1
    if time_occasions == []:
        time_occasions = 1
    if occasion_duration == []:
        occasion_duration = 1
    if int(occasion_duration) == 0 and str(preamble_format) in ("0", "1", "2", "3"):
        occasion_duration = {"0": 1, "1": 2, "2": 4, "3": 4}[str(preamble_format)]
    if preamble_format in ("0", "1", "2"):
        ra_spacing, ra_length = 1250, 839
    elif preamble_format == "3":
        ra_spacing, ra_length = 5000, 839
    else:
        ra_spacing, ra_length = 15000 * 2**carrier.mu, 139
    if preamble_format == "0":
        repetitions = 1
    elif preamble_format == "B4":
        repetitions = 12
    elif preamble_format == "1":
        repetitions = 2
    else:
        raise ValueError("preambleFormat is not supported ...")

    n_cs = _n_cs(
        table=table,
        spacing=ra_spacing,
        zero_zone=prach.zeroCorrelationZone,
        restricted_set=prach.restrictedSet,
    )
    frequency_occasion, selected_slot, start_ra_symbol, last_occasion = (
        _derive_legacy_prach_occasion_indices(
            prach_config=prach,
            slots_per_subframe=slots_per_subframe,
            time_occasions=time_occasions,
            ra_spacing=ra_spacing,
            starting_symbol=starting_symbol,
            occasion_duration=occasion_duration,
            ra_length=ra_length,
        )
    )
    ra_length, ra_spacing, n_u, n_cp_ra = read_format(
        preamble_format, carrier.mu, last_occasion
    )
    n_rb_ra, k_bar = _find_kbar(
        table=table.kBar_table,
        ra_length=ra_length,
        ra_spacing=ra_spacing,
        carrier_spacing=carrier.delta_f,
    )
    k1 = (
        carrier.k0_mu
        + (carrier.N_BWP_start - carrier.N_grid_start_mu) * carrier.N_sc_RB
        + prach.n_RA_start * carrier.N_sc_RB
        + frequency_occasion * n_rb_ra * carrier.N_sc_RB
        - carrier.N_grid_size_mu * carrier.N_sc_RB / 2
    )
    prach.SFN_x = sfn_x
    prach.SFN_y = sfn_y
    prach.subframeNum = subframe_number
    prach.startingSym = starting_symbol
    prach.N_slot_subframe = slots_per_subframe
    prach.N_t_RA_slot = time_occasions
    prach.N_dur_RA = occasion_duration
    prach.preambleFormat = preamble_format
    prach.delta_f_RA = ra_spacing
    prach.n_RA = frequency_occasion
    # MATLAB computes the local startRaSym above, but stores startingSym.
    prach.startRaSym = starting_symbol
    prach.n_slot_RA_sel = selected_slot
    prach.N_u = n_u
    prach.N_CP_RA = n_cp_ra
    prach.kBar = k_bar
    prach.K = carrier.delta_f / ra_spacing
    prach.k1 = k1
    prach.L_RA = ra_length
    prach.N_rep = repetitions
    prach.N_CS = n_cs
    _configure_legacy_prach_resampling_filters(
        prach_config=prach,
        ra_length=ra_length,
        ra_spacing=ra_spacing,
        carrier_config=carrier,
    )
    return prach


def _n_cs(table, spacing, zero_zone, restricted_set):
    if spacing in (1250, 5000):
        if restricted_set not in (0, 1, 2):
            raise ValueError("restrictedSet is not supported ...")
        values = table.table_NCS_1p25k if spacing == 1250 else table.table_NCS_5k
        return np.asarray(values)[int(zero_zone), int(restricted_set)]
    return np.asarray(table.table_NCS_15kplus)[int(zero_zone)]


def _find_kbar(table, ra_length, ra_spacing, carrier_spacing):
    for row in np.asarray(table):
        if (
            row[0] == ra_length
            and row[1] * 1000 == ra_spacing
            and row[2] * 1000 == carrier_spacing
        ):
            return row[3], row[4]
    raise ValueError("kBar table error ...")


def _load_prach_firs():
    # Exact values from the versioned MATLAB v5 assets.  Keeping the nine- and
    # eight-tap filters inline avoids adding scipy solely to decode 451 bytes.
    x2 = np.asarray(
        [
            -0.0010011635433759,
            -0.0506246573359155,
            0.00200232708675198,
            0.295062125997631,
            0.497497757773131,
            0.295062125997631,
            0.00200232708675198,
            -0.0506246573359155,
            -0.0010011635433759,
        ]
    )
    x3 = np.asarray(
        [
            -0.0107246218513781,
            0.0386624139271393,
            0.172934648379258,
            0.306112468626566,
            0.306112468626566,
            0.172934648379258,
            0.0386624139271393,
            -0.0107246218513781,
        ]
    )
    return x2, x3


def _required(module_name, symbol):
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Required conversion dependency {module_name}.{symbol} is missing"
        ) from exc
    return getattr(module, symbol)
