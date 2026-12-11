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

"""Complete translation of ``config/initSionnaChan.m``."""

from __future__ import annotations

import importlib
import math


def initSionnaChan(SysPar, Chan, sionna_module=None):
    sionna = sionna_module or _import_sionna()
    tr38901 = sionna.channel.tr38901
    carrier_frequency = SysPar.carrier.carrierFreq * 1e9
    maximum_speed = Chan.MaximumDopplerShift / carrier_frequency * 3e8

    if Chan.type == "TDL":
        channel_model = tr38901.TDL(
            model=Chan.DelayProfile,
            delay_spread=Chan.DelaySpread,
            carrier_frequency=carrier_frequency,
            min_speed=0,
            max_speed=maximum_speed,
            num_rx_ant=int(Chan.Nout),
            num_tx_ant=int(Chan.Nin),
        )
    elif Chan.type in ("CDL", "UMi", "UMa", "RMa"):
        ue_panel = _panel_array(
            tr38901=tr38901,
            channel=Chan,
            prefix="UE",
            carrier_frequency=carrier_frequency,
        )
        gnb_panel = _panel_array(
            tr38901=tr38901,
            channel=Chan,
            prefix="gNB",
            carrier_frequency=carrier_frequency,
        )
        direction = Chan.link_direction.lower()
        if Chan.type == "CDL":
            channel_model = tr38901.CDL(
                model=Chan.DelayProfile,
                delay_spread=Chan.DelaySpread,
                carrier_frequency=carrier_frequency,
                ut_array=ue_panel,
                bs_array=gnb_panel,
                direction=direction,
                min_speed=0.0,
                max_speed=maximum_speed,
            )
        else:
            model_class = getattr(tr38901, Chan.type)
            arguments = dict(
                carrier_frequency=carrier_frequency,
                ut_array=ue_panel,
                bs_array=gnb_panel,
                direction=direction,
                enable_pathloss=False,
                enable_shadow_fading=True,
            )
            if Chan.type in ("UMi", "UMa"):
                arguments["o2i_model"] = "low"
            channel_model = model_class(**arguments)
            topology = sionna.channel.gen_single_sector_topology(
                batch_size=1,
                num_ut=1,
                scenario=Chan.type.lower(),
                min_bs_ut_dist=None,
                isd=None,
                bs_height=None,
                min_ut_height=None,
                max_ut_height=None,
                min_ut_velocity=0.0,
                max_ut_velocity=maximum_speed,
            )
            channel_model.set_topology(*topology[:6])
    else:
        raise ValueError("The channel type is not defined or integrated from Sionna!")

    resource_grid = sionna.ofdm.ResourceGrid(
        num_ofdm_symbols=int(SysPar.carrier.N_symb_slot),
        fft_size=int(SysPar.carrier.N_grid_size_mu * 12),
        subcarrier_spacing=int(2**SysPar.carrier.mu * 15000),
        num_tx=1,
        num_streams_per_tx=int(Chan.Nin),
        dc_null=False,
    )
    Chan.sionna_chan = sionna.channel.OFDMChannel(
        channel_model=channel_model,
        resource_grid=resource_grid,
        normalize_channel=False,
        add_awgn=False,
        return_channel=True,
    )
    return Chan


def findTwoIntegerFactorsCloseToSquareRoot(x: int) -> tuple[int, int]:
    x = int(x)
    first = math.floor(math.sqrt(x))
    while first > 0:
        if x % first == 0:
            return first, x // first
        first -= 1
    raise ValueError("x must be positive")


def _panel_array(tr38901, channel, prefix: str, carrier_frequency: float):
    angles = list(getattr(channel, f"{prefix}_AntPolarizationAngles"))
    polarization = ("single", "dual")[len(angles) - 1]
    angle_types = {
        (0,): "V",
        (90,): "H",
        (0, 90): "VH",
        (45, -45): "cross",
    }
    angle_key = tuple(angles)
    if angle_key not in angle_types:
        raise ValueError(
            f"Undefined {prefix} polarization angles for Sionna channel model!"
        )
    rows, columns = getattr(channel, f"{prefix}_AntArraySize")
    pattern = getattr(channel, f"{prefix}_AntPattern").replace("isotropic", "omni")
    return tr38901.PanelArray(
        num_rows_per_panel=int(rows),
        num_cols_per_panel=int(columns),
        polarization=polarization,
        polarization_type=angle_types[angle_key],
        antenna_pattern=pattern,
        carrier_frequency=carrier_frequency,
        num_rows=1,
        num_cols=1,
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
    )


def _import_sionna():
    try:
        return importlib.import_module("sionna")
    except ModuleNotFoundError as exc:
        raise RuntimeError("Sionna is required for model_source='sionna'") from exc
