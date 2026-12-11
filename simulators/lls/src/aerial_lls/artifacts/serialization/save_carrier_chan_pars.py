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

"""Donor-compatible carrier/channel parameter materialization."""

from __future__ import annotations

import re

import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import hdf5_write_nv
from aerial_lls.interop.matlab.structure import struct


def saveCarrierChanPars(h5File, SimCtrl, carrier, prachInd=0):
    ue_antennas = SimCtrl.UE[0].Nant
    carrier_pars = struct(
        N_sc=np.uint16(carrier.N_sc),
        N_FFT=np.uint16(carrier.Nfft),
        N_bsAnt=np.uint16(SimCtrl.gNB.Nant),
        id_slot=np.uint16(carrier.idxSlot),
        id_subFrame=np.uint16(carrier.idxSubframe),
        mu=np.uint8(carrier.mu),
        cpType=np.uint8(carrier.CpType),
        f_c=np.float32(1 / carrier.T_c),
        f_samp=np.float32(carrier.f_samp),
        N_symbol_slot=np.uint16(carrier.N_symb_slot),
        kappa_bits=np.uint16(np.log2(carrier.k_const)),
        N_ueAnt=np.uint16(ue_antennas),
    )
    if prachInd:
        carrier_pars.N_u_mu = np.uint32(carrier.N_u_mu)
        carrier_pars.N_samp_slot = np.uint32(carrier.N_samp_slot)
        carrier_pars.k_const = np.uint16(carrier.k_const)

    channel = SimCtrl.channel_info.Chan_UL[0]
    channel_type = channel.type
    if channel_type == "CDL":
        channel_type += channel.DelayProfile[-1]
    profile_map = {f"TDL{x}": (index, 1) for index, x in enumerate("ABCDE")}
    profile_map.update({f"CDL{x}": (index, 2) for index, x in enumerate("ABCDE")})
    profile_map.update({"AWGN": (0, 0), "P2P": (0, 3)})
    matched = next(
        (value for key, value in profile_map.items() if key in channel_type), None
    )
    if matched is None:
        raise ValueError(f"Unsupported channel type {channel_type}")
    chan_pars = struct(delayProfile=np.uint8(matched[0]), chanType=np.uint8(matched[1]))
    if channel_type in ("AWGN", "P2P"):
        chan_pars.delaySpread = np.float32(0)
        chan_pars.maxDopplerShift = np.float32(0)
    elif "TDL" in channel_type:
        _, spread, doppler, correlation = deriveChanPar_TDL(channel_type)
        if correlation != "Low":
            raise AssertionError("GPU TDL channel supports only Low correlation")
        chan_pars.delaySpread = np.float32(spread)
        chan_pars.maxDopplerShift = np.float32(doppler)
    else:
        chan_pars.delaySpread = np.float32(channel.DelaySpread * 1e9)
        chan_pars.maxDopplerShift = np.float32(channel.MaximumDopplerShift)
    chan_pars.delay = np.float32(channel.delay)
    chan_pars.CFO = np.float32(channel.CFO)
    chan_pars.f_samp = np.float32(carrier.f_samp)
    chan_pars.numBsAnt = carrier_pars.N_bsAnt
    chan_pars.numUeAnt = carrier_pars.N_ueAnt
    chan_pars.fBatch = np.uint32(15e3)
    if chan_pars.chanType == 1:
        chan_pars.useSimplifiedPdp = np.uint8(channel.simplifiedDelayProfile)
        chan_pars.numPath = np.uint32(48)
    elif chan_pars.chanType == 2:
        chan_pars.numRay = np.uint32(20)
        chan_pars.ueAntSize = np.asarray(
            toCdlAntSize5(channel.UE_AntArraySize), dtype=np.uint16
        )
        chan_pars.ueAntSpacing = np.asarray(
            toCdlAntSpacing4(channel.UE_AntSpacing), dtype=np.float32
        )
        chan_pars.ueAntPolarAngles = np.asarray(
            channel.UE_AntPolarizationAngles, dtype=np.float32
        )
        chan_pars.ueAntPattern = findAntPatternMap(channel.UE_AntPattern)
        chan_pars.bsAntSize = np.asarray(
            toCdlAntSize5(channel.gNB_AntArraySize), dtype=np.uint16
        )
        chan_pars.bsAntSpacing = np.asarray(
            toCdlAntSpacing4(channel.gNB_AntSpacing), dtype=np.float32
        )
        chan_pars.bsAntPolarAngles = np.asarray(
            channel.gNB_AntPolarizationAngles, dtype=np.float32
        )
        chan_pars.bsAntPattern = findAntPatternMap(channel.gNB_AntPattern)
        chan_pars.vDirection = np.asarray([90, 0], dtype=np.float32)
    hdf5_write_nv(h5File, "carrier_pars", _structured(carrier_pars))
    hdf5_write_nv(h5File, "chan_pars", _structured(chan_pars))
    return carrier_pars, chan_pars


def findAntPatternMap(antPattern):
    if antPattern == "isotropic":
        return np.uint16(0)
    if antPattern == "38.901":
        return np.uint16(1)
    raise ValueError(f"Unsupported antenna pattern {antPattern}")


def deriveChanPar_TDL(chanType):
    match = re.fullmatch(r"TDL([A-E])(\d+)-(\d+)-(\w+)", chanType)
    if not match:
        raise ValueError("Invalid chanType format")
    return (
        f"TDL-{match.group(1)}",
        float(match.group(2)),
        float(match.group(3)),
        match.group(4),
    )


def toCdlAntSize5(value):
    values = np.asarray(value).reshape(-1).tolist()
    if len(values) == 5:
        return values
    if len(values) == 3:
        return [1, 1, *values]
    raise ValueError("Expected 3- or 5-element antenna size")


def toCdlAntSpacing4(value):
    values = np.asarray(value).reshape(-1).tolist()
    if len(values) == 4:
        return values
    if len(values) == 2:
        return [1.0, 1.0, values[1], values[0]]
    raise ValueError("Expected 2- or 4-element antenna spacing")


def _structured(value):
    fields, row = [], []
    for name, item in value.items():
        array = np.asarray(item)
        fields.append(
            (name, array.dtype, array.shape) if array.shape else (name, array.dtype)
        )
        row.append(array if array.shape else array.item())
    return np.asarray([tuple(row)], dtype=np.dtype(fields))
