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

"""Complete structural translation of ``config/initChan.m``."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np

from aerial_lls.channel.cdl_generator import genCDL2
from aerial_lls.channel.tdl_generator import genTDL
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.configuration.initSionnaChan import initSionnaChan

_NAMED_TDL = {
    "TDLA30-5-Low": ("TDLA30", "TDL-A", 30e-9, 5, "Low"),
    "TDLA30-10-Low": ("TDLA30", "TDL-A", 30e-9, 10, "Low"),
    "TDLB100-400-Low": ("TDLB100", "TDL-B", 100e-9, 400, "Low"),
    "TDLC300-100-Low": ("TDLC300", "TDL-C", 300e-9, 100, "Low"),
    "TDLA30-10-UplinkMedium": ("TDLA30", "TDL-A", 30e-9, 10, "UplinkMedium"),
    "TDLB100-400-UplinkMedium": ("TDLB100", "TDL-B", 100e-9, 400, "UplinkMedium"),
    "TDLC300-100-UplinkMedium": ("TDLC300", "TDL-C", 300e-9, 100, "UplinkMedium"),
}


def _initialize_named_tdl_channel(SysPar, Chan):
    """Initialize a named TDL profile through its configured model source."""
    if Chan.model_source == "MATLAB5Gtoolbox":
        Chan.tdl = _toolbox_tdl_config(Chan, *_NAMED_TDL[Chan.type])
    elif Chan.model_source == "custom":
        Chan = genTDL(Chan, SysPar)
    else:
        raise ValueError("Undefined channel model given the model_source!")
    return Chan


def _initialize_tdl_channel(SysPar, Chan):
    """Initialize a generic TDL profile through its configured model source."""
    if Chan.model_source == "MATLAB5Gtoolbox":
        Chan.tdl = _toolbox_tdl_config(
            Chan=Chan,
            simplified_profile=Chan.DelayProfile,
            full_profile=Chan.DelayProfile,
            delay_spread=Chan.DelaySpread,
            doppler=Chan.MaximumDopplerShift,
            correlation=Chan.MIMOCorrelation,
        )
    elif Chan.model_source == "sionna":
        Chan = initSionnaChan(SysPar, Chan)
    elif Chan.model_source == "custom":
        Chan = genTDL(Chan, SysPar)
    else:
        raise ValueError("Not defined!")
    return Chan


def _initialize_cdl_channel(SysPar, DLUL, Chan):
    """Initialize a CDL profile through its configured model source."""
    if Chan.model_source == "MATLAB5Gtoolbox":
        profile_fields = _toolbox_cdl_profile_fields(Chan)
        sample_density = _toolbox_cdl_sample_density(Chan, SysPar)
        if math.prod(Chan.gNB_AntArraySize) != SysPar.carrier.Nant_gNB:
            raise AssertionError("gNB antenna array size mismatch")
        if math.prod(Chan.UE_AntArraySize) != SysPar.carrier.Nant_UE:
            raise AssertionError("UE antenna array size mismatch")
        Chan.cdl = struct(
            backend="MATLAB5Gtoolbox-oracle",
            **profile_fields,
            CarrierFrequency=SysPar.carrier.carrierFreq * 1000000000.0,
            MaximumDopplerShift=Chan.MaximumDopplerShift,
            SampleRate=Chan.f_samp,
            SampleDensity=sample_density,
            TransmitAntennaArray=struct(
                PolarizationAngles=Chan.gNB_AntPolarizationAngles,
                Size=[*Chan.gNB_AntArraySize, 1, 1],
                Element=Chan.gNB_AntPattern,
                ElementSpacing=[Chan.gNB_AntSpacing, 1.0, 1.0],
                PolarizationModel="Model-2",
            ),
            ReceiveAntennaArray=struct(
                PolarizationAngles=Chan.UE_AntPolarizationAngles,
                Size=[*Chan.UE_AntArraySize, 1, 1],
                Element=Chan.UE_AntPattern,
                ElementSpacing=[Chan.UE_AntSpacing, 1.0, 1.0],
                PolarizationModel="Model-2",
            ),
            swapped=DLUL == "UL",
            NormalizePathGains=True,
            NormalizeChannelOutputs=False,
            RandomStream="Global Stream",
        )
    elif Chan.model_source == "sionna":
        Chan = initSionnaChan(SysPar, Chan)
    elif Chan.model_source == "custom":
        Chan = genCDL2(Chan, SysPar)
    else:
        raise ValueError(
            "To use CDL channel model, set model_source to MATLAB5Gtoolbox, sionna, or custom."
        )
    return Chan


def _toolbox_cdl_profile_fields(Chan):
    """Validate explicit CDL realizations and assemble the toolbox profile fields."""
    has_initial_phases = hasattr(Chan, "CDL2_InitialPhases")
    has_ray_coupling = hasattr(Chan, "CDL2_RayCoupling")
    if has_initial_phases != has_ray_coupling:
        raise ValueError(
            "CDL2_InitialPhases and CDL2_RayCoupling must be provided together."
        )
    if has_initial_phases:
        if (
            Chan.DelayProfile != "CDL_customized"
            or not hasattr(Chan, "CDL_DPA")
            or (not hasattr(Chan, "CDL_PCP"))
        ):
            raise ValueError(
                "An explicit CDL realization requires DelayProfile='CDL_customized', CDL_DPA, and CDL_PCP."
            )
        dpa = np.asarray(Chan.CDL_DPA, dtype=np.float64)
        pcp = np.asarray(Chan.CDL_PCP, dtype=np.float64).reshape(-1)
        if int(getattr(Chan, "CDL_LOSPathIndex", 0)) > 0:
            raise ValueError(
                "Custom CDL LOS fixtures are not mapped to nrCDLChannel in this branch."
            )
        profile_fields = dict(
            DelayProfile="Custom",
            PathDelays=dpa[:, 0] * Chan.DelaySpread,
            AveragePathGains=dpa[:, 1],
            AnglesAoA=dpa[:, 2],
            AnglesAoD=dpa[:, 3],
            AnglesZoA=dpa[:, 4],
            AnglesZoD=dpa[:, 5],
            AngleSpreads=np.asarray([pcp[1], pcp[0], pcp[3], pcp[2]]),
            XPR=pcp[4],
            RayCoupling=np.asarray(Chan.CDL2_RayCoupling),
            InitialPhases=np.asarray(Chan.CDL2_InitialPhases),
            HasLOSCluster=False,
            NumStrongestClusters=0,
        )
    else:
        profile_fields = dict(
            DelayProfile=Chan.DelayProfile, DelaySpread=Chan.DelaySpread
        )
    return profile_fields


def _toolbox_cdl_sample_density(Chan, SysPar):
    """Resolve the existing per-sample or per-symbol toolbox sample density."""
    if Chan.CDL_updateRateType == "perSample":
        sample_density = math.inf
    elif Chan.CDL_updateRateType == "perSymbol":
        sample_density = math.inf
        if Chan.MaximumDopplerShift != 0:
            sample_density = (
                100
                * SysPar.carrier.N_slot_frame_mu
                * (SysPar.carrier.N_symb_slot - 1)
                / 2
                / Chan.MaximumDopplerShift
            )
    else:
        sample_density = None
    return sample_density


def initChan(SysPar, idxUE: int, DLUL: str, isInterferenceChan: int = 0):
    if DLUL is None:
        raise ValueError("Not enough arguments!")
    channels = SysPar.Interf_Chan if isInterferenceChan else SysPar.Chan
    Chan = deepcopy(channels[0] if len(channels) <= idxUE else channels[idxUE])
    Chan.T_samp = SysPar.carrier.T_samp
    Chan.f_samp = SysPar.carrier.f_samp
    if DLUL == "UL":
        Chan.link_direction = "Uplink"
        Chan.Nin = int(SysPar.SimCtrl.UE[idxUE].Nant)
        Chan.Nout = int(SysPar.SimCtrl.gNB.Nant)
    else:
        Chan.link_direction = "Downlink"
        Chan.Nin = int(SysPar.SimCtrl.gNB.Nant)
        Chan.Nout = int(SysPar.SimCtrl.UE[idxUE].Nant)

    if Chan.type == "P2P":
        Chan.chanMatrix = np.zeros((Chan.Nin, Chan.Nout), dtype=complex)
        dimension = min(Chan.Nin, Chan.Nout)
        Chan.chanMatrix[:dimension, :dimension] = np.eye(dimension)
    elif Chan.type == "AWGN":
        random_values = _matlab_rng_rand(SysPar, Chan.Nin * Chan.Nout)
        if random_values is None:
            random_values = np.random.rand(Chan.Nin * Chan.Nout)
        Chan.chanMatrix = np.exp(
            2j
            * np.pi
            * np.asarray(random_values).reshape((Chan.Nin, Chan.Nout), order="F")
        )
    elif Chan.type in _NAMED_TDL:
        Chan = _initialize_named_tdl_channel(SysPar, Chan)
    elif Chan.type == "TDL":
        Chan = _initialize_tdl_channel(SysPar, Chan)
    elif Chan.type == "CDL":
        Chan = _initialize_cdl_channel(SysPar, DLUL, Chan)
    elif Chan.type in ("UMi", "UMa", "RMa"):
        if Chan.model_source != "sionna":
            raise ValueError("To use UMi/UMa/RMa, set model_source to sionna.")
        Chan = initSionnaChan(SysPar, Chan)
    else:
        raise ValueError("Channel type is not supported ...")
    return Chan


def findTwoIntegerFactorsCloseToSquareRoot(x: int):
    first = math.floor(math.sqrt(x))
    while first > 0:
        if x % first == 0:
            return first, x // first
        first -= 1
    raise ValueError("x must be positive")


def _toolbox_tdl_config(
    Chan, simplified_profile, full_profile, delay_spread, doppler, correlation
):
    simplified = bool(Chan.simplifiedDelayProfile)
    return struct(
        backend="MATLAB5Gtoolbox-oracle",
        DelayProfile=simplified_profile if simplified else full_profile,
        DelaySpread=None if simplified else delay_spread,
        MaximumDopplerShift=doppler,
        MIMOCorrelation=correlation,
        Polarization="Co-Polar",
        TransmissionDirection=Chan.link_direction,
        NumTransmitAntennas=Chan.Nin,
        NumReceiveAntennas=Chan.Nout,
        SampleRate=Chan.f_samp,
        NormalizeChannelOutputs=False,
        RandomStream="Global Stream",
    )


def _matlab_rng_rand(SysPar, count):
    control = getattr(SysPar, "SimCtrl", None)
    stream = getattr(control, "matlabRngStream", None)
    return None if stream is None else stream.rand(count)
