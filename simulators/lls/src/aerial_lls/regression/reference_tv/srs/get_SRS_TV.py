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

"""Author a standalone SRS compatibility TV."""

import math

import numpy as np

from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.twister import MatlabTwister

from .apply_channel import apply_channel
from .assign_pdu import assign_pdu
from .compute_ChEst_snr import compute_ChEst_snr
from .derive_ChEst_objects import derive_ChEst_objects
from .generate_rnd_channel_srs import generate_rnd_channel_srs
from .genSrsChEstTv import genSrsChEstTv
from .set_cuphy_srs_paramaters import set_cuphy_srs_paramaters
from .srs_ChEst_main import srs_ChEst_main
from .srs_tx_main import srs_tx_main


def get_SRS_TV(L_gNB, nPrb):
    if int(nPrb) % 4:
        raise ValueError("number of prbs must be multiple of 4")
    stream = MatlabTwister(0)
    fp16 = 1
    gnb = struct(Nf=12 * int(nPrb), Nt=14, L=int(L_gNB), df=30e3)
    sim = struct(N0=1e-2, channelModel="randomDelay", delaySpread=0.5e-6, nTaps=30)
    srs = struct(nRes=8, nSym=2, symIdx=[12, 13], pdu_cell=assign_pdu())
    chest = struct(delaySpread=1.2e-6, N0=1e-2, df=gnb.df, nPrbPerThreadBlock=4)
    if 272 % int(chest.nPrbPerThreadBlock):
        raise ValueError("nPrbPerThreadBlock must divide 272")
    filters = derive_ChEst_objects(chest)
    channel = generate_rnd_channel_srs(gnb=gnb, srs=srs, sim=sim, stream=stream)
    transmit = srs_tx_main(gnb, srs)
    received = apply_channel(
        channel=channel, signal=transmit, gnb=gnb, srs=srs, sim=sim, stream=stream
    )
    params = set_cuphy_srs_paramaters(gnb, srs, chest)

    slot_shape = (int(gnb.Nf), 14, int(gnb.L))
    count = math.prod(slot_shape)
    slot = math.sqrt(float(sim.N0) / 2) * (
        np.asarray(stream.randn(count)).reshape(slot_shape, order="F")
        + 1j * np.asarray(stream.randn(count)).reshape(slot_shape, order="F")
    )
    slot_symbols = np.asarray(srs.symIdx, dtype=int) - 1
    slot[:, slot_symbols, :] = received
    if fp16:
        slot = fp16nv(np.real(slot).astype(np.float64), 2) + 1j * fp16nv(
            np.imag(slot).astype(np.float64), 2
        )
        received = slot[:, slot_symbols, :]
    estimate, debug = srs_ChEst_main(received, filters, params)
    compute_ChEst_snr(channel, estimate)
    return genSrsChEstTv(
        srsPrms=params,
        freqInterpCoef=filters,
        dataRx=slot,
        HEst=estimate,
        dbg=debug,
        fp16=fp16,
    )


__all__ = ["get_SRS_TV"]
