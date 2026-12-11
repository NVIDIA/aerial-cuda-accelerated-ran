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

"""Complete translation of ``config/updateCarrier.m``."""

from __future__ import annotations

import math

from aerial_lls.prach.readFrameStructureTable import readFrameStructureTable


def updateCarrier(carrier, SimCtrl=None):
    # MATLAB stores integer-valued configuration fields as doubles and accepts
    # them directly in dimensions and indices.  Captured R2024a DLMIX states
    # therefore deserialize as floats; normalize only fields whose contract is
    # integral before Python/NumPy consumes them.
    for name in (
        "N_grid_start_mu",
        "N_grid_size_mu",
        "CpType",
        "mu",
        "numTxAnt",
        "numRxAnt",
        "Nant_gNB",
        "Nant_gNB_srs",
        "numTxPort",
        "numRxPort",
        "N_FhPort_DL",
        "N_FhPort_UL",
        "N_ID_CELL",
        "SFN_start",
        "dmrsTypeAPos",
    ):
        if name in carrier:
            carrier[name] = int(carrier[name])
    carrier.T_c = 1 / (480e3 * 4096)
    carrier.T_s = 1 / (15e3 * 2048)
    carrier.k_const = 64
    carrier.N_sc_RB = 12
    carrier.N_subframe = 10
    carrier.T_subframe = 1e-3

    mu = int(carrier.mu)
    start_mu = carrier.N_grid_start_mu
    n_sc_rb = carrier.N_sc_RB
    n_rb = carrier.N_grid_size_mu
    cp_type = carrier.CpType

    n_symb_slot, n_slot_frame_mu, n_slot_subframe_mu = readFrameStructureTable(
        mu, cp_type
    )
    delta_f = 15e3 * 2**mu
    n_sc = n_sc_rb * n_rb
    nfft = 2 ** math.ceil(math.log2(n_sc))
    f_samp = delta_f * nfft
    t_samp = 1 / f_samp
    t_slot = carrier.T_subframe / n_slot_subframe_mu

    carrier.N_symb_slot = n_symb_slot
    carrier.N_slot_frame_mu = n_slot_frame_mu
    carrier.N_slot_subframe_mu = n_slot_subframe_mu
    carrier.N_symb_subframe_mu = n_symb_slot * n_slot_subframe_mu
    carrier.N_u_mu = 2048 * carrier.k_const * 2 ** (-mu)
    carrier.delta_f = delta_f
    carrier.N_sc = n_sc
    carrier.Nfft = nfft
    carrier.f_samp = f_samp
    carrier.T_samp = t_samp
    carrier.N_samp_slot = int(round(t_slot * f_samp))
    carrier.N_samp_subframe = int(round(carrier.T_subframe * f_samp))
    carrier.FR = 1 if carrier.carrierFreq <= 6 else 2
    carrier.BW = math.ceil((n_rb * delta_f * n_sc_rb) / 1e6 / 5) * 5

    carrier.mu0 = mu
    carrier.N_grid_size_mu0 = n_rb
    carrier.N_grid_start_mu0 = start_mu
    carrier.N_BWP_start = start_mu
    carrier.N_BWP_size = n_rb
    carrier.k0_mu = (start_mu + n_rb / 2) * n_sc_rb - (
        carrier.N_grid_start_mu0 + carrier.N_grid_size_mu0 / 2
    ) * n_sc_rb * 2 ** (carrier.mu0 - mu)

    if "Nant_gNB" in carrier and SimCtrl is not None and SimCtrl.enable_dynamic_BF == 0:
        carrier.N_FhPort_DL = carrier.Nant_gNB
        carrier.N_FhPort_UL = carrier.Nant_gNB
    return carrier
