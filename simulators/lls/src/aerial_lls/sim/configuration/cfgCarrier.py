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

"""Line-by-line translation seed for ``nr_matlab/config/cfgCarrier.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgCarrier() -> struct:
    """Create carrier defaults used by translated TV slices."""

    carrier = struct()
    carrier.carrierFreq = 3.5
    carrier.duplex = 1
    carrier.CpType = 0
    carrier.mu = 1
    carrier.N_grid_start_mu = 0
    carrier.N_grid_size_mu = 273
    carrier.N_ID_CELL = 41
    carrier.Nant_gNB = 4
    carrier.Nant_gNB_srs = 4
    carrier.N_FhPort_DL = 4
    carrier.N_FhPort_UL = 4
    carrier.Nant_UE = 4
    carrier.freqShift7p5KHz = 0
    carrier.SFN_start = 0
    carrier.dmrsTypeAPos = 2
    carrier.TddPeriod = 2.5
    dlSlot = [0] * 14
    specialSlot = [0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 1, 1, 1, 1]
    ulSlot = [1] * 14
    carrier.SlotConfig = dlSlot + dlSlot + specialSlot + ulSlot + ulSlot
    carrier.numRxPort = 4
    carrier.numTxPort = 4
    carrier.N_sc = 273 * 12
    carrier.Nfft = 4096
    carrier.delta_f = 15e3 * 2**carrier.mu
    carrier.f_samp = carrier.delta_f * carrier.Nfft
    carrier.T_samp = 1 / carrier.f_samp
    carrier.N_symb_slot = 14
    carrier.N_slot_frame_mu = 20
    carrier.idxSlotInFrame = 0
    carrier.idxSlot = 0
    carrier.idxSubframe = 0
    carrier.idxFrame = 0
    return carrier
