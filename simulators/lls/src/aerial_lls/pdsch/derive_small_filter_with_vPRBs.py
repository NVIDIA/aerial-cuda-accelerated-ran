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

"""Complete translation of ``pxsch/derive_small_filter_with_vPRBs.m``."""

import numpy as np

from aerial_lls.pdsch._filter_common import _delay_spread, _sinc_tbf


def derive_small_filter_with_vPRBs(nprb, nprb_valid, nprb_offset, N0, df):
    delay_spread = _delay_spread(None)
    channel_energy = 1
    dmrs_energy = 2
    nfc = int(nprb) * 12
    nfc_dmrs = int(nprb) * 6
    nfc_valid = int(nprb_valid) * 12

    f = df * np.arange(nfc_valid + 1, dtype=float)[:, None]
    f_dmrs = (
        df
        * (np.arange(0, nfc - 1, 2, dtype=float) + int(nprb_offset) * 12 + 1)[:, None]
    )
    f_occ = np.ones((nfc_dmrs, 1))
    f_occ[1::2] = -1

    f1, f2 = np.meshgrid(f_dmrs[:, 0], f_dmrs[:, 0])
    ryy = _sinc_tbf(delay_spread * (f1 - f2))
    ryy = (f_occ @ f_occ.T + np.ones((nfc_dmrs, nfc_dmrs))) * ryy
    ryy = dmrs_energy * channel_energy * ryy + N0 * np.eye(nfc_dmrs)

    f1, f2 = np.meshgrid(f_dmrs[:, 0], f[:, 0])
    rxy = np.sqrt(dmrs_energy) * channel_energy * _sinc_tbf(delay_spread * (f1 - f2))
    return rxy @ np.linalg.pinv(ryy)
