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

"""Line-by-line translation of ``ssb/build_pbch_dmrs.m``."""

from __future__ import annotations

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch
from aerial_lls.common.qpsk import qpsk_modulate


def build_pbch_dmrs(L_max, block_idx, n_hf, N_id, *, device=None):
    l_max = int(L_max)
    block_index = int(block_idx)
    if l_max == 4:
        i_ssb = block_index % 4 + 4 * int(n_hf)
    else:
        i_ssb = block_index % 8
    cell_id = int(N_id)
    c_init = 2**11 * (i_ssb + 1) * (cell_id // 4 + 1) + 2**6 * (i_ssb + 1) + cell_id % 4
    bits = (
        build_Gold_sequence_torch(c_init, 288, device=device)
        if device is not None
        else build_Gold_sequence(c_init, 288)
    )
    return qpsk_modulate(bits, 288)
