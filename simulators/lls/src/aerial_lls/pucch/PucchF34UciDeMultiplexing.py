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

"""Line-by-line translation of ``PucchF34UciDeMultiplexing.m``."""

from __future__ import annotations

import numpy as np

from aerial_lls.pucch.PucchF34UciMultiplexing import _sequence_mask


def PucchF34UciDeMultiplexing(
    nSym, nSym_dmrs, pi2Bpsk, nSymUci, E_seq1, E_seq2, descrmLLRArr
):
    mask = _sequence_mask(
        nSym=nSym, nSym_dmrs=nSym_dmrs, pi2Bpsk=pi2Bpsk, nSymUci=nSymUci, E_seq1=E_seq1
    ).reshape(-1)
    values = np.asarray(descrmLLRArr).reshape(-1)
    return values[mask][: int(E_seq1)], values[~mask][: int(E_seq2)]


__all__ = ["PucchF34UciDeMultiplexing"]
