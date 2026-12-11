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

"""Derive standalone SRS channel-estimation objects."""

import numpy as np

from .compute_srs_ChEst_filter import compute_srs_ChEst_filter


def derive_ChEst_objects(srsChEst):
    n_prb = int(srsChEst.nPrbPerThreadBlock)
    filters = np.zeros((n_prb // 2, n_prb * 3, 4), dtype=np.complex128)
    for comb_offset in range(4):
        filters[:, :, comb_offset] = compute_srs_ChEst_filter(comb_offset, srsChEst)
    return filters


__all__ = ["derive_ChEst_objects"]
