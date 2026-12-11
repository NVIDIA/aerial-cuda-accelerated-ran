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

"""Reference LU solve used by standalone BFW TV authoring."""

from __future__ import annotations

import numpy as np


def lu_solve2(gram, channel):
    rows = gram.shape[0]
    a0 = np.concatenate((gram, np.eye(rows), channel), axis=1)
    a1 = a0.copy()
    for k in range(rows - 1):
        for i in range(k + 1, rows):
            a1[i, k] = -a1[i, k] / a1[k, k]
            for j in range(k + 1, a1.shape[1]):
                a1[i, j] = a1[i, j] + a1[i, k] * a1[k, j]
    upper = np.triu(a1[:, :rows])
    diagonal = np.diag(np.diag(upper))
    linv = a1[:, rows : 2 * rows]
    return upper, diagonal, linv, a0, a1


__all__ = ["lu_solve2"]
