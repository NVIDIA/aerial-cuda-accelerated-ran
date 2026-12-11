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

"""Shared PxSCH DMRS frequency-scrambling sequence construction."""

from __future__ import annotations

from typing import Any


def build_freq_scrambling_sequence(c: Any, M: int):
    np = _import_numpy()
    c = np.asarray(c, dtype=np.uint8).reshape(-1)
    M = int(M)
    if c.size < 2 * M:
        raise ValueError("scrambling sequence is shorter than 2*M")
    pairs = c[: 2 * M].reshape(M, 2).astype(np.float64, copy=False)
    r = np.sqrt(0.5) * ((1.0 - 2.0 * pairs[:, 0]) + 1j * (1.0 - 2.0 * pairs[:, 1]))
    return r.reshape(-1, 1)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native DMRS frequency scrambling"
        ) from exc
    return np
