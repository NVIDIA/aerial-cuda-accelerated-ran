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

"""Self-contained PRACH sequence checks."""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from aerial_lls.prach import (
    derive_prach_config,
    generate_prach_grid,
    load_prach_tables,
    resolve_gentv_case,
)


def test_tc5001_ue_grid_uses_the_frozen_sequence_configuration(
    lls_tv_signatures: dict[str, Any],
) -> None:
    config = resolve_gentv_case(5001)
    occasion = config.occasions[0]
    derived = derive_prach_config(occasion, config.carrier)
    grid, root, shift, repetitions = generate_prach_grid(
        derived, occasion, load_prach_tables(), device="cpu"
    )

    assert grid.shape == (1668, 1)
    assert grid.dtype == torch.complex128
    assert root == 1
    assert shift == 20
    assert repetitions == 11
    expected = lls_tv_signatures["cases"]["5001"]["prach_ue"]["X_tf"]
    candidate = grid[:, 0].to(torch.complex64).numpy()
    assert list(candidate.shape) == expected["shape"]
    assert hashlib.sha256(candidate.tobytes()).hexdigest() == expected["sha256"]
