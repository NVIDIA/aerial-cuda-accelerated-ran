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

"""Compose the supported mx2c kernel emulations."""

from __future__ import annotations

from typing import Any

import torch

from . import mxkn_g1, mxkn_g2, mxkn_g4b, mxkn_k2f8, mxkn_k78b


def run_chain(X0: torch.Tensor, P: dict[str, torch.Tensor], B: int, H: int, packed: dict[str, Any]) -> torch.Tensor:
    g1 = mxkn_g1.run(X0, P, B, H)
    S0 = g1['S0']
    S1 = mxkn_k2f8.run(S0, P, B, H)['S1']
    PS1 = mxkn_g2.run(S1, P, B, H)['PS1']
    PS2 = mxkn_k78b.run(PS1, S1, P, B, H)['PS2']
    return mxkn_g4b.run(PS2, S0, g1['E'], g1['D'], packed, B, H)['Y']
