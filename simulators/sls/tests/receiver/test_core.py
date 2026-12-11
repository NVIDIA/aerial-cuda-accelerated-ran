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

"""Smoke and self-consistency tests for shared numerics and MMSE reception.

These run fully offline without an external reference.
"""

from __future__ import annotations

import torch

from aerial_sls.receiver import mmse_irc
from aerial_sls.shared.math import interp1_linear

COMPLEX = torch.complex64
REAL = torch.float32


def test_interp1_matches_manual() -> None:
    xp = torch.tensor([0.0, 1.0, 2.0], dtype=REAL)
    fp = torch.tensor([0.0, 10.0, 30.0], dtype=REAL)
    x = torch.tensor([0.5, 1.5], dtype=REAL)
    out = interp1_linear(xp, fp, x)
    assert torch.allclose(out, torch.tensor([5.0, 20.0], dtype=REAL))


def test_mmse_irc_single_stream_awgn() -> None:
    """Single Rx, single stream, identity-scaled noise: SINR = |h|^2 / noise."""
    h = torch.tensor([[[2.0]]], dtype=COMPLEX)  # (P=1, rx=1, streams=1)
    r = torch.tensor([[[4.0]]], dtype=COMPLEX)  # noise power 4
    sinr = mmse_irc(h, r)
    # |h|^2 / n = 4 / 4 = 1
    assert torch.allclose(sinr, torch.tensor([[1.0]], dtype=REAL), atol=1e-12)


def test_mmse_irc_orthogonal_streams() -> None:
    """Orthogonal streams report |h|^2 / n in the input column order."""
    channel = torch.tensor([[3.0, 0.0], [0.0, 1.0]], dtype=COMPLEX)
    h = torch.stack((channel, channel.flip(-1)))
    r = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]], dtype=COMPLEX)
    sinr = mmse_irc(h, r)
    expected = torch.tensor([[9.0, 1.0], [1.0, 9.0]], dtype=REAL) / 2.0
    assert torch.allclose(sinr, expected, atol=1e-10)
