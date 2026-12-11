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

"""Exact candidate counts and the compact history's representable boundary."""

from __future__ import annotations

import pytest
import torch

from aerial_sls.shared._transmission_state import _encode_transmission_state


def test_candidate_encoding_preserves_full_int8_boundary() -> None:
    state = _encode_transmission_state(
        torch.tensor([0, 1, 2, 3, 63, 63]),
        torch.tensor([False, True, True, False, False, True]),
    )

    assert state.tolist() == [0, 3, 5, 6, 126, 127]
    assert state.dtype == torch.int8


def test_candidate_encoding_rejects_counts_that_would_wrap_to_unrecorded() -> None:
    with pytest.raises(ValueError, match="more than 63 retries"):
        _encode_transmission_state(torch.tensor([64]), torch.tensor([True]))
