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

"""Executable exact-mode representative gates for the DL shadow oracle."""

from __future__ import annotations

import pytest
import torch

from tools.downlink_shadow import (
    REPRESENTATIVE_DOWNLINK_SHADOW_CASES,
    execute_representative_downlink_shadow_case,
)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    REPRESENTATIVE_DOWNLINK_SHADOW_CASES,
    ids=lambda value: value.name,
)
def test_representative_exact_downlink_shadow_case(case) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    _accepted, snapshot = execute_representative_downlink_shadow_case(case)

    assert snapshot.case is case
    assert snapshot.passed
    assert snapshot.tensors
    assert snapshot.rng_final_offset >= 0
