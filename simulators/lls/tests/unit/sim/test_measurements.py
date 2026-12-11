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

"""Tests for shared reported-measurement reductions."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.sim.measurements import last_dmrs_measurement_db, mean_reported_db


def test_last_dmrs_measurement_flattens_and_selects_final_value() -> None:
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    assert last_dmrs_measurement_db(values).item() == 4.0


def test_last_dmrs_measurement_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        last_dmrs_measurement_db(())


def test_reported_measurements_are_averaged_directly_in_db() -> None:
    assert mean_reported_db((20.0, 40.0)).item() == pytest.approx(30.0)


def test_reported_measurement_mean_preserves_tensor_device_and_dtype() -> None:
    values = torch.tensor([20.0, 40.0], dtype=torch.float32)

    result = mean_reported_db(values)

    assert result.device == values.device
    assert result.dtype == values.dtype
