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

"""CPU regressions for MATLAB-equivalent PUSCH state and reductions."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.pusch.performance import _rms_error
from aerial_lls.pusch.receiver import prepare_harq_decoder_llrs


def test_harq_accumulator_is_persisted_before_decoder_clipping() -> None:
    current = torch.tensor([9_000.0, -9_000.0, 100.0], dtype=torch.float64)
    previous = torch.tensor([4_000.0, -5_000.0, 20_000.0], dtype=torch.float32)

    accumulated, decoder_llrs = prepare_harq_decoder_llrs(current, previous)

    torch.testing.assert_close(
        accumulated,
        torch.tensor([13_000.0, -14_000.0, 20_100.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        decoder_llrs,
        torch.tensor([10_000.0, -10_000.0, 10_000.0], dtype=torch.float64),
    )
    assert accumulated.dtype == current.dtype
    assert decoder_llrs.dtype == current.dtype


def test_harq_accumulator_rejects_mismatched_state_shape() -> None:
    with pytest.raises(ValueError, match="HARQ LLR buffer shape"):
        prepare_harq_decoder_llrs(torch.zeros(3), torch.zeros(4))


def test_measurement_error_is_rms_over_all_observations() -> None:
    observations = torch.tensor([1.0, 5.0, 7.0], dtype=torch.float64)

    error = _rms_error(observations, 3.0)

    torch.testing.assert_close(
        error, torch.sqrt(torch.tensor(8.0, dtype=torch.float64))
    )
    assert error.item() != abs(observations[-1].item() - 3.0)


def test_measurement_error_supports_one_genie_target_per_observation() -> None:
    observations = torch.tensor([1.0, 5.0, 7.0], dtype=torch.float64)
    targets = torch.tensor([0.0, 4.0, 10.0], dtype=torch.float64)

    error = _rms_error(observations, targets)

    torch.testing.assert_close(
        error, torch.sqrt(torch.tensor(11.0 / 3.0, dtype=torch.float64))
    )
