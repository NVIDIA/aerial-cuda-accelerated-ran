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

"""Checks for the independent PUSCH all-observation metric oracle."""

import math
from collections.abc import Callable
from types import SimpleNamespace

import torch


def test_measurement_checker_reduces_powers_in_result_precision(
    assert_matlab_pusch_measurements: Callable[..., None],
) -> None:
    # A float32 reduction drops the second observation's unit of power.
    receivers = [
        SimpleNamespace(
            cfo_hz=torch.tensor([0.0], dtype=torch.float64),
            timing_microseconds=torch.tensor([0.0], dtype=torch.float64),
            sinr_db=torch.tensor([0.0], dtype=torch.float64),
            post_eq_sinr_db=torch.tensor([value], dtype=torch.float32),
        )
        for value in (4096.0, 1.0)
    ]
    result = SimpleNamespace(
        slots=[SimpleNamespace(receiver=value) for value in receivers],
        cfo_error_hz=torch.tensor(0.0, dtype=torch.float64),
        timing_error_microseconds=torch.tensor(0.0, dtype=torch.float64),
        sinr_error_db=torch.tensor(0.0, dtype=torch.float64),
        post_eq_sinr_error_db=torch.tensor(math.sqrt(8388608.5), dtype=torch.float64),
    )
    config = SimpleNamespace(
        receiver=SimpleNamespace(genie_measurements_enabled=False),
        channel=SimpleNamespace(
            cfo_hz=0.0, delay_seconds=0.0, snr_db=0.0, output_antennas=1
        ),
        allocation=SimpleNamespace(layers=1),
    )
    assert_matlab_pusch_measurements(
        result, config, post_eq_sinr_rtol=1e-12, post_eq_sinr_atol=0.0
    )
