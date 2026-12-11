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

"""Native UMa is exposed alongside the existing TDL/CDL channel primitives."""

from __future__ import annotations

import subprocess
import sys

import torch


def test_native_uma_direct_api_samples_and_evaluates_without_wheel_import() -> None:
    from aerial_lls.channel import (
        UmaConfig,
        sample_uma,
        uma_cir,
        uma_frequency_response,
    )

    state = sample_uma(UmaConfig(los=False), seed=101)
    cir = uma_cir(state, times_seconds=[0.0, 0.001])
    cfr = uma_frequency_response(
        state, times_seconds=[0.0, 0.001], frequencies_hz=[-30e3, 0.0, 30e3]
    )
    assert cir.coefficients.shape[:2] == (4, 1)
    assert cfr.shape == (4, 1, 3, 2)
    assert torch.equal(cfr[..., 0], cfr[..., 1])
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from aerial_lls.channel import UmaConfig, sample_uma; sample_uma(UmaConfig(), seed=1); "
            "assert not any(k.startswith(('gpu3gppchan', 'cu3gppchan', 'cupy')) for k in sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
