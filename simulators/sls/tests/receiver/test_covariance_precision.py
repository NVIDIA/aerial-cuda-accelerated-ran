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

"""Strong low-rank interference must not erase the receiver's noise floor."""

from __future__ import annotations

import pytest
import torch

from aerial_sls.phy.mmse import mmse_irc
from aerial_sls.receiver.frequency import frequency_interference_covariance
from aerial_sls.receiver.receive import _cov_batched, _cov_sequential, inter_cell_cov_ue_batched
from aerial_sls.receiver.receive_batch import _alloc_cov
from aerial_sls.state import FrequencyInstance


@pytest.mark.parametrize("path", ["sequential", "batched", "ue_batched", "frequency", "co_ue"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_low_rank_interference_preserves_noise_and_orthogonal_signal(
    path: str, dtype: torch.dtype, device: str
) -> None:
    """Retain thermal noise and the analytic SINR under rank-one interference."""
    channel = torch.ones(1, 3, 4, 1, dtype=dtype, device=device)
    precoder = torch.ones(1, 1, 1, 1, dtype=dtype, device=device)
    ranks = torch.ones(1, 1, 1, 1, dtype=torch.long, device=device)
    noise = 1e-10
    eye = torch.eye(4, dtype=torch.complex128, device=device)
    if path == "sequential":
        covariance = _cov_sequential({0}, 1, 3, 3, 4, ranks, precoder, channel)
    elif path == "batched":
        covariance = _cov_batched({0}, 1, 3, 3, 4, 1, ranks, precoder, channel)
    elif path == "ue_batched":
        covariance = inter_cell_cov_ue_batched(
            torch.ones(1, 1, dtype=torch.bool, device=device),
            1,
            3,
            3,
            4,
            1,
            ranks,
            precoder,
            channel[None],
        )[0]
    elif path == "frequency":
        instance = FrequencyInstance(0, 0, 3, precoder[0, :, :, 0])
        covariance = frequency_interference_covariance(
            {0}, [[instance]], channel, samples_per_prb=1
        )
    else:
        covariance = _alloc_cov(
            rcov_sl=torch.zeros(3, 4, 4, dtype=dtype, device=device),
            served_ues_col=torch.tensor([0, 1]),
            bf_ue_all=torch.ones(1, 1, 2, dtype=dtype, device=device),
            tmp_h=channel[0],
            indx=0,
            totrnk=2,
            rnk_ue=1,
            num_tx=1,
            noisefloor=noise,
            eye=eye.to(dtype),
        )
    if path != "co_ue":
        covariance = covariance + noise * eye

    assert covariance.dtype == torch.complex128
    assert bool((torch.linalg.eigvalsh(covariance) > 0).all())
    desired = (
        torch.tensor([1, -1, 1, -1], dtype=dtype, device=device).reshape(1, 4, 1).expand(3, -1, -1)
    )
    sinr = mmse_irc(desired, covariance)
    torch.testing.assert_close(sinr, torch.full_like(sinr, 4 / noise), rtol=2e-5, atol=0)
    assert sinr.dtype == desired.real.dtype
