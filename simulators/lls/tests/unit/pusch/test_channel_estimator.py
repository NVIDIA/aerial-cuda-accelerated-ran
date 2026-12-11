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

"""Exact LLS TC7201 selector-1 estimator boundaries."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


@pytest.mark.gpu
def test_tc7201_selector1_ls_and_mmse_estimates_are_exact() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )
    result = PuschCasePlan(
        config, ExecutionPolicy(device="cuda", fidelity="exact", precision="fp64")
    ).run(None)
    estimate = result.receiver.channel_estimate
    with np.load(ROOT / "tests/fixtures/tc7201/tc7201_lls_rx_trace.npz") as oracle:
        expected_ls = torch.from_numpy(
            oracle["reference_ChEst_w_delay_est_H_LS_est_save0"]
            .transpose(2, 1, 0)
            .copy()
        ).to(estimate.ls_estimate.device)
        expected_h = torch.from_numpy(oracle["reference_H_est0"].copy()).to(
            estimate.estimate.device
        )
    assert torch.equal(estimate.ls_estimate[::2].to(expected_ls.dtype), expected_ls)
    assert torch.equal(
        estimate.estimate.permute(2, 1, 0).to(expected_h.dtype), expected_h
    )
