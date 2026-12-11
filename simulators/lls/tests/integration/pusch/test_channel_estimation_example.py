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

"""The small interface example runs without a trained estimator or weights."""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from ml.chest.example.generate import estimate
from tests._paths import PROJECT_ROOT


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("cdm_groups", [1, 2])
def test_example_returns_physical_scale_and_allocation_padding(
    dtype: torch.dtype, cdm_groups: int
) -> None:
    base = pusch_gentv_case(7201).configs[0]
    config = replace(
        base,
        carrier=replace(base.carrier, subcarriers=72),
        allocation=replace(
            base.allocation, rb_size=2, rb_start=2, start_prb_one_based=3
        ),
        dmrs=replace(base.dmrs, cdm_groups_without_data=cdm_groups),
    )
    input_scale = math.sqrt(2) if cdm_groups == 2 else 1
    pilots = torch.full((12, 1, 4), (2 + 3j) * input_scale, dtype=dtype)
    result = estimate(pilots, config=config)
    assert result.shape == (4, 1, 72)
    assert result.dtype == pilots.dtype and result.device == pilots.device
    assert torch.count_nonzero(result[..., :24]) == 0
    assert torch.count_nonzero(result[..., 48:]) == 0
    torch.testing.assert_close(
        result[..., 24:48], torch.full((4, 1, 24), 2 + 3j, dtype=dtype)
    )


@pytest.mark.gpu
def test_example_cli_generates_real_reference_vector(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = PROJECT_ROOT
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.chest.example.generate",
            "--device",
            "cuda:0",
            "--output-dir",
            str(tmp_path / "7201-custom"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "7201-custom"
    files = list((output / "GPU_test_input").glob("*.h5"))
    assert len(files) == 3
    with h5py.File(next((output / "GPU_test_input").glob("*gNB_CUPHY*"))) as artifact:
        value = artifact["reference_H_est0"][()]
        assert np.isfinite(value["re"]).all() and np.isfinite(value["im"]).all()
    metadata = json.loads((output / "generation.json").read_text())
    assert metadata["base_case_id"] == 7201
    assert metadata["channel_estimator"].endswith(".estimate")
