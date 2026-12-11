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

"""Analytical contract and real TV generation for the model-free BFW example."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.bfw import BfwEstimateInput, resolve_gentv_case
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw
from ml.bf.example import generate as example
from ml.bf.example.generate import estimate


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("algorithm", [0, 1])
def test_analytic_coefficients_match_orthogonal_channels(
    dtype: torch.dtype, algorithm: int
) -> None:
    config = replace(resolve_gentv_case(9054), power_normalization_algorithm=algorithm)
    group = config.groups[0]
    channel = torch.tensor([[[1j, 0], [0, 1]]], dtype=dtype)
    original = channel.clone()
    result = estimate(channel, config=config, group=group)
    expected = torch.tensor([[-1j, 0], [0, 1]], dtype=dtype).unsqueeze(-1)
    if algorithm == 0:
        expected = expected / 2**0.5
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(channel, original, rtol=0, atol=0)
    assert result.dtype == dtype and result.device == channel.device


def test_model_free_cli_generates_standard_vectors(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(project_root), environment.get("PYTHONPATH", "")]
    )
    # Reuse one working directory: the second case must not collide with the
    # default case's generation identity or overwrite its vectors.
    for case_id, arguments in [(9054, []), (9890, ["9890"])]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.bf.example.generate",
                *arguments,
                "--device",
                "cpu",
            ],
            cwd=tmp_path,
            env=environment,
            check=True,
        )
        output = tmp_path / "vectors" / f"{case_id}-custom"
        paths = list((output / "GPU_test_input").glob("*.h5"))
        assert len(paths) == 2
        assert (output / "generation.json").is_file()
    assert len(list((tmp_path / "vectors").glob("*/GPU_test_input/*.h5"))) == 4


def test_example_cli_exports_known_analytic_coefficients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = resolve_gentv_case(9054)
    group = replace(
        base.groups[0],
        start_prb=0,
        start_prb_group=0,
        prb_count=2,
        prb_group_count=1,
        layer_count=2,
        ue_indices=(0, 1),
        ue_layer_indices=(0, 0),
        compress_bit_width=8,
        beta=1.0,
    )
    config = replace(
        base,
        groups=(group,),
        estimate_buffers=tuple(
            replace(
                value,
                start_prb_group=0,
                prb_group_count=1,
                ue_antennas=1,
                start_valid_prg=0,
                valid_prg_count=1,
            )
            for value in base.estimate_buffers[:2]
        ),
        acceptance=replace(base.acceptance, minimum_sinr_db=None),
    )
    first = torch.zeros((1, 64, 1), dtype=torch.complex64)
    second = torch.zeros_like(first)
    first[0, 0, 0] = 1j
    second[0, 1, 0] = 1
    # Supply deterministic captured channels while retaining the real CLI,
    # analytic callable, accepted execution and HDF5 writers.
    monkeypatch.setattr(
        example,
        "gen_ml_tv_bfw",
        partial(
            gen_ml_tv_bfw,
            configuration=config,
            estimates=BfwEstimateInput((first, second)),
        ),
    )
    example.main(["9054", "--device", "cpu", "--output-dir", str(tmp_path)])
    # Orthogonal unit channels and normalization algorithm 1 give -j and +1
    # on antennas 0 and 1, respectively, with all other coefficients zero.
    expected = np.zeros((2, 64), dtype=np.complex64)
    expected[0, 0] = -1j
    expected[1, 1] = 1
    # With beta=1 and 8-bit compression, the exponent is zero. Each antenna
    # contributes I,Q bytes: -1 -> 0xff; +1 -> 0x01 (two's complement).
    compressed = np.zeros((2, 1, 129), dtype=np.uint8)
    compressed[0, 0, 2] = 255
    compressed[1, 0, 3] = 1
    with h5py.File(
        tmp_path / "GPU_test_input/TVnr_9054_BFW_gNB_CUPHY_s0.h5"
    ) as artifact:
        raw = artifact["bfwMlUeGrp0"][()]
        assert "bfwMlCompUeGrp0" not in artifact
        np.testing.assert_array_equal(raw, artifact["bfwBuf0"][()])
        np.testing.assert_array_equal(raw["re"], expected.real)
        np.testing.assert_array_equal(raw["im"], expected.imag)
        np.testing.assert_array_equal(artifact["bfwCompBuf0"][()], compressed)
