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

"""SSB reference selection retains real producer buffers and cached views."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.ssb import waveform


@pytest.mark.parametrize("backend", ["numpy", "torch_cpu", "torch_cuda"])
@pytest.mark.parametrize(
    "cell_id,lmax,half_frame,block", [(37, 4, 1, 3), (1007, 8, 0, 7)]
)
def test_reference_selection_borrows_producer_arrays_and_bank_views(
    monkeypatch, backend, cell_id, lmax, half_frame, block
):
    if backend == "torch_cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tensor_path = backend != "numpy"
    grid = (
        torch.zeros(
            (240, 4, 1),
            dtype=torch.complex64 if backend == "torch_cuda" else torch.complex128,
            device="cuda" if backend == "torch_cuda" else "cpu",
        )
        if tensor_path
        else np.zeros((240, 4, 1), dtype=np.complex128)
    )
    parameters = struct(NID=cell_id, Lmax=lmax, nHF=half_frame, blockIndex=block)
    produced = {}

    def observe(name):
        original = getattr(waveform, name)

        def call(*args, **kwargs):
            value = original(*args, **kwargs)
            produced[name] = value
            return value

        monkeypatch.setattr(waveform, name, call)

    for name in (
        "genSsbIdx",
        "indices_torch",
        "dmrs_bank_torch",
        "pss_bank_torch",
        "sss_bank_torch",
    ):
        observe(name)

    required = waveform._required

    def observe_required(module, name):
        original = required(module, name)

        def call(*args, **kwargs):
            value = original(*args, **kwargs)
            produced[name] = value
            return value

        return call

    monkeypatch.setattr(waveform, "_required", observe_required)
    references = waveform._select_ssb_reference_sequences_and_indices(
        parameters, grid, tensor_path
    )
    actual_indices = (
        references.pbch_indices,
        references.dmrs_indices,
        references.pss_indices,
        references.sss_indices,
    )
    if tensor_path:
        assert all(
            actual is expected
            for actual, expected in zip(
                actual_indices, produced["indices_torch"], strict=True
            )
        )
        sequence_index = block + (4 * half_frame if lmax == 4 else 0)
        expected_sequences = (
            produced["dmrs_bank_torch"][sequence_index],
            produced["pss_bank_torch"][cell_id % 3],
            produced["sss_bank_torch"][cell_id // 3],
        )
        for actual, expected in zip(
            (
                references.dmrs_sequence,
                references.pss_sequence,
                references.sss_sequence,
            ),
            expected_sequences,
            strict=True,
        ):
            assert actual.data_ptr() == expected.data_ptr()
            assert actual.stride() == expected.stride()
            assert actual.dtype == grid.dtype
            assert actual.device == grid.device
            assert torch.equal(actual, expected)
    else:
        expected_indices = produced["genSsbIdx"]
        assert all(
            actual is getattr(expected_indices, name)
            for actual, name in zip(
                actual_indices,
                ("qam_idx", "dmrs_idx", "pss_idx", "sss_idx"),
                strict=True,
            )
        )
        assert references.dmrs_sequence is produced["build_pbch_dmrs"]
        assert references.pss_sequence is produced["build_pss"]
        assert references.sss_sequence is produced["build_sss"]
