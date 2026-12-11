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

"""Memory-bounded TDL frame generation contracts."""

from __future__ import annotations

import torch

from aerial_lls.channel import (
    derive_tdl_frame,
    derive_tdl_matrix,
    tdl_frame_start_batch,
)
from aerial_lls.pusch import performance_case_config


def test_frame_matrices_numerically_partition_full_realization() -> None:
    channel = performance_case_config(7001, frame_count=2).channel

    full = derive_tdl_matrix(
        channel,
        device="cpu",
        dtype=torch.complex128,
        stable_ray_reduction=True,
    )
    for frame in range(channel.frame_count):
        streamed = derive_tdl_frame(
            channel, frame, device="cpu", dtype=torch.complex128
        )
        start = tdl_frame_start_batch(channel, frame)
        assert torch.equal(streamed, full[..., start : start + streamed.shape[3]])


def test_frame_generation_rejects_out_of_range_index() -> None:
    channel = performance_case_config(7001, frame_count=2).channel

    for frame in (-1, 2):
        try:
            derive_tdl_frame(channel, frame, device="cpu")
        except ValueError as error:
            assert "frame index" in str(error)
        else:
            raise AssertionError("out-of-range frame index was accepted")
