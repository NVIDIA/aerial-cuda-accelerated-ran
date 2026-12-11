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

"""SRS performance frame and slot progression regressions."""

from argparse import Namespace

import pytest
import torch

from aerial_lls.regression.applications.performance.testPerformance_srs import (
    _one,
    _slot_inputs,
)
from aerial_lls.srs import SrsSlotInput


def test_one_mu1_frame_expands_to_twenty_distinct_rng_slots() -> None:
    inputs = _slot_inputs(frames=1, slots_per_frame=20)

    assert len(inputs) == 20
    assert tuple(value.slot_index for value in inputs) == tuple(range(20))
    assert tuple(value.rng_slot_index for value in inputs) == tuple(range(20))


def test_multiple_frames_repeat_radio_slots_but_continue_rng_slots() -> None:
    inputs = _slot_inputs(frames=2, slots_per_frame=20)

    assert tuple(value.slot_index for value in inputs[18:22]) == (18, 19, 0, 1)
    assert tuple(value.rng_slot_index for value in inputs[18:22]) == (18, 19, 20, 21)


@pytest.mark.parametrize("field", ("slot_index", "rng_slot_index"))
def test_slot_input_rejects_negative_indices(field: str) -> None:
    values = {"slot_index": 0, "rng_slot_index": 0}
    values[field] = -1

    with pytest.raises(ValueError, match="nonnegative"):
        SrsSlotInput(**values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_tc8001_exact_one_frame_matches_lls_aggregate(capsys) -> None:
    args = Namespace(
        frames=1,
        channel="AWGN",
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    )

    assert _one(8001, 0.0, args) == 0
    fields = capsys.readouterr().out.strip().split()

    assert fields[0] == "8001"
    assert fields[-3:] == ["1.1", "0.07", "-4.8"]
