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

"""LLS device-resident Threefry tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_lls.runtime import RngState, RngTransaction, ThreefryStream, rng_draw_site

RAW_SEED_7201 = np.array(
    [
        14700315582335836963,
        3680080657009792600,
        1293368396148756276,
        6839379128235349926,
        4115430336442872371,
        585193703825822858,
        6317236500276324368,
        6648763751264556696,
    ],
    dtype=np.uint64,
)


def _unsigned(values: torch.Tensor) -> np.ndarray:
    return values.detach().cpu().numpy().astype(np.int64, copy=False).view(np.uint64)


def test_threefry_raw_reset_snapshot_and_clone() -> None:
    stream = ThreefryStream(7201, device="cpu")
    assert np.array_equal(_unsigned(stream.raw(8)), RAW_SEED_7201)
    advanced = stream.snapshot()
    second = stream.randn(12)
    stream.restore(advanced)
    torch.testing.assert_close(stream.randn(12), second, rtol=0, atol=0)
    stream.reset()
    assert np.array_equal(_unsigned(stream.raw(8)), RAW_SEED_7201)
    cloned = stream.clone()
    torch.testing.assert_close(stream.rand(17), cloned.rand(17), rtol=0, atol=0)


def test_rng_transaction_audits_named_boundaries_and_commits_final_offset() -> None:
    transaction = RngTransaction(RngState())
    stream = ThreefryStream(7201, device="cpu")
    with transaction.capture():
        stream.seek(69)
        with rng_draw_site("pusch.payload"):
            stream.payload_bits(17)
        stream.reset(7202)
        with rng_draw_site("channel.awgn.noise"):
            stream.randn(32)
    transaction.validate_final_offset(stream.offset.clone())
    result = transaction.commit()
    assert result.state == RngState(seed=7202, offset=32, version=1)
    assert [event.site for event in result.events if event.count] == [
        "pusch.payload",
        "channel.awgn.noise",
    ]
    assert all(
        event.after_offset - event.before_offset == event.count
        for event in result.events
        if event.count
    )


def test_rng_transaction_owns_existing_stream_mutation_and_abort_restores_it() -> None:
    stream = ThreefryStream(7201, device="cpu")
    stream.seek(11)
    before = stream.snapshot()
    transaction = RngTransaction(RngState(seed=7201, offset=11, version=4))

    with transaction.capture():
        stream.reset(7202)
        with rng_draw_site("channel.awgn.noise"):
            stream.randn(32)
    transaction.validate_final_offset(stream.offset.clone())

    assert transaction.owned_stream_count == 1
    assert int(stream.seed.item()) == 7202
    assert int(stream.offset.item()) == 32
    transaction.abort()
    assert transaction.status == "aborted"
    assert int(stream.seed.item()) == before.logical_seed
    assert int(stream.offset.item()) == before.logical_offset


def test_rng_transaction_commit_keeps_owned_stream_candidate_state() -> None:
    stream = ThreefryStream(7201, device="cpu")
    transaction = RngTransaction(RngState())

    with transaction.capture():
        with rng_draw_site("pusch.payload"):
            stream.payload_bits(19)
    transaction.validate_final_offset(stream.offset.clone())
    result = transaction.commit()

    assert transaction.owned_stream_count == 1
    assert int(stream.offset.item()) == 19
    assert result.state == RngState(seed=7201, offset=19, version=1)


@pytest.mark.gpu
def test_threefry_gpu_matches_cpu_and_keeps_state_on_device() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cpu = ThreefryStream(7201, device="cpu")
    gpu = ThreefryStream(7201, device="cuda")
    assert gpu.seed.device.type == "cuda"
    assert gpu.offset.device.type == "cuda"
    torch.testing.assert_close(gpu.rand(4097).cpu(), cpu.rand(4097), rtol=0, atol=0)
    # CUDA and CPU libm differ by at most a few binary64 ulps in AS241's
    # logarithm/square-root tail.  Both consume identical Threefry uniforms.
    torch.testing.assert_close(
        gpu.randn(4097).cpu(), cpu.randn(4097), rtol=0, atol=2e-15
    )
