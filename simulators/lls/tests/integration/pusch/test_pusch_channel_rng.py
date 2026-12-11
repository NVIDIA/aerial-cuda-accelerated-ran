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

"""P2P fallback paths must not reserve random flat-channel phase draws."""

from contextlib import closing
from dataclasses import replace

import pytest
import torch

from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschCasePlan,
    PuschMultiUePlan,
    mmimo_performance_config,
)
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import ExecutionPolicy, ThreefryStream
from aerial_lls.sim.slots.pusch_mmimo import _initial_rng_offset


def _config(channel_type: str, index: int = 0) -> PuschCaseConfig:
    manifest = gentv_manifest(7208)
    manifest["configuration"]["channel"]["type"] = channel_type
    manifest["configuration"]["pusch"].update(pduBitmap=2, harqAckBitLength=4)
    base = PuschCaseConfig.from_semantic_manifest(manifest)
    return replace(
        base,
        ue_index=index,
        ue_group_index=index,
        allocation=replace(
            base.allocation, rb_start=1 + index, start_prb_one_based=2 + index
        ),
    )


@pytest.mark.parametrize("channel_type, expected", (("P2P", 69), ("AWGN", 101)))
def test_mmimo_initial_stream_skips_p2p_matrix_draws(
    channel_type: str, expected: int
) -> None:
    source = mmimo_performance_config(7701)
    config = replace(source, pusch=(_config(channel_type),))
    assert _initial_rng_offset(config) == expected


@pytest.fixture
def gpu_policy() -> ExecutionPolicy:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64")


@pytest.mark.gpu
@pytest.mark.parametrize("channel_type, initial", (("P2P", 69), ("AWGN", 101)))
def test_uci_only_single_user_uses_channel_initialization_end(
    channel_type: str, initial: int, gpu_policy: ExecutionPolicy
) -> None:
    config = _config(channel_type)
    with closing(PuschCasePlan(config, gpu_policy)) as plan:
        plan.prepare()
        stream, _, _, harq, _, _ = plan._transmit(None)
        expected = ThreefryStream(config.channel.rng_seed, device="cuda:0")
        expected.seek(initial)
        assert torch.equal(harq, expected.payload_bits(4))
        assert int(stream.offset) == initial + 4


@pytest.mark.gpu
@pytest.mark.parametrize(
    "types, expected",
    (
        (("P2P", "P2P"), (69, 69)),
        (("P2P", "AWGN"), (69, 69)),
        (("AWGN", "P2P"), (69, 101)),
        (("AWGN", "AWGN"), (69, 101)),
    ),
)
def test_multi_user_default_offsets_skip_prior_p2p_channels(
    types: tuple[str, ...], expected: tuple[int, ...], gpu_policy: ExecutionPolicy
) -> None:
    configs = tuple(_config(kind, index) for index, kind in enumerate(types))
    with closing(PuschMultiUePlan(configs, gpu_policy)) as plan:
        plan.prepare()
        assert (
            tuple(user.config.channel.matrix_rng_offset for user in plan.user_plans)
            == expected
        )


@pytest.mark.gpu
@pytest.mark.parametrize("channel_type, initial", (("P2P", 69), ("AWGN", 133)))
def test_uci_only_multi_user_initial_stream_skips_p2p_draws(
    channel_type: str, initial: int, gpu_policy: ExecutionPolicy
) -> None:
    configs = tuple(_config(channel_type, index) for index in range(2))
    with closing(PuschMultiUePlan(configs, gpu_policy)) as plan:
        result = plan.run(None)
        expected = ThreefryStream(configs[0].channel.rng_seed, device="cuda:0")
        expected.seek(initial)
        for user in result.users:
            assert torch.equal(user.harq_payload, expected.payload_bits(4))
        # Real/imaginary draws for a 3276x14x4 noise grid and 1668x4 PRACH samples.
        assert int(result.rng_final_offset) == initial + 8 + 380256


@pytest.mark.gpu
def test_mixed_slot_absolute_offsets_and_external_stream_remain_authoritative(
    gpu_policy: ExecutionPolicy,
) -> None:
    configs = tuple(
        replace(
            _config("P2P", index),
            channel=replace(_config("P2P", index).channel, matrix_rng_offset=offset),
        )
        for index, offset in enumerate((200, 500))
    )
    with closing(
        PuschMultiUePlan(configs, gpu_policy, absolute_channel_offsets=True)
    ) as plan:
        plan.prepare()
        assert tuple(
            user.config.channel.matrix_rng_offset for user in plan.user_plans
        ) == (
            200,
            500,
        )
        stream = ThreefryStream(configs[0].channel.rng_seed, device="cuda:0")
        stream.seek(173)
        transmitted = plan.user_plans[0].transmit_with_stream(stream)
        expected = ThreefryStream(configs[0].channel.rng_seed, device="cuda:0")
        expected.seek(173)
        assert torch.equal(transmitted.harq_payload, expected.payload_bits(4))
        assert int(stream.offset) == 177


@pytest.mark.parametrize("channel_type, expected", (("P2P", 69), ("AWGN", 85)))
def test_interference_offset_skips_desired_p2p_matrix_draws(
    channel_type: str, expected: int
) -> None:
    manifest = gentv_manifest(7208)
    manifest["configuration"]["channel"]["type"] = channel_type
    manifest["configuration"]["interference"] = {"type": "AWGN", "count": 1, "SIR": 10}
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    assert config.interference.matrix_rng_offset == expected
