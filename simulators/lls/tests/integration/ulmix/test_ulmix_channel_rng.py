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

"""Mixed-slot physical-channel matrices, RNG boundaries, and transport recovery."""

from contextlib import closing

import pytest


def test_seed_override_survives_native_mixed_conversion() -> None:
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config

    config = build_ulmix_case_config(9249)
    assert {p.channel.rng_seed for p in config.pusch} == {10049}
    assert [p.channel.gain for p in config.pusch] == pytest.approx(
        [
            10 ** ((snr - config.pusch[0].channel.snr_db) / 20)
            for snr in (5.6, 5.6, 10.25, 10.25, 17.5, 17.5, 26.2, 26.2)
        ]
    )


@pytest.mark.parametrize("case", (9076, 9249))
def test_prepared_mixed_physical_links_preserve_p2p_identity(case: int) -> None:
    import torch

    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.sim.slots.uplink import UlMixCasePlan

    with closing(
        UlMixCasePlan(build_ulmix_case_config(case), ExecutionPolicy(device="cpu"))
    ) as plan:
        plan.prepare()
        links = plan._composition.config.links
        expected = torch.eye(4, dtype=torch.complex128)
        for link in links[:8]:
            torch.testing.assert_close(link.matrix, expected, rtol=0, atol=0)
        # The first random-phase channel begins at the original stream boundary:
        # none of the first eight identity channels consumes matrix RNG draws.
        from dataclasses import replace

        from aerial_lls.channel.awgn import derive_channel_matrix

        channel = replace(
            plan.config.pusch[0].channel, channel_type="AWGN", matrix_rng_offset=69
        )
        torch.testing.assert_close(
            links[8].matrix,
            derive_channel_matrix(channel, device="cpu"),
            rtol=0,
            atol=0,
        )


def test_prepared_mixed_awgn_link_batch_keeps_existing_matrices() -> None:
    import torch

    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
    from aerial_lls.channel.awgn import derive_channel_matrix
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.sim.slots.uplink import UlMixCasePlan

    with closing(
        UlMixCasePlan(build_ulmix_case_config(8712), ExecutionPolicy(device="cpu"))
    ) as plan:
        plan.prepare()
        for index in (0, 1, 7):
            torch.testing.assert_close(
                plan._composition.config.links[index].matrix,
                derive_channel_matrix(plan.config.pusch[index].channel, device="cpu"),
                rtol=0,
                atol=0,
            )


def test_case_9078_first_pucch_payload_matches_source_draw_boundary() -> None:
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.sim.slots.uplink import (
        UlMixCasePlan,
        _prepare_ulmix_transmit_context,
    )

    with closing(
        UlMixCasePlan(build_ulmix_case_config(9078), ExecutionPolicy(device="cpu"))
    ) as plan:
        plan.prepare()
        _prepare_ulmix_transmit_context(plan)
        transmitted = plan._pucch.transmit_pdu_with_stream(0, plan._stream)
        # MATLAB 9078 PDU1_payload is [0,0]: the first HARQ bit is zero and the
        # second FAPI element is padding. The old all-UE matrix count produced one.
        assert transmitted.payload.sequence1.reshape(-1).tolist() == [0]


@pytest.mark.slow
@pytest.mark.parametrize("case", (9076, 9249))
def test_heterogeneous_mixed_pusch_smoke_recovers_every_transport_block(
    case: int,
) -> None:
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.sim.slots.uplink import UlMixCasePlan

    with closing(
        UlMixCasePlan(build_ulmix_case_config(case), ExecutionPolicy(device="cpu"))
    ) as plan:
        plan.prepare()
        result = plan.run(None)
        assert [
            bool(user.receiver.transport_block_error.item())
            for user in result.pusch.users
        ] == [False] * 8
