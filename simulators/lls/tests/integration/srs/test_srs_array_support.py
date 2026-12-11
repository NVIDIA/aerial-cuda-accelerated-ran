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

"""Native receiver regressions independent of campaign orchestration."""

import pytest
import torch

from aerial_lls.srs.config import (
    SrsAlgorithmConfig,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsChannelConfig,
    SrsPduConfig,
)
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


def _four_port_case(estimator):
    return SrsCaseConfig(
        case_id=0,
        carrier=SrsCarrierConfig(
            gnb_antennas=4,
            gnb_srs_antennas=4,
            ue_antennas=1,
            downlink_fronthaul_ports=4,
            uplink_fronthaul_ports=4,
        ),
        pdus=(
            SrsPduConfig(
                ue_index=0,
                rnti=100,
                antenna_ports=1,
                start_symbol=13,
                sequence_id=3,
                comb_offset=0,
                cyclic_shift=0,
                frequency_position=0,
                frequency_shift=0,
                frequency_hopping=0,
                prg_size=4,
                total_ue_antennas=1,
                resource_set_ue_antennas=1,
                sampled_ue_antennas=1,
                estimate_buffer_index=0,
            ),
        ),
        channels=(
            SrsChannelConfig(
                snr_db=0.0,
                delay_seconds=0.0,
                cfo_hz=0.0,
                gain=1.0,
                rng_seed=0,
                matrix_rng_offset=0,
                input_antennas=1,
                output_antennas=4,
            ),
        ),
        slot_index=0,
        algorithm=SrsAlgorithmConfig(
            estimator={"dft": 2, "rkhs": 1}[estimator],
            report_prg_mean=True,
        ),
    )


def test_prepared_small_panel_rkhs_matches_direct_receiver():
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
    from aerial_lls.srs.workflow import SrsCasePlan

    case = _four_port_case("rkhs")
    tx = transmit_srs(
        case.pdus[0], case.carrier, slot_index=0, device="cpu", dtype=torch.complex64
    )
    received = tx.grid[..., 0, None].expand(-1, -1, 4).clone()
    table = derive_srs_receiver_tables()
    expected = detect_srs_cuphy(received, case, table)[0][0].Hest
    plan = SrsCasePlan(
        case,
        ExecutionPolicy(device="cpu", fidelity="fast", precision="fp32", mode="eager"),
    )
    try:
        plan.prepare()
        actual = detect_srs_cuphy(
            received, case, table, rkhs_scratch=plan._rkhs_scratch
        )[0][0].Hest
        torch.testing.assert_close(actual, expected)
    finally:
        plan.close()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("estimator", ["dft", "rkhs"])
def test_spatial_graph_owner_can_be_reused_on_another_device(estimator):
    from aerial_lls.runtime.channel_graph_cache import (
        bind_channel_graph_cache,
        reset_channel_graph_cache,
    )
    from aerial_lls.runtime.numerical_policy import RuntimeConfig
    from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy

    case = _four_port_case(estimator)
    tx = transmit_srs(
        case.pdus[0], case.carrier, slot_index=0, device="cpu", dtype=torch.complex64
    )
    signal = tx.grid[..., 0, None].expand(-1, -1, 4).clone()
    cache, outputs, owner = {}, [], object()
    try:
        with bind_channel_graph_cache(cache):
            for device in ("cuda:0", "cuda:1"):
                with RuntimeConfig.create(
                    device=device, fidelity="fast", precision="fp32", backend="graph"
                ).activated():
                    value = detect_srs_cuphy(
                        signal.to(device),
                        case,
                        derive_srs_receiver_tables(),
                        rkhs_graph_owner=owner,
                    )[0][0]
                    outputs.append(value.HestPhysical.cpu())
        torch.testing.assert_close(outputs[0], outputs[1])
    finally:
        reset_channel_graph_cache(cache)
