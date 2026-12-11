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

"""Rectangular physical panels must retain their vertical/horizontal coordinates."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.srs.config import SrsCaseConfig, resolve_gentv_case
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


def _spatial_case(
    antennas: int, device: str = "cpu"
) -> tuple[SrsCaseConfig, torch.Tensor, torch.Tensor]:
    base = resolve_gentv_case(8559)
    case = replace(
        base,
        carrier=replace(
            base.carrier,
            gnb_antennas=antennas,
            gnb_srs_antennas=antennas,
            ue_antennas=1,
        ),
        pdus=(
            replace(
                base.pdus[0],
                antenna_ports=1,
                total_ue_antennas=1,
                resource_set_ue_antennas=1,
                sampled_ue_antennas=1,
                frequency_shift=0,
                prg_size=4,
            ),
        ),
        algorithm=replace(base.algorithm, report_prg_mean=True),
    )
    vertical, horizontal = canonical_bs_panel(antennas)
    v = torch.arange(vertical, device=device)[:, None, None]
    h = torch.arange(horizontal, device=device)[None, :, None]
    p = torch.arange(2, device=device)[None, None, :]
    truth = torch.exp(2j * torch.pi * (0.1 * v + 0.3 * h + 0.1 * p)).reshape(antennas)
    tx = transmit_srs(
        case.pdus[0],
        case.carrier,
        slot_index=case.slot_index,
        device=device,
        dtype=torch.complex64,
    ).grid[..., 0, None]
    # CPU-owned draws keep the spatial observation identical across execution devices.
    noise = torch.randn(
        (3276, 14, antennas),
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(1777),
    ).to(device)
    return case, tx * truth + 0.1 * noise, truth


@pytest.mark.parametrize("antennas,mse_limit", [(16, 5.5e-5), (256, 1.6e-5)])
@pytest.mark.parametrize("field", ["Hest", "HestPhysical"])
def test_rectangular_rkhs_preserves_spatial_channel(
    antennas: int, mse_limit: float, field: str
) -> None:
    """Swapping physical axes degrades a seeded spatially varying channel."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        case, samples, truth = _spatial_case(antennas)
        result = detect_srs_cuphy(samples, case, derive_srs_receiver_tables())[0][0]
        estimate = getattr(result, field)[:68, :, 0]
        error = float((estimate - truth).abs().square().mean())
        assert error < mse_limit, f"{antennas}-port {field} spatial MSE: {error}"
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    "antennas,srs_antennas", [(16, 16), (16, 64), (64, 16), (64, 64)]
)
def test_rectangular_prepared_rkhs_matches_direct_receiver(
    antennas: int, srs_antennas: int
) -> None:
    """Prepared plans must use the same physical coordinates as direct reception."""
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.srs.workflow import SrsCasePlan

    case, samples, _truth = _spatial_case(antennas)
    case = replace(case, carrier=replace(case.carrier, gnb_srs_antennas=srs_antennas))
    tables = derive_srs_receiver_tables()
    expected = detect_srs_cuphy(samples, case, tables)[0][0]
    plan = SrsCasePlan(
        case,
        ExecutionPolicy(device="cpu", fidelity="fast", precision="fp32"),
        external_receive_only=True,
    )
    try:
        plan.prepare()
        actual = detect_srs_cuphy(
            samples, case, tables, rkhs_scratch=plan._rkhs_scratch
        )[0][0]
        for field in ("Hest", "HestPhysical"):
            torch.testing.assert_close(
                getattr(actual, field), getattr(expected, field), rtol=0, atol=0
            )
        assert (plan._rkhs_scratch is not None) == (antennas == 64)
    finally:
        plan.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_rectangular_rkhs_graph_replays_changed_samples() -> None:
    """Captured center and PRG-mean outputs must retain canonical port coordinates."""
    from aerial_lls.runtime.channel_graph_cache import channel_graph_cache_scope
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    case, first, _truth = _spatial_case(16, "cuda:0")
    second = first * (0.6 + 0.2j)
    tables = derive_srs_receiver_tables()
    owner = object()
    with channel_graph_cache_scope():
        with RuntimeConfig.create(device="cuda:0", backend="original").activated():
            expected = [
                detect_srs_cuphy(value, case, tables)[0][0] for value in (first, second)
            ]
        stream = torch.cuda.Stream(device="cuda:0")
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            RuntimeConfig.create(device="cuda:0", backend="graph").activated(),
        ):
            for samples, reference in (
                (first, expected[0]),
                (second, expected[1]),
                (first, expected[0]),
            ):
                actual = detect_srs_cuphy(
                    samples, case, tables, rkhs_graph_owner=owner
                )[0][0]
                for field in ("Hest", "HestPhysical"):
                    torch.testing.assert_close(
                        getattr(actual, field),
                        getattr(reference, field),
                        rtol=2e-4,
                        atol=2e-4,
                    )
        torch.cuda.current_stream().wait_stream(stream)
