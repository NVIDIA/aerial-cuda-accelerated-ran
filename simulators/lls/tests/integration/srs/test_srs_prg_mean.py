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

"""Physical PRG averages must not be replaced by a center-tone sample."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.srs.config import SrsCaseConfig, resolve_gentv_case
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


def _multipath_input(
    estimator: int, antennas: int, comb_offset: int = 0, device: str = "cpu"
) -> tuple[SrsCaseConfig, torch.Tensor, torch.Tensor]:
    base = resolve_gentv_case(8559)
    config = replace(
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
                comb_offset=comb_offset,
                prg_size=4,
            ),
        ),
        algorithm=replace(base.algorithm, estimator=estimator),
    )
    tx = transmit_srs(
        config.pdus[0],
        config.carrier,
        slot_index=config.slot_index,
        device=device,
        dtype=torch.complex128,
    )
    frequency = torch.arange(config.carrier.subcarriers, device=device) * 30e3
    cfr = 0.8 * torch.exp(-2j * torch.pi * frequency * 0.35e-6) + 0.6 * torch.exp(
        0.4j - 2j * torch.pi * frequency * 1.35e-6
    )
    received = tx.grid[..., 0, None] * cfr[:, None, None]
    received = received.expand(-1, -1, antennas).contiguous()
    # Four PRBs, comb four: exactly twelve sounded tones per PRG.
    truth = cfr[comb_offset:3264:4].reshape(68, 12).mean(dim=1)
    return config, received, truth[:, None].expand(68, antennas)


def _nmse(estimate: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return (estimate - truth).abs().square().sum() / truth.abs().square().sum()


@pytest.mark.parametrize("estimator", [1, 2])
@pytest.mark.parametrize("antennas", [4, 64])
@pytest.mark.parametrize("comb_offset", [0, 3])
def test_multipath_prg_report_removes_center_tone_error_floor(
    estimator: int, antennas: int, comb_offset: int
) -> None:
    """A center-tone substitution must fail on a real two-path CFR."""
    config, received, truth = _multipath_input(estimator, antennas, comb_offset)
    tables = derive_srs_receiver_tables()
    baseline, *_ = detect_srs_cuphy(received, config, tables)
    center_error = _nmse(baseline[0].Hest[:68, :, 0], truth)
    assert center_error > 0.02
    print(f"center-tone NMSE: {float(center_error):.8f}")
    diagnostic = replace(
        config, algorithm=replace(config.algorithm, report_prg_mean=True)
    )
    outputs, *_ = detect_srs_cuphy(received, diagnostic, tables)
    mean_error = _nmse(outputs[0].HestPhysical[:68, :, 0], truth)
    print(f"PRG-mean NMSE: {float(mean_error):.8f}")
    assert mean_error < center_error / 10
    assert mean_error < 0.003
    assert not hasattr(baseline[0], "HestPhysical")
    for field in (
        "Hest",
        "HestToL2",
        "HestNormToL2",
        "widebandNoiseEnergy",
        "widebandSignalEnergy",
    ):
        torch.testing.assert_close(
            getattr(outputs[0], field),
            getattr(baseline[0], field),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


@pytest.mark.parametrize("antennas", [4, 64])
def test_prg_report_preserves_mmse_physical_phase_boundary(antennas: int) -> None:
    """The new flag must not replace MMSE's phase-restored measurement path."""
    config, received, _truth = _multipath_input(0, antennas)
    physical = replace(
        config, algorithm=replace(config.algorithm, report_physical_phase=True)
    )
    with pytest.raises(ValueError, match="report_prg_mean requires RKHS or DFT"):
        replace(physical.algorithm, report_prg_mean=True)
    tables = derive_srs_receiver_tables()
    baseline, *_ = detect_srs_cuphy(received, config, tables)
    actual, *_ = detect_srs_cuphy(received, physical, tables)
    assert not hasattr(baseline[0], "HestPhysical")
    assert torch.isfinite(actual[0].HestPhysical).all()
    torch.testing.assert_close(actual[0].Hest, baseline[0].Hest, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [1, 2])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_prg_report_graph_replays_new_samples_and_separates_default(
    estimator: int,
) -> None:
    """Graph caches must distinguish the optional report and use each new grid."""
    from aerial_lls.runtime.channel_graph_cache import (
        active_channel_graph_telemetry_snapshot,
    )
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    config, first, _truth = _multipath_input(estimator, 4, device="cuda:0")
    first = first.to(torch.complex64)
    second = first * (0.6 + 0.2j)
    diagnostic = replace(
        config, algorithm=replace(config.algorithm, report_prg_mean=True)
    )
    tables = derive_srs_receiver_tables()
    owner = object()
    eager = RuntimeConfig.create(device="cuda:0", backend="original")
    with eager.activated():
        expected_first, *_ = detect_srs_cuphy(first, diagnostic, tables)
        expected_second, *_ = detect_srs_cuphy(second, diagnostic, tables)
        expected_default, *_ = detect_srs_cuphy(second, config, tables)
    graph = RuntimeConfig.create(device="cuda:0", backend="graph", graph_warmup=0)
    stream = torch.cuda.Stream(device="cuda:0")
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), graph.activated():
        # Reuse the same owner and case identity across both report settings.
        detect_srs_cuphy(first, config, tables, rkhs_graph_owner=owner)
        for samples, expected in (
            (first, expected_first),
            (second, expected_second),
            (first, expected_first),
        ):
            actual, *_ = detect_srs_cuphy(
                samples, diagnostic, tables, rkhs_graph_owner=owner
            )
            torch.testing.assert_close(
                actual[0].HestPhysical,
                expected[0].HestPhysical,
                rtol=2e-4,
                atol=2e-4,
            )
        actual_default, *_ = detect_srs_cuphy(
            second, config, tables, rkhs_graph_owner=owner
        )
        assert not hasattr(actual_default[0], "HestPhysical")
        torch.testing.assert_close(
            actual_default[0].Hest, expected_default[0].Hest, rtol=2e-4, atol=2e-4
        )
        telemetry = active_channel_graph_telemetry_snapshot()
        assert telemetry is not None
        assert telemetry.counters["graph_capture_count"] >= 4
        assert telemetry.counters["graph_replay_count"] >= 10
    torch.cuda.current_stream().wait_stream(stream)
