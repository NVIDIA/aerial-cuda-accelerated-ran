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

"""Channel-neutral result, sweep, IQ, estimate, and EVM contracts."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.bfw.workflow import BfwCaseResult
from aerial_lls.csirs.workflow import CsirsCaseResult
from aerial_lls.pdcch.workflow import PdcchCaseResult
from aerial_lls.pdsch.workflow import PdschCaseResult
from aerial_lls.prach.workflow import PrachCaseResult
from aerial_lls.pucch.workflow import PucchCaseResult
from aerial_lls.sim import (
    AllocationResult,
    ChannelRxInput,
    RuAggregate,
    analyze_result,
    analyze_snr_sweep,
    evm,
)
from aerial_lls.sim.runsim.executor import RunSimCaseResult
from aerial_lls.sim.slots.downlink import DlMixCaseResult
from aerial_lls.sim.slots.uplink_plan import MixedUlPlanResult
from aerial_lls.srs.workflow import SrsCaseResult
from aerial_lls.ssb.workflow import SsbCaseResult


@dataclass(frozen=True, slots=True)
class _Estimate:
    estimate: torch.Tensor


@dataclass(frozen=True, slots=True)
class _Receiver:
    channel_estimate: _Estimate
    transport_block_errors: torch.Tensor
    transport_blocks: torch.Tensor


@dataclass(frozen=True, slots=True)
class _Accepted:
    raw_receive_samples: torch.Tensor
    channel_matrix: torch.Tensor
    receiver: _Receiver


@dataclass(frozen=True, slots=True)
class _Point:
    snr_offset_db: float
    accepted: _Accepted


def _accepted() -> _Accepted:
    return _Accepted(
        raw_receive_samples=torch.tensor([1 + 2j], dtype=torch.complex128),
        channel_matrix=torch.eye(2, dtype=torch.complex128),
        receiver=_Receiver(
            _Estimate(torch.ones((2, 2), dtype=torch.complex128)),
            torch.tensor(1, dtype=torch.int64),
            torch.tensor(8, dtype=torch.int64),
        ),
    )


def test_analysis_is_zero_copy_and_materialization_is_explicit() -> None:
    accepted = _accepted()
    analysis = analyze_result(accepted, channel="pusch")
    assert analysis.channel == "pusch"
    assert analysis.received_iq[0].tensor is accepted.raw_receive_samples
    assert analysis.channel_truth[0].tensor is accepted.channel_matrix
    assert (
        analysis.channel_estimates[0].tensor
        is accepted.receiver.channel_estimate.estimate
    )
    assert (
        analysis.metric("transport_blocks").value is accepted.receiver.transport_blocks
    )
    assert analysis.metric("transport_blocks").device_resident
    assert analysis.metric("transport_blocks").materialize() == 8
    copied = analysis.received_iq[0].materialize()
    assert copied.device.type == "cpu"
    assert copied is not accepted.raw_receive_samples


def test_error_rate_stays_tensor_backed_until_materialized() -> None:
    analysis = analyze_result(_accepted(), channel="pusch")
    rate = analysis.error_rate(
        errors="transport_block_errors",
        total="transport_blocks",
        name="bler",
    )
    assert isinstance(rate.rate.value, torch.Tensor)
    assert rate.rate.materialize() == pytest.approx(0.125)


def test_sweep_preserves_named_snr_lane_order() -> None:
    points = (
        _Point(-1.0, _accepted()),
        _Point(0.0, _accepted()),
        _Point(1.0, _accepted()),
    )
    sweep = analyze_snr_sweep(points, channel="pusch")
    assert sweep.layout.axes.names == ("snr_offset_db",)
    assert tuple(lane.value("snr_offset_db") for lane in sweep.layout.lanes) == (
        -1.0,
        0.0,
        1.0,
    )
    assert len(sweep.metric("transport_blocks")) == 3


def test_allocation_result_uses_the_same_analysis_contract() -> None:
    accepted = _accepted()
    allocation = AllocationResult(
        allocation_id="pusch-0",
        channel="pusch",
        ue_id="ue-0",
        radio_link_id="link-0",
        accepted=accepted,
    )
    assert allocation.analysis.received_iq[0].tensor is accepted.raw_receive_samples


def test_evm_computes_on_the_input_device_without_scalar_materialization() -> None:
    reference = torch.tensor([1 + 0j, 1 + 0j], dtype=torch.complex128)
    observed = torch.tensor([1 + 0j, 2 + 0j], dtype=torch.complex128)
    result = evm(reference, observed)
    assert isinstance(result.rms.value, torch.Tensor)
    assert result.rms.value.device == reference.device
    assert result.rms.materialize() == pytest.approx(2**-0.5)


def test_evm_rejects_implicit_device_or_shape_reconciliation() -> None:
    with pytest.raises(ValueError, match="same shape"):
        evm(torch.ones(2), torch.ones(3))


@pytest.mark.gpu
def test_analysis_views_preserve_cuda_residency_until_materialized() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    iq = torch.ones(4, dtype=torch.complex64, device="cuda:0")
    accepted = _Accepted(
        raw_receive_samples=iq,
        channel_matrix=torch.eye(2, dtype=torch.complex64, device="cuda:0"),
        receiver=_Receiver(
            _Estimate(torch.ones((2, 2), dtype=torch.complex64, device="cuda:0")),
            torch.ones((), dtype=torch.int64, device="cuda:0"),
            torch.full((), 8, dtype=torch.int64, device="cuda:0"),
        ),
    )
    analysis = analyze_result(accepted, channel="pusch")
    assert analysis.received_iq[0].tensor is iq
    assert analysis.received_iq[0].device.type == "cuda"
    rate = analysis.error_rate(
        errors="transport_block_errors",
        total="transport_blocks",
        name="bler",
    )
    assert rate.rate.device is not None
    assert rate.rate.device.type == "cuda"
    assert rate.rate.materialize() == pytest.approx(0.125)


def test_channel_workflows_share_the_analysis_contract() -> None:
    iq = torch.ones(2, dtype=torch.complex64)
    matrix = torch.eye(1, dtype=torch.complex64)
    offset = torch.zeros((), dtype=torch.int64)
    prach = PrachCaseResult(
        config=None,
        transmitters=(),
        channel_matrices=(matrix,),
        clean_receive_samples=iq,
        noise_samples=iq,
        raw_receive_samples=iq,
        occasions=(),
        fapi_occasions=(),
        rng_final_offset=offset,
    )  # type: ignore[arg-type]
    pucch = PucchCaseResult(
        config=None,
        transmitters=(),
        channel_matrices=(matrix,),
        clean_receive=iq,
        noise=iq,
        raw_receive=iq,
        raw_prach_receive=None,
        detector_input=iq,
        detections=(),
        rng_final_offset=offset,  # type: ignore[arg-type]
    )
    srs = SrsCaseResult(
        config=None,
        transmitters=(),
        channel_matrices=(matrix,),
        clean_receive=iq,
        noise=iq,
        raw_receive=iq,
        raw_prach_receive=iq,
        detector_input=iq,
        cuphy_outputs=(),
        artifact_cuphy_outputs=None,
        cuphy_parameters=(),
        cuphy_cell_parameters=None,
        cuphy_detector_input=iq,
        detections=(),
        rng_final_offset=offset,
        estimate_generation=0,  # type: ignore[arg-type]
    )
    pdsch = PdschCaseResult(
        case_id=3201,
        passed=True,
        detected=True,
        detection_error_count=0,
        resource_grid=iq,
        simulator_result=object(),
        rng_final_offset=0,
    )
    ssb = SsbCaseResult(
        case_id=1001,
        passed=True,
        detected=True,
        detection_error_count=0,
        resource_grid=iq,
        frame_grid=iq,
        simulator_result=object(),
        rng_final_offset=0,
    )
    pdcch = PdcchCaseResult(
        case_id=2001,
        passed=True,
        detected=True,
        detection_error_count=0,
        resource_grid=iq,
        simulator_result=object(),
        rng_final_offset=0,
    )
    csirs = CsirsCaseResult(
        case_id=4001,
        passed=True,
        detected=True,
        detection_error_count=0,
        resource_grid=iq,
        simulator_result=object(),
        rng_final_offset=0,
    )
    dlmix = DlMixCaseResult(
        case_id=100,
        passed=True,
        detected=True,
        detection_error_count=0,
        resource_grid=iq,
        simulator_result=object(),
        execution_scope="direct",
    )
    bfw = BfwCaseResult(
        config=None,
        estimate_buffers=(iq,),
        channel_truth=(matrix,),
        groups=(),
        rng_final_offset=offset,
        result_generation=0,
    )  # type: ignore[arg-type]
    mixed = MixedUlPlanResult(
        tx_outputs=(),
        ue_signals=(),
        link_outputs=(),
        ru_aggregate=RuAggregate("ru-0", (), regular_grid=iq, noise=iq),
        rx_inputs=(ChannelRxInput("pusch-0", "pusch", regular_grid=iq),),
        rng_final_offset=offset,
    )
    runsim = RunSimCaseResult(SimpleNamespace(raw_receive_samples=iq, detected=True))

    for result, channel in (
        (prach, "prach"),
        (pucch, "pucch"),
        (srs, "srs"),
        (bfw, "bfw"),
        (pdsch, "pdsch"),
        (ssb, "ssb"),
        (pdcch, "pdcch"),
        (csirs, "csirs"),
        (dlmix, "dlmix"),
        (mixed, "ulmix"),
        (runsim, "runsim"),
    ):
        assert result.analysis.channel == channel
        assert result.analysis.tensors
    assert prach.analysis.received_iq
    assert pucch.analysis.received_iq
    assert srs.analysis.received_iq
    assert bfw.analysis.channel_estimates
    assert bfw.analysis.channel_truth
    assert mixed.analysis.received_iq
    assert runsim.analysis.received_iq
