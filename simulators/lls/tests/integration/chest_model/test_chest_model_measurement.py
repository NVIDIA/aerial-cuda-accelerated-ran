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

"""Production transmit/estimate/metric seams and controlled truth projection."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.chest_model.config import CampaignConfig, make_pusch_config
from aerial_lls.chest_model.dmrs import (
    measure_pusch_channel_estimation,
    prepare_slot_inputs,
)
from aerial_lls.pusch.receiver_performance import (
    _estimate_channels,
    _measure_pusch_performance_channel_estimation_error,
    prepare_performance_channel_estimators,
)


def _config(**changes):
    options = dict(
        families=("dmrs",),
        bs_rx=(4,),
        precision="fp64",
        drops=1,
        bootstrap_replicates=32,
    )
    options.update(changes)
    return CampaignConfig(**options)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("normalize", [True, False])
def test_physical_propagation_and_genie_truth_have_one_layer_scaling(layers, normalize):
    study = _config(
        channel_model="awgn", layers=(layers,), resource_blocks=4, slots_per_drop=1
    )
    case = make_pusch_config(study, layers=layers, estimator="ms-mmse", slot_index=0)
    case = replace(case, normalize_power_over_layers=normalize)
    h = (
        torch.arange(1, 4 * layers + 1, dtype=torch.float64)
        .reshape(4, layers)
        .to(torch.complex128)
    )
    response = h[:, :, None, None].expand(4, layers, 48, 14)
    inputs = prepare_slot_inputs(
        study, case, response, channel="awgn", drop=0, slot_index=0
    )
    expected = torch.einsum("rtks,kst->ksr", response, inputs.transmit.resource_grid)
    torch.testing.assert_close(inputs.clean_grid, expected)
    torch.testing.assert_close(
        inputs.genie_channel_symbols, response / (layers**0.5 if normalize else 1)
    )
    again = prepare_slot_inputs(
        study, case, response, channel="awgn", drop=0, slot_index=0
    )
    assert torch.equal(inputs.standard_noise, again.standard_noise)
    assert torch.equal(inputs.transmit.resource_grid, again.transmit.resource_grid)


def test_dft_truth_projection_averages_dmrs_symbols_before_error(monkeypatch):
    study = _config(resource_blocks=4, slots_per_drop=1)
    base = make_pusch_config(study, layers=1, estimator="dft", slot_index=0)
    case = replace(base, dmrs=replace(base.dmrs, symbols=(3, 4), max_length=2))
    truth = torch.ones((4, 1, 48, 14), dtype=torch.complex128)
    truth[..., 2] = 2
    truth[..., 3] = 4
    estimated = SimpleNamespace(
        estimate=torch.full((4, 1, 48), 3.0, dtype=torch.complex128)
    )
    monkeypatch.setattr(
        "aerial_lls.chest_model.dmrs._estimate_channels",
        lambda **kwargs: (estimated,),
    )
    _, error, reference = measure_pusch_channel_estimation(
        case,
        torch.zeros((48, 14, 4), dtype=torch.complex128),
        torch.ones((24, 2), dtype=torch.complex128),
        truth,
        channel_estimators=(),
    )
    assert error.item() == 0
    assert reference.item() == 4 * 48 * 9


@pytest.mark.parametrize("estimator", ["ms-mmse", "dft", "rkhs"])
def test_measurement_matches_production_helpers_on_identical_inputs(estimator):
    study = _config(
        channel_model="awgn", layers=(2,), resource_blocks=4, slots_per_drop=1
    )
    case = make_pusch_config(study, layers=2, estimator=estimator, slot_index=0)
    response = torch.ones((4, 2, 48, 14), dtype=torch.complex128)
    inputs = prepare_slot_inputs(
        study, case, response, channel="awgn", drop=0, slot_index=0
    )
    prepared = prepare_performance_channel_estimators(
        case, device="cpu", complex_dtype=torch.complex128
    )
    from aerial_lls.channel import apply_awgn_standard

    noise, receive = apply_awgn_standard(inputs.clean_grid, 6.0, inputs.standard_noise)
    estimates = _estimate_channels(
        case, receive, inputs.transmit.trace["dmrs_sequence"], prepared
    )
    _, error, reference, _ = _measure_pusch_performance_channel_estimation_error(
        case,
        receive,
        tuple(value.estimate for value in estimates),
        inputs.genie_channel_symbols,
    )
    measured, measured_error, measured_reference = measure_pusch_channel_estimation(
        case,
        receive,
        inputs.transmit.trace["dmrs_sequence"],
        inputs.genie_channel_symbols,
        channel_estimators=prepared,
    )
    assert measured_error.item() == error.item()
    assert measured_reference.item() == reference.item()
    for actual, expected in zip(measured, estimates, strict=True):
        torch.testing.assert_close(actual.estimate, expected.estimate)
    # Standard noise remains paired when only its requested SNR changes.
    high_noise, _ = apply_awgn_standard(inputs.clean_grid, 12.0, inputs.standard_noise)
    torch.testing.assert_close(high_noise, noise * 10 ** (-0.3))
