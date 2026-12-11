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

"""Regularized ZF precoding and post-RZF SINR, shared by both schedulers.

The two properties the RAT 1 phases depend on are that one layer collapses to
max-ratio beamforming with the regularization cancelling out, and that
collinear layers self-limit through leakage instead of being rejected by a
condition-number rule.

Greedy's behaviour is guarded by its own suite and the WP0b tripwire, not
here; what this file adds on that front is only that greedy still shares this
code and that its cached-Gram path is honoured.
"""

from __future__ import annotations

import math

import pytest
import torch

from aerial_sls.scheduler.precoding import post_rzf_sinr, rzf_precoder, rzf_sinr

COMPLEX = torch.complex64

_ALPHA = 1e-2
_PORTS = 4
_TEST_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.slow,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ],
    ),
]


def _unit(*values: complex) -> torch.Tensor:
    vector = torch.tensor(values, dtype=COMPLEX)
    return vector / vector.abs().pow(2).sum().sqrt()


def _gain(h_eff: torch.Tensor) -> float:
    return float(h_eff.abs().pow(2).sum())


def test_one_layer_is_max_ratio_and_ignores_the_regularization() -> None:
    h_eff = (10.0 * _unit(1, 2j, -1, 0.5)).reshape(_PORTS, 1)

    weak, strong = (
        rzf_precoder(h_eff, regularization=1e-6),
        rzf_precoder(h_eff, regularization=10.0),
    )
    matched = h_eff / h_eff.abs().pow(2).sum().sqrt()

    torch.testing.assert_close(weak, matched)
    torch.testing.assert_close(weak, strong)
    # No interferer, so the SINR is just the channel gain.
    sinr = post_rzf_sinr(h_eff, weak)
    assert float(sinr) == pytest.approx(_gain(h_eff), rel=1e-5)


def test_orthogonal_layers_leak_nothing_and_split_power() -> None:
    gain = 100.0
    h_eff = math.sqrt(gain) * torch.stack([_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)], dim=-1)

    _, sinr = rzf_sinr(h_eff, regularization=_ALPHA)

    # Half the gain each: unit total power split across two layers, no cross-talk.
    torch.testing.assert_close(sinr, torch.full((2,), gain / 2), rtol=1e-4, atol=0)


def test_collinear_layers_self_limit_instead_of_being_rejected() -> None:
    beam = 100.0 * _unit(1, 1j, 0, 0)
    collinear = torch.stack([beam, beam], dim=-1)
    orthogonal = 100.0 * torch.stack([_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)], dim=-1)

    _, collinear_sinr = rzf_sinr(collinear, regularization=_ALPHA)
    _, orthogonal_sinr = rzf_sinr(orthogonal, regularization=_ALPHA)

    # Leakage equals the desired term, so SINR cannot exceed 0 dB however
    # strong the channel is -- the pairing test rejects the pair on its own.
    assert float(collinear_sinr.max()) < 1.0
    assert float(collinear_sinr.max()) < float(orthogonal_sinr.min()) / 100
    assert torch.isfinite(collinear_sinr).all()


def test_regularization_changes_sinr_for_correlated_layers() -> None:
    h_eff = 10.0 * torch.stack([_unit(1, 0, 0, 0), _unit(0.8, 0.6, 0, 0)], dim=-1)

    _, weak = rzf_sinr(h_eff, regularization=1e-4)
    _, strong = rzf_sinr(h_eff, regularization=1.0)

    assert not torch.allclose(weak, strong)


def test_precoder_carries_unit_total_power() -> None:
    torch.manual_seed(0)
    h_eff = torch.randn(_PORTS, 3, dtype=COMPLEX)

    precoder = rzf_precoder(h_eff, regularization=_ALPHA)

    assert float(precoder.abs().pow(2).sum()) == pytest.approx(1.0, rel=1e-5)


def test_weight_scales_the_desired_term() -> None:
    torch.manual_seed(1)
    h_eff = torch.randn(_PORTS, 2, dtype=COMPLEX)
    precoder = rzf_precoder(h_eff, regularization=_ALPHA)

    unweighted = post_rzf_sinr(h_eff, precoder)
    weighted = post_rzf_sinr(h_eff, precoder, weight=torch.tensor([2.0, 0.5]))

    torch.testing.assert_close(weighted, unweighted * torch.tensor([2.0, 0.5]))


def test_batched_matches_the_looped_matrix_form() -> None:
    torch.manual_seed(2)
    h_eff = torch.randn(5, 2, _PORTS, 2, dtype=COMPLEX)

    precoder, sinr = rzf_sinr(h_eff, regularization=_ALPHA)

    for i in range(h_eff.shape[0]):
        for j in range(h_eff.shape[1]):
            one_precoder, one_sinr = rzf_sinr(h_eff[i, j], regularization=_ALPHA)
            torch.testing.assert_close(precoder[i, j], one_precoder)
            torch.testing.assert_close(sinr[i, j], one_sinr)


@pytest.mark.parametrize(
    "regularization", [0.0, -1e-6, -1.0, float("inf"), float("-inf"), float("nan")]
)
def test_regularization_must_be_positive_and_finite(regularization: float) -> None:
    h_eff = torch.eye(_PORTS, 2, dtype=COMPLEX)

    with pytest.raises(ValueError, match="must be positive and finite"):
        rzf_precoder(h_eff, regularization=regularization)


def test_input_is_not_mutated() -> None:
    torch.manual_seed(4)
    h_eff = torch.randn(_PORTS, 2, dtype=COMPLEX)
    original = h_eff.clone()

    rzf_sinr(h_eff, regularization=_ALPHA)

    torch.testing.assert_close(h_eff, original)


def _svd_trace_reference(
    h_eff: torch.Tensor, coefficient: float, *, average_layer_power: bool = False
) -> torch.Tensor:
    """Compute a double-precision reference from the channel's SVD."""
    channel = h_eff.detach().cpu().to(torch.complex128)
    left, singular_values, right = torch.linalg.svd(channel, full_matrices=False)
    loading = coefficient * singular_values.square().sum()
    if average_layer_power:
        loading /= channel.shape[-1]
    gains = singular_values / (singular_values.square() + loading)
    precoder = (left * gains.unsqueeze(0)) @ right
    column_norms = torch.linalg.vector_norm(precoder, dim=0)
    return precoder / (column_norms * math.sqrt(channel.shape[-1])).unsqueeze(0)


def _correlated_channel(device: str) -> torch.Tensor:
    """Return three unequal, nonorthogonal layer channels."""
    return torch.tensor(
        [[4, 3 + 1j, 1j], [0, 2, 2], [1j, 0, 1], [0, 1j, 0]],
        dtype=torch.complex64,
        device=device,
    )


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_trace_loading_stabilizes_high_power_collinear_complex64_layers(device: str) -> None:
    """Compare collinear high-power layers against a double-precision reference.

    Args:
        device: Tensor device, ``"cpu"`` or ``"cuda"``.
    """
    phases = torch.linspace(-math.pi, math.pi, 64, device=device)
    beam = torch.polar(torch.ones_like(phases) / 8, phases).to(torch.complex64)
    gains = torch.tensor([2662.0, 12526.0], device=device).sqrt()
    channel = beam[:, None] * gains

    precoder = rzf_precoder(channel, _ALPHA)
    expected = _svd_trace_reference(channel, _ALPHA).to(device=device, dtype=channel.dtype)

    assert torch.isfinite(precoder).all()
    assert precoder.dtype == channel.dtype
    assert precoder.device == channel.device
    torch.testing.assert_close(precoder, expected, rtol=5e-5, atol=5e-6)
    torch.testing.assert_close(
        precoder.abs().square().sum(dim=0),
        torch.full((2,), 0.5, device=device),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_regularization_uses_total_layer_power_instead_of_average_layer_power(device: str) -> None:
    """Distinguish total-power loading from loading by average layer power.

    Args:
        device: Tensor device, ``"cpu"`` or ``"cuda"``.
    """
    channel = _correlated_channel(device)
    coefficient = 0.2

    precoder = rzf_precoder(channel, coefficient)
    expected = _svd_trace_reference(channel, coefficient).to(device=device, dtype=channel.dtype)
    average_reference = _svd_trace_reference(channel, coefficient, average_layer_power=True).to(
        device=device, dtype=channel.dtype
    )

    torch.testing.assert_close(precoder, expected, rtol=1e-5, atol=1e-6)
    assert torch.linalg.vector_norm(precoder - average_reference) > 0.05


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_normalized_precoder_is_invariant_to_common_channel_gain(device: str) -> None:
    """Preserve normalized beams when every channel column has the same gain change.

    Args:
        device: Tensor device, ``"cpu"`` or ``"cuda"``.
    """
    channel = _correlated_channel(device)
    expected = rzf_precoder(channel, _ALPHA)

    for amplitude in (1e-3, 1e3):
        precoder = rzf_precoder(amplitude * channel, _ALPHA)
        torch.testing.assert_close(precoder, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("fixture", ["scaled_correlated", "well_conditioned_scalar"])
def test_batched_trace_loading_preserves_cached_gram_and_layer_power(
    device: str, fixture: str
) -> None:
    """Preserve input tensors and equal layer power across batched cached-Gram inputs.

    Args:
        device: Tensor device, ``"cpu"`` or ``"cuda"``.
        fixture: Scaled correlated batch or independently seeded scalar channel.
    """
    if fixture == "well_conditioned_scalar":
        generator = torch.Generator().manual_seed(3)
        channels = torch.randn(_PORTS, 3, dtype=COMPLEX, generator=generator).to(device)
    else:
        channel = _correlated_channel(device)
        amplitudes = torch.tensor([[1e-3, 1, 1e3], [2, 3, 4]], device=device)
        channels = amplitudes[..., None, None] * channel
    gram = channels.mH @ channels
    original_channels, original_gram = channels.clone(), gram.clone()

    precoders = rzf_precoder(channels, _ALPHA, gram=gram)

    assert precoders.dtype == channels.dtype
    assert precoders.device == channels.device
    torch.testing.assert_close(channels, original_channels, rtol=0, atol=0)
    torch.testing.assert_close(gram, original_gram, rtol=0, atol=0)
    torch.testing.assert_close(
        precoders,
        rzf_precoder(channels, _ALPHA),
        rtol=2e-5,
        atol=2e-6,
    )
    torch.testing.assert_close(
        precoders.abs().square().sum(dim=-2),
        torch.full((*channels.shape[:-2], 3), 1 / 3, device=device),
        rtol=1e-5,
        atol=1e-6,
    )
    for channel, precoder in zip(
        channels.reshape(-1, _PORTS, 3), precoders.reshape(-1, _PORTS, 3), strict=True
    ):
        expected = _svd_trace_reference(channel, _ALPHA).to(device=device, dtype=channels.dtype)
        torch.testing.assert_close(precoder, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_zero_channel_in_batch_does_not_invalidate_usable_precoders(device: str) -> None:
    """Keep usable channels finite when an adjacent batch entry has zero power.

    Args:
        device: Tensor device, ``"cpu"`` or ``"cuda"``.
    """
    channel = _correlated_channel(device)
    channels = torch.stack([channel, torch.zeros_like(channel), 100 * channel])
    gram = channels.mH @ channels

    precoders = rzf_precoder(channels, _ALPHA, gram=gram)

    assert torch.isfinite(precoders).all()
    torch.testing.assert_close(precoders[1], torch.zeros_like(channel), rtol=0, atol=0)
    torch.testing.assert_close(
        post_rzf_sinr(channels[1], precoders[1]),
        torch.zeros(3, device=device),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        precoders[[0, 2]],
        rzf_precoder(channels[[0, 2]], _ALPHA),
        rtol=2e-5,
        atol=2e-6,
    )
