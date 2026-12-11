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

"""Post-LS callable replacement, including failure and shared-moment behavior."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.channel_estimator import (
    PuschChannelEstimator,
)


def _config(selector=1):
    base = pusch_gentv_case(7201).configs[0]
    return replace(
        base,
        carrier=replace(base.carrier, subcarriers=144),
        allocation=replace(
            base.allocation, rb_size=8, rb_start=2, start_prb_one_based=3
        ),
        receiver=replace(base.receiver, channel_estimator=selector),
    )


def _output(pilots, *, config):
    result = pilots.new_zeros(
        (pilots.shape[2], pilots.shape[1], config.carrier.subcarriers)
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    result[..., first : first + 12 * config.allocation.rb_size] = 2 + 1j
    return result


def _run(config, callback, *, device="cpu"):
    estimator = PuschChannelEstimator(config, device=device, ext_estimate_func=callback)
    grid = torch.full(
        (config.carrier.subcarriers, 14, 4),
        3 + 2j,
        dtype=torch.complex128,
        device=device,
    )
    sequence = torch.ones(
        (6 * config.allocation.rb_size, config.dmrs.max_length),
        dtype=grid.dtype,
        device=device,
    )
    return estimator, grid, sequence, estimator.run(grid, sequence)


@pytest.mark.parametrize("selector", [0, 1, 2, 4])
@pytest.mark.parametrize("bound", [False, True])
def test_callable_overrides_builtins_and_receives_unshifted_ls(
    selector, bound, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("a replacement must not initialize built-in filters")

    monkeypatch.setattr("aerial_lls.pusch.channel_estimator._legacy_filter", forbidden)
    monkeypatch.setattr(
        "aerial_lls.pusch.channel_estimator.PuschDftEstimator", forbidden
    )
    monkeypatch.setattr(
        "aerial_lls.pusch.channel_estimator.PuschRkhsEstimator", forbidden
    )
    calls = []

    def estimate(pilots, *, config):
        calls.append((pilots.clone(), config))
        return _output(pilots, config=config)

    class Model:
        def estimate(self, pilots, *, config):
            return estimate(pilots, config=config)

    config = _config(selector)
    estimator, grid, sequence, result = _run(
        config, Model().estimate if bound else estimate
    )
    assert len(calls) == 1
    pilots, received_config = calls[0]
    assert received_config is config
    assert pilots.shape == (48, 1, 4)
    assert torch.all(pilots == 3 + 2j)
    assert torch.equal(result.estimate, _output(pilots, config=config))
    assert result.delay_mean.item() == 0
    shared = (result.r0 * 2, result.r1 * 3)
    second = estimator.run_with_shared_moments(grid, sequence, result, shared)
    assert len(calls) == 1
    assert second.estimate is result.estimate
    assert torch.equal(second.r0, shared[0])
    assert torch.equal(second.r1, shared[1])


@pytest.mark.parametrize(
    "kind", ["not_tensor", "shape", "dtype", "nan", "inf", "padding"]
)
def test_malformed_output_is_rejected(kind):
    def estimate(pilots, *, config):
        value = _output(pilots, config=config)
        if kind == "not_tensor":
            return 42
        if kind == "shape":
            return value[..., :-1]
        if kind == "dtype":
            return value.to(torch.complex64)
        if kind == "padding":
            value[..., 0] = 1
        else:
            value[..., 24] = float(kind) if kind in ("nan", "inf") else value[..., 24]
        return value

    with pytest.raises((TypeError, ValueError), match="channel estimator"):
        _run(_config(), estimate)


@pytest.mark.parametrize("condition", ["per_prg", "transform", "type2", "max_length"])
def test_unsupported_custom_tensor_configuration_is_rejected(condition):
    config = _config()
    if condition == "per_prg":
        config = replace(config, per_prg_channel_estimation_enabled=True)
    elif condition == "transform":
        config = replace(config, transform_precoding=True)
    else:
        dmrs = (
            replace(config.dmrs, configuration_type=1)
            if condition == "type2"
            else replace(config.dmrs, max_length=2, symbols=(3, 4))
        )
        config = replace(config, dmrs=dmrs)
    with pytest.raises(ValueError, match="custom channel estimator"):
        _run(config, _output)


def test_inference_error_propagates():
    def broken(pilots, *, config):
        raise RuntimeError("example inference failed")

    with pytest.raises(RuntimeError, match="example inference failed"):
        _run(_config(), broken)


def test_noncallable_rejected_before_preparation():
    with pytest.raises(TypeError, match="callable"):
        PuschChannelEstimator(_config(), device="cpu", ext_estimate_func=42)


@pytest.mark.gpu
def test_result_device_must_match_pilots():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def wrong_device(pilots, *, config):
        return _output(pilots, config=config).cpu()

    with pytest.raises(ValueError, match="device"):
        _run(_config(), wrong_device, device="cuda:0")


def test_two_dmrs_positions_infer_once_and_report_shared_moments():
    from aerial_lls.pusch.receiver import _estimate_and_equalize_pusch

    base = _config()
    config = replace(
        base, dmrs=replace(base.dmrs, symbols=(3, 12), additional_position=1)
    )
    calls = []

    def estimate(pilots, *, config):
        calls.append(config.dmrs.symbols)
        return _output(pilots, config=config)

    estimators = tuple(
        PuschChannelEstimator(
            replace(config, dmrs=replace(config.dmrs, symbols=(symbol,))),
            device="cpu",
            ext_estimate_func=estimate,
        )
        for symbol in (3, 12)
    )
    grid = torch.full((144, 14, 4), 3 + 2j, dtype=torch.complex128)
    grid[:, 11] *= 2
    sequence = torch.ones((48, 2), dtype=grid.dtype)
    initial, _, final, _ = _estimate_and_equalize_pusch(
        sequence, config, estimators, 2, grid, False
    )
    assert calls == [(3,), (12,)]
    for result in final:
        assert result.delay_mean.item() == 0
        assert torch.equal(result.r0, (initial[0].r0 + initial[1].r0) / 2)
        assert torch.equal(result.r1, (initial[0].r1 + initial[1].r1) / 2)


@pytest.mark.parametrize(
    "selector,per_prg", [(0, False), (1, False), (2, False), (4, False), (1, True)]
)
def test_none_uses_the_exact_builtin_and_shared_moments(
    selector: int, per_prg: bool
) -> None:
    config = _config(selector)
    if per_prg:
        config = replace(config, per_prg_channel_estimation_enabled=True, prg_size=2)
    estimator, grid, sequence, result = _run(config, lambda *a, **kw: None)
    reference, _, _, builtin = _run(config, None)
    shared = (builtin.r0 * 1.5, builtin.r1 * 0.3)
    actual = estimator.run_with_shared_moments(grid, sequence, result, shared)
    expected = reference.run_with_shared_moments(grid, sequence, builtin, shared)
    for left, right in [(result, builtin), (actual, expected)]:
        for field in fields(left):
            assert torch.equal(getattr(left, field.name), getattr(right, field.name)), (
                field.name
            )
