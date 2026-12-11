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

"""BFW PRG batching preserves scalar mapping and serialized solve results."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.bfw import BfwCasePlan, resolve_gentv_case
from aerial_lls.bfw.config import BfwCaseConfig, BfwGroupConfig
from aerial_lls.bfw.workflow import build_synthetic_estimates
from aerial_lls.runtime import ExecutionPolicy


def _policy() -> ExecutionPolicy:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return ExecutionPolicy(
        device="cuda:0", fidelity="exact", precision="fp64", noise_backend="threefry"
    )


def test_channel_quantization_batches_prgs_without_batching_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.bfw import workflow

    policy = replace(_policy(), mode="eager", optimization_backend="original")
    config = resolve_gentv_case(9000)
    inputs = build_synthetic_estimates(config, policy)
    shapes = []
    inverse_shapes = []
    quantize = workflow.complex_fp16nv
    inverse = torch.linalg.inv_ex

    def observe(value: torch.Tensor, algorithm: int) -> torch.Tensor:
        shapes.append(tuple(value.shape))
        return quantize(value, algorithm)

    def observe_inverse(
        value: torch.Tensor, **kwargs: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inverse_shapes.append(tuple(value.shape))
        return inverse(value, **kwargs)

    monkeypatch.setattr(workflow, "complex_fp16nv", observe)
    monkeypatch.setattr(torch.linalg, "inv_ex", observe_inverse)
    plan = BfwCasePlan(config, policy)
    try:
        result = plan.run(inputs)
        for group in config.groups:
            assert (
                shapes.count(
                    (group.prb_group_count, group.layer_count, group.receive_antennas)
                )
                == 1
            )
        assert sum(len(shape) == 2 for shape in shapes) == sum(
            group.prb_group_count for group in config.groups
        )
        assert inverse_shapes == [
            (group.layer_count, group.layer_count)
            for group in config.groups
            for _ in range(group.prb_group_count)
        ]
        assert all(torch.isfinite(group.weights).all() for group in result.groups)
    finally:
        plan.close()


@pytest.mark.parametrize(
    "prg_size,start_prb,first,second",
    [
        (2, 0, (1, 1, 1, 1, 1, 1, 2, 2), (1, 1, 1, 1, 2, 3, 4, 4)),
        (8, 12, (3, 4, 4, 4, 4, 4, 4, 4), (4, 4, 4, 4, 4, 4, 4, 4)),
        (4, 1, (1, 1, 1, 2, 3, 4, 4, 4), (1, 1, 3, 4, 4, 4, 4, 4)),
    ],
)
@pytest.mark.parametrize("algorithm", [0, 1, 2])
def test_batched_channels_preserve_layer_mapping_clamps_and_quantization(
    prg_size: int,
    start_prb: int,
    first: tuple[int, ...],
    second: tuple[int, ...],
    algorithm: int,
) -> None:
    from aerial_lls.bfw.workflow import _group_channels
    from aerial_lls.channel import complex_fp16nv

    policy = _policy()
    config = resolve_gentv_case(9000)
    estimates = (
        replace(
            config.estimate_buffers[0],
            start_prb_group=1,
            start_valid_prg=2,
            valid_prg_count=4,
            prg_size=4,
        ),
        replace(
            config.estimate_buffers[1],
            start_prb_group=2,
            start_valid_prg=3,
            valid_prg_count=4,
            prg_size=2,
        ),
    )
    group = replace(
        config.groups[0],
        prb_group_count=8,
        layer_count=2,
        receive_antennas=3,
        ue_indices=(0, 1),
        ue_layer_indices=(1, 0),
        start_prb=start_prb,
        prg_size=prg_size,
    )
    config = replace(config, estimate_buffers=estimates, groups=(group,))
    values = torch.arange(6 * 4 * 2, device=policy.device).reshape(6, 4, 2)
    base = values.to(torch.float64) / 7
    buffers = (torch.complex(base, -base), torch.complex(base + 100, base / 3))
    expected = torch.stack(
        [
            torch.stack((buffers[0][i, :3, 1], buffers[1][j, :3, 0]))
            for i, j in zip(first, second, strict=True)
        ]
    )
    actual = _group_channels(
        group,
        config,
        buffers,
        torch.arange(group.prb_group_count, dtype=torch.float64, device=policy.device),
        torch.empty_like(expected),
    )
    assert torch.equal(actual, expected)
    assert all(channel.is_contiguous() for channel in actual)
    assert torch.equal(
        complex_fp16nv(actual, algorithm),
        torch.stack([complex_fp16nv(channel, algorithm) for channel in expected]),
    )


@pytest.mark.parametrize(
    "case_id,algorithm,normalization",
    [
        (9000, 0, 0),
        (9306, 1, 1),
        (9469, 2, 1),
    ],
)
@pytest.mark.parametrize("backend", ["original", "graph"])
def test_batched_channels_preserve_serial_reference_weights_and_rng(
    case_id: int,
    algorithm: int,
    normalization: int,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.bfw import workflow

    policy = replace(
        _policy(),
        optimization_backend=backend,
        mode="eager" if backend == "original" else "graph",
    )
    config = replace(
        resolve_gentv_case(case_id),
        fp16_algorithm=algorithm,
        power_normalization_algorithm=normalization,
    )
    inputs = build_synthetic_estimates(config, policy)

    def scalar_reference(
        group: BfwGroupConfig,
        config: BfwCaseConfig,
        buffers: tuple[torch.Tensor, ...],
        _prgs: torch.Tensor,
        _channels: torch.Tensor,
    ) -> torch.Tensor:
        channels = []
        for prg in range(group.prb_group_count):
            layers = []
            for index, layer in zip(
                group.ue_indices, group.ue_layer_indices, strict=True
            ):
                estimate = config.estimate_buffers[index]
                ratio = group.prg_size / estimate.prg_size
                candidate = (
                    group.start_prb / estimate.prg_size + ratio * prg + ratio // 2
                )
                absolute = min(
                    estimate.start_valid_prg + estimate.valid_prg_count - 1,
                    max(candidate, estimate.start_valid_prg),
                )
                local = int(absolute - estimate.start_prb_group)
                layers.append(buffers[index][local, : group.receive_antennas, layer])
            channels.append(torch.stack(layers))
        return torch.stack(channels)

    baseline = BfwCasePlan(config, policy)
    candidate = BfwCasePlan(config, policy)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(workflow, "_group_channels", scalar_reference)
            expected = baseline.run(inputs)
        actual = candidate.run(inputs)
        for left, right in zip(expected.groups, actual.groups, strict=True):
            assert torch.equal(left.weights, right.weights)
            assert torch.equal(left.minimum_sinr_db, right.minimum_sinr_db)
        assert torch.equal(expected.rng_final_offset, actual.rng_final_offset)
        assert torch.equal(baseline._stream.randn(8), candidate._stream.randn(8))
    finally:
        baseline.close()
        candidate.close()


def test_prepared_bfw_reuses_prg_indices_without_hot_path_arange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = replace(_policy(), mode="eager", optimization_backend="original")
    config = resolve_gentv_case(9000)
    inputs = build_synthetic_estimates(config, policy)
    plan = BfwCasePlan(config, policy)
    try:
        plan.prepare()

        def forbidden_arange(*args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("fixed PRG indices were rebuilt after preparation")

        monkeypatch.setattr(torch, "arange", forbidden_arange)
        first = plan.run(inputs)
        weights = tuple(group.weights.clone() for group in first.groups)
        second = plan.run(inputs)
        for actual, expected in zip(second.groups, weights, strict=True):
            assert torch.equal(actual.weights, expected)
    finally:
        plan.close()


def test_prepared_bfw_reuses_channel_storage_for_changed_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.bfw import workflow

    policy = replace(_policy(), mode="eager", optimization_backend="original")
    config = resolve_gentv_case(9000)
    inputs = build_synthetic_estimates(config, policy)
    plan = BfwCasePlan(config, policy)
    try:
        plan.prepare()
        storage = tuple(
            plan.workspace.tensor(f"channels.{group.group_index}")
            for group in config.groups
        )
        gather = workflow._group_channels

        def observe(*args: object) -> torch.Tensor:
            result = gather(*args)
            assert result.data_ptr() in {value.data_ptr() for value in storage}
            return result

        monkeypatch.setattr(workflow, "_group_channels", observe)
        first = plan.run(inputs)
        weights = tuple(group.weights.clone() for group in first.groups)
        changed = workflow.BfwEstimateInput(
            tuple(value.conj() for value in inputs.buffers), inputs.channel_truth
        )
        second = plan.run(changed)
        assert any(
            not torch.equal(group.weights, previous)
            for group, previous in zip(second.groups, weights, strict=True)
        )
        assert all(torch.isfinite(group.weights).all() for group in second.groups)
    finally:
        plan.close()
