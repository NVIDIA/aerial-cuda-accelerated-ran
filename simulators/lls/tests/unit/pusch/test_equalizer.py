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

"""Failed equalization must not publish accepted tensors, including on replay."""

from types import SimpleNamespace as Namespace

import pytest
import torch

from aerial_lls.pusch import equalizer
from aerial_lls.runtime.cuda_graph import CudaGraphRunner
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def _inputs(device, *, irc=False):
    config = Namespace(
        allocation=Namespace(
            rb_size=2, start_prb_one_based=1, layers=1, data_symbols=(1,)
        ),
        carrier=Namespace(subcarriers=24),
        receiver=Namespace(irc_enabled=irc, subslot_processing_option=0),
    )
    values = {
        "grid": torch.ones((24, 14, 2), dtype=torch.complex128, device=device),
        "channel": torch.ones((2, 1, 24), dtype=torch.complex128, device=device),
        "covariance": torch.eye(2, dtype=torch.complex128, device=device)[
            :, :, None, None
        ].repeat(1, 1, 2, 1),
        "noise": torch.tensor(0.5, dtype=torch.float64, device=device),
    }
    return config, values


def _equalize(config, values, **options):
    return equalizer.equalize_pusch_mmse(
        config,
        values["grid"],
        values["channel"],
        values["covariance"],
        values["noise"],
        **options,
    )


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return request.param


@pytest.mark.parametrize("noise", [0.0, -1.0, -2.0, float("nan"), float("inf")])
def test_equalizer_rejects_invalid_noise(device, noise):
    config, values = _inputs(device)
    values["noise"].fill_(noise)
    with pytest.raises(ValueError, match="noise_variance"):
        _equalize(config, values)


@pytest.mark.parametrize(
    "backend,fast", [("original", True), ("graph", True), ("graph", False)]
)
def test_equalizer_rejects_nonpd_page_even_with_finite_outputs(device, backend, fast):
    config, values = _inputs(device, irc=True)
    values["covariance"][0, 0, 1, 0] = -1
    originals = {key: value.clone() for key, value in values.items()}
    with RuntimeConfig.create(
        device=device, fidelity="exact", precision="fp64", backend=backend
    ).activated():
        with pytest.raises(torch.linalg.LinAlgError, match="cholesky.*page"):
            _equalize(config, values, fast=fast)
    for key, value in values.items():
        torch.testing.assert_close(value, originals[key], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["grid", "channel", "covariance"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_equalizer_rejects_nonfinite_inputs(device, name, bad):
    config, values = _inputs(device, irc=True)
    values[name].reshape(-1)[0] = complex(bad, 0)
    with pytest.raises(ValueError, match="nonfinite"):
        _equalize(config, values, fast=True)


@pytest.mark.parametrize("include_tv_residual", [False, True])
def test_healthy_equalizer_retains_tensor_tuple_contract(device, include_tv_residual):
    config, values = _inputs(device)
    output = _equalize(config, values, include_tv_residual=include_tv_residual)
    assert type(output) is tuple
    assert len(output) == (4 if include_tv_residual else 3)
    assert all(torch.isfinite(value).all() for value in output)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("irc,fast", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("start_failed", [False, True])
def test_equalizer_failure_does_not_survive_successful_replay(irc, fast, start_failed):
    config, values = _inputs("cuda", irc=irc)
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(caller),
        RuntimeConfig.create(
            device="cuda", fidelity="exact", precision="fp64", backend="graph"
        ).activated(),
    ):
        reference = tuple(
            value.clone() for value in _equalize(config, values, fast=fast)
        )
        runner = CudaGraphRunner(
            lambda current: _equalize(config, current, fast=fast),
            stream=caller,
            warmup=0,
        )
        try:
            states = (False, True, False) if start_failed else (True, False, True)
            for healthy in states:
                values["noise"].fill_(0.5 if healthy else 0)
                values["covariance"][0, 0, 1, 0] = 1 if healthy else -1
                if healthy:
                    output = runner(values)
                    for actual, wanted in zip(output, reference, strict=True):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                else:
                    with pytest.raises((ValueError, torch.linalg.LinAlgError)):
                        runner(values)
            assert runner.telemetry.snapshot().counters["graph_capture_count"] == 1
        finally:
            caller.synchronize()
            runner.reset()


@pytest.mark.parametrize("operation", ["inverse", "solve"])
def test_singular_operation_status_retains_failing_page(device, operation):
    checks = equalizer._PuschEqualizerChecks()
    matrices = torch.eye(2, dtype=torch.complex128, device=device).repeat(2, 1, 1)
    matrices[1].zero_()
    if operation == "inverse":
        equalizer._checked_pusch_inverse(matrices, checks, "test.inverse")
    else:
        equalizer._checked_pusch_solve(
            matrices, torch.ones_like(matrices), checks, "test.solve"
        )
    with pytest.raises(torch.linalg.LinAlgError, match=rf"test\.{operation}.*page.*1"):
        checks.validate()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_equalizer_rejects_raw_cuda_graph_capture_without_completion_owner() -> None:
    config, values = _inputs("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        RuntimeConfig.create(
            device="cuda", fidelity="exact", precision="fp64", backend="graph"
        ).activated(),
    ):
        # Warm device-index caches and linear algebra before capture. Capture
        # rejection must exercise the completion-owner guard, not lazy setup.
        _equalize(config, values)
        graph = torch.cuda.CUDAGraph()
        try:
            with pytest.raises(
                RuntimeError,
                match="PUSCH status validation requires CudaGraphRunner completion",
            ):
                with torch.cuda.graph(graph, stream=stream):
                    _equalize(config, values)
        finally:
            stream.synchronize()
            graph.reset()
