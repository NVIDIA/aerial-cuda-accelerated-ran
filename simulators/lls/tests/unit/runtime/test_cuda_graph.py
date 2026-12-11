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

"""Raw CUDA-graph capture, replay, fallback, and reset tests."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import CudaGraphRunner, PerformanceGraphCache, RuntimeTelemetry
from aerial_lls.runtime.channel_graph_cache import (
    bind_channel_graph_cache,
    reset_active_channel_graph_cache,
)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("stable_inputs", [False, True], ids=["copied", "stable"])
@pytest.mark.parametrize(
    "nondefault_producer", [False, True], ids=["default", "producer"]
)
@pytest.mark.parametrize(
    "explicit_capture_stream", [False, True], ids=["implicit", "explicit"]
)
def test_replay_waits_for_delayed_input_producer(
    stable_inputs, nondefault_producer, explicit_capture_stream
) -> None:
    device = torch.device("cuda:0")
    inputs = torch.ones(4, device=device)
    runner = CudaGraphRunner(
        lambda value: value + 1,
        warmup=1,
        stable_inputs=stable_inputs,
        stream=torch.cuda.Stream(device=device) if explicit_capture_stream else None,
    )
    torch.testing.assert_close(runner(inputs), torch.full_like(inputs, 2))
    producer = (
        torch.cuda.Stream(device=device)
        if nondefault_producer
        else torch.cuda.default_stream(device)
    )
    producer.wait_stream(torch.cuda.current_stream(device))
    try:
        # Repeated updates expose both missing producer dependencies and stale
        # staging buffers. Clone on the caller stream to verify publication too.
        for value in (9, 0, 5):
            with torch.cuda.stream(producer):
                torch.cuda._sleep(30_000_000)
                inputs.fill_(value)
                result = runner(inputs).clone()
            producer.synchronize()
            torch.testing.assert_close(result, torch.full_like(inputs, value + 1))
        assert runner.telemetry.snapshot().counters["graph_capture_count"] == 1
    finally:
        producer.synchronize()
        runner.reset()


def test_active_channel_graph_cache_resets_at_campaign_boundary() -> None:
    runner = CudaGraphRunner(lambda tree: tree, warmup=0)
    cache = {(id(runner), ("graph", "test")): runner}

    with bind_channel_graph_cache(cache):
        reset_active_channel_graph_cache()

    assert cache == {}
    assert runner.telemetry.snapshot().counters["graph_reset_count"] == 1


def test_cuda_graph_fails_closed_on_cpu() -> None:
    runner = CudaGraphRunner(lambda tree: tree, warmup=0)
    with pytest.raises(ValueError, match="requires every input tensor"):
        runner(torch.ones(2))


def test_cuda_graph_cpu_fallback_is_explicit_and_counted() -> None:
    telemetry = RuntimeTelemetry()
    runner = CudaGraphRunner(
        lambda tree: tree["x"] + 1,
        telemetry=telemetry,
        warmup=0,
        allow_fallback=True,
    )
    output = runner({"x": torch.tensor([1.0])})
    torch.testing.assert_close(output, torch.tensor([2.0]))
    counters = telemetry.snapshot().counters
    assert counters["graph_fallback_count"] == 1
    assert counters["cpu_fallback_count"] == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_replays_nested_inputs_with_stable_outputs() -> None:
    device = torch.device("cuda:0")
    telemetry = RuntimeTelemetry()

    def function(tree):
        return {
            "sum": tree["x"] + tree["bias"],
            "nested": (tree["x"] * 2.0,),
        }

    runner = CudaGraphRunner(function, telemetry=telemetry, warmup=1)
    first = runner(
        {
            "x": torch.arange(4, device=device, dtype=torch.float32),
            "bias": torch.ones(4, device=device, dtype=torch.float32),
        }
    )
    first_sum = first["sum"].clone()
    output_ptr = first["sum"].data_ptr()
    second = runner(
        {
            "x": torch.full((4,), 3.0, device=device),
            "bias": torch.full((4,), 0.5, device=device),
        }
    )
    torch.testing.assert_close(
        first_sum, torch.arange(4, device=device, dtype=torch.float32) + 1
    )
    torch.testing.assert_close(second["sum"], torch.full((4,), 3.5, device=device))
    torch.testing.assert_close(
        second["nested"][0], torch.full((4,), 6.0, device=device)
    )
    assert second["sum"].data_ptr() == output_ptr
    assert runner.captured
    counters = telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 1
    assert counters["graph_replay_count"] == 2
    assert counters["graph_warmup_count"] == 1
    with pytest.raises(ValueError, match="changed after capture"):
        runner(
            {"x": torch.ones(5, device=device), "bias": torch.ones(5, device=device)}
        )
    runner.reset()
    assert not runner.captured


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_replaces_explicit_default_capture_stream() -> None:
    device = torch.device("cuda:0")
    runner = CudaGraphRunner(
        lambda tree: tree + 1,
        warmup=1,
        stream=torch.cuda.default_stream(device),
    )

    first = runner(torch.ones(4, device=device)).clone()
    second = runner(torch.full((4,), 2.0, device=device)).clone()

    torch.testing.assert_close(first, torch.full((4,), 2.0, device=device))
    torch.testing.assert_close(second, torch.full((4,), 3.0, device=device))
    assert runner.captured
    assert runner.telemetry.snapshot().counters["graph_capture_count"] == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_registered_rng_draws_fresh_values_per_replay() -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(7201)

    def function(tree):
        return tree + torch.rand(
            tree.shape,
            dtype=tree.dtype,
            device=tree.device,
            generator=generator,
        )

    runner = CudaGraphRunner(function, warmup=1, rng_generator=generator)
    inputs = torch.zeros(16, device=device)
    first = runner(inputs).clone()
    second = runner(inputs).clone()
    assert not torch.equal(first, second)
    counters = runner.telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 1
    assert counters["graph_replay_count"] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_performance_graph_cache_is_signature_bounded_and_resettable() -> None:
    device = torch.device("cuda:0")
    telemetry = RuntimeTelemetry()
    stream = torch.cuda.Stream(device=device)
    cache = PerformanceGraphCache(
        telemetry=telemetry,
        stream=stream,
        warmup=1,
        counter_prefix="test",
    )

    first = cache.execute(
        "even", lambda value: value + 1, torch.ones(4, device=device)
    ).clone()
    second = cache.execute(
        "even", lambda value: value + 1, torch.full((4,), 2.0, device=device)
    ).clone()
    third = cache.execute(
        "odd", lambda value: value * 2, torch.ones(4, device=device)
    ).clone()

    torch.testing.assert_close(first, torch.full((4,), 2.0, device=device))
    torch.testing.assert_close(second, torch.full((4,), 3.0, device=device))
    torch.testing.assert_close(third, torch.full((4,), 2.0, device=device))
    assert cache.signature_count == 2
    assert telemetry.snapshot().counters["test_graph_signature_count"] == 2
    cache.close()
    assert cache.signature_count == 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_performance_graph_cache_rejects_signature_growth() -> None:
    device = torch.device("cuda:0")
    telemetry = RuntimeTelemetry()
    cache = PerformanceGraphCache(
        telemetry=telemetry,
        stream=torch.cuda.Stream(device=device),
        warmup=0,
        counter_prefix="bounded",
        max_signatures=1,
    )
    cache.execute("first", lambda value: value + 1, torch.ones(1, device=device))
    with pytest.raises(RuntimeError, match="signature limit 1 exceeded"):
        cache.execute("second", lambda value: value + 2, torch.ones(1, device=device))
    assert telemetry.snapshot().counters["bounded_graph_signature_limit_count"] == 1
    cache.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_performance_graph_cache_explicit_unbounded_policy_retains_manual_capacity():
    """PUSCH can share runner ownership without adopting bounded cache policy."""
    device = torch.device("cuda:0")
    telemetry = RuntimeTelemetry()
    cache = PerformanceGraphCache(
        telemetry=telemetry,
        stream=torch.cuda.Stream(device=device),
        warmup=0,
        counter_prefix="manual",
        max_signatures=1,
        max_memory_bytes=1,
        bounded=False,
        enforce_owner=False,
    )
    inputs = torch.ones(4, device=device)
    for key in ("first", "second"):
        output = cache.execute(key, lambda value: value + 1, inputs, warmup=1)
        torch.testing.assert_close(output, inputs + 1)
    assert cache.signature_count == 2
    assert telemetry.snapshot().counters["manual_graph_signature_count"] == 2
    cache.reset()
    assert cache.signature_count == 0
    assert telemetry.snapshot().counters["graph_reset_count"] == 2
