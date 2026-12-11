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

"""Completion tokens guard eager producers as well as runtime-owned streams."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import DeviceRuntime, ExecutionPolicy


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("producer_kind", ["default", "caller", "runtime"])
@pytest.mark.parametrize("wait_kind", ["stream", "host"])
def test_completion_orders_delayed_producer(producer_kind: str, wait_kind: str) -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(
            device="cuda:0",
            fidelity="fast",
            precision="fp32",
            optimization_backend="graph" if producer_kind == "runtime" else "original",
        )
    )
    device = runtime.context.device
    try:
        produced = torch.zeros(1, device=device)
        torch.cuda.synchronize(device)
        if producer_kind == "runtime":
            producer = runtime.context.stream
            assert producer is not None
        elif producer_kind == "caller":
            producer = torch.cuda.Stream(device=device)
            assert runtime.context.stream is None
        else:
            # CUDA-DET-1.3: intentional coverage of the existing eager default stream.
            producer = torch.cuda.default_stream(device)
            assert runtime.context.stream is None
        consumer = torch.cuda.Stream(device=device)
        with torch.cuda.stream(producer):
            torch.cuda._sleep(100_000_000)
            produced.fill_(7)
        # An explicit runtime owner wins even when the caller changes streams.
        with torch.cuda.stream(consumer if producer_kind == "runtime" else producer):
            token = runtime.completion_token()
        assert token.state == "pending"
        if wait_kind == "stream":
            token.wait_on(consumer)
            with torch.cuda.stream(consumer):
                observed = produced.clone()
            consumer.synchronize()
        else:
            token.wait()
            observed = produced.clone()
        assert observed.item() == 7
        assert token.state == "released"
        counters = runtime.telemetry.snapshot().counters
        assert counters.get("result_completion_stream_wait_count", 0) == int(
            wait_kind == "stream"
        )
        assert counters.get("result_completion_wait_count", 0) == int(
            wait_kind == "host"
        )
        assert counters.get("explicit_synchronization_count", 0) == int(
            wait_kind == "host"
        )
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_eager_completion_event_reuse_preserves_waited_generations(monkeypatch) -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(
            device="cuda:0",
            fidelity="fast",
            precision="fp32",
            optimization_backend="original",
        )
    )
    try:
        producer = torch.cuda.Stream(device=runtime.context.device)
        consumer = torch.cuda.Stream(device=runtime.context.device)
        buffers, copies = [], []

        def reject_host_synchronization(*args, **kwargs) -> None:
            pytest.fail("record/wait_on must not synchronize the host")

        with monkeypatch.context() as no_host_wait:
            no_host_wait.setattr(torch.cuda, "synchronize", reject_host_synchronization)
            no_host_wait.setattr(
                torch.cuda.Event, "synchronize", reject_host_synchronization
            )
            no_host_wait.setattr(
                torch.cuda.Stream, "synchronize", reject_host_synchronization
            )
            for value in range(4):
                with torch.cuda.stream(producer):
                    produced = torch.empty(1, device=runtime.context.device)
                    torch.cuda._sleep(10_000_000)
                    produced.fill_(value)
                    token = runtime.completion_token()
                token.wait_on(consumer)
                with torch.cuda.stream(consumer):
                    copies.append(produced.clone())
                buffers.append(produced)
        consumer.synchronize()
        assert [copy.item() for copy in copies] == list(range(4))
        assert (
            runtime.telemetry.snapshot().counters["result_completion_stream_wait_count"]
            == 4
        )
        assert (
            runtime.telemetry.snapshot().counters.get("result_completion_wait_count", 0)
            == 0
        )
    finally:
        runtime.close()


def test_cpu_completion_remains_already_complete() -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(device="cpu", optimization_backend="original")
    )
    try:
        token = runtime.completion_token()
        assert token.state == "complete" and token.ready
        token.wait()
        assert (
            runtime.telemetry.snapshot().counters["completion_token_completed_count"]
            == 1
        )
        assert (
            runtime.telemetry.snapshot().counters.get(
                "completion_token_pending_count", 0
            )
            == 0
        )
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_discarded_eager_completion_does_not_poison_next_generation() -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(
            device="cuda:0",
            fidelity="fast",
            precision="fp32",
            optimization_backend="original",
        )
    )
    try:
        producer = torch.cuda.Stream(device=runtime.context.device)
        consumer = torch.cuda.Stream(device=runtime.context.device)
        with torch.cuda.stream(producer):
            produced = torch.empty(1, device=runtime.context.device)
            torch.cuda._sleep(10_000_000)
            produced.fill_(3)
            abandoned = runtime.completion_token()
            abandoned.discard()
            assert abandoned.state == "released"
            produced.fill_(7)
            accepted = runtime.completion_token()
        accepted.wait_on(consumer)
        with torch.cuda.stream(consumer):
            observed = produced.clone()
        consumer.synchronize()
        assert observed.item() == 7
        counters = runtime.telemetry.snapshot().counters
        assert counters["completion_token_discard_count"] == 1
        assert counters["result_completion_stream_wait_count"] == 1
        assert counters.get("result_completion_wait_count", 0) == 0
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_explicitly_synchronized_cuda_completion_remains_complete() -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(
            device="cuda:0",
            fidelity="fast",
            precision="fp32",
            optimization_backend="original",
        )
    )
    try:
        produced = torch.full((1,), 7, device=runtime.context.device)
        runtime.context.synchronize()
        token = runtime.completion_token(synchronized=True)
        assert token.state == "complete" and produced.item() == 7
        token.wait_on(torch.cuda.Stream(device=runtime.context.device))
        counters = runtime.telemetry.snapshot().counters
        assert counters["completion_token_completed_count"] == 1
        assert counters.get("result_completion_stream_wait_count", 0) == 0
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("retain", [False, True])
def test_eager_completions_have_no_prepared_pool_capacity_limit(
    monkeypatch: pytest.MonkeyPatch, retain: bool
) -> None:
    runtime = DeviceRuntime(
        ExecutionPolicy(device="cuda:0", optimization_backend="original")
    )
    producer = torch.cuda.Stream(device=runtime.context.device)
    consumer = torch.cuda.Stream(device=runtime.context.device)
    tokens = []
    produced = []
    observed = []

    def reject_host_wait(*args: object, **kwargs: object) -> None:
        pytest.fail("eager completion must not wait for event-pool capacity")

    try:
        assert runtime.completion_events is not None
        with monkeypatch.context() as no_host_wait:
            no_host_wait.setattr(torch.cuda.Event, "synchronize", reject_host_wait)
            # Keep saturation deterministic even on a fast GPU.
            no_host_wait.setattr(torch.cuda.Event, "query", lambda self: False)
            with torch.cuda.stream(producer):
                torch.cuda._sleep(100_000_000)
                for value in range(runtime.completion_events.max_events + 1):
                    produced.append(
                        torch.full((1,), value, device=runtime.context.device)
                    )
                    token = runtime.completion_token()
                    if retain:
                        tokens.append(token)
                    else:
                        token.discard()
                if retain:
                    for token, value in zip(tokens, produced, strict=True):
                        token.wait_on(consumer)
                        with torch.cuda.stream(consumer):
                            observed.append(value.clone())
        consumer.synchronize()
        producer.synchronize()
        if retain:
            assert [value.item() for value in observed] == list(range(65))
            assert all(token.state == "released" for token in tokens)
        else:
            assert token.state == "released"
        assert (
            runtime.telemetry.snapshot().counters.get(
                "explicit_synchronization_count", 0
            )
            == 0
        )
    finally:
        runtime.close()
