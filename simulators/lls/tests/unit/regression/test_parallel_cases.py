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

"""GPU-affinity selection tests for parallel regression workers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aerial_lls.regression import parallel_cases


def test_least_loaded_filters_and_ranks_gpu_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = iter(
        (
            ((0, 90.0, 24000), (1, 10.0, 16000), (2, 5.0, 7000), (3, 15.0, 24000)),
            ((0, 80.0, 24000), (1, 20.0, 15000), (2, 5.0, 7000), (3, 10.0, 23000)),
            ((0, 85.0, 24000), (1, 15.0, 15500), (2, 5.0, 7000), (3, 20.0, 23500)),
        )
    )
    monkeypatch.setattr(parallel_cases, "_query_gpu_load_sample", lambda: next(samples))
    monkeypatch.setattr(parallel_cases.time, "sleep", lambda _seconds: None)

    assert parallel_cases.configured_gpu_ids("least-loaded", workers=2) == (3, 1)


def test_least_loaded_selects_four_gpus_for_eight_two_context_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = (
        (0, 10.0, 20000),
        (1, 5.0, 18000),
        (2, 15.0, 24000),
        (3, 0.0, 16000),
        (4, 8.0, 22000),
    )
    monkeypatch.setattr(parallel_cases, "_query_gpu_load_sample", lambda: sample)
    monkeypatch.setattr(parallel_cases.time, "sleep", lambda _seconds: None)

    assert parallel_cases.configured_gpu_ids(
        "least-loaded", workers=8, contexts_per_gpu=2
    ) == (3, 1, 4, 0)


def test_least_loaded_respects_cuda_visible_devices_logical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = "\n".join(
        (
            "4, GPU-four, 3, 20000",
            "7, GPU-seven, 4, 21000",
        )
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,4")
    monkeypatch.setattr(
        parallel_cases.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=output),
    )

    assert parallel_cases._query_gpu_load_sample() == (
        (1, 3.0, 20000),
        (0, 4.0, 21000),
    )


def test_least_loaded_fails_when_no_gpu_is_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        parallel_cases,
        "_query_gpu_load_sample",
        lambda: ((0, 100.0, 24000), (1, 0.0, 4096)),
    )
    monkeypatch.setattr(parallel_cases.time, "sleep", lambda _seconds: None)

    with pytest.raises(ValueError, match="no eligible visible GPU"):
        parallel_cases.configured_gpu_ids("least-loaded", workers=4)


def test_gpu_selection_rejects_unknown_policy() -> None:
    with pytest.raises(ValueError, match="least-loaded"):
        parallel_cases.configured_gpu_ids("least-loade", workers=4)


def test_gpu_selection_defaults_to_one_long_lived_context_per_gpu() -> None:
    with pytest.raises(ValueError, match="exceed the admitted GPU contexts"):
        parallel_cases.configured_gpu_ids("0,1", workers=3)
    assert parallel_cases.configured_gpu_ids("0,1", workers=3, contexts_per_gpu=2) == (
        0,
        1,
    )


def test_gpu_configuration_publishes_explicit_context_density() -> None:
    assert parallel_cases.configure_gpu_ids(
        "0,1,2,3", workers=16, contexts_per_gpu=4
    ) == (0, 1, 2, 3)
    assert parallel_cases.configured_contexts_per_gpu() == 4
    parallel_cases.configure_gpu_ids("0,1,2,3", workers=4, contexts_per_gpu=1)


def test_gpu_cli_configuration_selects_fallback_device() -> None:
    args = SimpleNamespace(
        gpu_ids="4,5",
        contexts_per_gpu=1,
        workers=2,
        device=None,
    )

    assert parallel_cases.configure_gpu_cli_arguments(args) == (4, 5)
    assert args.device == "cuda:4"

    parallel_cases.configure_gpu_ids("", workers=1)
