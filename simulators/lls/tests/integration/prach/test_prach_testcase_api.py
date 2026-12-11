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

"""PRACH typed GenTV and performance catalog API contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aerial_lls.prach.catalogs.gentv import (
    prach_gentv_case,
    prach_gentv_cases,
)
from aerial_lls.prach.catalogs.performance import (
    prach_performance_case,
    prach_performance_cases,
)
from aerial_lls.runtime import ExecutionPolicy


def test_complete_prach_catalogs_are_visible_without_case_execution() -> None:
    gentv = prach_gentv_cases()
    performance = prach_performance_cases()
    assert len(gentv) == 71
    assert len({case.case_id for case in gentv}) == 71
    assert len(performance) == 24
    assert tuple(case.case_id for case in performance) == tuple(range(5001, 5025))


def test_prach_catalogs_resolve_configuration_in_real_time() -> None:
    gentv = prach_gentv_case(5001)
    performance = prach_performance_case(5001)
    assert gentv.config.case_id == 5001
    assert gentv.provenance.builder == "resolve_gentv_case"
    assert performance.spec.case_id == 5001
    assert performance.provenance.builder == "resolve_performance_case"

    config = performance.config(
        frames=3,
        snr_offset_db=-1.5,
        false_detection=True,
    )
    assert config.frames == 3
    assert config.false_detection
    assert config.channel.snr_db == pytest.approx(
        performance.spec.required_snr_db - 1.5
    )


def test_prach_catalog_reports_disabled_and_invalid_cases() -> None:
    assert prach_gentv_case(5023).status.state == "disabled"
    assert not prach_gentv_case(5023).status.runnable
    with pytest.raises(ValueError, match="not in the catalog"):
        prach_gentv_case(4999)
    with pytest.raises(ValueError, match="not in the catalog"):
        prach_performance_case(5025)


@pytest.mark.gpu
def test_prach_typed_examples_share_gpu_execution_and_artifact_path(
    tmp_path: Path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    exact = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    gentv = prach_gentv_case(5001)
    execution = gentv.run(policy=exact)
    assert execution.detected
    assert execution.accepted.raw_receive_samples.device.type == "cuda"
    artifacts = gentv.emit_tv(execution, tmp_path)
    assert artifacts.config_yaml is None
    assert all(path.is_file() for path in artifacts.paths)

    fast = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
    )
    sweep = prach_performance_case(5001).run(
        frames=1,
        snr_offsets_db=(0.0,),
        false_detection=False,
        policy=fast,
    )
    assert len(sweep.points) == 1
    point = sweep.points[0]
    assert point.total_count.device.type == "cuda"
    assert point.total_count.item() == 10
    assert point.false_count.item() == 0
    assert point.miss_count.item() == 0
