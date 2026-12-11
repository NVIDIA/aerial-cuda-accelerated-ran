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

"""TC7201 UE cuPHY and resolved-SysPar oracle tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.validation.pusch_oracles import (
    compare_tc7201_config_yaml,
    compare_tc7201_ue_h5,
    tc7201_config_projection,
)
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
UE_SHA256 = "be9ac61e719bde74d37d8d059400689fbad1f78e11787628716403a529b8aa32"


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json").read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def _projection_document(config: PuschCaseConfig) -> dict[str, Any]:
    """Build a minimal resolved-SysPar document from the owned projection."""

    document: dict[str, Any] = {}
    for path, value in tc7201_config_projection(config).items():
        current: Any = document
        for index, component in enumerate(path[:-1]):
            next_component = path[index + 1]
            if isinstance(component, str):
                current = current.setdefault(
                    component, [] if isinstance(next_component, int) else {}
                )
            else:
                while len(current) <= component:
                    current.append({} if isinstance(next_component, str) else [])
                current = current[component]
        current[path[-1]] = value
    return document


def test_tc7201_config_projection_is_complete_and_detects_a_mismatch(
    tmp_path: Path,
) -> None:
    config = _config()
    document = _projection_document(config)
    reference = tmp_path / "Cfg_7201.yaml"
    reference.write_text(yaml.safe_dump(document), encoding="utf-8")

    comparison = compare_tc7201_config_yaml(config, reference)
    assert comparison["passed"]
    assert comparison["checked_fields"] == 61

    document["pusch"][0]["mcsIndex"] += 1
    reference.write_text(yaml.safe_dump(document), encoding="utf-8")
    comparison = compare_tc7201_config_yaml(config, reference)
    assert not comparison["passed"]
    assert comparison["mismatches"] == [
        {"path": "$.pusch[0].mcsIndex", "expected": 1, "actual": 2}
    ]


@pytest.mark.gpu
def test_tc7201_gpu_matches_generated_reference_ue_and_config_oracles(
    pytestconfig: pytest.Config,
) -> None:
    oracle_root_value = pytestconfig.getoption("--reference-tv-root")
    if oracle_root_value is None:
        pytest.skip("pass --reference-tv-root with accepted reference artifacts")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    oracle_root = Path(oracle_root_value)
    config = _config()
    result = PuschCasePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)
    ue_comparison = compare_tc7201_ue_h5(
        config=config,
        payload=result.payload,
        transmit=result.transmit,
        reference=oracle_root / "GPU_test_input/TVnr_7201_PUSCH_UE_CUPHY_s0p0.h5",
    )
    config_comparison = compare_tc7201_config_yaml(
        config, oracle_root / "GPU_test_input/Cfg_7201.yaml"
    )

    assert ue_comparison["passed"]
    assert ue_comparison["candidate_sha256"] == UE_SHA256
    assert ue_comparison["reference_sha256"] == UE_SHA256
    assert all(dataset["passed"] for dataset in ue_comparison["datasets"])
    assert config_comparison["passed"]
    assert config_comparison["checked_fields"] == 61
