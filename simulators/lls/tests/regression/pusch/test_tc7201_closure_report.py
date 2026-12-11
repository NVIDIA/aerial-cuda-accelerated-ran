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

"""Integrity checks for the retained TC7201 fidelity-closure evidence."""

from __future__ import annotations

import json
import subprocess

from tests._paths import PROJECT_ROOT

LLS_ROOT = PROJECT_ROOT
REPOSITORY_ROOT = LLS_ROOT.parents[1]
REPORT_PATH = (
    LLS_ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_fidelity_closure_report.json"
)


def _load_report() -> dict:
    return json.loads(REPORT_PATH.read_text())


def test_tc7201_retained_closure_evidence_passes_every_gate() -> None:
    report = _load_report()
    semantic = report["semantic_trace"]
    artifact = report["artifact_comparison"]
    gnb = report["gnb_artifact_comparison"]
    fapi = report["fapi_artifact_comparison"]
    matlab = report["matlab_compliance"]

    assert report["schema"] == "lls.tc7201_fidelity_closure.v2"
    assert report["case_identity"] == "pusch:7201"
    assert report["passed"] is True
    assert semantic["passed"] is True
    assert semantic["first_divergence"] is None
    assert artifact["passed"] is True
    assert artifact["candidate_sha256"] == artifact["reference_sha256"]
    assert artifact["datasets"]
    assert all(dataset["passed"] for dataset in artifact["datasets"])
    for complete_artifact in (gnb, fapi):
        assert complete_artifact["passed"] is True
        assert len(complete_artifact["datasets"]) == 83
        assert all(dataset["passed"] for dataset in complete_artifact["datasets"])
    assert report["scope"]["deferred"] == []
    assert matlab["passed"] is True
    assert matlab["matlab_release"] == "2024a"
    assert matlab["max_abs_error"] < matlab["tolerance"]


def test_tc7201_closure_report_pins_a_reachable_tested_commit() -> None:
    commit = _load_report()["tested_commit"]
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
