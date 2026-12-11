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

"""Proof-backed selection of accepted versus reference SRS products."""

from types import SimpleNamespace

import torch

from aerial_lls.artifacts.srs_results import srs_artifact_outputs


def _result(case_id: int, outputs: tuple[object, ...]) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(case_id=case_id),
        cuphy_outputs=outputs,
        artifact_cuphy_outputs=None,
        detector_input=torch.zeros((1, 1, 1)),
    )


def test_audited_standalone_case_reuses_accepted_outputs() -> None:
    expected = (object(),)
    assert srs_artifact_outputs(_result(8001, expected)) is expected


def test_standalone_precomputed_artifact_outputs_are_retained() -> None:
    expected = (object(),)
    result = _result(8226, (object(),))
    result.artifact_cuphy_outputs = expected
    assert srs_artifact_outputs(result) is expected


def test_force_accepted_bypasses_precomputed_artifact_outputs() -> None:
    expected = (object(),)
    result = _result(8001, expected)
    result.artifact_cuphy_outputs = (object(),)
    assert (
        srs_artifact_outputs(result, ulmix_case_id=21563, force_accepted=True)
        is expected
    )
