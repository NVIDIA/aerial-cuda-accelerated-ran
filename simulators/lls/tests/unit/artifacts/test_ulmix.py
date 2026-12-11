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

"""ULMIX artifact-boundary acceleration contracts."""

from types import SimpleNamespace

import torch

from aerial_lls.artifacts.ulmix import _srs_artifact_outputs


def test_fast_ulmix_reuses_srs_receiver_outputs() -> None:
    expected = (object(),)
    result = SimpleNamespace(
        case_id=508,
        reuse_srs_receiver_outputs_for_artifacts=True,
        srs=SimpleNamespace(cuphy_outputs=expected, artifact_cuphy_outputs=None),
    )
    assert _srs_artifact_outputs(result) is expected


def test_exact_ulmix_preserves_precomputed_srs_artifact_outputs() -> None:
    expected = (object(),)
    result = SimpleNamespace(
        case_id=21563,
        reuse_srs_receiver_outputs_for_artifacts=False,
        srs=SimpleNamespace(
            cuphy_outputs=(object(),),
            artifact_cuphy_outputs=expected,
            detector_input=torch.zeros((1, 1, 1)),
            config=object(),
        ),
    )
    assert _srs_artifact_outputs(result) is expected


def test_exact_ulmix_reuses_audited_srs_outputs() -> None:
    expected = (object(),)
    result = SimpleNamespace(
        case_id=508,
        reuse_srs_receiver_outputs_for_artifacts=False,
        srs=SimpleNamespace(
            cuphy_outputs=expected, artifact_cuphy_outputs=None, config=object()
        ),
    )
    assert _srs_artifact_outputs(result) is expected
