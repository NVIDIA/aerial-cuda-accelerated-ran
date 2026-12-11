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

"""PUSCH DTX thresholds must fit the MATLAB-compatible uint32 FAPI field."""

from dataclasses import replace

import pytest

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest


@pytest.mark.parametrize(
    "threshold",
    (0.5, 1.5, -1.0, 4294967296.0, float("nan"), float("inf"), -float("inf")),
)
@pytest.mark.parametrize("construction", ("manifest", "replace"))
def test_unrepresentable_dtx_threshold_rejected_before_receiver_use(
    threshold: float, construction: str
) -> None:
    manifest = gentv_manifest(7208)
    if construction == "manifest":
        manifest["configuration"]["pusch"]["DTXthreshold"] = threshold
        with pytest.raises(ValueError):
            PuschCaseConfig.from_semantic_manifest(manifest)
    else:
        receiver = PuschCaseConfig.from_semantic_manifest(manifest).receiver
        with pytest.raises(ValueError, match="DTXthreshold"):
            replace(receiver, uci_dtx_threshold=threshold)


@pytest.mark.parametrize("threshold", (0, 1.0, 2.0, 4294967295))
def test_whole_uint32_dtx_thresholds_remain_valid(threshold: float) -> None:
    manifest = gentv_manifest(7208)
    manifest["configuration"]["pusch"]["DTXthreshold"] = threshold
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    assert config.receiver.uci_dtx_threshold == threshold
    updated = replace(config.receiver, uci_dtx_threshold=threshold)
    assert updated.uci_dtx_threshold == threshold
