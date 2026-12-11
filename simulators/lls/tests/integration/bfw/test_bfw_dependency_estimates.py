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

"""BFW estimate generation and captured SRS buffer ownership contracts."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.bfw import resolve_gentv_case
from aerial_lls.bfw.dependencies import load_dependency_estimates
from aerial_lls.bfw.workflow import build_synthetic_estimates
from aerial_lls.runtime import ExecutionPolicy


def test_routing_cases_share_actual_channel_realization() -> None:
    policy = ExecutionPolicy(device="cpu", precision="fp64", noise_backend="threefry")
    inputs = []
    for case in (9900, 9902, 9904):
        config = resolve_gentv_case(case)
        small = replace(
            config,
            estimate_buffers=(
                replace(config.estimate_buffers[0], gnb_antennas=1, ue_antennas=1),
            ),
        )
        inputs.append(build_synthetic_estimates(small, policy).buffers[0])
    assert torch.equal(inputs[0], inputs[1])
    assert torch.equal(inputs[0], inputs[2])


def _write_srs(path: Path, rnti: int, chest: int | None, value: complex) -> None:
    fields = [
        (name, "<u4")
        for name in (
            "RNTI",
            "srsChestBufferIndex",
            "configIndex",
            "bandwidthIndex",
            "frequencyPosition",
            "frequencyShift",
            "frequencyHopping",
            "prgSize",
        )
        if name != "srsChestBufferIndex" or chest is not None
    ]
    pdu = np.zeros(1, dtype=fields)
    pdu["RNTI"] = rnti
    if chest is not None:
        pdu["srsChestBufferIndex"] = chest
    pdu["prgSize"] = 2
    with h5py.File(path, "w") as artifact:
        artifact["PDU1"] = pdu
        artifact["IND1_Hest"] = np.full((1, 1, 137), value, dtype=np.complex128)


@pytest.mark.parametrize("dependencies", [(763,), (763, 783)])
def test_shifted_estimates_fill_unclaimed_chest_and_preserve_unshifted_owner(
    tmp_path: Path, dependencies: tuple[int, ...]
) -> None:
    base = resolve_gentv_case(9284)
    buffers = tuple(
        replace(v, gnb_antennas=1, ue_antennas=1) for v in base.estimate_buffers[:2]
    )
    config = replace(
        base,
        estimate_buffers=buffers,
        groups=(replace(base.groups[0], source_srs_tv=dependencies),),
    )
    _write_srs(tmp_path / "TVnr_0763_gNB_FAPI_s0.h5", 9, 0, 3 + 2j)
    if len(dependencies) > 1:
        _write_srs(tmp_path / "TVnr_0783_gNB_FAPI_s0.h5", 1, None, 7 + 4j)
    result = load_dependency_estimates(
        config,
        tmp_path,
        ExecutionPolicy(device="cpu", precision="fp64", noise_backend="threefry"),
    )
    expected = 7 + 4j if len(dependencies) > 1 else 3 + 2j
    assert torch.all(result.buffers[0] == expected)


def test_shifted_collision_falls_back_to_rnti_slot(tmp_path: Path) -> None:
    base = resolve_gentv_case(9284)
    buffers = tuple(
        replace(v, gnb_antennas=1, ue_antennas=1) for v in base.estimate_buffers[:2]
    )
    config = replace(
        base,
        estimate_buffers=buffers,
        groups=(replace(base.groups[0], source_srs_tv=(763, 783)),),
    )
    _write_srs(tmp_path / "TVnr_0763_gNB_FAPI_s0.h5", 2, 0, 3 + 2j)
    _write_srs(tmp_path / "TVnr_0783_gNB_FAPI_s0.h5", 1, 0, 7 + 4j)
    result = load_dependency_estimates(
        config,
        tmp_path,
        ExecutionPolicy(device="cpu", precision="fp64", noise_backend="threefry"),
    )
    assert torch.all(result.buffers[0] == 7 + 4j)
    assert torch.all(result.buffers[1] == 3 + 2j)
