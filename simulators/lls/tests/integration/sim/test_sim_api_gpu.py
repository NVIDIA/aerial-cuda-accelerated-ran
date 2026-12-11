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

"""GPU and artifact acceptance gates for the public TC7201 API."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts.simulation import emit_pusch
from aerial_lls.sim import Carrier, Grid, Pusch, Scenario, run_pusch_slot


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_signatures(
    path: Path, expected: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    with h5py.File(path) as artifact:
        return {
            name: {
                "shape": list(artifact[name].shape),
                "sha256": hashlib.sha256(
                    np.asarray(artifact[name][()]).tobytes()
                ).hexdigest(),
            }
            for name in expected
        }


def _scenario() -> Scenario:
    return Scenario(
        carrier=Carrier(),
        grid=Grid(),
        channels=[Pusch()],
    )


@pytest.mark.gpu
def test_scenario_result_is_gpu_resident_and_maps_exact_workflow_boundaries() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = _scenario().run(device="cuda:0")
    assert result.pusch is not None
    view = result.pusch
    workflow = view._workflow

    assert view.tb_bits is workflow.receiver.decoded_transport_block
    assert view.block_error is workflow.receiver.transport_block_error
    assert result.grid_tx_ul is workflow.transmit.resource_grid
    assert result.grid_rx_ul is workflow.raw_receive_grid
    assert result.grid_tx is result.grid_tx_ul
    assert result.grid_rx is result.grid_rx_ul
    tensors = (
        view.tb_bits,
        view.tx_tb_bits,
        view.block_error,
        view.bit_errors,
        result.grid_tx_ul,
        result.grid_rx_ul,
    )
    assert {value.device.type for value in tensors if value is not None} == {"cuda"}
    assert view.bit_errors.ndim == 0
    assert view.bit_errors.dtype == torch.int64
    assert torch.equal(view.bit_errors, torch.zeros_like(view.bit_errors))


@pytest.mark.gpu
def test_direct_and_scenario_runs_are_deterministic_and_isolated() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    scenario = _scenario()
    first = scenario.run(device="cuda:0")
    second = scenario.run(device="cuda:0")
    direct = run_pusch_slot(Pusch(), Carrier(), grid=Grid(), device="cuda:0")

    assert first.pusch is not None and second.pusch is not None
    assert torch.equal(first.pusch.tx_tb_bits, second.pusch.tx_tb_bits)
    assert torch.equal(first.grid_rx_ul, second.grid_rx_ul)
    assert torch.equal(first.pusch.tb_bits, direct.tb_bits)
    assert first.grid_rx_ul is not second.grid_rx_ul
    assert first.pusch._workflow.rng_final_offset.item() == 396392
    assert second.pusch._workflow.rng_final_offset.item() == 396392


@pytest.mark.gpu
def test_emit_pusch_writes_the_frozen_public_artifact_content(
    tmp_path: Path,
    lls_tv_signatures: dict[str, Any],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    artifacts = emit_pusch(_scenario().run(device="cuda:0"), tmp_path)

    assert artifacts.ue_cuphy.name == "TVnr_7201_PUSCH_UE_CUPHY_s0p0.h5"
    assert artifacts.gnb_cuphy.name == "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5"
    assert artifacts.gnb_fapi.name == "TVnr_7201_gNB_FAPI_s0.h5"
    assert all(
        path.is_file()
        for path in (
            artifacts.ue_cuphy,
            artifacts.gnb_cuphy,
            artifacts.gnb_fapi,
        )
    )
    expected = lls_tv_signatures["cases"]["7201"]
    assert _file_sha256(artifacts.ue_cuphy) == expected["ue_cuphy"]["sha256"]
    assert (
        _dataset_signatures(artifacts.gnb_cuphy, expected["gnb_cuphy"]["datasets"])
        == expected["gnb_cuphy"]["datasets"]
    )
    assert (
        _dataset_signatures(artifacts.gnb_fapi, expected["gnb_fapi"]["datasets"])
        == expected["gnb_fapi"]["datasets"]
    )
