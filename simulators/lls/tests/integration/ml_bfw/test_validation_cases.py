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

"""MLBF comparison inputs, real inference, and explicit backend selection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts.bfw import write_bfw_fapi, write_bfw_gnb_cuphy
from aerial_lls.bfw import BfwCasePlan
from aerial_lls.bfw.config import (
    BfwCaseConfig,
    BfwEstimateBufferConfig,
    BfwGroupConfig,
    resolve_gentv_case,
)
from aerial_lls.runtime import ExecutionPolicy
from ml.bf.m3 import estimator as estimator_module
from ml.bf.m3.adapter import EstimatorModel
from ml.bf.m3.inputs import group_layout, validate_ml_bfw_inputs


@dataclass(frozen=True)
class MlBfwValidationCase:
    case_id: int
    ranks: tuple[tuple[int, ...], ...]
    prg_counts: tuple[int, ...]
    snr_db: tuple[tuple[float, ...] | None, ...]

    @property
    def ml_sample_count(self) -> int:
        return sum(self.prg_counts)

    def configuration(self) -> BfwCaseConfig:
        """Build distinct per-UE SRS buffers on a two-PRB grid, with 64 antennas."""
        estimates, groups = [], []
        for index, (ranks, prgs, snr) in enumerate(
            zip(self.ranks, self.prg_counts, self.snr_db, strict=True)
        ):
            owners, ports = [], []
            for rank in ranks:
                ue = len(estimates)
                estimates.append(
                    BfwEstimateBufferConfig(
                        ue_index=ue,
                        start_prb_group=0,
                        prb_group_count=prgs,
                        ue_antennas=rank,
                        gnb_antennas=64,
                        gain_db=0.0,
                        prg_size=2,
                        start_valid_prg=0,
                        valid_prg_count=prgs,
                    )
                )
                owners.extend([ue] * rank)
                ports.extend(range(rank))
            groups.append(
                BfwGroupConfig(
                    group_index=index,
                    start_prb=0,
                    prb_count=min(273, 2 * prgs),
                    receive_antennas=64,
                    layer_count=sum(ranks),
                    ue_indices=tuple(owners),
                    ue_layer_indices=tuple(ports),
                    regularization=0.01,
                    coefficient_buffer_index=index,
                    placement="dl",
                    prg_size=2,
                    pdu_prg_size=2,
                    start_prb_group=0,
                    prb_group_count=prgs,
                    target_snr_db=snr,
                )
            )
        base = resolve_gentv_case(9054)
        return replace(
            base,
            case_id=self.case_id,
            carrier_resource_blocks=273,
            gnb_antennas=64,
            gnb_srs_antennas=64,
            estimate_buffers=tuple(estimates),
            groups=tuple(groups),
            noise_energy_db=-30.0,
            rng_seed=self.case_id,
            source_row=None,
            acceptance=replace(base.acceptance, minimum_sinr_db=None),
        )


_MIXED_SNR = (-10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 5.0, 15.0)
VALIDATION_CASES = (
    MlBfwValidationCase(
        9890,
        ((2,) * 8,),
        (137,),
        ((-20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0),),
    ),
    MlBfwValidationCase(
        9892,
        ((2,) * 16,),
        (137,),
        (
            (
                -10.0,
                -5.0,
                0.0,
                5.0,
                10.0,
                15.0,
                20.0,
                25.0,
                30.0,
                35.0,
                40.0,
                -10.0,
                0.0,
                10.0,
                20.0,
                30.0,
            ),
        ),
    ),
    MlBfwValidationCase(
        9894,
        ((1, 2) * 4,),
        (137,),
        (_MIXED_SNR,),
    ),
    MlBfwValidationCase(
        9896,
        ((4, 4, 4, 4, 2, 2, 2, 2),),
        (137,),
        (_MIXED_SNR,),
    ),
)


@pytest.fixture(scope="module", autouse=True)
def single_thread() -> Any:
    torch.set_num_threads(1)


# Independent expectations for the four positive PyTorch/CUDA comparison TVs.
EXPECTED = {
    9890: ((8,), (16,), (137,)),
    9892: ((16,), (32,), (137,)),
    9894: ((8,), (12,), (137,)),
    9896: ((8,), (24,), (137,)),
}


@pytest.fixture
def multi_group_config() -> Any:
    # Runtime inputs, not deployment-routing TVs: both MU groups use PyTorch
    # independently, while the SU group retains the classical calculation.
    return MlBfwValidationCase(
        case_id=0,
        ranks=((2,) * 8, (2, 2), (2,)),
        prg_counts=(3, 2, 1),
        snr_db=((10.0,) * 8, (10.0, 10.0), (10.0,)),
    ).configuration()


@pytest.mark.parametrize("case", VALIDATION_CASES, ids=lambda c: f"TV{c.case_id}")
def test_requested_inputs(case: Any) -> None:
    config = case.configuration()
    ue_counts, layers, prgs = EXPECTED[case.case_id]
    assert tuple(len(group_layout(g)[0]) for g in config.groups) == ue_counts
    assert tuple(group_layout(g)[1] for g in config.groups) == case.ranks
    assert tuple(g.layer_count for g in config.groups) == layers
    assert tuple(g.prb_group_count for g in config.groups) == prgs
    assert all(e.gnb_antennas == 64 for e in config.estimate_buffers)
    validate_ml_bfw_inputs(config.groups, config.estimate_buffers)
    assert case.ml_sample_count == 137


@pytest.mark.parametrize("case", VALIDATION_CASES, ids=lambda c: f"TV{c.case_id}")
def test_real_reference_inference_and_artifacts(case: Any, tmp_path: Path) -> None:
    config = case.configuration()
    policy = ExecutionPolicy(
        device="cpu", precision="fp64", fidelity="exact", noise_backend="threefry"
    )
    calls = []
    infer = estimator_module.infer_precoder

    def observe(
        network: Any,
        solver: Any,
        utils: Any,
        channel: torch.Tensor,
        snr: Any,
        layout: Any,
    ) -> torch.Tensor:
        calls.append((tuple(channel.shape), snr.clone()))
        return infer(network, solver, utils, channel, snr, layout)

    plan = BfwCasePlan(config, policy, beamformer=EstimatorModel().estimate)
    try:
        with patch.object(estimator_module, "infer_precoder", side_effect=observe):
            result = plan.run(None)
        assert [shape for shape, _ in calls] == [
            (137, 64, group.layer_count) for group in config.groups
        ]
        for i, (_, snr) in enumerate(calls):
            target = (
                torch.tensor(config.groups[i].target_snr_db)
                .clamp(-10, 40)
                .expand(137, -1)
            )
            torch.testing.assert_close(snr, target, rtol=0, atol=0)
        for group in result.groups:
            assert tuple(group.weights.shape) == (
                64,
                group.config.layer_count,
                group.config.prb_group_count,
            )
            assert torch.isfinite(group.weights).all()
        cuphy_path = write_bfw_gnb_cuphy(tmp_path / "cuphy.h5", result)
        fapi_path = write_bfw_fapi(tmp_path / "fapi.h5", result)
        with h5py.File(cuphy_path) as artifact:
            summaries = artifact["cuphyBfwUeGrpPrm"]
            assert "snrDb" in summaries.dtype.names
            for i, group in enumerate(config.groups):
                assert f"bfwBuf{i}" in artifact and f"bfwCompBuf{i}" in artifact
                if group.target_snr_db is not None:
                    np.testing.assert_array_equal(
                        summaries["snrDb"][i], group.target_snr_db
                    )
        with h5py.File(fapi_path) as artifact:
            for i, group in enumerate(config.groups, 1):
                assert ("snrDb" in artifact[f"PDU{i}"].dtype.names) == (
                    group.target_snr_db is not None
                )
    finally:
        plan.close()


def test_mu_groups_run_ml_and_su_coefficients_are_unchanged(
    multi_group_config: Any, tmp_path: Path
) -> None:
    config = multi_group_config
    policy = ExecutionPolicy(device="cpu", precision="fp64", fidelity="exact")
    plan = BfwCasePlan(config, policy, beamformer=EstimatorModel().estimate)
    classical = BfwCasePlan(config, policy)
    try:
        with patch.object(
            estimator_module, "infer_precoder", wraps=estimator_module.infer_precoder
        ) as infer:
            result = plan.run(None)
        assert [call.args[3].shape for call in infer.call_args_list] == [
            (3, 64, 16),
            (2, 64, 4),
        ]
        expected = classical.run(None)
        torch.testing.assert_close(
            result.groups[-1].weights, expected.groups[-1].weights, rtol=0, atol=0
        )
        for group in result.groups:
            assert torch.isfinite(group.weights).all()
        path = write_bfw_gnb_cuphy(tmp_path / "mixed.h5", result)
        with h5py.File(path) as artifact:
            for index, group in enumerate(config.groups):
                np.testing.assert_array_equal(
                    artifact["cuphyBfwUeGrpPrm"]["snrDb"][index], group.target_snr_db
                )
    finally:
        plan.close()
        classical.close()
