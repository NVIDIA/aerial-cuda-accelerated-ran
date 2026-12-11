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

"""PUSCH decoder-control and DTX serialization in FAPI and cuPHY artifacts."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts import write_pusch_fapi_core, write_pusch_gnb_core
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan, PuschCaseResult
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import ExecutionPolicy


def _decoder_config(iterations: int, early_termination: int) -> PuschCaseConfig:
    manifest = gentv_manifest(7208)
    configuration = manifest["configuration"]
    configuration["simulation"]["alg"].update(
        LDPC_DMI_method="per_UE", LDPC_maxItr=20, LDPC_enableEarlyTerm=early_termination
    )
    configuration["pusch"].update(
        ldpcMaxNumItrPerUe=iterations, ldpcEarlyTerminationPerUe=early_termination
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


@pytest.fixture(scope="module")
def one_prb_execution() -> tuple[PuschCaseConfig, PuschCaseResult]:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    plan = PuschCasePlan(
        config, ExecutionPolicy(device="cpu", fidelity="exact", precision="fp64")
    )
    try:
        return config, plan.run(None)
    finally:
        plan.close()


@pytest.mark.parametrize("duplex", (0, 1))
def test_fapi_preserves_authored_carrier_duplex(
    tmp_path: Path,
    one_prb_execution: tuple[PuschCaseConfig, PuschCaseResult],
    duplex: int,
) -> None:
    """Write the authored carrier duplex with the required FAPI field type."""
    _, result = one_prb_execution
    manifest = gentv_manifest(7208)
    manifest["configuration"]["carrier"]["duplex"] = duplex
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    path = write_pusch_fapi_core(
        tmp_path / "duplex.h5", config, result, include_prach=False
    )
    with h5py.File(path) as artifact:
        cell = artifact["Cell_Config"]
        assert cell.dtype["FrameDuplexType"] == np.dtype("<u4")
        assert cell[()]["FrameDuplexType"].item() == duplex


@pytest.mark.parametrize("iterations", (4, 8, 20, 6))
def test_authored_per_ue_decoder_controls_reach_both_artifacts(
    tmp_path: Path,
    one_prb_execution: tuple[PuschCaseConfig, PuschCaseResult],
    iterations: int,
) -> None:
    _, result = one_prb_execution
    config = _decoder_config(iterations, 1)
    gnb = write_pusch_gnb_core(tmp_path / "gnb.h5", config, result)
    fapi = write_pusch_fapi_core(
        tmp_path / "fapi.h5", config, result, include_prach=False
    )
    with h5py.File(gnb) as artifact:
        global_config = artifact["gnb_pars"][0]
        per_ue = artifact["tb_pars"][0]
        assert (
            global_config["ldpcMaxNumItr"],
            global_config["ldpcEarlyTermination"],
            global_config["ldpcMaxNumItrAlgIdx"],
            per_ue["ldpcMaxNumItrPerUe"],
            per_ue["ldpcEarlyTerminationPerUe"],
        ) == (20, 1, 2, iterations, 1)
    with h5py.File(fapi) as artifact:
        global_config = artifact["Alg_Config"][0]
        per_ue = artifact["PDU1"][0]
        assert (
            global_config["LDPC_maxItr"],
            global_config["LDPC_enableEarlyTerm"],
            global_config["LDPC_DMI_method"],
            per_ue["ldpcMaxNumItrPerUe"],
            per_ue["ldpcEarlyTerminationPerUe"],
        ) == (20, 1, 2, iterations, 1)


def test_default_decoder_controls_keep_existing_artifact_values(
    tmp_path: Path, one_prb_execution: tuple[PuschCaseConfig, PuschCaseResult]
) -> None:
    config, result = one_prb_execution
    gnb = write_pusch_gnb_core(tmp_path / "gnb_default.h5", config, result)
    fapi = write_pusch_fapi_core(
        tmp_path / "fapi_default.h5", config, result, include_prach=False
    )
    with h5py.File(gnb) as artifact:
        assert artifact["gnb_pars"][0]["ldpcEarlyTermination"] == 0
        assert artifact["tb_pars"][0]["ldpcEarlyTerminationPerUe"] == 0
        assert artifact["tb_pars"][0]["ldpcMaxNumItrPerUe"] == 10
    with h5py.File(fapi) as artifact:
        assert artifact["Alg_Config"][0]["LDPC_maxItr"] == 10
        assert artifact["Alg_Config"][0]["LDPC_enableEarlyTerm"] == 0
        assert artifact["PDU1"][0]["ldpcEarlyTerminationPerUe"] == 0
        assert artifact["PDU1"][0]["ldpcMaxNumItrPerUe"] == 10


@pytest.mark.parametrize(
    "algorithm, consecutive_iterations, bad_iteration_threshold, codes",
    (("SAFEET", 2, 2, [83, 65, 70, 69, 69, 84]), ("NBF", 3, 4, [78, 66, 70])),
)
def test_fapi_preserves_decoder_stopping_options_and_character_length(
    tmp_path: Path,
    one_prb_execution: tuple[PuschCaseConfig, PuschCaseResult],
    algorithm: str,
    consecutive_iterations: int,
    bad_iteration_threshold: int,
    codes: list[int],
) -> None:
    base, result = one_prb_execution
    config = replace(
        base,
        receiver=replace(
            base.receiver,
            ldpc_early_termination_algorithm=algorithm,
            ldpc_early_termination_consecutive_iterations=consecutive_iterations,
            ldpc_early_termination_bad_iteration_threshold=bad_iteration_threshold,
        ),
    )
    path = write_pusch_fapi_core(
        tmp_path / "stopping_options.h5", config, result, include_prach=False
    )
    with h5py.File(path) as artifact:
        algorithms = artifact["Alg_Config"][0]
        character_dtype = artifact["Alg_Config"].dtype.fields["LDPC_earlyTermAlg"][0]
        assert algorithms["LDPC_earlyTermAlg"].tolist() == codes
        assert character_dtype.shape == (len(codes),)
        assert character_dtype.base.str == "<u4"
        assert (
            algorithms["LDPC_earlyTerm_NBF_num_consecutive_itr"]
            == consecutive_iterations
        )
        assert (
            algorithms["LDPC_earlyTerm_SAFEET_badItrThres"] == bad_iteration_threshold
        )


@pytest.mark.parametrize("threshold", (None, 0.0, 2.0, 4294967295.0))
def test_supported_dtx_threshold_preserves_fapi_and_cuphy_field_types(
    tmp_path: Path,
    one_prb_execution: tuple[PuschCaseConfig, PuschCaseResult],
    threshold: float | None,
) -> None:
    base, result = one_prb_execution
    config = (
        base
        if threshold is None
        else replace(
            base,
            receiver=replace(
                base.receiver,
                uci_dtx_threshold=threshold,
                uci_dtx_enabled=threshold != 2.0,
            ),
        )
    )
    expected = 1 if threshold is None else threshold
    gnb = write_pusch_gnb_core(tmp_path / "gnb.h5", config, result)
    fapi = write_pusch_fapi_core(
        tmp_path / "fapi.h5", config, result, include_prach=False
    )
    with h5py.File(fapi) as artifact:
        pdu = artifact["PDU1"]
        assert pdu.dtype.fields["DTXthreshold"][0] == np.dtype("<u4")
        assert pdu[0]["DTXthreshold"] == expected
        assert artifact["Alg_Config"][0]["dtxModeUciOnPusch"] == int(threshold != 2.0)
    with h5py.File(gnb) as artifact:
        pdu = artifact["tb_pars"]
        assert pdu.dtype.fields["DTXthreshold"][0] == np.dtype("<f4")
        assert pdu[0]["DTXthreshold"] == np.float32(expected)
