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

"""BFW table, GPU oracle, and shared-state contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.bfw import (
    BfwCasePlan,
    dependency_tv_ids,
    gentv_case_ids,
    load_only_tv_ids,
    requires_dependency_estimates,
    resolve_gentv_case,
)
from aerial_lls.bfw.catalogs.gentv import bfw_gentv_case, emit_bfw_gentv
from aerial_lls.runtime import EntityIds, ExecutionPolicy, RngState
from aerial_lls.sim import (
    BeamWeightState,
    ChannelEstimateState,
    SharedSlotState,
    SharedStateUpdate,
)
from aerial_lls.sim.session.state import advance_shared_state


def test_all_bfw_rows_resolve_up_front() -> None:
    cases = gentv_case_ids(include_disabled=True, include_load_only=True)
    assert len(cases) == 378
    for case in cases:
        resolve_gentv_case(case)
    assert len(gentv_case_ids()) == 170
    assert not resolve_gentv_case(9000).generate_yaml


def test_bfw_gentv_omits_disabled_config_yaml(monkeypatch, tmp_path) -> None:
    result = SimpleNamespace(config=resolve_gentv_case(9000))
    monkeypatch.setattr(
        "aerial_lls.bfw.catalogs.gentv.write_bfw_gnb_cuphy",
        lambda path, _result: Path(path),
    )
    monkeypatch.setattr(
        "aerial_lls.bfw.catalogs.gentv.write_bfw_fapi", lambda path, _result: Path(path)
    )
    artifacts = emit_bfw_gentv(SimpleNamespace(accepted=result), tmp_path)
    assert tuple(path.name for path in artifacts.paths) == (
        "TVnr_9000_BFW_gNB_CUPHY_s0.h5",
        "TVnr_9000_gNB_FAPI_s0.h5",
    )
    assert artifacts.configuration is None
    assert not (tmp_path / "GPU_test_input" / "Cfg_9000.yaml").exists()


def test_bfw_ul_and_dl_placement_profiles() -> None:
    assert resolve_gentv_case(9000).placements == ("dl",)
    assert resolve_gentv_case(9001).placements == ("ul",)
    assert set(resolve_gentv_case(9800).placements) == {"dl"}
    assert set(resolve_gentv_case(9802).placements) == {"ul"}


def test_combined_bfw_dependencies_are_explicit() -> None:
    standalone = resolve_gentv_case(9000)
    combined = resolve_gentv_case(9469)
    assert not requires_dependency_estimates(standalone)
    assert requires_dependency_estimates(combined)
    assert dependency_tv_ids(combined) == (21833, 21843)
    assert load_only_tv_ids(combined) == (9470, 9471, 9472, 9473, 9474)
    assert load_only_tv_ids(resolve_gentv_case(9470)) == ()


def test_nr_sim_90608_bfw_cases_keep_rnti_separate_from_srs_buffer() -> None:
    expected = {
        9279: tuple(range(265, 270)),
        9821: tuple(range(271, 276)),
        9823: tuple(range(325, 330)),
        9825: tuple(range(331, 336)),
    }
    for case, rntis in expected.items():
        config = resolve_gentv_case(case)
        assert all(group.rnti_by_ue_index == rntis for group in config.groups)
    assert load_only_tv_ids(resolve_gentv_case(9280)) == (9279, 9821, 9823, 9825)


def test_dependency_bearing_typed_case_rejects_implicit_synthetic_estimates() -> None:
    with pytest.raises(ValueError, match="requires captured SRS estimates"):
        bfw_gentv_case(9226).run()


def test_bfw_exceptional_fapi_profiles_resolve_up_front() -> None:
    assert resolve_gentv_case(9262).groups[0].ue_indices == (
        0,
        0,
        0,
        0,
        3,
        3,
        3,
        3,
        6,
        6,
        6,
        6,
        5,
        5,
        5,
        5,
    )
    assert resolve_gentv_case(9306).estimate_buffers[0].prg_size == 2
    assert resolve_gentv_case(9306).groups[0].prg_size == 4
    assert resolve_gentv_case(9306).groups[0].pdu_prg_size == 2
    assert resolve_gentv_case(9461).downlink_fronthaul_ports == 32
    assert resolve_gentv_case(9461).groups[0].pdu_prg_size == 16
    assert resolve_gentv_case(9024).source_row.regularization == 0.01
    assert resolve_gentv_case(9024).groups[0].regularization == 0.0


def test_beam_weights_require_committed_source_estimates() -> None:
    update = SharedStateUpdate(
        beam_weights=(
            BeamWeightState(
                weight_id="bfw-dl-0",
                placement="dl",
                coefficient_buffer_index=0,
                source_estimate_ids=("srs-buffer-0",),
                source_state_version=1,
                value=torch.ones(1),
            ),
        )
    )
    with pytest.raises(ValueError, match="unavailable SRS estimates"):
        advance_shared_state(
            SharedSlotState(),
            entities=(EntityIds(),),
            absolute_slot=1,
            rng=RngState(),
            update=update,
        )
    estimate = ChannelEstimateState(
        estimate_id="srs-buffer-0",
        ue_id="ue-0",
        cell_id="cell-0",
        source_channel="srs",
        source_state_version=1,
        value=torch.ones(1),
    )
    state = advance_shared_state(
        SharedSlotState(),
        entities=(EntityIds(),),
        absolute_slot=1,
        rng=RngState(),
        update=SharedStateUpdate(
            channel_estimates=(estimate,), beam_weights=update.beam_weights
        ),
    )
    assert state.beam_weights[0].source_estimate_ids == ("srs-buffer-0",)


@pytest.mark.gpu
def test_tc9000_matches_lls_gpu_exact_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    plan = BfwCasePlan(
        resolve_gentv_case(9000),
        ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        ),
    )
    try:
        result = plan.run(None)
    finally:
        plan.close()
    weights = result.groups[0].weights.detach().cpu().numpy().transpose(2, 1, 0).copy()
    estimate = (
        result.estimate_buffers[0].detach().cpu().numpy().transpose(2, 1, 0).copy()
    )
    assert (
        hashlib.sha256(weights.tobytes()).hexdigest()
        == "4c762ddb0365303a1256a3994b460c8db2121a2f62de46f72c77b437152485d1"
    )
    assert (
        hashlib.sha256(estimate.tobytes()).hexdigest()
        == "bf8b9e078b1b0876612715d383551e7791b5c8d9e6673cf6ebd722bac13bdc6d"
    )
    assert result.passed


@pytest.mark.parametrize("case,count", [(9000, 8), (9892, 16)])
def test_target_snr_override_accepts_scalar_and_per_ue_values(
    case: int, count: int
) -> None:
    config = resolve_gentv_case(case, target_snr_db=7.5)
    assert config.groups[0].target_snr_db == (7.5,) * count
    values = tuple(range(count))
    assert (
        resolve_gentv_case(case, target_snr_db=values).groups[0].target_snr_db == values
    )


def test_target_snr_defaults_and_unsupported_cases_omit_override() -> None:
    assert resolve_gentv_case(9898, target_snr_db=7.5).groups[0].target_snr_db is None
    assert resolve_gentv_case(9001, target_snr_db=7.5).groups[0].target_snr_db is None
    assert resolve_gentv_case(9000).groups[0].target_snr_db is None


def test_target_snr_rejects_wrong_per_ue_value_count() -> None:
    with pytest.raises(ValueError, match="target SNR"):
        resolve_gentv_case(9890, target_snr_db=(1, 2, 3))


@pytest.mark.parametrize("target", [float("nan"), float("inf"), (1, float("nan"))])
def test_invalid_target_snr_is_rejected(target: float | tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="target SNR"):
        resolve_gentv_case(9890, target_snr_db=target)
