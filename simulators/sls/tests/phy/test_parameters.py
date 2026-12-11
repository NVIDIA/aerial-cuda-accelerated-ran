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

from __future__ import annotations

from typing import Any

import pytest
import torch

from aerial_sls import Channel, RuntimeContext, Scene, Simulation
from aerial_sls.phy import parameters as phy_parameters
from aerial_sls.phy.awgn_curves import reconstruct_raw_curve
from aerial_sls.phy.parameters import build_phy_params
from aerial_sls.phy.segmentation import LdpcSegmentation
from aerial_sls.phy.table_loader import AwgnCurveKey, load_phy_abstraction_bundle


@pytest.mark.parametrize(
    "profile",
    ["tdl_a", "uma"],
)
def test_profile_builds_its_complete_mcs_ordered_beta_tensor(profile: str) -> None:
    params = build_phy_params(beta_profile=profile, runtime=RuntimeContext(device="cpu"))
    records = load_phy_abstraction_bundle().beta_table(profile).records
    expected = torch.tensor([record.beta_linear for record in records], dtype=torch.float32)

    assert params.beta_profile == profile
    assert params.beta_values.shape == (28,)
    torch.testing.assert_close(params.beta_values.cpu(), expected)
    assert torch.all(torch.isfinite(params.beta_values) & (params.beta_values > 0))


def test_context_free_phy_factory_uses_the_cuphy_tdl_a_beta_profile() -> None:
    assert build_phy_params(runtime=RuntimeContext(device="cpu")).beta_profile == "tdl_a"


@pytest.mark.parametrize("isd_m", [200.0, 500.0, 420.0, 350.0])
def test_uma_simulation_uses_the_reference_beta_table_independently_of_isd(isd_m: float) -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=1, isd=isd_m),
        channel=Channel(backend="native", model="UMa"),
        runtime=RuntimeContext(device="cpu"),
    ).build_params(num_slots=1)

    assert params.phy is not None
    assert params.phy.beta_profile == "uma"
    assert params.phy.beta_values[0].item() == pytest.approx(1.0533802953832299)
    assert params.phy.beta_values[27].item() == pytest.approx(73.6280365343309)
    torch.testing.assert_close(
        params.phy.beta_values,
        build_phy_params(beta_profile="uma", runtime=RuntimeContext(device="cpu")).beta_values,
    )


def test_non_uma_simulation_keeps_the_tdl_a_beta_table() -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native", model="UMi"),
        runtime=RuntimeContext(device="cpu"),
    ).build_params(num_slots=1)

    assert params.phy is not None
    assert params.phy.beta_profile == "tdl_a"
    assert params.phy.beta_values[0].item() == pytest.approx(0.5881094014219229)


@pytest.mark.parametrize("profile", ["missing", "uma_isd500_tilt6"])
def test_unknown_beta_profile_is_rejected(profile: str) -> None:
    with pytest.raises(ValueError, match="unknown EESM beta profile"):
        build_phy_params(beta_profile=profile, runtime=RuntimeContext(device="cpu"))


def test_cuphy_is_default_and_maps_prb_boundary_to_exact_curve_keys() -> None:
    phy = build_phy_params(max_rbs_scheduled=273, runtime=RuntimeContext(device="cpu"))

    for n_prb, expected in (
        (114, AwgnCurveKey(2, 0, 1, 2, 3840)),
        (115, AwgnCurveKey(2, 0, 1, 2, 1960)),
    ):
        curve_index = int(phy.curve_index_by_prb_count[0, 0, n_prb - 1])
        assert phy.curve_keys[curve_index] == expected
        assert bool(phy.curve_exact_by_prb_count[0, 0, n_prb - 1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_curve_bank_construction_batches_tensors_and_preserves_measurements(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    phy_parameters._cuphy_curve_tables.cache_clear()
    tensor_calls = []
    original_tensor = torch.tensor

    def tracked_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        tensor_calls.append(kwargs.get("device"))
        return original_tensor(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "tensor", tracked_tensor)
        _, curves, x, y, lengths, indices, exact = phy_parameters._cuphy_curve_tables(
            RuntimeContext(device="cpu", dtype=dtype)
        )
    assert len(tensor_calls) <= 6
    assert x.is_contiguous() and y.is_contiguous()
    assert x.dtype == y.dtype == dtype
    assert indices.dtype == lengths.dtype == torch.long
    assert exact.dtype == torch.bool
    bundle = load_phy_abstraction_bundle()
    selected = sorted(bundle.runtime_curve_indices, key=lambda item: item[1])
    for compact, (_, raw_index) in enumerate(selected):
        raw = bundle.curves[raw_index]
        expected = torch.tensor([raw.snr_db, reconstruct_raw_curve(raw)], dtype=dtype)
        assert torch.equal(curves[compact], expected)
        n = expected.shape[1]
        assert lengths[compact] == n
        assert torch.equal(x[compact, :n], expected[0])
        assert torch.equal(y[compact, :n], expected[1])
        assert torch.all(x[compact, n:] == expected[0, -1])
        assert torch.all(y[compact, n:] == expected[1, -1])


def test_repeated_sizing_does_not_recompute_segmentation(monkeypatch: pytest.MonkeyPatch) -> None:
    phy_parameters._tbs_tables.cache_clear()
    calls = []
    original = phy_parameters.segment_transport_block

    def tracked_segmentation(*args: Any, **kwargs: Any) -> LdpcSegmentation:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(phy_parameters, "segment_transport_block", tracked_segmentation)
    first = phy_parameters._tbs_tables(28, 2, 271, 142)
    calls.clear()
    repeated = phy_parameters._tbs_tables(28, 2, 271, 142)
    assert not calls
    assert repeated == first
    other_width = phy_parameters._tbs_tables(28, 2, 270, 142)
    assert calls
    assert all(len(rank) == 270 for mcs in other_width[0] for rank in mcs)
