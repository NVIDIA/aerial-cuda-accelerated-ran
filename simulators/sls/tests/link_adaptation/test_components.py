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

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import aerial_sls.link_adaptation.olla as olla_module
from aerial_sls import RuntimeContext
from aerial_sls.link_adaptation import ILLA, OLLA, LinkAdaptationModel, OllaFeedback
from aerial_sls.link_adaptation.factory import link_adaptation_model_from_params
from aerial_sls.phy import default_phy_params
from aerial_sls.sim_params import SimParams


@pytest.mark.parametrize("override", ["subclass", "instance"])
def test_prefix_selection_preserves_custom_pooled_evaluator(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    class ScaledILLA(ILLA):
        def batched_pooled_sinr_to_mcs_to_tbs(
            self, *args: Any, **kwargs: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mcs, tbs = super().batched_pooled_sinr_to_mcs_to_tbs(*args, **kwargs)
            return mcs, tbs * 0.5

    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.full((17, 1), 3.0, dtype=torch.float32)
    custom = ScaledILLA()
    illa = custom if override == "subclass" else ILLA()
    if override == "instance":
        monkeypatch.setattr(
            illa, "batched_pooled_sinr_to_mcs_to_tbs", custom.batched_pooled_sinr_to_mcs_to_tbs
        )
    actual = illa.prefix_sinr_to_mcs_to_tbs(sinr, phy, target_bler=0.1)
    expected = [
        illa.batched_pooled_sinr_to_mcs_to_tbs(
            sinr[:width], 1, phy, target_bler=0.1, num_physical_prbs=width
        )
        for width in range(1, 18)
    ]
    for field, values in zip(actual, zip(*expected, strict=True), strict=True):
        assert torch.equal(field, torch.stack(values))


def _params(*, phy_abs_method: int = 2) -> SimParams:
    return cast(
        SimParams,
        SimpleNamespace(
            phy_abs_method=phy_abs_method,
            olla=SimpleNamespace(step_dn=0.5, step_up=2.0),
            phy=SimpleNamespace(
                mcs_table=torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32),
            ),
        ),
    )


def test_olla_parameters_are_derived_from_the_target_bler() -> None:
    params = olla_module.olla_from_target_bler(0.1)

    assert params.step_dn_db == pytest.approx(0.25)
    assert params.step_up_db == pytest.approx(0.02777777777777778)
    assert params.step_dn == pytest.approx(0.9440608762859234)
    assert params.step_up == pytest.approx(1.006416232786019)


def test_factory_rejects_unsupported_phy_abstraction() -> None:
    with pytest.raises(NotImplementedError, match="phy_abs_method=1 is unsupported"):
        link_adaptation_model_from_params(_params(phy_abs_method=1))


@pytest.mark.parametrize("entrypoint", ["direct", "factory"])
def test_illa_selects_highest_strictly_supported_standard_mcs(entrypoint: str) -> None:
    """Exercise MCS decisions and receiver feedback through both controller entrypoints.

    Args:
        entrypoint: Direct controllers or the factory-composed runtime model.
    """
    params = _params()
    if entrypoint == "factory":
        model = link_adaptation_model_from_params(params)
        assert isinstance(model, LinkAdaptationModel)
        assert isinstance(model.illa, ILLA)
        assert isinstance(model.olla, OLLA)
        illa, olla = model.illa, model.olla
    else:
        illa, olla = ILLA(), OLLA()
    bler = torch.tensor(
        [[0.2, 0.1, 0.01], [0.5, 0.4, 0.3]],
        dtype=torch.float32,
    )

    assert illa.select_mcs(bler[0], 0.1) == 2
    assert illa.select_mcs(bler[1], 0.1) == -1
    assert torch.equal(
        illa.select_mcs_batched(bler, 0.1),
        torch.tensor([2.0, -1.0], dtype=torch.float32),
    )
    offsets = torch.ones(2, 2, dtype=torch.float32)
    olla.apply_feedback_batch(
        params,
        offsets,
        [
            OllaFeedback(ue=0, mu_orders=(1,), nack=False, mcs=1),
            OllaFeedback(ue=1, mu_orders=(2,), nack=True, mcs=2),
        ],
    )
    torch.testing.assert_close(offsets, torch.tensor([[2.0, 1.0], [1.0, 0.5]], dtype=torch.float32))


def test_olla_scalar_update_preserves_strict_floor_and_ceiling_gates() -> None:
    params = _params()
    offsets = torch.tensor([[0.3, 3.0]], dtype=torch.float32)

    OLLA.update(params, offsets, ue=0, n_mu=1, nack=True, mcs=1)
    OLLA.update(params, offsets, ue=0, n_mu=2, nack=False, mcs=1)

    assert torch.equal(offsets, torch.tensor([[0.3, 3.0]], dtype=torch.float32))


def test_olla_updates_offset_tensor_directly() -> None:
    params = _params()
    offsets = torch.ones(1, 1, dtype=torch.float32)

    OLLA.update(params, offsets, ue=0, n_mu=1, nack=True, mcs=2)

    assert torch.equal(offsets, torch.full((1, 1), 0.5, dtype=torch.float32))


def test_olla_batch_uses_strict_gates_and_skips_ack_at_max_mcs() -> None:
    params = _params()
    offsets = torch.tensor([[0.3], [3.0], [1.0]], dtype=torch.float32)

    OLLA.update_batch(
        params,
        offsets,
        ue_ids=torch.tensor([0, 1, 2]),
        n_mu_ids=torch.ones(3, dtype=torch.long),
        nack=torch.tensor([True, False, False]),
        mcs=torch.tensor([1, 1, 2]),
    )

    assert torch.allclose(
        offsets[:, 0],
        torch.tensor([0.3, 3.0, 1.0], dtype=torch.float32),
    )


def test_olla_applies_receiver_feedback_to_each_mu_order() -> None:
    params = _params()
    offsets = torch.ones(1, 2, dtype=torch.float32)
    feedback = OllaFeedback(ue=0, mu_orders=(1, 2), nack=True, mcs=2)

    OLLA.apply_feedback(params, offsets, feedback)

    assert torch.equal(offsets, torch.full((1, 2), 0.5, dtype=torch.float32))


def test_olla_feedback_batch_keeps_last_outcome_per_ue_mu_pair() -> None:
    params = _params()
    offsets = torch.ones(1, 1, dtype=torch.float32)
    feedback = [
        OllaFeedback(ue=0, mu_orders=(1,), nack=False, mcs=2),
        OllaFeedback(ue=0, mu_orders=(1,), nack=True, mcs=2),
    ]

    OLLA.apply_feedback_batch(params, offsets, feedback)

    assert torch.equal(offsets, torch.full((1, 1), 0.5, dtype=torch.float32))
