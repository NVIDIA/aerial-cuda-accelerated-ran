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

import hashlib
from dataclasses import replace

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.artifacts.pusch import (
    _structured_complex_fp16,
    write_pusch_gnb_core,
)
from aerial_lls.pusch import PuschCaseConfig, PuschHarqPlan
from aerial_lls.pusch.catalogs.gentv import HARQ_TRANSMISSIONS, pusch_gentv_case
from aerial_lls.pusch.harq import (
    PuschHarqProcessState,
    advance_pusch_harq_state,
    schedule_pusch_harq_attempt,
)
from aerial_lls.runtime import ExecutionPolicy

DATA_RX_SHA256 = (
    "eebb4b8afa22739fdbbdbf1c96cbcd5b26f3a9107f55bd757728c359b7724216",
    "e679de152b951b87a3f09b5310785869dd4e49c61c41c86e3089eb87d24e5f2b",
    "2ec3d9e4a85230ba4f9fc5a0190295765e664b1ddfd8ddd02e4dc6fdb6b0c930",
    "940696ecfb84e5a02be31cd24ec70c4d1276fe10e7f85fda2ab52ea27241923a",
)


def _config() -> PuschCaseConfig:
    return pusch_gentv_case(7324).configs[0]


def test_tc7324_resolves_lls_harq_configuration() -> None:
    config = _config()
    assert config.case_id == 7324
    assert config.coding.transport_block_size == 104
    assert config.coding.transport_crc == "16"
    assert config.coding.base_graph == 2
    assert config.coding.rate_matched_bits == 576
    assert config.allocation.rb_size == 8
    assert not config.transform_precoding


@pytest.mark.parametrize("case_id,transmissions", HARQ_TRANSMISSIONS.items())
def test_all_authored_single_ue_harq_cases_enable_matlab_scheduler(
    case_id: int,
    transmissions: int,
) -> None:
    config = pusch_gentv_case(case_id).configs[0]
    assert config.harq.enabled
    assert config.harq.minimum_transmissions == 1
    assert config.harq.maximum_transmissions == transmissions
    assert config.harq.redundancy_versions == (0, 2, 3, 1)


def test_tc7324_scheduler_uses_committed_feedback_and_cleans_on_success() -> None:
    config = _config()
    templates = tuple(
        replace(config, coding=replace(config.coding, redundancy_version=rv))
        for rv in (0, 2, 3, 1)
    )
    state = PuschHarqProcessState()

    index, scheduled, ndi, rv = schedule_pusch_harq_attempt(config, templates, state)
    assert (index, ndi, rv, scheduled.coding.redundancy_version) == (0, 1, 0, 0)

    soft_buffer = torch.tensor([1.0])
    state = advance_pusch_harq_state(
        config,
        state,
        transport_block_failed=True,
        soft_buffer=soft_buffer,
    )
    index, scheduled, ndi, rv = schedule_pusch_harq_attempt(config, templates, state)
    assert state.soft_buffer is soft_buffer
    assert (index, ndi, rv, scheduled.coding.redundancy_version) == (1, 0, 2, 2)

    state = advance_pusch_harq_state(
        config,
        state,
        transport_block_failed=False,
        soft_buffer=torch.tensor([2.0]),
    )
    assert state == PuschHarqProcessState()
    index, scheduled, ndi, rv = schedule_pusch_harq_attempt(config, templates, state)
    assert (index, ndi, rv, scheduled.coding.redundancy_version) == (0, 1, 0, 0)


def test_tc7324_scheduler_cleans_on_maximum_transmissions() -> None:
    config = _config()
    state = PuschHarqProcessState(attempt_count=3, soft_buffer=torch.tensor([1.0]))
    state = advance_pusch_harq_state(
        config,
        state,
        transport_block_failed=True,
        soft_buffer=torch.tensor([2.0]),
    )
    assert state == PuschHarqProcessState()


def test_harq_scheduler_honors_minimum_transmissions_and_wraps_rv() -> None:
    config = _config()
    config = replace(
        config,
        harq=replace(
            config.harq,
            minimum_transmissions=2,
            maximum_transmissions=6,
        ),
    )
    state = advance_pusch_harq_state(
        config,
        PuschHarqProcessState(),
        transport_block_failed=False,
        soft_buffer=torch.tensor([1.0]),
    )
    assert state.attempt_count == 1
    state = PuschHarqProcessState(4, torch.tensor([1.0]))
    _, _, ndi, rv = schedule_pusch_harq_attempt(config, (config,), state)
    assert (ndi, rv) == (0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tc7324_matches_lls_four_transmission_oracle(tmp_path) -> None:
    plan = PuschHarqPlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    )
    result = plan.run(None)

    assert result.redundancy_versions == (0, 2, 3, 1)
    assert result.new_data_indicators == (1, 0, 0, 0)
    assert [int(slot.receiver.transport_block_error) for slot in result.slots] == [
        1,
        1,
        1,
        0,
    ]
    assert [int(slot.rng_final_offset) for slot in result.slots] == [491520] * 4
    assert result.detected

    hashes = tuple(
        hashlib.sha256(
            _structured_complex_fp16(
                slot.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
            ).tobytes()
        ).hexdigest()
        for slot in result.slots
    )
    assert hashes == DATA_RX_SHA256

    for slot, (config, result, ndi) in enumerate(
        zip(
            result.configs,
            result.slots,
            result.new_data_indicators,
            strict=True,
        )
    ):
        path = write_pusch_gnb_core(
            tmp_path / f"slot{slot}.h5",
            config,
            result,
            new_data_indicator=ndi,
        )
        with h5py.File(path) as artifact:
            assert artifact["reference_cfoEst"].dtype == np.dtype("<f4")
            assert np.array_equal(
                artifact["reference_cfoEst"][()],
                np.ones((1, 14), dtype="<f4"),
            )
