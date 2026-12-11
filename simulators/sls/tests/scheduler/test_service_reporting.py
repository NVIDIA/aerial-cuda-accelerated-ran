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

"""Completed histories supply service counts without duplicating live counters."""

from __future__ import annotations

import pytest
import torch

from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.service_reporting import summarize_file_scheduling
from aerial_sls.traffic.progress import CellServiceRecord, SchedulingSnapshot, UeServiceRecord


@pytest.mark.parametrize("dynamic", [False, True])
def test_summary_counts_dl_service_once_and_unions_shared_prbs(dynamic: bool) -> None:
    history = SchedulerDecisionHistory.allocate(3, 1, 4, 4, record_prb_extents=dynamic)
    if dynamic:
        history._ensure_allocation_capacity(4, slot=0)
    history.eligible[:2, :3] = True
    history.queue_position[0, :3] = 0
    history.queue_position[1, :2] = 1
    history.process_id[0, :2, 0] = 0
    history.process_id[1, [0, 2], 0] = 1
    history.is_retransmission[1, [0, 2], 0] = True
    history.process_id[:, :, 1] = 0
    history.process_id[0, 1, 2] = 0
    if dynamic:
        assert history.prb_start is not None
        history.prb_start[0, :2, 0] = history.prb_start.new_tensor([8, 0])
        assert history.prb_length is not None
        history.prb_length[0, :2, 0] = 16
        history.prb_start[1, [0, 2], 0] = history.prb_start.new_tensor([8, 32])
        history.prb_length[1, [0, 2], 0] = history.prb_length.new_tensor([16, 8])
        history.prb_start[0, 1, 2] = 4
        history.prb_length[0, 1, 2] = 4
    snapshot = SchedulingSnapshot(
        ues=(UeServiceRecord(0, 0), UeServiceRecord(1, 0), UeServiceRecord(2, 1)),
        cells=(CellServiceRecord(0), CellServiceRecord(1)),
    )

    summary = summarize_file_scheduling(
        snapshot,
        history,
        torch.tensor([0, 0, 1]),
        downlink_slots=torch.tensor([True, False, True, True]),
        allocation_size_rbs=16,
        max_rbs_scheduled=64,
    )

    assert [ue.eligible_dl_slots for ue in summary.ues] == [2, 2, 0]
    assert [ue.selected_dl_slots for ue in summary.ues] == [2, 1, 0]
    assert [ue.new_data_slots for ue in summary.ues] == [2, 0, 0]
    assert [ue.retry_slots for ue in summary.ues] == [0, 1, 0]
    assert [cell.dl_slots for cell in summary.cells] == [3, 3]
    assert [cell.available_prb_slots for cell in summary.cells] == [192, 192]
    assert [cell.occupied_prb_slots for cell in summary.cells] == [36 if dynamic else 64, 0]
    assert snapshot.ues[0].eligible_dl_slots is None
    assert snapshot.cells[0].occupied_prb_slots is None
    history.process_id.fill_(-1)
    history.eligible.zero_()
    assert summary.ues[0].new_data_slots == 2
    assert summary.ues[0].eligible_dl_slots == 2
