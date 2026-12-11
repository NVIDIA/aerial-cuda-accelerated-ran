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

from dataclasses import replace

import pytest
import torch

from aerial_sls.feedback.process import (
    CsiFeedbackReport,
    merge_feedback_reports,
)


def _report(ue: int, slot: int) -> CsiFeedbackReport:
    value = torch.tensor(float(ue + slot + 1))
    return CsiFeedbackReport(
        source="csirs",
        measured_direction="dl",
        updated_slot=slot,
        channel_estimate=value,
        reported_precoder=value,
        reported_rank=torch.tensor(1),
        reported_sinr=value,
    )


def test_merge_builds_and_partially_refreshes_a_source_report() -> None:
    initial = merge_feedback_reports(
        None,
        {ue: _report(ue, -1) for ue in range(3)},
        source="csirs",
        slot=-1,
        num_ues=3,
    )
    refreshed = merge_feedback_reports(
        initial,
        {1: _report(1, 4)},
        source="csirs",
        slot=4,
        num_ues=3,
    )

    assert refreshed.updated_slot == 4
    assert refreshed.channel_estimate is not None
    assert torch.equal(refreshed.channel_estimate, torch.tensor([0.0, 6.0, 2.0]))
    assert initial.channel_estimate is not None
    assert torch.equal(initial.channel_estimate, torch.tensor([0.0, 1.0, 2.0]))


def test_initial_report_requires_every_ue() -> None:
    with pytest.raises(ValueError, match="cover every UE"):
        merge_feedback_reports(None, {0: _report(0, -1)}, source="csirs", slot=-1, num_ues=2)


def test_persistent_report_drops_the_raw_channel() -> None:
    report = _report(0, -1).persisted()

    assert report.channel_estimate is None
    assert report.reported_precoder is not None


@pytest.mark.parametrize("direction", ["dl", "ul"])
def test_partial_merge_retains_omitted_fields_and_clones_refreshed_fields(direction: str) -> None:
    initial = merge_feedback_reports(
        None,
        {
            ue: replace(
                _report(ue, -1),
                measured_direction=direction,
                singular_values=torch.tensor([ue + 1.0]),
            )
            for ue in range(3)
        },
        source="csirs",
        slot=-1,
        num_ues=3,
    )
    assert initial.reported_sinr is not None
    initial = replace(initial, reported_sinr=initial.reported_sinr.to(torch.float64))
    update = replace(
        _report(1, 4),
        measured_direction=direction,
        reported_sinr=torch.tensor(7.0, dtype=torch.float64),
    )

    refreshed = merge_feedback_reports(initial, {1: update}, source="csirs", slot=4, num_ues=3)

    assert refreshed.measured_direction == direction
    assert refreshed.singular_values is initial.singular_values
    assert refreshed.reported_sinr is not initial.reported_sinr
    assert refreshed.reported_sinr is not None
    assert refreshed.reported_sinr.dtype == torch.float64
    assert initial.reported_sinr is not None
    assert refreshed.reported_sinr.device == initial.reported_sinr.device
    assert torch.equal(refreshed.reported_sinr, torch.tensor([0.0, 7.0, 2.0]))
    refreshed.reported_sinr[0] = 99
    assert initial.reported_sinr.tolist() == [0.0, 1.0, 2.0]


def test_partial_merge_rejects_a_new_optional_field() -> None:
    initial = merge_feedback_reports(None, {0: _report(0, -1)}, source="csirs", slot=-1, num_ues=1)
    update = replace(_report(0, 4), singular_values=torch.ones(2))

    with pytest.raises(
        ValueError, match="^feedback field singular_values is absent from the previous report$"
    ):
        merge_feedback_reports(initial, {0: update}, source="csirs", slot=4, num_ues=1)


def test_initial_merge_rejects_optional_fields_missing_for_one_ue() -> None:
    updates = {0: _report(0, -1), 1: replace(_report(1, -1), reported_sinr=None)}

    with pytest.raises(
        ValueError, match="^feedback field reported_sinr must be present for every updated UE$"
    ):
        merge_feedback_reports(None, updates, source="csirs", slot=-1, num_ues=2)


@pytest.mark.parametrize("previous_direction, update_direction", [("dl", "ul"), ("ul", "dl")])
@pytest.mark.parametrize("updated_ues", [(1,), (0, 1, 2)])
def test_merge_rejects_changes_to_the_previous_measured_direction(
    previous_direction: str, update_direction: str, updated_ues: tuple[int] | tuple[int, int, int]
) -> None:
    initial = merge_feedback_reports(
        None,
        {ue: replace(_report(ue, -1), measured_direction=previous_direction) for ue in range(3)},
        source="csirs",
        slot=-1,
        num_ues=3,
    )
    updates = {
        ue: replace(_report(ue, 4), measured_direction=update_direction) for ue in updated_ues
    }

    with pytest.raises(
        ValueError, match="^feedback updates must match the previous measured direction$"
    ):
        merge_feedback_reports(initial, updates, source="csirs", slot=4, num_ues=3)

    assert initial.measured_direction == previous_direction
    assert initial.reported_sinr is not None
    assert initial.reported_sinr.tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"ue": 3}, "UE 3 is outside a 3-UE report"),
        ({"source": "srs"}, "csirs update contains a srs report"),
        ({"updated_slot": 3}, "feedback report slot must be 4, got 3"),
    ],
)
def test_cross_direction_merge_preserves_update_validation_precedence(
    arguments: dict[str, int] | dict[str, str], message: str
) -> None:
    initial = merge_feedback_reports(
        None,
        {ue: _report(ue, -1) for ue in range(3)},
        source="csirs",
        slot=-1,
        num_ues=3,
    )
    ue = arguments.get("ue", 1)
    assert isinstance(ue, int)
    fields = {name: value for name, value in arguments.items() if name != "ue"}
    update = replace(_report(1, 4), measured_direction="ul", **fields)

    with pytest.raises(ValueError, match=f"^{message}$"):
        merge_feedback_reports(initial, {ue: update}, source="csirs", slot=4, num_ues=3)
