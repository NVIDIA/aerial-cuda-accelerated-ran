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

"""Exact oracle/candidate comparison gates for the DL spine migration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.slots.stages import (
    DlDuTransmit,
    DlPduIntent,
    DlRadioLinkOutput,
    DlRuTransmit,
    DlUeRxInput,
    DownlinkSlotStages,
)
from tools.downlink_shadow import (
    REPRESENTATIVE_DOWNLINK_SHADOW_CASES,
    assert_downlink_parity,
    capture_downlink_parity,
    compare_downlink_parity,
    compare_downlink_shadow_runners,
    representative_downlink_shadow_case,
)


def _accepted(*, grid_delta: complex = 0j, rng_offset: int = 17):
    grid = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex128) + grid_delta
    clean = grid * 2
    received = clean + (0.25 - 0.5j)
    gnb_pdu = struct(type="pdsch", pdschPduIdx=1, idxUE=0, TBSize=16)
    ue_pdu = struct(type="pdsch", pdschPduIdx=1, idxUE=0, TBSize=16)
    stages = DownlinkSlotStages(
        du_transmit=DlDuTransmit(
            (
                DlPduIntent(
                    allocation_id="pdsch-1",
                    channel="pdsch",
                    pdu_index=1,
                    ue_indices=(0,),
                    compatibility_pdu=gnb_pdu,
                ),
            ),
            grid,
        ),
        ru_transmit=DlRuTransmit(grid, None),
        link_outputs=(
            DlRadioLinkOutput(
                ue_index=0,
                clean_signal=clean,
                received_signal=received,
                time_domain=False,
            ),
        ),
        ue_rx_inputs=(
            DlUeRxInput(
                ue_index=0,
                clean_signal=clean,
                received_signal=received,
                pdus=(ue_pdu,),
                time_domain=False,
            ),
        ),
    )
    compatibility = struct(
        passFlag=1,
        detErr=1,
        detectionErrorCount=0,
        gNB=struct(FAPIpdu=[gnb_pdu], Phy=struct(tx=struct(Xtf=grid))),
        UE=[struct(FAPIpdu=[ue_pdu])],
        SysPar=struct(SimCtrl=struct(matlabRngStream=struct(offset=rng_offset))),
    )
    return SimpleNamespace(
        passed=True,
        detected=True,
        detection_error_count=0,
        rng_final_offset=rng_offset,
        stages=stages,
        simulator_result=compatibility,
    )


def test_representative_inventory_covers_six_distinct_migration_paths() -> None:
    assert tuple(case.name for case in REPRESENTATIVE_DOWNLINK_SHADOW_CASES) == (
        "ssb",
        "pdcch",
        "csirs",
        "pdsch-single",
        "pdsch-mmimo",
        "dlmix",
    )
    assert representative_downlink_shadow_case("pdsch-mmimo").runner == ("performance")
    with pytest.raises(KeyError, match="unknown DL shadow case"):
        representative_downlink_shadow_case("not-real")


def test_exact_snapshot_is_immutable_against_later_execution_mutation() -> None:
    case = representative_downlink_shadow_case("pdsch-single")
    accepted = _accepted()
    oracle = capture_downlink_parity(case, accepted)
    accepted.stages.du_transmit.frequency_grid.add_(100)
    candidate = capture_downlink_parity(case, _accepted())

    assert compare_downlink_parity(oracle, candidate).passed
    assert_downlink_parity(oracle, candidate)


def test_runner_harness_compares_independent_paths() -> None:
    case = representative_downlink_shadow_case("pdsch-single")

    report = compare_downlink_shadow_runners(
        case, lambda _case: _accepted(), lambda _case: _accepted()
    )

    assert report.passed


@pytest.mark.parametrize(
    ("field", "expected_path"),
    (
        ("passed", "passed"),
        ("detected", "detected"),
        ("detection_error_count", "detection_error_count"),
        ("rng_final_offset", "rng_final_offset"),
        ("gnb_pdus", "gnb_pdus"),
        ("ue_pdus", "ue_pdus"),
        ("tensors", "tensors"),
        ("artifact_digests", "artifact_digests"),
    ),
)
def test_exact_comparator_reports_every_observable_boundary(
    field: str,
    expected_path: str,
) -> None:
    case = representative_downlink_shadow_case("pdsch-single")
    oracle = capture_downlink_parity(case, _accepted())
    if field == "passed":
        candidate = replace(oracle, passed=False)
    elif field == "detected":
        candidate = replace(oracle, detected=False)
    elif field == "detection_error_count":
        candidate = replace(oracle, detection_error_count=1)
    elif field == "rng_final_offset":
        candidate = replace(oracle, rng_final_offset=18)
    elif field == "gnb_pdus":
        candidate = replace(oracle, gnb_pdus=("changed",))
    elif field == "ue_pdus":
        candidate = replace(oracle, ue_pdus=("changed",))
    elif field == "tensors":
        candidate = replace(
            oracle,
            tensors=(("du.frequency_grid", torch.zeros(2, dtype=torch.complex128)),),
        )
    else:
        candidate = replace(oracle, artifact_digests=(("TV.h5", "0" * 64),))

    report = compare_downlink_parity(oracle, candidate)

    assert not report.passed
    assert any(expected_path in difference for difference in report.differences)
    with pytest.raises(AssertionError, match="DL shadow parity failed"):
        assert_downlink_parity(oracle, candidate)


def test_artifact_bytes_are_part_of_exact_shadow_contract(tmp_path: Path) -> None:
    case = representative_downlink_shadow_case("dlmix")
    first = tmp_path / "oracle" / "TV.h5"
    second = tmp_path / "candidate" / "TV.h5"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"accepted")
    second.write_bytes(b"candidate")
    oracle = capture_downlink_parity(case, _accepted(), artifacts=(first,))
    candidate = capture_downlink_parity(case, _accepted(), artifacts=(second,))

    assert not compare_downlink_parity(oracle, candidate).passed
    second.write_bytes(b"accepted")
    candidate = capture_downlink_parity(case, _accepted(), artifacts=(second,))
    assert compare_downlink_parity(oracle, candidate).passed
