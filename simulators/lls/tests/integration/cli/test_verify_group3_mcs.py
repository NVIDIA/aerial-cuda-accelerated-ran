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

"""Cheap checks for the documented Group-3 fixed-MCS replay command."""

import json
from pathlib import Path

import pytest

from aerial_lls.test import verify_group3_mcs
from tests._paths import PROJECT_ROOT

SOURCE_REPORT = PROJECT_ROOT / "docs/run_perfsim_validation.md"


def test_group3_mcs_table_has_all_documented_points() -> None:
    assert verify_group3_mcs.DEFAULT_TABLE.is_file()
    for mode in ("mmse", "dft", "rkhs", "perfect"):
        points = verify_group3_mcs.table_points(verify_group3_mcs.DEFAULT_TABLE, mode)
        assert points == verify_group3_mcs.table_points(SOURCE_REPORT, mode)
        assert set(points) == set(range(7911, 7919))
        assert all(len(row) == 7 for row in points.values())
    assert (
        verify_group3_mcs.table_points(verify_group3_mcs.DEFAULT_TABLE, "mmse")[7916][0]
        is None
    )
    assert (
        verify_group3_mcs.table_points(verify_group3_mcs.DEFAULT_TABLE, "rkhs")[7916][0]
        == 0
    )


def test_group3_mcs_replay_dry_run_does_not_execute_gpu(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    output = tmp_path / "results.json"
    assert (
        verify_group3_mcs.main(
            [
                "--mode",
                "rkhs",
                "--gpu-ids",
                "4,5,6,7",
                "--output",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "56 fixed-MCS points" in capsys.readouterr().out
    assert not output.exists()


def test_group3_malformed_mcs_cell_reports_parser_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    table = tmp_path / "malformed.md"
    source = verify_group3_mcs.DEFAULT_TABLE.read_text(encoding="utf-8")
    rows = source.splitlines()
    for index, row in enumerate(rows):
        if row.startswith("| 7911 "):
            cells = row.split("|")
            cells[4] = " 0 "
            rows[index] = "|".join(cells)
            break
    else:
        pytest.fail("default MCS table has no TC7911 row")
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        verify_group3_mcs.main(
            [
                "--mode",
                "dft",
                "--table",
                str(table),
                "--output",
                str(tmp_path / "output.json"),
                "--dry-run",
            ]
        )
    assert error.value.code == 2
    assert "error: list index out of range" in capsys.readouterr().err


def test_group3_dft_replay_reads_search_results(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    search = tmp_path / "dft-search.json"
    search.write_text(
        json.dumps(
            {
                "schema": "lls.group3-mcs-search.v1",
                "configuration": {
                    "channel_knowledge": "estimated",
                    "estimated_channel_estimator": "dft",
                },
                "cases": [
                    {
                        "case_id": case_id,
                        "snr_results": [
                            {"snr_db": snr, "selected_mcs": 0 if snr >= 0 else None}
                            for snr in verify_group3_mcs.SNRS_DB
                        ],
                    }
                    for case_id in range(7911, 7919)
                ],
            }
        )
    )
    assert verify_group3_mcs.dft_search_points(search)[7911] == (None, 0, 0, 0, 0, 0, 0)
    assert (
        verify_group3_mcs.main(
            [
                "--mode",
                "dft",
                "--search-json",
                str(search),
                "--output",
                str(tmp_path / "replay.json"),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "56 fixed-MCS points" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ("mmse", "dft", "rkhs", "perfect"))
def test_group3_replay_reads_matching_search_results(
    mode: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    search = tmp_path / "search.json"
    search.write_text(
        json.dumps(
            {
                "schema": "lls.group3-mcs-search.v1",
                "configuration": {
                    "channel_knowledge": "perfect"
                    if mode == "perfect"
                    else "estimated",
                    "estimated_channel_estimator": None if mode == "perfect" else mode,
                },
                "cases": [
                    {
                        "case_id": case_id,
                        "snr_results": [
                            {"snr_db": snr, "selected_mcs": 0 if snr >= 0 else None}
                            for snr in verify_group3_mcs.SNRS_DB
                        ],
                    }
                    for case_id in range(7911, 7919)
                ],
            }
        )
    )
    assert (
        verify_group3_mcs.main(
            [
                "--mode",
                mode,
                "--search-json",
                str(search),
                "--output",
                str(tmp_path / "qualified.json"),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "56 fixed-MCS points" in capsys.readouterr().out

    wrong_mode = "mmse" if mode != "mmse" else "perfect"
    with pytest.raises(SystemExit):
        verify_group3_mcs.main(
            [
                "--mode",
                wrong_mode,
                "--search-json",
                str(search),
                "--output",
                str(tmp_path / "qualified.json"),
                "--dry-run",
            ]
        )
