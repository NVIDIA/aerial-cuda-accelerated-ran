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

"""POC2 explicit cell requests use configured capacity, preserving defaults."""

from pathlib import Path

import pytest
import yaml

from aerial_lls.regression.launch_patterns.genLP_POC2 import (
    genLP_POC2,
)


@pytest.mark.parametrize("pattern,cells", [(109, 2), (110, 2), (203, 7), (61, 2)])
def test_explicit_cell_count_uses_full_configured_tv_stride(
    tmp_path: Path, pattern: int, cells: int
) -> None:
    assert genLP_POC2(pattern, cells, tv_dir=tmp_path) == 0
    assert {path.name for path in tmp_path.glob("*.yaml")} == {
        f"launch_pattern_F08_{count}C_{pattern}.yaml" for count in range(1, cells + 1)
    }
    document = yaml.safe_load(
        (tmp_path / f"launch_pattern_F08_{cells}C_{pattern}.yaml").read_text()
    )
    assert len(document["Cell_Configs"]) == cells
    assert all(len(slot["config"]) == cells for slot in document["SCHED"])
    if pattern in (109, 110, 203):
        # D and U slot groups keep config_cells as their TV stride, even when
        # requested cells exceeds the usual full_cells/compact_cells defaults.
        final_cell = document["SCHED"][0]["config"][-1]
        assert any(
            f"_{(8872 if pattern == 109 else 8992 if pattern == 110 else 13967) + cells - 1}_"
            in name
            for name in final_cell["channels"]
        )


@pytest.mark.parametrize(
    "patterns,cells", [(109, 41), (110, 41), (203, 16), ([109, 203], 16), ("full", 41)]
)
def test_oversized_cell_count_fails_before_any_output_changes(
    tmp_path: Path, patterns: int | str | list[int], cells: int
) -> None:
    preserved = tmp_path / "launch_pattern_F08_1C_103.yaml"
    preserved.write_text("preserve-existing-output")
    with pytest.raises(ValueError, match="config_cells"):
        genLP_POC2(patterns, cells, tv_dir=tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {preserved.name}
    assert preserved.read_text() == "preserve-existing-output"


@pytest.mark.parametrize("pattern,full_cells", [(109, 1), (110, 1), (203, 6)])
def test_omitted_count_keeps_registry_full_default(
    tmp_path: Path, pattern: int, full_cells: int
) -> None:
    assert genLP_POC2(pattern, tv_dir=tmp_path) == 0
    assert len(list(tmp_path.glob("*.yaml"))) == full_cells
