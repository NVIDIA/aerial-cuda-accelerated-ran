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

"""Check SLS cell/slot selection and the five H5 paths passed to F14."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

PERF_DIR = Path(__file__).resolve().parents[1]


def test_select_exported_cells_at_absolute_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(PERF_DIR))
    from generate_sls_tvs import _select_pairs

    dump = SimpleNamespace(
        meta={"slot_indices": [1, 6, 10]},
        pairs=[(3, 1), (3, 6), (19, 1), (19, 6), (19, 10)],
    )
    assert _select_pairs(dump, [5, 9]) == [(3, 6), (19, 6), (19, 10)]
    with pytest.raises(ValueError, match="requested zero-based slots absent"):
        _select_pairs(dump, [4])


def test_f14_yaml_uses_selected_h5_paths(tmp_path: Path) -> None:
    channels = ("PDSCH", "PUSCH", "SRS", "DLBFW", "ULBFW")
    records = []
    for cell in (19, 3):
        for slot in (0, 5):
            for channel in channels:
                path = Path(
                    f"cell_{cell}/slot_{slot}", channel.lower(), "ranPerf_gNB_CUPHY.h5"
                )
                (tmp_path / path).parent.mkdir(parents=True)
                (tmp_path / path).touch()
                records.append(
                    {
                        "channel": channel.lower(),
                        "source_cell": cell,
                        "source_slot": slot + 1,
                        "absolute_slot": slot,
                        "artifacts": [{"path": str(path)}],
                    }
                )

    manifest = {"source_cells": [19, 3], "slot_indices": [0, 5], "records": records}
    (tmp_path / "summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    template = PERF_DIR / "cubb_gpu_test_config_sls_tvs_f14.yaml"
    output = tmp_path / "benchmark"
    subprocess.run(
        [
            sys.executable,
            str(PERF_DIR / "prepare_cubb_gpu_test_bench.py"),
            "--template",
            str(template),
            "--tv-root",
            str(tmp_path),
            "--output-root",
            str(output),
            "--slots",
            "5",
        ],
        check=True,
    )

    generated = output / "cubb_gpu_test_bench.yaml"
    config = yaml.safe_load(generated.read_text(encoding="utf-8"))["config"]
    assert config["vector_files"] == {
        channel: [
            str(tmp_path / f"cell_{cell}/slot_5/{channel.lower()}/ranPerf_gNB_CUPHY.h5")
            for cell in (3, 19)
        ]
        for channel in channels
    }
