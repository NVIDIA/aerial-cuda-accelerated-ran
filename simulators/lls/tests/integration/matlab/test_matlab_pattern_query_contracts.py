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

"""Pattern query aliases, argument errors and POC2 row-schema contracts."""

import importlib

import numpy as np
import pytest


@pytest.fixture(
    params=[
        "aerial_lls.catalogs.mixed_runtime",
        "aerial_lls.regression.launch_patterns._matlab_runtime",
    ]
)
def runtime(request, monkeypatch):
    module = importlib.import_module(request.param)
    entry = {
        "id": "tiny",
        "pattern": 3.5,
        "genperf": True,
        "base_tv_only": True,
        "pattern_type": "CA",
        "channel": "demo",
        "config_cells": [1, 2],
        "full_cells": [2, 3],
        "compact_cells": [1],
        "dl_tv": [[100, 101], [102]],
        "ul_tv": 500,
        "ranges": {"DLMIX": {"main": [100, 102]}, "BFW": 9350},
        "s_slot": {"tv": "700:701"},
        "bfw": {"dl_tv": 900, "ul_tv": 901},
        "bfw_srs_bind": [
            {
                "srs_tv": 800,
                "srs_slot": 2,
                "srs_name_slot": 1,
                "bfw_dl_tv": 900,
                "bfw_dl_slots": 3,
                "bfw_ul_tv": 901,
                "bfw_ul_slots": 4,
            }
        ],
        "overrides": [
            {
                "base_pattern": 2,
                "cell_idx": 1,
                "tv": 100,
                "tv_increments": 5,
                "slot": 3,
                "tv_name_slot": 2,
                "mix_tv": 4,
                "target_dl": 1,
                "verbose": 0,
            }
        ],
    }
    registry = {
        "genperf": {"compact_patterns": ["tiny"]},
        "poc2": {"compact_patterns": [3.5]},
    }
    monkeypatch.setattr(module, "_yaml_patterns", lambda: (registry, [entry]))
    return module


def test_pattern_queries_preserve_aliases_and_command_range_format(runtime):
    query = runtime.perfPatternTvYaml
    assert query("GENPERF_PATTERN_NAMES") == ["tiny"]
    assert query("genperf_pattern_names", "selected") == ["tiny"]
    assert query("genperf_pattern_names", "compact") == ["tiny"]
    assert query("base_tv_only", "tiny") is True
    assert query("pattern_number", "tiny") == 3.5
    assert query("pattern_id", 3.5) == "tiny"
    assert query("poc2_pattern", "tiny") is True
    assert query("genperf_commands", "tiny") == (
        "testCompGenTV_dlmix([100:102])",
        "",
        "testCompGenTV_bfw([9350])",
    )
    assert np.asarray(query("compact_case_set")).tolist() == [[3.5]]


@pytest.mark.parametrize(
    "action,args,message",
    [
        ("genperf_pattern_names", ("full", "extra"), "expects zero or one"),
        ("genperf_pattern_names", ("missing",), "Unknown genPerfPattern caseSet"),
        ("genperf_commands", (), "expects one pattern id"),
        ("genperf_commands", ("tiny", "extra"), "expects one pattern id"),
        ("unknown", (), "Unsupported perfPatternTvYaml action"),
    ],
)
def test_pattern_queries_preserve_argument_errors(runtime, action, args, message):
    with pytest.raises(RuntimeError, match=message):
        runtime.perfPatternTvYaml(action, *args)


def test_poc2_configuration_keeps_all_seven_cell_table_schemas(runtime):
    tables = runtime.perfPatternTvYaml("poc2_cfg", {"demo": 7})
    assert [table.shape for table in tables] == [
        (1, 7),
        (1, 1),
        (1, 1),
        (1, 3),
        (1, 3),
        (1, 9),
        (1, 10),
    ]
    config = np.asarray(tables[0])
    assert config[0, 0] == 3.5 and config[0, 2] == "CA" and config[0, 6] == 7
    assert np.asarray(config[0, 1]).tolist() == [[1, 2]]
    assert runtime._plain(config[0, 3]) == [[100, 101], 102]
    assert np.asarray(np.asarray(tables[1])[0, 0]).tolist() == [[2, 3]]
    assert np.asarray(np.asarray(tables[2])[0, 0]).tolist() == [[1]]
    assert np.asarray(np.asarray(tables[3])[0, 2]).tolist() == [[700, 701]]
    assert np.asarray(np.asarray(tables[5])[0, 1]).tolist() == [[800]]
    assert np.asarray(np.asarray(tables[5])[0, 8]).size == 0
    assert np.asarray(np.asarray(tables[6])[0, 9]).tolist() == [[0]]
