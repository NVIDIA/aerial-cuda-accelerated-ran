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

"""All-pattern configuration and native execution contracts."""

from __future__ import annotations

from aerial_lls.catalogs.patterns import (
    configurable_genperf_pattern_ids,
    configured_pattern_tv_case_ids,
    configured_perf_pattern_ids,
    executable_pattern_tv_case_ids,
    executable_perf_pattern_ids,
    resolve_perf_pattern,
    select_configurable_perf_patterns,
    select_executable_perf_patterns,
    write_perf_pattern_configs,
)


def test_all_registry_patterns_are_configurable() -> None:
    assert len(configured_perf_pattern_ids()) == 100
    assert len(configurable_genperf_pattern_ids()) == 65
    assert (
        select_configurable_perf_patterns("full") == configurable_genperf_pattern_ids()
    )
    assert select_configurable_perf_patterns("compact")[-1] == "203"
    assert len(select_configurable_perf_patterns("compact")) == 30
    assert resolve_perf_pattern("59.3").pattern_id == "59c"
    assert resolve_perf_pattern("62b").base_tv_only


def test_commands_match_lls_registry_derivation() -> None:
    pattern = resolve_perf_pattern("59c")
    assert pattern.dlmix_command == "testCompGenTV_dlmix([9472:10271])"
    assert pattern.ulmix_command == "testCompGenTV_ulmix([4471:4630])"
    assert pattern.bfw_command == ""


def test_all_live_genperf_patterns_are_executable() -> None:
    assert executable_perf_pattern_ids() == configurable_genperf_pattern_ids()
    assert select_executable_perf_patterns("full") == configurable_genperf_pattern_ids()
    assert select_executable_perf_patterns(
        "compact"
    ) == select_configurable_perf_patterns("compact")
    assert select_executable_perf_patterns((103,)) == ("103",)
    assert select_executable_perf_patterns((107,)) == ("107",)
    assert select_executable_perf_patterns((59.3,)) == ("59c",)


def test_pattern_103_resolves_its_mixed_tv_ranges() -> None:
    assert executable_pattern_tv_case_ids(103, "dlmix") == tuple(range(7520, 7640))
    assert executable_pattern_tv_case_ids(103, "ulmix") == tuple(range(8712, 8872))
    assert executable_pattern_tv_case_ids(103, "bfw") == ()
    assert configured_pattern_tv_case_ids("59c", "dlmix") == tuple(range(9472, 10272))
    assert executable_pattern_tv_case_ids("59c", "dlmix") == tuple(range(9472, 10272))


def test_pattern_107_authorizes_its_fdd_mixed_tv_ranges() -> None:
    assert executable_pattern_tv_case_ids(107, "dlmix") == tuple(range(7640, 7712))
    assert executable_pattern_tv_case_ids(107, "ulmix") == tuple(range(8872, 9016))
    assert executable_pattern_tv_case_ids(107, "bfw") == ()


def test_configuration_export_accepts_non_executable_pattern(tmp_path) -> None:
    paths = write_perf_pattern_configs(("39", "59c", "103"), tmp_path)
    assert {path.name for path in paths} == {
        "Cfg_PERF_PATTERN_39.yaml",
        "Cfg_PERF_PATTERN_59c.yaml",
        "Cfg_PERF_PATTERN_103.yaml",
    }
