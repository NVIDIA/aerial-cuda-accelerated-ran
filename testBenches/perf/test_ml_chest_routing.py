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

"""CPU regression coverage for the Phase-3 ML ChEst routing-log checks."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path


class MlChestRoutingTest(unittest.TestCase):
    ROUTE = (
        "ML-based ChEst routing summary: scope=full_slot_admission setup=1 "
        "ml_admitted_groups=7 ml_admitted_samples=17 mmse_routed_groups=1 "
        "mmse_routed_samples=3 capacity=32 active_plans=0xf"
    )
    COUNTER = (
        "ML-based ChEst fallback counter: scope=full_slot_admission "
        "reason=dmrs_occasions slot_groups=1 total_groups=1 emitted=1 suppressed=0"
    )
    FALLBACK = (
        "ML-based ChEst fallback: scope=full_slot_admission setup=1 cell=0 slot=0 "
        "group=0 route=MMSE reason=dmrs_occasions reason_mask=0x4 total=1 "
        "suppressed=0 layers=1 start_prb=18 prbs=8 dmrs_occasions=3 dmrs_bitmap=0x884 "
    )
    INITIALIZED = "ML-based ChEst initialized: capacity=32 abi=5"

    @classmethod
    def setUpClass(cls: type["MlChestRoutingTest"]) -> None:
        script = (Path(__file__).parent / "ml_chest" / "perf_func_ml_chest.sh").read_text()
        # Load only the real checker, not the GPU/MPS orchestration at top level.
        helper = re.search(r"(?ms)^function checkMlChestFallback \{\n.*?^\}", script)
        pattern = re.search(r"^ML_CHEST_MMSE_FALLBACK_PATTERN='([^']*)'", script, re.M)
        if helper is None or pattern is None:
            raise AssertionError("Phase-3 routing checker or allowed-fallback pattern is missing")
        cls.helper = helper.group()
        cls.allowed_fallback = pattern.group(1)

    def routing_log(
        self, route: str | None = None, counter: str | None = None, pipelines: int = 2
    ) -> str:
        return "\n".join(
            [self.INITIALIZED]
            + [self.FALLBACK, route or self.ROUTE, counter or self.COUNTER] * pipelines
        ) + "\n"

    def check_log(self, log: str, allowed: str | None = None) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="ml-chest-routing-") as temporary:
            (Path(temporary) / "run.log").write_text(log)
            return subprocess.run(
                ["bash", "-c", "set -eo pipefail\n" + self.helper
                 + '\ncheckMlChestFallback "$1"\n', "routing-test",
                 self.allowed_fallback if allowed is None else allowed],
                cwd=temporary, capture_output=True, text=True, timeout=10, check=False,
            )

    def test_one_symbol_routing_is_accepted_for_both_pipelines(self) -> None:
        result = self.check_log(self.routing_log())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_routing_pattern_matches_cuphy_unit_test(self) -> None:
        unit_script = (Path(__file__).resolve().parents[2]
                       / "cuPHY" / "test" / "cuphy_unit_test.sh").read_text()
        pattern = r"local expected_route='(ML-based ChEst routing summary:[^']*)'"
        unit_match = re.search(pattern, unit_script)
        perf_match = re.search(pattern, self.helper)
        self.assertIsNotNone(unit_match)
        self.assertIsNotNone(perf_match)
        self.assertEqual(perf_match.group(1), unit_match.group(1))

    def test_incorrect_routing_fields_are_rejected(self) -> None:
        for old, new in (
            ("ml_admitted_groups=7", "ml_admitted_groups=6"),
            ("ml_admitted_samples=17", "ml_admitted_samples=11"),
            ("mmse_routed_groups=1", "mmse_routed_groups=3"),
            ("mmse_routed_samples=3", "mmse_routed_samples=1"),
            ("capacity=32", "capacity=16"),
            ("active_plans=0xf", "active_plans=0x7"),
        ):
            with self.subTest(field=old):
                self.assertNotEqual(self.check_log(
                    self.routing_log(route=self.ROUTE.replace(old, new))).returncode, 0)

    def test_exactly_two_pipeline_summaries_and_counters_are_required(self) -> None:
        for pipelines in (1, 3):
            with self.subTest(pipelines=pipelines):
                self.assertNotEqual(self.check_log(
                    self.routing_log(pipelines=pipelines)).returncode, 0)
        for record in (self.ROUTE, self.COUNTER):
            with self.subTest(missing=record):
                log = self.routing_log().replace(record + "\n", "", 1)
                self.assertNotEqual(self.check_log(log).returncode, 0)

    def test_incorrect_fallback_counters_are_rejected(self) -> None:
        for old, new in (
            ("slot_groups=1", "slot_groups=2"),
            ("total_groups=1", "total_groups=3"),
            ("emitted=1", "emitted=0"),
            ("suppressed=0", "suppressed=1"),
        ):
            with self.subTest(field=old):
                self.assertNotEqual(self.check_log(
                    self.routing_log(counter=self.COUNTER.replace(old, new))).returncode, 0)

    def test_unexpected_fallback_is_rejected(self) -> None:
        log = self.routing_log() + self.FALLBACK.replace("group=0", "group=1") + "\n"
        self.assertNotEqual(self.check_log(log).returncode, 0)

    def test_missing_runtime_initialization_is_rejected(self) -> None:
        log = self.routing_log().replace(self.INITIALIZED, "")
        self.assertNotEqual(self.check_log(log).returncode, 0)

    def test_other_tvs_accept_no_fallback(self) -> None:
        result = self.check_log(self.INITIALIZED + "\n", allowed="^$")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_other_tvs_reject_even_the_known_fallback(self) -> None:
        self.assertNotEqual(self.check_log(self.routing_log(), allowed="^$").returncode, 0)


if __name__ == "__main__":
    unittest.main()
