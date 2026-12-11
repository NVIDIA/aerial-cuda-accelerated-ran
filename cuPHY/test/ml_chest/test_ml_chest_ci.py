#!/usr/bin/env python3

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

"""Stdlib-only CI runner regressions; no compiler, CTest process or GPU is used."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET


if TYPE_CHECKING:
    import run_ml_chest_ci as RUNNER
else:
    # run_path avoids writing bytecode into a read-only source checkout.
    RUNNER = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("run_ml_chest_ci.py"))))


def registration(name: str, labels: Iterable[str] = ("cpu", "mlbased")) -> RUNNER.CTestRegistration:
    # Fresh CTest JSON omits command until the executable has been built.
    return {"name": name, "properties": [{"name": "LABELS", "value": list(labels)}]}


class ConfigureCommandTests(unittest.TestCase):
    def test_host_uses_existing_architecture_presets_and_explicit_native_toolchain(self) -> None:
        for machine, preset in (("x86_64", "minimal-x86"), ("AMD64", "minimal-x86"),
                                ("aarch64", "minimal-arm"), ("arm64", "minimal-arm")):
            with self.subTest(machine=machine):
                command = RUNNER.configure_command("host", Path("/build"), Path("/weights"), machine)
                self.assertEqual(["cmake", "--preset", preset], command[:3])
                self.assertEqual(str(RUNNER.SOURCE / "cuPHY/cmake/toolchains/native"),
                                 command[command.index("--toolchain") + 1])
                self.assertIn("-DENABLE_TESTS=ON", command)
                self.assertIn("-DACAR_ENABLE_ML_CHEST=OFF", command)
                self.assertIn("-DACAR_ENABLE_JOB_POOLS=OFF", command)
                self.assertIn("-DML_CHEST_WEIGHTS_DIR=/weights", command)
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=80-real", command)

    def test_gpu_enables_model_and_required_geometry_without_a_model_preset(self) -> None:
        command = RUNNER.configure_command("gpu", Path("/build"), Path("/weights"), "aarch64")
        self.assertEqual(["cmake", "--preset", "minimal-arm"], command[:3])
        self.assertIn("-DACAR_ENABLE_ML_CHEST=ON", command)
        self.assertIn("-DACAR_ML_CHEST_PLAN_MAX_PRBS=32;64;128;273", command)
        self.assertIn("-DML_CHEST_CUDA_ARCHITECTURES=120f-real", command)
        self.assertNotIn("-DACAR_ENABLE_JOB_POOLS=OFF", command)

    def test_unknown_host_architecture_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "unsupported host architecture"):
            RUNNER.configure_command("host", Path("/build"), Path("/weights"), "unknown")


class BuildTargetsTests(unittest.TestCase):
    def test_fresh_records_without_commands_build_same_named_targets(self) -> None:
        records = [registration("ml_chest_tensor_host_tests"),
                   registration("ml_chest_staging_buffer_host_tests")]
        self.assertEqual(["ml_chest_staging_buffer_host_tests", "ml_chest_tensor_host_tests"],
                         RUNNER.build_targets(records))

    def test_concurrent_and_sanitizer_aliases_resolve_and_deduplicate(self) -> None:
        names = ["ml_chest_validation_concurrent_first_use", "ml_chest_validation_tests",
                 "ml_chest_model_lifecycle_memcheck", "ml_chest_model_ring_racecheck",
                 "ml_chest_model_ring_synccheck", "ml_chest_model_inactive_tests"]
        self.assertEqual(["ml_chest_model_inactive_tests", "ml_chest_validation_tests"],
                         RUNNER.build_targets([registration(name) for name in names]))

    def test_script_registrations_do_not_become_executable_targets(self) -> None:
        names = ["ml_chest_ci_runner_tests", "ml_chest_routing_config",
                 "ml_chest_model_init_tests"]
        self.assertEqual(["ml_chest_model_init_tests"],
                         RUNNER.build_targets([registration(name) for name in names]))

    def test_empty_or_script_only_selection_is_rejected(self) -> None:
        for names in ([], ["ml_chest_ci_runner_tests", "ml_chest_routing_config"]):
            with self.subTest(names=names):
                with self.assertRaisesRegex(RuntimeError, "no ML executable build targets"):
                    RUNNER.build_targets([registration(name) for name in names])

    def test_existing_command_does_not_change_registration_mapping(self) -> None:
        record = registration("ml_chest_tensor_host_tests")
        record["command"] = ["/previous-build/ml_chest_tensor_host_tests"]
        self.assertEqual(["ml_chest_tensor_host_tests"], RUNNER.build_targets([record]))


class DiscoveryTests(unittest.TestCase):
    @staticmethod
    def host_records() -> list[RUNNER.CTestRegistration]:
        return [registration(name) for name in sorted(RUNNER.HOST_REQUIRED)]

    @classmethod
    def gpu_records(cls) -> list[RUNNER.CTestRegistration]:
        return cls.host_records() + [registration(name, ("mlbased", "gpu"))
                                     for name in sorted(RUNNER.GPU_REQUIRED)]

    def discover(self, records: Sequence[RUNNER.CTestRegistration],
                 lane: RUNNER.Lane = "host") -> list[RUNNER.CTestRegistration]:
        result = SimpleNamespace(stdout=json.dumps({"tests": records}))
        with patch.object(RUNNER.subprocess, "run", return_value=result) as query:
            tests = RUNNER.discover(Path("/fresh-build"), lane, {})
        query.assert_called_once()
        self.assertEqual(["ctest", "--test-dir", "/fresh-build", "--show-only=json-v1"],
                         query.call_args.args[0])
        self.assertTrue(query.call_args.kwargs["check"])
        return tests

    def test_host_requires_both_labels_and_includes_future_host_suites(self) -> None:
        records = self.host_records() + [
            registration("future_host_suite"), registration("gpu_only", ("gpu", "mlbased")),
            registration("metadata_only", ("metadata", "mlbased")),
            registration("unrelated_cpu", ("cpu",)), registration("prefix_label", ("cpu_extra", "mlbased"))]
        selected = self.discover(records)
        self.assertEqual(RUNNER.HOST_REQUIRED | {"future_host_suite"},
                         {test["name"] for test in selected})
        self.assertIn("future_host_suite", RUNNER.build_targets(selected))

    def test_python_runner_is_required_but_has_no_build_target(self) -> None:
        self.assertIn("ml_chest_ci_runner_tests", RUNNER.HOST_REQUIRED)
        selected = self.discover(self.host_records())
        self.assertIn("ml_chest_ci_runner_tests", {test["name"] for test in selected})
        self.assertNotIn("ml_chest_ci_runner_tests", RUNNER.build_targets(selected))

    def test_gpu_includes_metadata_and_cpu_labeled_model_init(self) -> None:
        records = self.gpu_records()
        for record in records:
            if record["name"] == "ml_chest_validation_tests":
                record["properties"] = [{"name": "LABELS", "value": ["metadata", "mlbased"]}]
            if record["name"] == "ml_chest_model_init_tests":
                record["properties"] = [{"name": "LABELS", "value": ["cpu", "mlbased"]}]
        self.assertEqual(RUNNER.HOST_REQUIRED | RUNNER.GPU_REQUIRED,
                         {test["name"] for test in self.discover(records, "gpu")})

    def test_missing_required_host_registration_fails_closed(self) -> None:
        records = [record for record in self.host_records()
                   if record["name"] != "ml_chest_runtime_contract_tests"]
        with self.assertRaisesRegex(RuntimeError, "ml_chest_runtime_contract_tests"):
            self.discover(records)

    def test_missing_required_gpu_fixture_fails_closed(self) -> None:
        records = [record for record in self.gpu_records()
                   if record["name"] != "ml_chest_model_init_tests"]
        with self.assertRaisesRegex(RuntimeError, "ml_chest_model_init_tests"):
            self.discover(records, "gpu")

    def test_disabled_selected_tests_are_rejected(self) -> None:
        for name in ("ml_chest_runtime_contract_tests", "future_host_suite"):
            with self.subTest(name=name):
                records = self.host_records() + [registration("future_host_suite")]
                record = next(item for item in records if item["name"] == name)
                record["properties"].append({"name": "DISABLED", "value": True})
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    self.discover(records)

    def test_test_properties_cannot_filter_shard_or_redirect_results(self) -> None:
        for property_name in ("ENVIRONMENT", "ENVIRONMENT_MODIFICATION"):
            for setting in ("GTEST_FILTER=*OneCase*", "GTEST_OUTPUT=xml:elsewhere", "GTEST_TOTAL_SHARDS=2"):
                with self.subTest(property_name=property_name, setting=setting):
                    records = self.host_records()
                    records[0]["properties"].append({"name": property_name, "value": [setting]})
                    with self.assertRaisesRegex(RuntimeError, "overrides GTest policy"):
                        self.discover(records)

    def test_failed_ctest_query_is_not_an_empty_success(self) -> None:
        with patch.object(RUNNER.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "ctest")):
            with self.assertRaises(subprocess.CalledProcessError):
                RUNNER.discover(Path("/fresh-build"), "host", {})


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="ml-chest-ci-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.report = self.root / "current-run"
        (self.report / "gtest").mkdir(parents=True)
        self.write_reports()

    def write_reports(self, registrations: Iterable[str] = ("required_registration",),
                      cases: Iterable[str] = ("GraphReplay/0",)) -> None:
        ctest = ET.Element("testsuite")
        for name in registrations:
            ET.SubElement(ctest, "testcase", name=name, status="run")
        ET.ElementTree(ctest).write(self.report / "ctest.xml", encoding="utf-8")
        gtest = ET.Element("testsuites")
        suite = ET.SubElement(gtest, "testsuite", name="Model")
        for name in cases:
            ET.SubElement(suite, "testcase", name=name, classname="Model", status="run", result="completed")
        ET.ElementTree(gtest).write(self.report / "gtest/result.xml", encoding="utf-8")
        (self.report / "ctest.log").write_text("All selected registrations executed\n", encoding="utf-8")

    def check(self) -> set[str]:
        return RUNNER.check_reports(self.report, {"required_registration"})

    def test_completed_reports_return_normalized_case_names(self) -> None:
        self.assertEqual({"GraphReplay"}, self.check())

    def test_stale_missing_or_extra_junit_registrations_are_rejected(self) -> None:
        for registrations in ((), ("previous_registration",),
                              ("required_registration", "previous_registration")):
            with self.subTest(registrations=registrations):
                self.write_reports(registrations=registrations)
                with self.assertRaisesRegex(RuntimeError, "exactly the selected"):
                    self.check()

    def test_ctest_skips_failures_errors_and_disabled_results_are_rejected(self) -> None:
        for field, value in (("tag", "skipped"), ("tag", "failure"), ("tag", "error"),
                             ("status", "notrun"), ("status", "disabled")):
            with self.subTest(field=field, value=value):
                self.write_reports()
                path = self.report / "ctest.xml"
                tree = ET.parse(path)
                case = tree.getroot().find("testcase")
                assert case is not None
                if field == "tag":
                    ET.SubElement(case, value)
                else:
                    case.set(field, value)
                tree.write(path, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "CTest did not pass"):
                    self.check()

    def test_gtest_skips_failures_errors_and_suppressed_cases_are_rejected(self) -> None:
        for field, value in (("tag", "skipped"), ("tag", "failure"), ("tag", "error"),
                             ("status", "notrun"), ("result", "skipped"), ("result", "suppressed")):
            with self.subTest(field=field, value=value):
                self.write_reports()
                path = self.report / "gtest/result.xml"
                tree = ET.parse(path)
                case = tree.getroot().find(".//testcase")
                assert case is not None
                if field == "tag":
                    ET.SubElement(case, value)
                else:
                    case.set(field, value)
                tree.write(path, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "skipped/failed GoogleTest"):
                    self.check()

    def test_zero_gtest_cases_are_rejected(self) -> None:
        self.write_reports(cases=())
        with self.assertRaisesRegex(RuntimeError, "zero GoogleTest cases"):
            self.check()

    def test_previous_run_xml_cannot_supply_missing_current_results(self) -> None:
        previous = self.root / "previous-run"
        previous.mkdir()
        (self.report / "gtest/result.xml").rename(previous / "result.xml")
        with self.assertRaisesRegex(RuntimeError, "no GoogleTest XML"):
            self.check()

    def test_missing_junit_does_not_fall_back_to_previous_run(self) -> None:
        (self.report / "ctest.xml").rename(self.root / "previous-ctest.xml")
        with self.assertRaises(FileNotFoundError):
            self.check()

    def test_malformed_xml_is_not_accepted_as_a_pass(self) -> None:
        for relative in ("ctest.xml", "gtest/result.xml"):
            with self.subTest(relative=relative):
                self.write_reports()
                (self.report / relative).write_text("<truncated", encoding="utf-8")
                with self.assertRaises(ET.ParseError):
                    self.check()

    def test_console_skip_or_zero_case_markers_are_rejected(self) -> None:
        for output in ("[  SKIPPED ] Model.GraphReplay\n", "Running 0 tests from 0 test suites.\n"):
            with self.subTest(output=output):
                (self.report / "ctest.log").write_text(output, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "skipped or zero-case"):
                    self.check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
