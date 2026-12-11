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

"""CPU-only contract tests: python3 cmake/tests/test_test_build_targets.py."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1] / "TestBuildTargets.cmake"
PRESETS = MODULE.parents[1] / "CMakePresets.json"


class TestBuildTargets(unittest.TestCase):
    def configure(
        self, registration: str, label: str = "sanitizer-oran"
    ) -> tuple[Path, subprocess.CompletedProcess[str]]:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name)
        (source / "child").mkdir()
        (source / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.25)\n'
            'project(test_build_targets NONE)\n'
            'enable_testing()\n'
            f'include("{MODULE.as_posix()}")\n'
            f'set(ACAR_TEST_BUILD_LABEL "{label}")\n'
            'add_subdirectory(child)\n'
            'sdk_add_test_build_target(selected)\n'
        )
        (source / "child" / "CMakeLists.txt").write_text(
            'add_custom_target(dependency COMMAND ${CMAKE_COMMAND} -E touch '
            '${CMAKE_BINARY_DIR}/dependency.built)\n'
            'add_custom_target(wanted COMMAND ${CMAKE_COMMAND} -E touch '
            '${CMAKE_BINARY_DIR}/wanted.built)\n'
            'add_dependencies(wanted dependency)\n'
            'add_custom_target(unrelated ALL COMMAND ${CMAKE_COMMAND} -E touch '
            '${CMAKE_BINARY_DIR}/unrelated.built)\n'
            'add_test(NAME selected_test COMMAND ${CMAKE_COMMAND} -E true)\n'
            + registration
            + '\nsdk_register_test_build_targets()\n'
        )
        build = source / "build"
        result = subprocess.run(
            ["cmake", "-S", str(source), "-B", str(build)],
            capture_output=True, text=True, check=False,
        )
        return build, result

    def test_selected_dependency_closure(self) -> None:
        build, result = self.configure(
            'set_tests_properties(selected_test PROPERTIES '
            'LABELS "cuphy-cp;sanitizer-oran" PROJECT_BUILD_TARGETS "wanted;wanted")'
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        subprocess.run(["cmake", "--build", str(build), "--target", "selected"], check=True)
        self.assertTrue((build / "wanted.built").exists())
        self.assertTrue((build / "dependency.built").exists())
        self.assertFalse((build / "unrelated.built").exists())
        tests = subprocess.run(
            ["ctest", "--test-dir", str(build), "-N", "-L", "^sanitizer-oran$"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("Total Tests: 1", tests.stdout)

    def test_missing_metadata_fails(self) -> None:
        _, result = self.configure(
            'set_tests_properties(selected_test PROPERTIES LABELS sanitizer-oran)'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must set PROJECT_BUILD_TARGETS", result.stderr)

    def test_unknown_target_fails(self) -> None:
        _, result = self.configure(
            'set_tests_properties(selected_test PROPERTIES '
            'LABELS sanitizer-oran PROJECT_BUILD_TARGETS nonexistent)'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown PROJECT_BUILD_TARGETS target", result.stderr)

    def test_empty_selection_fails(self) -> None:
        _, result = self.configure(
            'set_tests_properties(selected_test PROPERTIES LABELS other)'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No build targets registered", result.stderr)

    def test_tv_dependent_sanitizer_registration_fails(self) -> None:
        _, result = self.configure(
            'set_tests_properties(selected_test PROPERTIES '
            'LABELS "sanitizer-oran;requires-tvs" PROJECT_BUILD_TARGETS wanted)'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not carry requires-tvs", result.stderr)

    def test_three_ci_preset_contracts(self) -> None:
        presets = json.loads(PRESETS.read_text())
        configure = {item["name"]: item for item in presets["configurePresets"]}
        build = {item["name"]: item for item in presets["buildPresets"]}
        tests = {item["name"]: item for item in presets["testPresets"]}
        for name in ("asan-arm-debug", "tsan-arm-debug"):
            cache = configure[name]["cacheVariables"]
            self.assertEqual(cache["CMAKE_CUDA_ARCHITECTURES"], "90")
            self.assertEqual(cache["ACAR_BUILD_ORAN_TESTS"]["value"], "ON")
            label = cache["ACAR_TEST_BUILD_LABEL"]
            self.assertEqual(tests[name]["filter"]["include"]["label"], f"^{label}$")
            self.assertEqual(tests[name]["filter"]["exclude"]["label"], "requires-tvs")
            self.assertEqual(build[name]["targets"], ["sdk_selected_tests"])
        regular = "cicd-test-arm-perf"
        self.assertEqual(configure[regular]["cacheVariables"]["CMAKE_CUDA_ARCHITECTURES"], "90")
        self.assertNotIn("targets", build[regular])
        self.assertEqual(tests[regular]["filter"], {"include": {"label": "cuphy-cp"}})


if __name__ == "__main__":
    unittest.main()
