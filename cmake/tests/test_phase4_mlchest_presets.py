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

"""CPU-only checks: python3 cmake/tests/test_phase4_mlchest_presets.py."""

import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "testBenches" / "phase4_test_scripts"
KEY = "ACAR_ENABLE_ML_CHEST"


class Phase4MlchestPresets(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name)
        self.presets = json.loads((ROOT / "CMakePresets.json").read_text())
        # Test real CMake inheritance and cache updates without SDK compilers.
        for preset in self.presets["configurePresets"]:
            if preset["name"].startswith("phase4-toolchain-"):
                preset["toolchainFile"] = "${sourceDir}/toolchain.cmake"
        (self.source / "toolchain.cmake").write_text("")
        (self.source / "CMakePresets.json").write_text(json.dumps(self.presets))
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.25)\nproject(preset_contract NONE)\n"
        )

    def configure(
        self, preset: str, build: str = "build", overrides: tuple[str, ...] = ()
    ) -> str:
        result = subprocess.run(
            ["cmake", "--preset", preset, "-B", str(self.source / build), *overrides],
            cwd=self.source, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.source / build / "CMakeCache.txt").read_text()

    def test_feature_block_only_enables_mlchest(self) -> None:
        feature = next(p for p in self.presets["configurePresets"]
                       if p["name"] == "phase4-feature-ml_chest")
        self.assertTrue(feature["hidden"])
        self.assertEqual(feature["cacheVariables"], {KEY: {"type": "BOOL", "value": "ON"}})

    def test_all_phase4_profiles_and_matching_build_presets(self) -> None:
        builds = {p["name"]: p for p in self.presets["buildPresets"]}
        for preset in self.presets["configurePresets"]:
            name = preset["name"]
            if not name.startswith("phase4-") or preset.get("hidden"):
                continue
            with self.subTest(preset=name):
                expected = "ON" if name.startswith("phase4-perf_mlchest-") else "OFF"
                cache = self.configure(name, build=preset["binaryDir"].replace("${sourceDir}/", ""))
                self.assertIn(f"{KEY}:BOOL={expected}\n", cache)
                self.assertEqual(builds[name]["configurePreset"], name)
                if expected == "ON":
                    self.assertEqual(preset["inherits"][0], "phase4-feature-ml_chest")
                    for key in ("SCF_FAPI_10_04", "ENABLE_20C",
                                "ENABLE_CONFORMANCE_TM_PDSCH_PDCCH"):
                        self.assertIn(f"{key}:BOOL=ON\n", cache)
                    result = subprocess.run(
                        ["cmake", "--build", "--preset", name], cwd=self.source,
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_normal_profiles_reset_cached_mlchest(self) -> None:
        normal = [p["name"] for p in self.presets["configurePresets"]
                  if p["name"].startswith("phase4-") and not p.get("hidden")
                  and not p["name"].startswith("phase4-perf_mlchest-")]
        for name in normal:
            with self.subTest(preset=name):
                arch = name.rsplit("-", 1)[1]
                cache = self.configure(f"phase4-perf_mlchest-{arch}")
                self.assertIn(f"{KEY}:BOOL=ON\n", cache)
                cache = self.configure(name)
                self.assertIn(f"{KEY}:BOOL=OFF\n", cache)

    def test_explicit_cache_overrides_win(self) -> None:
        for arch in ("x86_64", "aarch64"):
            for profile, expected in (("perf", "ON"), ("perf_mlchest", "OFF")):
                with self.subTest(arch=arch, profile=profile):
                    cache = self.configure(
                        f"phase4-{profile}-{arch}", overrides=(f"-D{KEY}:BOOL={expected}",)
                    )
                    self.assertIn(f"{KEY}:BOOL={expected}\n", cache)


class Phase4MlchestParameters(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location(
            "phase4_parser", SCRIPTS / "parse_test_config_params.py"
        )
        cls.parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.parser)

    def test_build_and_run_directories_match_selected_profile(self) -> None:
        for enabled in (False, True):
            for custom in (None, "build.custom"):
                for early_harq in (False, True):
                    with self.subTest(mlchest=enabled, custom=custom, eh=early_harq):
                        modifiers = ("MLCHEST_" if enabled else "") + ("EH_" if early_harq else "")
                        params = self.parser.parse_test_case_string(
                            f"F08_1C_59c_BFP9_{modifiers}1P", "MGX1", "MGX1"
                        )
                        profile = "perf_mlchest" if enabled else "perf"
                        scripts = self.parser.generate_f08_script_params(
                            SimpleNamespace(custom_build_dir=custom), params, "MGX1", "MGX1"
                        )
                        directory = f"{custom or 'build.' + profile}.$(uname -m)"
                        self.assertEqual(params["preset"], profile)
                        self.assertEqual(scripts["build_aerial"],
                                         f"--preset {profile} --build_dir {directory}")
                        for name in ("run1_ru", "run2_cuphycontroller", "run3_testmac"):
                            self.assertIn(f"--build_dir {directory}", scripts[name])
                        self.assertEqual("--mlchest" in scripts["test_config"].split(), enabled)

    def test_build_wrapper_rejects_retired_flag(self) -> None:
        result = subprocess.run(
            ["bash", str(SCRIPTS / "build_aerial_sdk.sh"), "--mlchest"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown option: --mlchest", result.stdout)

    @unittest.skipUnless(Path("/.dockerenv").exists(), "build wrapper requires a container")
    def test_build_wrapper_resolves_mlchest_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "build"
            result = subprocess.run(
                ["bash", str(SCRIPTS / "build_aerial_sdk.sh"), "--preset", "perf_mlchest",
                 "--build_dir", str(directory), "--dry-run"],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"--preset phase4-perf_mlchest-{platform.machine()}", result.stdout)
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
