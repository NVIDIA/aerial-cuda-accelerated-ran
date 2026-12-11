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

"""CPU-only checks: python3 cmake/tests/test_phase4_mlbfw_presets.py."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "testBenches" / "phase4_test_scripts"
MLBFW_KEYS = ("ACAR_ENABLE_ML_BFW", "ACAR_ML_BFW_FULL_RANK")
MLBFW_PRESET_PREFIXES = ("phase4-perf_mlbfw-", "phase4-10_04_MLBFW-")


class Phase4MlbfwPresets(unittest.TestCase):
    def setUp(self) -> None:
        """Stage the shipped presets in a compiler-free temporary CMake project."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name)
        self.presets = json.loads((ROOT / "CMakePresets.json").read_text())
        # Exercise CMake's real inheritance/cache handling without SDK compilers.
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
        """Configure a staged preset and return its generated CMake cache."""
        result = subprocess.run(
            ["cmake", "--preset", preset, "-B", str(self.source / build), *overrides],
            cwd=self.source, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.source / build / "CMakeCache.txt").read_text()

    def test_all_phase4_profiles_and_matching_build_presets(self) -> None:
        """Check feature flags and build-preset pairing for every Phase 4 profile."""
        builds = {preset["name"]: preset for preset in self.presets["buildPresets"]}
        for preset in self.presets["configurePresets"]:
            name = preset["name"]
            if not name.startswith("phase4-") or preset.get("hidden"):
                continue
            with self.subTest(preset=name):
                expected = "ON" if name.startswith(MLBFW_PRESET_PREFIXES) else "OFF"
                cache = self.configure(name, build=name)
                for key in MLBFW_KEYS:
                    self.assertIn(f"{key}:BOOL={expected}\n", cache)
                self.assertEqual(builds[name]["configurePreset"], name)
                if expected == "ON":
                    self.assertEqual(preset["inherits"][0], "phase4-feature-ml_bfw")
                    self.assertIn("SCF_FAPI_10_04:BOOL=ON\n", cache)
                    if name.startswith("phase4-perf_mlbfw-"):
                        self.assertIn("ENABLE_20C:BOOL=ON\n", cache)
                        self.assertIn("ENABLE_CONFORMANCE_TM_PDSCH_PDCCH:BOOL=ON\n", cache)

    def test_profile_switch_resets_cached_mlbfw_flags(self) -> None:
        """Verify profile changes reset cached MLBF flags on both architectures."""
        for arch in ("x86_64", "aarch64"):
            with self.subTest(arch=arch):
                for profile, expected in (("perf_mlbfw", "ON"), ("perf", "OFF"),
                                          ("perf_mlbfw", "ON")):
                    cache = self.configure(f"phase4-{profile}-{arch}", build=arch)
                    for key in MLBFW_KEYS:
                        self.assertIn(f"{key}:BOOL={expected}\n", cache)

    def test_explicit_cache_overrides_win(self) -> None:
        """Keep explicit command-line cache overrides authoritative over presets."""
        for profile, expected in (("perf", "ON"), ("perf_mlbfw", "OFF")):
            with self.subTest(profile=profile):
                cache = self.configure(
                    f"phase4-{profile}-x86_64",
                    overrides=tuple(f"-D{key}:BOOL={expected}" for key in MLBFW_KEYS),
                )
                for key in MLBFW_KEYS:
                    self.assertIn(f"{key}:BOOL={expected}\n", cache)


class Phase4MlbfwParameters(unittest.TestCase):
    @classmethod
    def setUpClass(cls: type["Phase4MlbfwParameters"]) -> None:
        """Load the Phase 4 parameter parser once for the test class."""
        spec = importlib.util.spec_from_file_location(
            "phase4_parser", SCRIPTS / "parse_test_config_params.py"
        )
        cls.parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.parser)

    def test_build_and_run_directories_match_selected_profile(self) -> None:
        """Check build and runtime paths for default and custom MLBF profiles."""
        for enabled in (False, True):
            for custom in (None, "build.custom"):
                with self.subTest(mlbfw=enabled, custom=custom):
                    case = "F08_3C_79_BFP9_" + ("MLBFW_" if enabled else "") + "1P"
                    params = self.parser.parse_test_case_string(case, "MGX1", "MGX1")
                    profile = "perf_mlbfw" if enabled else "perf"
                    scripts = self.parser.generate_f08_script_params(
                        SimpleNamespace(custom_build_dir=custom), params, "MGX1", "MGX1"
                    )
                    directory = f"{custom or 'build.' + profile}.$(uname -m)"
                    self.assertEqual(params["preset"], profile)
                    self.assertEqual(scripts["build_aerial"],
                                     f"--preset {profile} --build_dir {directory}")
                    for name in ("run1_ru", "run2_cuphycontroller", "run3_testmac"):
                        self.assertIn(f"--build_dir {directory}", scripts[name])
                    self.assertEqual("--mlbfw" in scripts["test_config"].split(), enabled)

    def test_mlbfw_still_requires_mumimo(self) -> None:
        """Reject MLBF for patterns that do not enable dynamic mMIMO."""
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_test_case_string("F08_1C_59c_BFP9_MLBFW_1P", "MGX1", "MGX1")


if __name__ == "__main__":
    unittest.main()
