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

import argparse
import tempfile
import unittest
from pathlib import Path

try:
    from . import run_perf_tests
except ImportError:
    import run_perf_tests


def deprecated_args(**overrides) -> argparse.Namespace:
    values = {
        "deprecated_tv": None,
        "deprecated_gpu": None,
        "deprecated_proc_mode": None,
        "deprecated_iterations": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


DEFAULTS = {"-i": "default.h5", "-g": "0", "-m": "1", "-r": "1000"}


class ManagedBinaryArgsTest(unittest.TestCase):
    def test_parse_args_preserves_deprecated_aliases_and_passthrough(self):
        args, binary_args = run_perf_tests.parse_args(
            ["--tv", "old.h5", "--iterations", "12", "-t", "chest.yaml"])

        self.assertEqual(args.deprecated_tv, ["old.h5"])
        self.assertEqual(args.deprecated_iterations, ["12"])
        self.assertEqual(binary_args, ["-t", "chest.yaml"])

    def test_consumes_each_managed_flag(self):
        values, remaining, notices = run_perf_tests.parse_managed_binary_args(
            ["-i", "input.h5", "-t", "chest.yaml", "-g", "2", "-m", "0", "-r", "25"],
            deprecated_args(), DEFAULTS)

        self.assertEqual(
            values, {"-i": "input.h5", "-g": "2", "-m": "0", "-r": "25"})
        self.assertEqual(remaining, ["-t", "chest.yaml"])
        self.assertEqual(notices, [])

    def test_maps_deprecated_aliases(self):
        values, remaining, notices = run_perf_tests.parse_managed_binary_args(
            [],
            deprecated_args(
                deprecated_tv=["old.h5"], deprecated_gpu=["3"],
                deprecated_proc_mode=["0"], deprecated_iterations=["50"]),
            DEFAULTS)

        self.assertEqual(values, {"-i": "old.h5", "-g": "3", "-m": "0", "-r": "50"})
        self.assertEqual(remaining, [])
        self.assertEqual(len(notices), 4)

    def test_rejects_duplicate_short_flag(self):
        with self.assertRaisesRegex(ValueError, "duplicate managed flag -g"):
            run_perf_tests.parse_managed_binary_args(
                ["-g", "0", "-g", "1"], deprecated_args(), DEFAULTS)

    def test_rejects_short_and_deprecated_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate managed flag -r"):
            run_perf_tests.parse_managed_binary_args(
                ["-r", "10"], deprecated_args(deprecated_iterations=["20"]), DEFAULTS)

    def test_rejects_missing_or_attached_values(self):
        for binary_args in (["-i"], ["-i", "-g", "0"], ["-i", "-t", "chest.yaml"], ["-m1"]):
            with self.subTest(binary_args=binary_args):
                with self.assertRaises(ValueError):
                    run_perf_tests.parse_managed_binary_args(
                        list(binary_args), deprecated_args(), DEFAULTS)

    def test_rejects_invalid_numeric_values(self):
        for binary_args in (["-g", "gpu0"], ["-g", "-1"], ["-m", "graph"], ["-r", "0"]):
            with self.subTest(binary_args=binary_args):
                with self.assertRaises(ValueError):
                    run_perf_tests.parse_managed_binary_args(
                        list(binary_args), deprecated_args(), DEFAULTS)


class ChestYamlTest(unittest.TestCase):
    def test_resolves_chest_yaml_path(self):
        binary_args = ["-t", "chest.yaml", "-d"]
        chest_yaml = run_perf_tests.normalize_chest_yaml_arg(binary_args)

        self.assertEqual(chest_yaml, Path("chest.yaml").resolve())
        self.assertEqual(binary_args[1], str(chest_yaml))

    def test_rejects_duplicate_and_malformed_chest_flags(self):
        for binary_args in (["-t"], ["-t", "-d"], ["-tchest.yaml"],
                            ["-t", "one.yaml", "-t", "two.yaml"]):
            with self.subTest(binary_args=binary_args):
                with self.assertRaises(ValueError):
                    run_perf_tests.normalize_chest_yaml_arg(list(binary_args))

    def test_missing_chest_yaml_fails_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "example"
            binary.write_text("#!/bin/sh\n")
            binary.chmod(binary.stat().st_mode | 0o111)
            tv = root / "input.h5"
            tv.touch()
            chest_yaml = root / "missing.yaml"

            error = run_perf_tests.validate_input_files(binary, tv, chest_yaml)

        self.assertEqual(error, f"channel-estimator YAML not found: {chest_yaml}")


class DeriveUsecaseTest(unittest.TestCase):
    def test_derives_known_channel_and_id(self):
        self.assertEqual(
            run_perf_tests.derive_usecase(Path("TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5")),
            "PUSCH7201")

    def test_falls_back_to_full_stem_when_pattern_is_missing(self):
        self.assertEqual(
            run_perf_tests.derive_usecase(Path("custom_vector.h5")),
            "custom_vector")


if __name__ == "__main__":
    unittest.main()
