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

"""CPU coverage for setup-policy precedence and generated benchmark commands."""

import contextlib
import io
import importlib
import shlex
import sys
import tempfile
import unittest
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from measure.cli import arguments, normalize_setup_level


class SetupPolicyTest(unittest.TestCase):
    GENERATORS: tuple[str, ...] = (
        "TDD.configure", "TDD.configure_power", "TDD.configure_debug",
        "TDD.configure_power_debug", "FDD.configure", "FDD.configure_power",
        "FDD.configure_debug",
    )

    def parse_args(
        self, options: Sequence[str] = (), yaml_text: str | None = None, duplex: str = "TDD"
    ) -> Namespace:
        argv = [
            "measure.py", "--cuphy", ".", "--vectors", ".",
            "--config", "cases.json", "--uc", f"uc_avg_F08_{duplex}.json",
            "--freq", "1000", "--cap", "1", "--target", "100",
        ]
        with tempfile.TemporaryDirectory() as temporary:
            if yaml_text is not None:
                config = Path(temporary) / "setup.yaml"
                config.write_text(yaml_text, encoding="utf-8")
                argv.extend(["--yaml", str(config)])
            argv.extend(options)
            with patch.object(sys, "argv", argv), patch(
                "measure.cli.subprocess.run", return_value=SimpleNamespace(stdout="Synthetic GPU\n")
            ), contextlib.redirect_stdout(io.StringIO()):
                return arguments()[1]

    def parse(self, options: Sequence[str] = (), yaml_text: str | None = None) -> int:
        return self.parse_args(options, yaml_text).setup_level

    def generate(self, generator: str, args: Namespace) -> str:
        configure: Any = importlib.import_module(f"measure.{generator}").configure
        common = (None, None, 8, "cubb_gpu_test_bench", "vectors.yaml", 0, 2)
        if generator.startswith("FDD."):
            return configure(args, (1, 1, 1), *common, 100)
        return configure(args, *common, [100, 100])

    def assert_command_policy(self, command: str, level: int) -> None:
        tokens = shlex.split(command)
        executable = tokens.index("cubb_gpu_test_bench")
        benchmark_args = tokens[executable + 1:]
        if len(benchmark_args) == 1:
            # Some profiler extensions receive the benchmark options as one
            # quoted argument and forward them to a shell themselves.
            benchmark_args = shlex.split(benchmark_args[0])
        self.assertEqual(benchmark_args.count("--setup-level"), 1, command)
        offset = benchmark_args.index("--setup-level")
        self.assertEqual(benchmark_args[offset + 1], str(level), command)
        self.assertNotIn("--O", benchmark_args)
        self.assertNotIn("--setup_once", benchmark_args)

    def test_default_and_supported_levels(self) -> None:
        self.assertEqual(self.parse(), 1)
        for level in range(3):
            with self.subTest(level=level):
                self.assertEqual(self.parse(["--setup-level", str(level)]), level)

    def test_historical_setup_once_boolean_switch(self) -> None:
        default = self.parse_args()
        self.assertFalse(default.is_setup_once)
        self.assertEqual(default.setup_level, 1)
        enabled = self.parse_args(["--setup_once"])
        self.assertTrue(enabled.is_setup_once)
        self.assertEqual(enabled.setup_level, 0)

    def test_added_aliases_and_valued_setup_once_forms_are_rejected(self) -> None:
        invalid_options: list[tuple[str, ...]] = [("--setup-once",), ("--O",)]
        for value in ("0", "1", "2", "true", "false"):
            invalid_options.extend([
                ("--setup_once", value),
                (f"--setup_once={value}",),
            ])
        for options in invalid_options:
            for yaml_text in (None, "config:\n  setup_level: 1\n"):
                with self.subTest(options=options, yaml=yaml_text):
                    with self.assertRaises(SystemExit) as error, \
                            contextlib.redirect_stderr(io.StringIO()):
                        self.parse(options, yaml_text)
                    self.assertEqual(error.exception.code, 2)

    def test_explicit_level_wins_in_either_cli_order(self) -> None:
        for level in range(3):
            for flags in (["--setup_once", "--setup-level", str(level)],
                          ["--setup_level", str(level), "--setup_once"]):
                with self.subTest(flags=flags):
                    self.assertEqual(self.parse(flags), level)

    def test_yaml_legacy_and_explicit_policy(self) -> None:
        self.assertEqual(self.parse(yaml_text="config:\n  setup_once: true\n"), 0)
        self.assertEqual(self.parse(yaml_text="config:\n  setup_once: false\n"), 1)
        self.assertEqual(self.parse(yaml_text="config:\n  setup_once: true\n  setup_level: 1\n"), 1)

    def test_cli_policy_overrides_yaml_including_other_spellings(self) -> None:
        self.assertEqual(self.parse(["--setup_once"], "config:\n  setup_level: 1\n"), 0)
        self.assertEqual(self.parse(["--setup-level=2"], "config:\n  setup_once: true\n"), 2)
        self.assertEqual(self.parse(["--setup_level", "0"], "config:\n  setup-level: 1\n"), 0)

    def test_invalid_policy_is_rejected(self) -> None:
        level: Any
        for level in (-1, 3, True, "0", 1.0):
            with self.subTest(level=level), self.assertRaises(ValueError):
                normalize_setup_level(level)

    def test_invalid_yaml_policy_is_rejected(self) -> None:
        for value in ("false", "true", "-1", "3", "1.0"):
            with self.subTest(value=value), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.parse(yaml_text=f"config:\n  setup_level: {value}\n")

    def test_all_command_generators_follow_same_precedence(self) -> None:
        cases: list[tuple[Sequence[str], str | None, int]] = [
            ((), None, 1),
            ((), "setup_once: true\n", 0),
            ((), "config:\n  setup_once: false\n", 1),
            ((), "config:\n  setup_once: true\n  setup_level: 1\n", 1),
            (("--setup_once",), "config:\n  setup_level: 2\n", 0),
            (("--setup_once",), "setup-level: 1\n", 0),
            (("--setup_once",), "measure:\n  config:\n    setup_level: 1\n", 0),
        ]
        for level in range(3):
            cases.extend([
                (("--setup-level", str(level)), None, level),
                (("--setup_level", str(level)), "setup_once: true\n", level),
                ((f"--setup-level={level}",), "setup_level: 2\n", level),
                (("--setup_once", "--setup-level", str(level)), "setup_level: 1\n", level),
                (("--setup_level", str(level), "--setup_once"), "setup_once: true\n", level),
                ((), f"config:\n  setup_level: {level}\n", level),
                ((), f"measure:\n  setup-level: {level}\n  setup_once: true\n", level),
            ])

        for generator in self.GENERATORS:
            for options, yaml_text, level in cases:
                with self.subTest(generator=generator, options=options, yaml=yaml_text):
                    args = self.parse_args(options, yaml_text, generator[:3])
                    self.assert_command_policy(self.generate(generator, args), level)

    def test_profilers_preserve_policy_and_execution_counts(self) -> None:
        for generator in ("TDD.configure_debug", "TDD.configure_power_debug", "FDD.configure_debug"):
            modes = ("nsys", "nsys_simple", "ncu") if generator == "TDD.configure_debug" else ("nsys", "nsys_simple")
            for mode in modes:
                for level in range(3):
                    with self.subTest(generator=generator, mode=mode, level=level):
                        args = self.parse_args(("--setup-level", str(level)), duplex=generator[:3])
                        args.debug_mode = mode
                        args.iterations, args.delay = 7, 11
                        command = self.generate(generator, args)
                        self.assert_command_policy(command, level)
                        tokens = shlex.split(command)
                        if "power" in generator:
                            expected = {"-r": "1", "-w": "10000", "-P": "7", "-W": "11"}
                        else:
                            expected = {"-r": "7", "-w": "11"}
                        for option, value in expected.items():
                            self.assertEqual(tokens[tokens.index(option) + 1], value)

    def test_wrapped_profiler_commands_preserve_policy(self) -> None:
        extension = SimpleNamespace(configure=lambda *unused: SimpleNamespace(
            command="synthetic_profiler", wraps_command=True, include_mps_target=True,
        ))
        for generator in ("TDD.configure_debug", "TDD.configure_power_debug"):
            for pattern in ("dddsu", "dddsuudddd"):
                for level in range(3):
                    with self.subTest(generator=generator, pattern=pattern, level=level):
                        args = self.parse_args(("--setup-level", str(level)))
                        args.debug_mode, args.pattern = "synthetic_profiler", pattern
                        with patch.dict(sys.modules, {"measure._debug_mode_extensions": extension}):
                            command = self.generate(generator, args)
                        self.assertIn("synthetic_profiler", shlex.split(command))
                        self.assert_command_policy(command, level)


if __name__ == "__main__":
    unittest.main()
