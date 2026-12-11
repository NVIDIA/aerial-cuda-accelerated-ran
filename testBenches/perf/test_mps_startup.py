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

"""CPU coverage for MPS startup ordering in the TDD and FDD runners."""

from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
import importlib
import shlex
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch


class _StartupComplete(Exception):
    """Stop the real runner after startup, before traffic or GPU execution."""


class MpsStartupTest(unittest.TestCase):
    @contextmanager
    def runner(self, duplex: str, status: int = 0) -> Iterator[tuple[ModuleType, Mock, Mock, Mock]]:
        # Startup needs neither traffic generation nor numerical/GPU packages.
        dependencies = {
            "numpy": SimpleNamespace(min=min, round=round),
            "yaml": SimpleNamespace(),
            f"measure.{duplex}.traffic": SimpleNamespace(traffic_avg=Mock(), traffic_het=Mock()),
            f"measure.{duplex}.execute": SimpleNamespace(run=Mock()),
        }
        if duplex == "TDD":
            dependencies["measure.TDD.check_cell_capacity"] = SimpleNamespace(check_cell_capacity=Mock())
        with patch.dict(sys.modules, dependencies):
            module = importlib.import_module(f"measure.{duplex}.run")
            with (
                patch("builtins.open", mock_open(read_data="{}")),
                patch.object(module.os, "mkdir"),
                patch.object(module.os, "system", return_value=status) as daemon,
                patch.object(module, "_git_commit_id", side_effect=_StartupComplete) as after,
                patch.object(module, "run") as benchmark,
            ):
                yield module, daemon, after, benchmark

    @staticmethod
    def arguments(duplex: str, **overrides: object) -> Namespace:
        args = Namespace(
            config="synthetic-config.json", uc=f"synthetic_het_{duplex}.json",
            is_graph=False, is_no_mps=False, target=["64"], seed=None,
            gpu=1, is_test=False, is_use_green_contexts=False,
            is_enable_mps_for_green_contexts=False, start=1, is_power=False,
        )
        vars(args).update(overrides)
        return args

    def test_failed_requested_startup_aborts_before_benchmark(self) -> None:
        for duplex in ("TDD", "FDD"):
            for green in (False, True):
                for mig in (None, "MIG-synthetic-device"):
                    # os.system encodes exit 1 and command-not-found exit 127.
                    for status in (1 << 8, 127 << 8):
                        with self.subTest(duplex=duplex, green=green, mig=mig, status=status), \
                                self.runner(duplex, status) as (module, daemon, after, benchmark):
                            args = self.arguments(duplex, is_use_green_contexts=green,
                                                  is_enable_mps_for_green_contexts=green)
                            run = getattr(module, f"run_{duplex}")
                            device = "1" if mig is None else mig
                            with self.assertRaisesRegex(RuntimeError, f"Failed to start MPS for device {device}"):
                                run(args, 128, mig)
                            daemon.assert_called_once()
                            self.assertIn("nvidia-cuda-mps-control -d", daemon.call_args.args[0])
                            self.assertIn(f"CUDA_VISIBLE_DEVICES={device}", daemon.call_args.args[0])
                            after.assert_not_called()
                            benchmark.assert_not_called()

    def test_successful_startup_continues(self) -> None:
        for duplex in ("TDD", "FDD"):
            for green in (False, True):
                with self.subTest(duplex=duplex, green=green), \
                        self.runner(duplex) as (module, daemon, after, benchmark):
                    args = self.arguments(duplex, is_use_green_contexts=green,
                                          is_enable_mps_for_green_contexts=green)
                    with self.assertRaises(_StartupComplete):
                        getattr(module, f"run_{duplex}")(args, 128)
                    daemon.assert_called_once()
                    after.assert_called_once()
                    benchmark.assert_not_called()

    def test_test_mode_prints_mps_command_without_running_it(self) -> None:
        for duplex in ("TDD", "FDD"):
            for green, enable_mps, expected_command in (
                    (False, False, "nvidia-cuda-mps-control -d"),
                    (True, True, "nvidia-cuda-mps-control -d"),
                    (True, False, "echo quit")):
                for mig in (None, "MIG-synthetic-device"):
                    with self.subTest(duplex=duplex, green=green, enable_mps=enable_mps, mig=mig), \
                            self.runner(duplex, 127 << 8) as (module, daemon, after, benchmark), \
                            patch("builtins.print") as output:
                        args = self.arguments(duplex, is_test=True,
                                              is_use_green_contexts=green,
                                              is_enable_mps_for_green_contexts=enable_mps)
                        with self.assertRaises(_StartupComplete):
                            getattr(module, f"run_{duplex}")(args, 128, mig)
                        daemon.assert_not_called()
                        after.assert_called_once()
                        benchmark.assert_not_called()
                        commands = [call.args[0] for call in output.call_args_list
                                    if "nvidia-cuda-mps-control" in str(call.args[0])]
                        self.assertEqual(len(commands), 1)
                        self.assertIn(expected_command, commands[0])

    def test_green_context_only_keeps_existing_stop_behavior(self) -> None:
        for duplex in ("TDD", "FDD"):
            for status in (0, 1 << 8):
                with self.subTest(duplex=duplex, status=status), \
                        self.runner(duplex, status) as (module, daemon, after, benchmark):
                    args = self.arguments(duplex, is_use_green_contexts=True)
                    with self.assertRaises(_StartupComplete):
                        getattr(module, f"run_{duplex}")(args, 128)
                    daemon.assert_called_once()
                    self.assertIn("echo quit", daemon.call_args.args[0])
                    self.assertNotIn("-d", shlex.split(daemon.call_args.args[0]))
                    after.assert_called_once()
                    benchmark.assert_not_called()

    def test_non_mps_execution_does_not_start_daemon(self) -> None:
        for duplex in ("TDD", "FDD"):
            with self.subTest(duplex=duplex), \
                    self.runner(duplex) as (module, daemon, after, benchmark):
                args = self.arguments(duplex, is_no_mps=True)
                with self.assertRaises(_StartupComplete):
                    getattr(module, f"run_{duplex}")(args, 128)
                daemon.assert_not_called()
                after.assert_called_once()
                benchmark.assert_not_called()


if __name__ == "__main__":
    unittest.main()
