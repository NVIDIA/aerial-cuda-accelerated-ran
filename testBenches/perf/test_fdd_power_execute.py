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

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class FddPowerExecuteTest(unittest.TestCase):
    def test_generated_command_preserves_quoted_config_paths(self) -> None:
        for no_mps in (True, False):
            for bfw_config in (
                "/synthetic/model configs/bfw.yaml",
                "/synthetic/model configs/beam's weights.yaml",
            ):
                with self.subTest(no_mps=no_mps, bfw_config=bfw_config):
                    self.check_generated_command(no_mps, bfw_config)

    def check_generated_command(self, no_mps: bool, bfw_config: str) -> None:
        args = SimpleNamespace(
            device_max_connections=8,
            is_power=True,
            is_test=False,
            is_unsafe=False,
            is_save_buffers=True,
            is_no_mps=no_mps,
            gpu=1,
            mig=None,
            numa=None,
            cfld="/synthetic/build",
            iterations=10,
            delay=0,
            is_groups_pdsch=False,
            is_pack_pdsch=False,
            is_groups_pusch=False,
            is_2_cb_per_sm=False,
            is_priority=False,
            is_use_green_contexts=False,
            trt_chest_config="/synthetic/model configs/chest.yaml",
            bfw_ml_config=bfw_config,
            is_enable_nvprof=False,
            is_setup_once=False,
            is_ref_check=False,
        )
        monitor = mock.Mock()
        benchmark = mock.Mock()
        results = [["1000", "2000", "100", "1", "50", "25", "30"]]

        # Fix connections above so numpy is unused; restore all temporary imports
        # afterward. This regression needs neither numpy nor GPU dependencies.
        with (
            mock.patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]),
            mock.patch.dict(sys.modules, {"numpy": mock.Mock()}),
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}),
        ):
            execute = importlib.import_module("measure.FDD.execute")
            with (
                mock.patch.object(execute.subprocess, "Popen", side_effect=[monitor, benchmark]) as popen,
                mock.patch.object(execute.os.path, "exists", return_value=False),
                mock.patch.object(execute.os, "remove") as remove,
                mock.patch("builtins.open", mock.mock_open(read_data="synthetic power sample\n")),
                mock.patch.object(execute, "parse_power", return_value=results) as parse_power,
            ):
                # run() calls the real configure_power.configure(), then launches
                # its generated command through the safe (shell-free) executor.
                actual = execute.run(
                    args, (1, 2, 3), None, None,
                    args.cfld + "/cubb_gpu_test_bench/cubb_gpu_test_bench",
                    "synthetic-vectors.yaml", 1, 50, 2,
                )

        self.assertEqual(actual, results)
        self.assertEqual(popen.call_count, 2)
        self.assertEqual(popen.call_args_list[0].args[0][0], "nvidia-smi")
        argv = popen.call_args_list[1].args[0]
        self.assertEqual(argv[0], args.cfld + "/cubb_gpu_test_bench/cubb_gpu_test_bench")
        self.assertEqual(argv[argv.index("--F") + 1], bfw_config)
        self.assertEqual(argv[argv.index("--E") + 1], args.trt_chest_config)
        self.assertEqual(argv[argv.index("-i") + 1], "synthetic-vectors.yaml")
        self.assertNotIn(">", argv)
        env = popen.call_args_list[1].kwargs["env"]
        self.assertEqual(env["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1" if no_mps else "0")
        if no_mps:
            self.assertNotIn("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", env)
        else:
            self.assertEqual(env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "50")
        benchmark.wait.assert_called_once_with(100)
        benchmark.kill.assert_not_called()
        monitor.kill.assert_called_once_with()
        parse_power.assert_called_once_with(["synthetic power sample\n"])
        self.assertEqual(
            remove.call_args_list,
            [mock.call("power.txt"), mock.call("buffer-02.txt")],
        )


if __name__ == "__main__":
    unittest.main()
