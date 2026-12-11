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

"""CPU subprocess coverage for physical versus MPS-remapped GPU selection."""

import importlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class TddMpsGpuSelectionTest(unittest.TestCase):
    GENERATORS = (
        "TDD.configure", "TDD.configure_power", "TDD.configure_debug",
        "TDD.configure_power_debug", "FDD.configure", "FDD.configure_power",
        "FDD.configure_debug",
    )

    @staticmethod
    def arguments(**overrides: object) -> Namespace:
        args = Namespace(
            gpu=1, mig=None, is_no_mps=False, is_use_green_contexts=False,
            is_enable_mps_for_green_contexts=False, pattern="dddsuudddd",
            prach_tgt=None, numa=None, iterations=1, delay=1000,
            is_pusch_cascaded=False, is_pucch_cascaded=False,
            is_ldpc_parallel=False, is_prach=False, is_isolated_prach=False,
            is_pdcch=False, is_isolated_pdcch=False, is_pucch=False,
            is_isolated_pucch=False, is_groups_pdsch=False,
            is_pack_pdsch=False, is_groups_pusch=False, is_2_cb_per_sm=False,
            is_priority=False, is_check_traffic=False, is_srs_isolate=False,
            is_ssb_isolate=False, is_mac=False, mac2=0, is_mac_timer=False,
            trt_chest_config="", bfw_ml_config="", is_no_pusch=False,
            is_no_pdsch=True, is_enable_nvprof=False, setup_level=1,
            is_ref_check=True, device_max_connections=None,
            debug_mode="synthetic", is_capture_via_nvtx=False,
            capture_range_end=None, is_enable_sqlite=False,
        )
        vars(args).update(overrides)
        args.gpu_uuid = f"GPU-00000000-0000-0000-0000-{args.gpu:012x}"
        return args

    def run_probe(
        self, args: Namespace, *, mode: int = 0,
        inherited_mask: str | None = "1", mig: str | None = None,
        generator: str = "TDD.configure",
    ) -> dict:
        # Execute the actual generated shell command, replacing only the GPU benchmark.
        program = (
            "import json, os, sys; "
            "print(json.dumps({'environment': dict(os.environ), 'argv': sys.argv[1:]}))"
        )
        benchmark = f"{shlex.quote(sys.executable)} -c {shlex.quote(program)}"
        mig_directory = "synthetic-mig-pipe" if mig is not None else None
        configure = importlib.import_module(f"measure.{generator}").configure
        # Replace only the profiler process, preserving each debug builder's
        # environment and benchmark argument construction.
        extension = SimpleNamespace(configure=lambda *unused: SimpleNamespace(
            command="env", wraps_command=False, include_mps_target=True,
        ))
        with patch.dict(sys.modules, {"measure._debug_mode_extensions": extension}):
            common = (mig, mig_directory, 8, benchmark, "synthetic-vectors.yaml", mode, 1)
            if generator.startswith("FDD."):
                command = configure(args, (1, 1, 1), *common, 80)
            else:
                command = configure(args, *common, [80])
        environment = os.environ.copy()
        if inherited_mask is None:
            environment.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            environment["CUDA_VISIBLE_DEVICES"] = inherited_mask
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        with tempfile.TemporaryDirectory(prefix="tdd-mps-gpu-") as temporary:
            result = subprocess.run(
                command, shell=True, executable="/bin/bash", env=environment,
                cwd=temporary, capture_output=True, text=True, timeout=10, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = "buffer-01.txt" if mig is None else f"buffer-{mig_directory}-01.txt"
            return json.loads((Path(temporary) / output).read_text())

    def test_mps_clients_remap_physical_masks_for_both_ml_suites_and_modes(self) -> None:
        for gpu in (0, 1, 3):
            for mode in (0, 1):
                for option, flag in (("trt_chest_config", "--E"), ("bfw_ml_config", "--F")):
                    with self.subTest(gpu=gpu, mode=mode, backend=option):
                        config = "/synthetic model configs/model.yaml"
                        args = self.arguments(gpu=gpu, **{option: config})
                        for generator in self.GENERATORS:
                            with self.subTest(generator=generator):
                                probe = self.run_probe(args, generator=generator,
                                                       mode=mode, inherited_mask=str(gpu))
                                self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"], "0")
                                self.assertEqual(probe["environment"]["CUDA_MPS_PIPE_DIRECTORY"], ".")
                                self.assertEqual(probe["environment"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
                                self.assertEqual(probe["environment"]["CUDA_DEVICE_MAX_CONNECTIONS"], "8")
                                argv = probe["argv"]
                                self.assertEqual(argv[argv.index(flag) + 1], config)
                                self.assertEqual(argv[argv.index("-m") + 1], str(mode))
                                if "--M" in argv:
                                    self.assertEqual(argv[argv.index("--M") + 1], "80")
                                self.assertEqual(args.gpu, gpu)

    def test_mps_client_without_inherited_mask_uses_server_device(self) -> None:
        for generator in self.GENERATORS:
            with self.subTest(generator=generator):
                probe = self.run_probe(self.arguments(), generator=generator,
                                       inherited_mask=None)
                self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"], "0")

    def test_non_mps_client_uses_requested_physical_device(self) -> None:
        for gpu in (0, 1, 3):
            with self.subTest(gpu=gpu):
                for generator in self.GENERATORS:
                    with self.subTest(generator=generator):
                        probe = self.run_probe(self.arguments(gpu=gpu, is_no_mps=True),
                                               generator=generator)
                        self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"],
                                         self.arguments(gpu=gpu).gpu_uuid)
                        self.assertNotIn("--M", probe["argv"])

    def test_green_context_only_selects_physical_device_without_inheriting(self) -> None:
        for inherited in (None, "0", "3", ""):
            with self.subTest(inherited_mask=inherited):
                for generator in self.GENERATORS:
                    with self.subTest(generator=generator):
                        probe = self.run_probe(self.arguments(is_use_green_contexts=True),
                                               generator=generator, inherited_mask=inherited)
                        self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"],
                                         self.arguments().gpu_uuid)
                        self.assertIn("-n", probe["argv"])

    def test_green_context_with_mps_selects_server_device(self) -> None:
        for generator in self.GENERATORS:
            with self.subTest(generator=generator):
                probe = self.run_probe(self.arguments(
                    is_use_green_contexts=True, is_enable_mps_for_green_contexts=True),
                    generator=generator)
                self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"], "0")
                self.assertIn("-n", probe["argv"])

    def test_mig_selection_is_remapped_only_for_mps_clients(self) -> None:
        mig = "MIG-synthetic-device"
        for no_mps, green, enable_mps in (
                (False, False, False), (True, False, False),
                (False, True, False), (False, True, True)):
            with self.subTest(no_mps=no_mps, green=green, enable_mps=enable_mps):
                args = self.arguments(mig=True, is_no_mps=no_mps,
                                      is_use_green_contexts=green,
                                      is_enable_mps_for_green_contexts=enable_mps)
                for generator in self.GENERATORS:
                    with self.subTest(generator=generator):
                        probe = self.run_probe(args, generator=generator, mig=mig)
                        expected = mig if no_mps or (green and not enable_mps) else "0"
                        self.assertEqual(probe["environment"]["CUDA_VISIBLE_DEVICES"], expected)
                        if not no_mps:
                            self.assertEqual(probe["environment"]["CUDA_MPS_PIPE_DIRECTORY"],
                                             "synthetic-mig-pipe")

    def test_failed_mask_assertion_checks_every_generator_without_cleanup_errors(self) -> None:
        for failed_index in (0, 3, 6):
            with self.subTest(failed_index=failed_index):
                case = TddMpsGpuSelectionTest(
                    "test_mps_client_without_inherited_mask_uses_server_device")
                responses = [
                    {"environment": {"CUDA_VISIBLE_DEVICES": "wrong" if index == failed_index else "0"}}
                    for index in range(len(self.GENERATORS))
                ]
                result = unittest.TestResult()
                with patch.object(case, "run_probe", side_effect=responses) as probe:
                    case.run(result)
                self.assertEqual(probe.call_count, len(self.GENERATORS))
                self.assertEqual(len(result.failures), 1)
                self.assertEqual(result.errors, [])

    def test_perf_func_uses_physical_device_only_before_mps_and_for_daemon(self) -> None:
        script = Path(__file__).with_name("perf_func.sh").read_text()
        # Exercise the real run commands, without starting MPS or a GPU workload.
        commands = script[script.index("# Green contexts (-n)"):]
        with tempfile.TemporaryDirectory(prefix="perf-func-gpu-") as temporary:
            build = Path(temporary) / "cubb_gpu_test_bench"
            build.mkdir()
            benchmark = build / "cubb_gpu_test_bench"
            benchmark.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "print(json.dumps({'mask': os.environ.get('CUDA_VISIBLE_DEVICES'), "
                "'argv': sys.argv[1:]}))\n"
            )
            benchmark.chmod(0o700)
            setup = (
                "set -e\n"
                "runTest() { shift; \"$@\"; }\n"
                "nvidia-cuda-mps-control() { printf 'daemon:%s\\n' \"$CUDA_VISIBLE_DEVICES\"; }\n"
                "closeMPS() { :; }\n"
                "GPU_ID=1\nRUN_COMPUTE_SANITIZER=0\n"
                f"BUILD_FOLDER={shlex.quote(temporary)}\n"
                "YAML_FOLDER=synthetic-yamls\nREF_CHECKS=()\n"
                "compute_sanitizer_cmd_prefix=()\n"
            )
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
            result = subprocess.run(
                ["/bin/bash", "-c", setup + commands], env=environment,
                capture_output=True, text=True, timeout=10, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[1], "daemon:1")
        probes = [json.loads(line) for line in lines if line.startswith("{")]
        self.assertEqual(len(probes), 10)
        self.assertEqual(probes[0]["mask"], "1")
        self.assertIn("-n", probes[0]["argv"])
        self.assertEqual([probe["mask"] for probe in probes[1:]], ["0"] * 9)


if __name__ == "__main__":
    unittest.main()
