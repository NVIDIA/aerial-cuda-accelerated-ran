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

"""CPU-only regression tests for input generation and workload ownership."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_dual", ROOT / "run_dual.py")
dual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dual)
sys.path.insert(0, str(dual.SDK_ROOT / "testBenches/perf"))


class DualRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.runs = Path(self.temporary.name)
        self.patchers = [patch.object(dual, "RUNS", self.runs),
                         patch.object(dual, "CUBB", dual.SDK_ROOT),
                         patch.object(dual, "execution_git_commit", return_value="c" * 40)]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        for role in ("cuphy", "cumac"):
            (self.runs / "green" / role).mkdir(parents=True)

    def mps(self) -> dual.MpsController:
        controller = dual.MpsController(policy="dynamic",
                                        active_thread_percentages={"cuphy": 90, "cumac": 20})
        self.addCleanup(controller.stop)
        return controller

    def launch(self, commands: dict[tuple[str, str], list[str]], timeout: float = 2,
               timeline_sync: bool = False) -> dict[str, int]:
        return dual.launch_pair(
            mode="green", mps=self.mps(), commands=commands, prepare_slots=10,
            timeout=timeout, cells=2, frequency=None, cuphy_target=None,
            ldpc_algo=None, debug_mode=None, enable_nvprof=False,
            nsys_capture_range_count=1, timeline_sync=timeline_sync,
            timeline_debug_timestamps=False, cumac_start_delay_us=0,
            power_iterations=None, setup_once=False, execution_mode="single-container",
            cuphy_container="unused-cuphy", cumac_container="unused-cumac", run_slots=10,
            container_user=None, nsys_profile_role="both", nsys_secondary_nvtx_role="none",
            nsys_cuda_trace_scope="process-tree", nsys_bin="unused-nsys",
            nsys_gpu_metrics=False, nsys_gpu_metrics_role="both", nsys_gpu_metrics_set="unused",
            nsys_cuda_event_trace=False,
        )

    def test_failed_mps_quit_preserves_recovery_handles(self) -> None:
        for failure in (subprocess.CompletedProcess([], 1, "simulated quit failure"),
                        OSError("simulated command failure")):
            with self.subTest(failure=type(failure).__name__):
                controller = dual.MpsController(policy="dynamic")
                self.addCleanup(shutil.rmtree, controller.base, ignore_errors=True)
                controller.started = True
                settings = ({"side_effect": failure} if isinstance(failure, Exception)
                            else {"return_value": failure})
                with patch.object(controller, "command", **settings):
                    with self.assertRaises((RuntimeError, OSError)):
                        controller.stop()
                self.assertTrue(controller.started)
                self.assertTrue(controller.pipe.is_dir())
                self.assertTrue(controller.log.is_dir())

    def test_successful_mps_quit_removes_private_handles(self) -> None:
        controller = dual.MpsController(policy="dynamic")
        self.addCleanup(shutil.rmtree, controller.base, ignore_errors=True)
        controller.started = True
        with patch.object(controller, "command", return_value=subprocess.CompletedProcess([], 0, "")) as command:
            controller.stop()
        command.assert_called_once_with(["nvidia-cuda-mps-control"], input_text="quit\n", check=False)
        self.assertFalse(controller.started)
        self.assertFalse(controller.base.exists())

    def test_dynamic_caps_are_independent_and_isolated(self) -> None:
        with patch.dict(os.environ, {"CUDA_MPS_SM_PARTITION": "foreign",
                                     "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "1",
                                     "CUBB_TIMELINE_ROLE": "foreign",
                                     "CUBB_TIMELINE_CUMAC_START_DELAY_US": "400",
                                     "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING": "1"}):
            mps = self.mps()
        self.assertNotIn("CUDA_MPS_SM_PARTITION", mps.env)
        self.assertNotIn("CUBB_TIMELINE_ROLE", mps.env)
        self.assertNotIn("CUBB_TIMELINE_CUMAC_START_DELAY_US", mps.env)
        self.assertNotIn("CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING", mps.env)
        self.assertEqual(mps.client_environment("cuphy")["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "90")
        self.assertEqual(mps.client_environment("cumac")["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "20")

    def write_prepared_inputs(self, algorithm: int | None = 103) -> Path:
        benchmark = self.runs / "custom-build/benchmark"
        benchmark.parent.mkdir(exist_ok=True)
        benchmark.write_text("#!/bin/sh\nexit 0\n")
        benchmark.chmod(0o700)
        for role in ("cuphy", "cumac"):
            work = self.runs / "green" / role
            vector = work / "vectors-02.yaml"
            document = {"cells": 2, "slots_per_pattern": 10,
                        "slots": [{} for _ in range(10)]}
            if role == "cuphy" and algorithm is not None:
                document["override_test_vectors"] = {
                    "enable_override": True, "PUSCH": {"ldpc_algorithm_index": algorithm},
                }
            vector.write_text(yaml.safe_dump(document))
            # The selected vector is authoritative even if a retained effective
            # configuration describes a different, older preparation.
            (work / "effective_config.yaml").write_text(yaml.safe_dump({
                "override_test_vectors": {"enable_override": True,
                                          "PUSCH": {"ldpc_algorithm_index": 99}},
            }))
            (work / "command.txt").write_text(dual.shlex.join([str(benchmark), "-i", str(vector)]))
        return benchmark

    def test_reusing_prepared_inputs_validates_the_recorded_custom_benchmark(self) -> None:
        benchmark = self.write_prepared_inputs()
        arguments = ["run_dual.py", "--skip-prepare", "--mode", "green", "--cells", "2",
                     "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs)]
        with patch.object(sys, "argv", arguments), patch.object(dual, "BENCH"), \
             patch.object(dual, "MpsController") as controller, \
             patch.object(dual, "GpuSettings") as settings, \
             patch.object(dual, "launch_pair", return_value={"cuphy": 0, "cumac": 0}) as launch:
            self.assertEqual(dual.main(), 0)
        launched_commands = launch.call_args.args[2]
        self.assertEqual(launched_commands[("green", "cuphy")][0], str(benchmark))
        self.assertEqual(launched_commands[("green", "cumac")][0], str(benchmark))
        self.assertEqual(launch.call_args.args[8], 103)
        controller.return_value.start.assert_called_once()
        controller.return_value.stop.assert_called_once()
        settings.return_value.restore.assert_called_once()

    def test_reused_inputs_without_cells_use_the_verified_workload_count(self) -> None:
        self.write_prepared_inputs()
        controller = self.mps()
        arguments = ["run_dual.py", "--skip-prepare", "--mode", "green",
                     "--mps-policy", "dynamic", "--sdk-dir", str(dual.SDK_ROOT),
                     "--output-dir", str(self.runs)]
        with patch.object(sys, "argv", arguments), patch.object(dual, "BENCH"), \
             patch.object(dual, "MpsController", return_value=controller), \
             patch.object(controller, "start"), patch.object(dual, "GpuSettings"):
            self.assertEqual(dual.main(), 0)
        summary = json.loads((self.runs / "green/run_summary.json").read_text())
        self.assertEqual(summary["cells"], 2)
        for role in ("cuphy", "cumac"):
            self.assertEqual(Path(summary["buffers"][role]).name, "buffer-2.txt")
            self.assertTrue((self.runs / "green" / role / "buffer-2.txt").is_file())
            self.assertFalse((self.runs / "green" / role / "buffer-17.txt").exists())

    def test_reused_cells_reject_an_explicit_count_conflict_before_launch(self) -> None:
        self.write_prepared_inputs()
        arguments = ["run_dual.py", "--skip-prepare", "--mode", "green", "--cells", "17",
                     "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs)]
        with patch.object(sys, "argv", arguments), patch.object(sys, "stderr", new_callable=io.StringIO) as errors, \
             patch.object(dual, "BENCH"), patch.object(dual, "MpsController") as controller, \
             patch.object(dual, "GpuSettings") as settings, patch.object(dual, "launch_pair") as launch:
            with self.assertRaises(SystemExit) as failure:
                dual.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--cells 17 conflicts", errors.getvalue())
        controller.assert_not_called()
        settings.assert_not_called()
        launch.assert_not_called()

    def test_reused_inputs_reject_mismatched_selected_vector_cell_counts(self) -> None:
        benchmark = self.write_prepared_inputs()
        selected = self.runs / "green/cumac/selected.yaml"
        selected.write_text(yaml.safe_dump({"cells": 3, "slots_per_pattern": 10,
                                            "slots": [{} for _ in range(10)]}))
        (selected.parent / "command.txt").write_text(dual.shlex.join([str(benchmark), "-i", str(selected)]))
        arguments = ["run_dual.py", "--skip-prepare", "--mode", "green",
                     "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs)]
        with patch.object(sys, "argv", arguments), patch.object(sys, "stderr", new_callable=io.StringIO) as errors, \
             patch.object(dual, "BENCH"), patch.object(dual, "MpsController") as controller, \
             patch.object(dual, "GpuSettings") as settings, patch.object(dual, "launch_pair") as launch:
            with self.assertRaises(SystemExit) as failure:
                dual.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("selected vector cell counts differ", errors.getvalue())
        controller.assert_not_called()
        settings.assert_not_called()
        launch.assert_not_called()

    def test_cumac_total_cells_are_not_the_number_of_mac_vector_files(self) -> None:
        selected = self.runs / "green/cumac/selected.yaml"
        selected.write_text(yaml.safe_dump({"cells": 17, "slots": [{
            "MAC": ["synthetic-MC-17PC.h5"],
        }]}))
        self.assertEqual(dual.command_cell_count("green", "cumac", ["benchmark", "-i", str(selected)]), 17)

    def test_skip_prepare_rejects_a_decoder_override_that_is_not_applied(self) -> None:
        self.write_prepared_inputs()
        arguments = ["run_dual.py", "--skip-prepare", "--mode", "green", "--cells", "2",
                     "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs),
                     "--ldpc-algo", "99"]
        with patch.object(sys, "argv", arguments), patch.object(sys, "stderr", new_callable=io.StringIO) as errors, \
             patch.object(dual, "BENCH"), patch.object(dual, "MpsController") as controller, \
             patch.object(dual, "GpuSettings") as settings, patch.object(dual, "launch_pair") as launch:
            with self.assertRaises(SystemExit) as failure:
                dual.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("does not match the prepared green vector", errors.getvalue())
        controller.assert_not_called()
        settings.assert_not_called()
        launch.assert_not_called()

    def test_decoder_selection_comes_from_the_selected_vector(self) -> None:
        self.write_prepared_inputs()
        work = self.runs / "green/cuphy"
        selected = work / "selected.yaml"
        selected.write_text(yaml.safe_dump({"override_test_vectors": {
            "enable_override": True, "PUSCH": {"ldpc_algorithm_index": 107},
        }}))
        self.assertEqual(dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(selected)]), 107)
        selected.write_text(yaml.safe_dump({"override_test_vectors": {
            "enable_override": False, "PUSCH": {"ldpc_algorithm_index": 107},
        }}))
        self.assertIsNone(dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(selected)]))

    def test_decoder_override_flags_match_supported_native_values(self) -> None:
        vector = self.runs / "green/cuphy/selected.yaml"
        for flag, expected in ((True, 103), (2, 103), (-1, 103), ("2", 103),
                               ("-1", 103), ("TrUe", 103), (False, None),
                               (0, None), ("0", None), ("FaLsE", None)):
            with self.subTest(flag=flag):
                vector.write_text(yaml.safe_dump({"override_test_vectors": {
                    "enable_override": flag, "PUSCH": {"ldpc_algorithm_index": 103},
                }}))
                self.assertEqual(dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(vector)]), expected)
        for flag in ("yes", "on", "2junk", "08", "+08", "-08", " true ", "", None,
                     1.0, [], 1 << 31, 1 << 32, 1 << 63):
            with self.subTest(ambiguous_flag=flag):
                vector.write_text(yaml.safe_dump({"override_test_vectors": {
                    "enable_override": flag, "PUSCH": {"ldpc_algorithm_index": 103},
                }}))
                with self.assertRaisesRegex(ValueError, "enable_override"):
                    dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(vector)])

    def test_decoder_override_is_bounded_to_native_uint16(self) -> None:
        vector = self.runs / "green/cuphy/selected.yaml"
        for algorithm, expected in ((-1, None), (0, 0), (65535, 65535)):
            with self.subTest(algorithm=algorithm):
                vector.write_text(yaml.safe_dump({"override_test_vectors": {
                    "enable_override": True, "PUSCH": {"ldpc_algorithm_index": algorithm},
                }}))
                self.assertEqual(dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(vector)]), expected)
        for algorithm in (-2, 65536, True, -1.0, "103"):
            with self.subTest(unsupported_algorithm=algorithm):
                vector.write_text(yaml.safe_dump({"override_test_vectors": {
                    "enable_override": True, "PUSCH": {"ldpc_algorithm_index": algorithm},
                }}))
                with self.assertRaisesRegex(ValueError, "ldpc_algorithm_index"):
                    dual.command_ldpc_algorithm("green", ["benchmark", "-i", str(vector)])

    def test_container_uid_resolution_supports_names_and_numeric_selectors(self) -> None:
        for selector in ("benchmark-user", "1234:5678", None):
            with self.subTest(selector=selector):
                with patch.object(dual.os, "geteuid", return_value=1234), \
                     patch.object(dual, "run", return_value=subprocess.CompletedProcess([], 0, "1234\n")) as command:
                    dual.validate_container_uid("synthetic-container", selector)
                expected = ["docker", "exec", *(["--user", selector] if selector else []),
                            "synthetic-container", "id", "-u"]
                command.assert_called_once_with(expected)

    def test_mismatched_container_uid_is_rejected_before_gpu_or_mps_actions(self) -> None:
        for selector in ("benchmark-user", "2000:2000", None):
            with self.subTest(selector=selector):
                arguments = ["run_dual.py", "--skip-prepare", "--mode", "green",
                             "--execution", "split-containers", "--timeline-sync",
                             "--cuphy-container", "synthetic-cuphy",
                             "--cumac-container", "synthetic-cumac",
                             "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs)]
                if selector is not None:
                    arguments.extend(["--container-user", selector])
                def read_only_probe(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                    if argv[:2] == ["docker", "inspect"]:
                        return subprocess.CompletedProcess(argv, 0, "true host host\n")
                    if argv[-2:] == ["id", "-u"]:
                        return subprocess.CompletedProcess(argv, 0, "2000\n")
                    raise AssertionError(f"unexpected action before UID rejection: {argv}")
                with patch.object(sys, "argv", arguments), patch.object(sys, "stderr", new_callable=io.StringIO) as errors, \
                     patch.object(dual, "BENCH"), patch.object(dual, "run", side_effect=read_only_probe), \
                     patch.object(dual.os, "geteuid", return_value=1234), \
                     patch.object(dual, "MpsController") as controller, \
                     patch.object(dual, "GpuSettings") as settings, patch.object(dual, "launch_pair") as launch:
                    with self.assertRaises(SystemExit) as failure:
                        dual.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("does not match host UID", errors.getvalue())
                controller.assert_not_called()
                settings.assert_not_called()
                launch.assert_not_called()

    def test_timeline_prefix_is_pair_shared_and_unique_across_equal_local_pids(self) -> None:
        commands = {( "green", role): [sys.executable, "-c",
                    "import os; print(os.environ['CUBB_TIMELINE_PREFIX'])"]
                    for role in ("cuphy", "cumac")}
        prefixes = []
        with patch.object(dual.os, "getpid", return_value=2468):
            for _ in range(2):
                self.assertEqual(self.launch(commands, timeline_sync=True),
                                 {"cuphy": 0, "cumac": 0})
                pair = [(self.runs / "green" / role / "buffer-2.txt").read_text().strip()
                        for role in ("cuphy", "cumac")]
                self.assertEqual(pair[0], pair[1])
                self.assertTrue(pair[0])
                self.assertLessEqual(len(pair[0]), 31)
                prefixes.append(pair[0])
        self.assertNotEqual(prefixes[0], prefixes[1])

    def test_prepared_benchmark_preflight_uses_the_selected_container_user(self) -> None:
        self.write_prepared_inputs()
        for selector in ("benchmark-user", "1234:5678"):
            with self.subTest(selector=selector):
                arguments = ["run_dual.py", "--skip-prepare", "--mode", "green", "--cells", "2",
                             "--execution", "split-containers", "--timeline-sync",
                             "--cuphy-container", "synthetic-cuphy",
                             "--cumac-container", "synthetic-cumac",
                             "--container-user", selector,
                             "--sdk-dir", str(dual.SDK_ROOT), "--output-dir", str(self.runs)]
                def read_only_probe(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                    if argv[:2] == ["docker", "inspect"]:
                        return subprocess.CompletedProcess(argv, 0, "true host private\n")
                    if argv[-2:] == ["id", "-u"]:
                        uid = "1234" if argv[2:4] == ["--user", selector] else "2000"
                        return subprocess.CompletedProcess(argv, 0, uid + "\n")
                    if "test" in argv and "-x" in argv:
                        self.assertEqual(argv[2:4], ["--user", selector],
                                         "the default UID cannot execute this private benchmark")
                        return subprocess.CompletedProcess(argv, 0, "")
                    raise AssertionError(f"unexpected action during mocked launch: {argv}")
                with patch.object(sys, "argv", arguments), patch.object(dual, "BENCH"), \
                     patch.object(dual, "run", side_effect=read_only_probe) as probes, \
                     patch.object(dual.os, "geteuid", return_value=1234), \
                     patch.object(dual, "MpsController") as controller, \
                     patch.object(dual, "GpuSettings"), \
                     patch.object(dual, "launch_pair", return_value={"cuphy": 0, "cumac": 0}):
                    self.assertEqual(dual.main(), 0)
                preflights = [call.args[0] for call in probes.call_args_list
                              if "test" in call.args[0] and "-x" in call.args[0]]
                self.assertEqual(len(preflights), 2)
                controller.return_value.start.assert_called_once()

    def test_successful_owned_cpu_workloads(self) -> None:
        commands = {( "green", role): [sys.executable, "-c", "print('completed')"]
                    for role in ("cuphy", "cumac")}
        self.assertEqual(self.launch(commands), {"cuphy": 0, "cumac": 0})
        self.assertFalse(list(self.runs.rglob(".workload-*.json")))

    def test_timeout_stops_owned_cpu_workloads(self) -> None:
        commands = {( "green", role): [sys.executable, "-c", "import time; time.sleep(30)"]
                    for role in ("cuphy", "cumac")}
        results = self.launch(commands, timeout=0.2)
        self.assertTrue(all(value == -signal.SIGTERM for value in results.values()))

    def test_second_spawn_failure_stops_first_workload(self) -> None:
        commands = {( "green", role): [sys.executable, "-c", "import time; time.sleep(30)"]
                    for role in ("cuphy", "cumac")}
        real_popen = subprocess.Popen
        launched = []

        def spawn(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
            if launched:
                raise OSError("second launch failed")
            process = real_popen(*args, **kwargs)
            launched.append(process)
            return process

        with patch.object(dual.subprocess, "Popen", side_effect=spawn):
            with self.assertRaisesRegex(OSError, "second launch"):
                self.launch(commands)
        self.assertIsNotNone(launched[0].poll())

    def test_cleanup_failure_does_not_skip_other_role(self) -> None:
        commands = {( "green", role): [sys.executable, "-c", "import time; time.sleep(30)"]
                    for role in ("cuphy", "cumac")}
        original_signal = dual.signal_owned_process
        attempts = []

        def fail_one(record_path: Path, token: str, signum: int) -> None:
            attempts.append(record_path.name)
            original_signal(record_path, token, signum)
            if "cuphy" in record_path.name:
                raise RuntimeError("simulated cleanup command failure")

        with patch.object(dual, "signal_owned_process", side_effect=fail_one):
            with self.assertRaisesRegex(RuntimeError, "failed to stop owned"):
                self.launch(commands, timeout=0.2)
        self.assertTrue(any("cuphy" in path for path in attempts))
        self.assertTrue(any("cumac" in path for path in attempts))

    def test_changed_model_invalidates_only_matching_engine_caches(self) -> None:
        source = self.runs / "synthetic.onnx"
        source.write_bytes(b"new graph")
        work = self.runs / "green/cumac"
        (work / source.name).write_bytes(b"old graph")
        for name in ("synthetic.engine", "synthetic.fp16.b24.engine", "other.engine"):
            (work / name).touch()
        with patch.object(dual, "cumac_model_source", return_value=source):
            dual.stage_cumac_model("green", work)
        self.assertEqual((work / source.name).read_bytes(), b"new graph")
        self.assertFalse((work / "synthetic.engine").exists())
        self.assertFalse((work / "synthetic.fp16.b24.engine").exists())
        self.assertTrue((work / "other.engine").exists())

    def test_shutdown_cancels_a_pending_container_launch(self) -> None:
        record = self.runs / "ownership.json"
        record.write_text(json.dumps({"token": "ours", "state": "pending"}))
        dual.signal_owned_process(record, "ours", signal.SIGTERM)
        self.assertEqual(json.loads(record.read_text())["state"], "cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            # Mock setsid because this exercises only publication/cancellation.
            with patch.object(dual.os, "setsid"), patch.object(dual.os, "execvpe") as execute:
                dual.run_owned_process(record, "ours", ["never-executed"])
            execute.assert_not_called()

    def test_refuses_reused_pid(self) -> None:
        record = self.runs / "ownership.json"
        record.write_text(json.dumps({"pid": 42, "start_time": "old", "token": "ours"}))
        with patch.object(dual, "process_start_time", return_value="new"), patch.object(dual.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "reused"):
                dual.signal_owned_process(record, "ours", signal.SIGTERM)
            kill.assert_not_called()

    def test_gpu_controls_are_opt_in(self) -> None:
        with patch.object(dual, "GPU_POWER_W", None), patch.object(dual, "run") as command:
            settings = dual.GpuSettings()
            settings.apply(None)
            settings.restore()
            command.assert_not_called()

    def test_cpu_preparation_preserves_timeline_and_priority_config(self) -> None:
        # This test requires the same NumPy/PyYAML dependencies as measure.py.
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy required for the existing TDD generator")
        with (ROOT / "configs/cuphy_green.yaml").open() as stream:
            config = yaml.safe_load(stream)
        config["config"]["vector_files"] = {
            key: ["synthetic_" + key + ".h5"]
            for key in config["config"]["vector_files"]
        }
        for paths in config["config"]["vector_files"].values():
            for name in paths:
                (self.runs / name).touch()
        config["config"]["testvectors_folder"] = str(self.runs)
        effective = self.runs / "green/cuphy/effective_config.yaml"
        effective.write_text(yaml.safe_dump(config))
        # Preload CPU libraries before prohibiting commands: h5py may ask the
        # standard platform module to run uname during its first import.
        from measure import analyze  # noqa: F401
        from measure.TDD import run as tdd_run  # noqa: F401
        with patch("measure.analyze.extract", return_value={}), \
             patch("measure.TDD.run._git_commit_id", return_value="synthetic"), \
             patch.object(dual.subprocess, "run", side_effect=AssertionError("subprocess is forbidden during prepare")), \
             patch.object(dual.subprocess, "Popen", side_effect=AssertionError("process launch is forbidden during prepare")), \
             patch.object(dual.os, "system", side_effect=AssertionError("shell is forbidden during prepare")):
            argv = dual.prepare_vectors("green", "cuphy", 10, 2, effective)
        document = yaml.safe_load((effective.parent / "vectors-02.yaml").read_text())
        self.assertEqual(len(document["slots"]), 10)
        self.assertTrue((effective.parent / "prepared_test_config.json").is_file())
        self.assertIn("--M", argv)
        self.assertNotIn("cuda", sys.modules)
        self.assertNotIn("cuda.bindings.runtime", sys.modules)


class CombinedLatencyTests(unittest.TestCase):
    def test_combiner_uses_summary_buffers_when_single_and_split_files_coexist(self) -> None:
        specification = importlib.util.spec_from_file_location("combine_latency_json", ROOT / "combine_latency_json.py")
        combiner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(combiner)
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            summary = {"return_codes": {"cuphy": 0, "cumac": 0}, "cells": 2, "execution_mode": "split-containers", "mps_policy": "dynamic",
                       "mps": {"policy": "dynamic"}, "buffers": {}}
            for role in ("cuphy", "cumac"):
                work = runs / "green" / role
                work.mkdir(parents=True)
                (work / "buffer-2.txt").write_text("old single-container data\n")
                selected = work / "buffer-2-split-latency.txt"
                selected.write_text("latest split-container data\n" + "".join(
                    f"  {channel} ctx[0] SM allocated: {count}\n"
                    for channel, count in zip(("PRACH", "PDCCH", "PUCCH", "PDSCH", "PUSCH"),
                                              (4, 8, 8, 56, 58), strict=True)))
                summary["buffers"][role] = str(Path("/previous-sdk-mount/green") / role / selected.name)
            (runs / "green/run_summary.json").write_text(json.dumps(summary))
            (runs / "green/cumac/prepared_test_config.json").write_text(json.dumps({"target": [8]}))
            template = runs / "template.json"
            template.write_text(json.dumps({"testConfig": {"target": [74] * 5},
                                            "constraints": {"PDSCH": 300}}))

            def parse_selected(args: SimpleNamespace, lines: list[str]) -> dict[str, Any]:
                if args.is_mac:
                    return {"MAC": [20.0, 21.0] if lines[0].startswith("latest") else [80.0, 81.0]}
                return {"Mode": "Sequential", "PDSCH": [50.0, 51.0] if lines[0].startswith("latest") else [90.0, 91.0]}

            with patch.object(combiner, "parse", side_effect=parse_selected):
                result = combiner.combine(runs, "green", 2, 2, template)
            self.assertEqual(result["02+00"]["MAC"], [20.0, 21.0])
            self.assertEqual(result["02+00"]["PDSCH"], [50.0, 51.0])
            self.assertEqual(result["testConfig"]["target"], [4, 8, 8, 56, 58, 8])
            self.assertEqual(result["testConfig"]["mps_policy"], "dynamic")

    def test_missing_summary_buffer_does_not_fall_back_to_an_older_run(self) -> None:
        specification = importlib.util.spec_from_file_location("combine_latency_json", ROOT / "combine_latency_json.py")
        combiner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(combiner)
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            work = runs / "green/cuphy"
            work.mkdir(parents=True)
            (work / "buffer-2.txt").write_text("old single-container data\n")
            summary = {"cells": 2, "buffers": {"cuphy": "buffer-2-split-latency.txt"}}
            with self.assertRaisesRegex(FileNotFoundError, "recorded cuphy buffer is missing"):
                combiner.applied_target(runs, "green", 2, summary)

    def test_template_free_constraints_use_cuphy_budgets(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy required by the established budget helper")
        specification = importlib.util.spec_from_file_location("combine_latency_json", ROOT / "combine_latency_json.py")
        combiner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(combiner)
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            for role in ("cuphy", "cumac"):
                (runs / "green" / role).mkdir(parents=True)
            (runs / "green/cuphy/prepared_test_config.json").write_text(json.dumps({
                "target": [4, 8, 8, 56, 58], "pattern": "dddsuudddd",
                "config": "effective_config.F08.testcases.json",
            }))
            (runs / "green/cumac/prepared_test_config.json").write_text(json.dumps({"target": [8]}))
            (runs / "green/cuphy/effective_config.yaml").write_text("config:\n  latency_budget:\n    PDSCH: 300\n")
            (runs / "green/run_summary.json").write_text(json.dumps({"return_codes": {"cuphy": 0, "cumac": 0}, "mps_policy": "static", "mps": {"static_sm_counts": {"cuphy": 74, "cumac": 8}}}))
            def parse_role(_runs: Path, _mode: str, role: str, _cells: int,
                           _summary: dict[str, Any] | None = None) -> dict[str, Any]:
                return {"Mode": "Sequential", "PDSCH": [50.0]} if role == "cuphy" else {"MAC": [40.0]}
            with patch.object(combiner, "parse_role", side_effect=parse_role), \
                 patch.object(combiner, "applied_target", return_value=None):
                result = combiner.combine(runs, "green", 1, 2, None)
            self.assertEqual(result["constraints"]["PDSCH"], 300)
            self.assertNotIn("MAC", result["constraints"])
            self.assertNotIn("ontimePercent", result["02+00"])

    def test_template_free_combined_output_renders_with_standard_compare(self) -> None:
        try:
            import numpy  # noqa: F401
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("NumPy and Matplotlib required for compare.py")
        specification = importlib.util.spec_from_file_location("combine_latency_json", ROOT / "combine_latency_json.py")
        combiner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(combiner)
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            for role in ("cuphy", "cumac"):
                (runs / "green" / role).mkdir(parents=True)
            (runs / "green/cuphy/prepared_test_config.json").write_text(json.dumps({
                "target": [4, 8, 8, 56, 58], "pattern": "dddsuudddd",
                "config": "effective_config.F08.testcases.json", "gpuName": "unqueried",
            }))
            (runs / "green/cumac/prepared_test_config.json").write_text(json.dumps({"target": [8]}))
            (runs / "green/cuphy/effective_config.yaml").write_text("config:\n  latency_budget:\n    PDSCH: 300\n")
            (runs / "green/run_summary.json").write_text(json.dumps({
                "return_codes": {"cuphy": 0, "cumac": 0},
                "mps_policy": "dynamic", "mps": {"policy": "dynamic"},
            }))
            def parse_role(_runs: Path, _mode: str, role: str, _cells: int,
                           _summary: dict[str, Any] | None = None) -> dict[str, Any]:
                return {"Mode": "Sequential", "PDSCH": [50.0, 52.0, 55.0]} if role == "cuphy" else {"MAC": [40.0, 45.0, 50.0]}
            with patch.object(combiner, "parse_role", side_effect=parse_role), \
                 patch.object(combiner, "applied_target", return_value=None):
                result = combiner.combine(runs, "green", 3, 2, None)
            combined_json = runs / "synthetic_F08.json"
            combined_json.write_text(json.dumps(result))
            output_png = runs / "latency.png"
            compared = subprocess.run(
                [sys.executable, str(dual.SDK_ROOT / "testBenches/perf/compare.py"),
                 "--filenames", str(combined_json), "--cells", "2+0",
                 "--mac_combine", "--legend", "Example",
                 "--output", str(output_png)],
                env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(runs / "mpl")},
                text=True, capture_output=True, timeout=60,
            )
            self.assertEqual(compared.returncode, 0, compared.stdout + compared.stderr)
            self.assertGreater(output_png.stat().st_size, 1000)
            self.assertEqual(output_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_dynamic_metadata_uses_actual_cumac_target_and_no_mac_deadline(self) -> None:
        specification = importlib.util.spec_from_file_location("combine_latency_json", ROOT / "combine_latency_json.py")
        combiner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(combiner)
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            (runs / "green/cumac").mkdir(parents=True)
            (runs / "green/cumac/prepared_test_config.json").write_text(json.dumps({"target": ["16"]}))
            (runs / "green/run_summary.json").write_text(json.dumps({
                "return_codes": {"cuphy": 0, "cumac": 0},
                "mps_policy": "dynamic", "frequency_mhz": None,
                "mps": {"policy": "dynamic", "active_thread_percentage_caps": {"cuphy": 90, "cumac": 20}},
            }))
            template = runs / "template.json"
            template.write_text(json.dumps({
                "testConfig": {"target": [4, 8, 8, 56, 58]},
                "constraints": {"PDSCH": 375, "MAC": 500, "MAC2": 500},
            }))
            def parse_role(_runs: Path, _mode: str, role: str, _cells: int,
                           _summary: dict[str, Any] | None = None) -> dict[str, Any]:
                return {"Mode": "Sequential", "PDSCH": [50.0]} if role == "cuphy" else {"MAC": [40.0, 45.0]}
            with patch.object(combiner, "parse_role", side_effect=parse_role), \
                 patch.object(combiner, "applied_target", return_value=[4, 8, 8, 56, 58]):
                result = combiner.combine(runs, "green", 2, 2, template)
            self.assertEqual(result["testConfig"]["target"][-1], 16)
            self.assertEqual(result["testConfig"]["mps_policy"], "dynamic")
            self.assertIsNone(result["testConfig"]["static_partition_sms"])
            self.assertEqual(result["constraints"], {"PDSCH": 375})
            self.assertEqual(result["02+00"]["MAC"], [40.0, 45.0])


if __name__ == "__main__":
    unittest.main()
