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

"""Functional-runner and generic reference-parser regressions without CUDA/MPS."""

from __future__ import annotations

import json
import os
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECK = runpy.run_path(str(ROOT / "perf/measure/check_ref_mismatch.py"))[
    "check_ref_mismatch"
]


class ReferenceParserTests(unittest.TestCase):
    def test_native_mi_pass_is_visible_to_every_measure_caller(self) -> None:
        passed, details = CHECK(
            [
                "MLBF_MI cell=0 module=MLBF result=PASS",
                "DLBFW MI reference check: PASSED!",
            ]
        )
        self.assertTrue(passed)
        self.assertEqual(set(details["ref_check_channels"]), {"PDSCH"})
        self.assertTrue(details["ref_check_channels"]["PDSCH"]["pass"])
        self.assertTrue(
            details["ref_check_channels"]["PDSCH"]["checks"]["mlbf_mi"]["pass"]
        )

    def test_one_group_failure_is_not_hidden_by_later_passes(self) -> None:
        passed, details = CHECK(
            ["MLBF_MI cell=0 result=FAIL", "MLBF_MI cell=1 result=PASS"]
        )
        self.assertFalse(passed)
        self.assertFalse(details["ref_check_channels"]["PDSCH"]["pass"])
        self.assertFalse(
            details["ref_check_channels"]["PDSCH"]["checks"]["mlbf_mi"]["pass"]
        )

    def test_native_mi_execution_error_is_not_a_pass(self) -> None:
        passed, details = CHECK(["MLBF_MI ERROR: missing reference"])
        self.assertFalse(passed)
        self.assertFalse(
            details["ref_check_channels"]["PDSCH"]["checks"]["mlbf_mi"]["pass"]
        )

    def test_mixed_su_group_uses_the_same_native_result_contract(self) -> None:
        passed, details = CHECK(
            ["MLBF_MI module=rZF reference_dataset=bfwBuf0 result=PASS"]
        )
        self.assertTrue(passed)
        self.assertEqual(set(details["ref_check_channels"]), {"PDSCH"})

    def test_whole_invocation_fallback_is_not_a_mlbf_pass_or_failure(self) -> None:
        passed, details = CHECK(
            [
                "MLBF_MI module=rZF result=NOT_APPLICABLE reason=whole_invocation_fallback",
                "DLBFW MI reference check: NOT_APPLICABLE (rZF fallback)!",
            ]
        )
        self.assertIsNone(passed)
        self.assertIsNone(
            details["ref_check_channels"]["PDSCH"]["checks"]["mlbf_mi"]["pass"]
        )
        self.assertEqual(
            details["ref_check_channels"]["PDSCH"]["checks"]["mlbf_mi"]["status"],
            "NOT_APPLICABLE",
        )

    def test_mi_failure_fails_pdsch_with_passing_reference_checks(self) -> None:
        for lines in (
            ["CRC Error Count: 0", "MLBF_MI result=FAIL"],
            ["MLBF_MI result=FAIL", "CRC Error Count: 0"],
        ):
            with self.subTest(lines=lines):
                passed, details = CHECK(lines)
                pdsch = details["ref_check_channels"]["PDSCH"]
                self.assertFalse(passed)
                self.assertFalse(pdsch["pass"])
                self.assertTrue(pdsch["checks"]["reference"]["pass"])
                self.assertFalse(pdsch["checks"]["mlbf_mi"]["pass"])
                self.assertEqual(pdsch["checks"]["reference"]["errors"], [])

    def test_pdsch_failure_is_not_hidden_by_passing_mi(self) -> None:
        for lines in (
            ["CRC Error Count: 1", "MLBF_MI result=PASS"],
            ["MLBF_MI result=PASS", "CRC Error Count: 1"],
        ):
            with self.subTest(lines=lines):
                passed, details = CHECK(lines)
                pdsch = details["ref_check_channels"]["PDSCH"]
                self.assertFalse(passed)
                self.assertFalse(pdsch["pass"])
                self.assertFalse(pdsch["checks"]["reference"]["pass"])
                self.assertTrue(pdsch["checks"]["mlbf_mi"]["pass"])

    def test_fallback_does_not_skip_passing_pdsch_reference_checks(self) -> None:
        passed, details = CHECK(["CRC Error Count: 0", "MLBF_MI result=NOT_APPLICABLE"])
        pdsch = details["ref_check_channels"]["PDSCH"]
        self.assertTrue(passed)
        self.assertEqual(pdsch["status"], "PASS")
        self.assertTrue(pdsch["checks"]["reference"]["pass"])
        self.assertIsNone(pdsch["checks"]["mlbf_mi"]["pass"])
        self.assertEqual(pdsch["checks"]["mlbf_mi"]["status"], "NOT_APPLICABLE")

    def test_pdsch_without_mi_retains_existing_result_format(self) -> None:
        passed, details = CHECK(["CRC Error Count: 0"])
        self.assertTrue(passed)
        self.assertEqual(
            details["ref_check_channels"],
            {"PDSCH": {"pass": True, "status": "PASS", "errors": []}},
        )

    def test_other_channel_failure_still_fails_overall_result(self) -> None:
        passed, details = CHECK(
            [
                "CRC Error Count: 0",
                "MLBF_MI result=PASS",
                "SSB REFERENCE CHECK: FAILED!",
            ]
        )
        self.assertFalse(passed)
        self.assertTrue(details["ref_check_channels"]["PDSCH"]["pass"])
        self.assertFalse(details["ref_check_channels"]["SSB"]["pass"])

    def test_unrecognized_mi_output_does_not_create_a_pass(self) -> None:
        passed, _ = CHECK(["MLBF_MI incomplete output"])
        self.assertFalse(passed)

    def test_incomplete_mi_fails_even_with_passing_crc(self) -> None:
        for lines in (
            ["CRC Error Count: 0", "MLBF_MI incomplete output"],
            ["MLBF_MI incomplete output", "CRC Error Count: 0"],
        ):
            with self.subTest(lines=lines):
                passed, details = CHECK(lines)
                pdsch = details["ref_check_channels"]["PDSCH"]
                self.assertFalse(passed)
                self.assertFalse(pdsch["pass"])
                self.assertTrue(pdsch["checks"]["reference"]["pass"])
                self.assertEqual(pdsch["checks"]["mlbf_mi"]["status"], "FAIL")
                self.assertIn(
                    "no recognized verdict or explicit fallback",
                    pdsch["checks"]["mlbf_mi"]["errors"][0],
                )


class PerfShellTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / "working directory"
        self.work.mkdir()
        self.build = self.root / "build"
        binary = self.build / "cubb_gpu_test_bench/cubb_gpu_test_bench"
        binary.parent.mkdir(parents=True)
        binary.write_text(
            f"#!{sys.executable}\n"
            + r"""
import json, os, sys
from pathlib import Path
Path(os.environ['CALL_RECORD']).write_text(json.dumps(sys.argv[1:]))
print('DL BFW module: MLBF')
if not os.environ.get('NO_PDSCH_REFERENCE'):
    print('CRC Error Count: 1' if os.environ.get('PDSCH_FAILURE') else 'CRC Error Count: 0')
if os.environ.get('NATIVE_FAILURE'):
    sys.exit(3)
if os.environ.get('ENABLE_ML_BFW_MI') != '1' or os.environ.get('NO_MI'):
    sys.exit(0)
if os.environ.get('INCOMPLETE_MI'):
    print('MLBF_MI incomplete output')
    sys.exit(0)
if os.environ.get('WHOLE_FALLBACK'):
    print('MLBF_MI module=rZF result=NOT_APPLICABLE reason=whole_invocation_fallback')
    print('DLBFW MI reference check: NOT_APPLICABLE (rZF fallback)!')
    sys.exit(0)
failed = bool(os.environ.get('MI_FAILURE'))
module, reference = ('rZF', 'bfwBuf0') if os.environ.get('CLASSICAL_GROUP') else ('MLBF', 'bfwMlUeGrp0')
print(f'MLBF_MI module={module} reference_dataset={reference} result={"FAIL" if failed else "PASS"}')
print('DLBFW MI reference check: FAILED!' if failed else 'DLBFW MI reference check: PASSED!')
sys.exit(1 if failed else 0)
"""
        )
        binary.chmod(0o755)
        self.perf = self.root / "perf driver"
        self.perf.mkdir()
        package = self.perf / "measure"
        package.mkdir()
        (package / "__init__.py").touch()
        shutil.copyfile(
            ROOT / "perf/measure/check_ref_mismatch.py",
            package / "check_ref_mismatch.py",
        )
        (self.perf / "measure.py").write_text("""
import argparse, os, signal, subprocess
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--cuphy', required=True)
p.add_argument('--yaml')
p.add_argument('--bfw_ml_config')
p.add_argument('--save_buffers', action='store_true')
args, extra = p.parse_known_args()
r = subprocess.run([str(Path(args.cuphy) / 'cubb_gpu_test_bench/cubb_gpu_test_bench'), *extra], capture_output=True, text=True)
cells = int(os.environ.get('CELL_COUNT', '1'))
Path(f'buffer-{cells:02d}.txt').write_text(r.stdout + r.stderr)
if os.environ.get('INTERRUPT_DRIVER'):
    os.kill(os.getppid(), signal.SIGTERM)
""")
        source = (HERE / "perf_func_ml_bfw.sh").read_text()
        start = source.index("function runMlBfwPerf() (")
        end = source.index("\n)\n", start) + 3
        self.function = source[start:end]
        self.finish = source[source.rindex('\nif [[ -f "$ML_BFW_MI_FAILURE_FILE"') :]
        self.marker = self.work / "mi-failed"
        self.log = self.work / "mi.log"
        self.calls = self.work / "call.json"

    def run_case(
        self,
        case: int = 9890,
        *,
        graph: bool = False,
        mi: str | None = "1",
        **environment: str,
    ) -> subprocess.CompletedProcess[str]:
        values = {
            "PYTHON3": sys.executable,
            "BUILD_FOLDER": str(self.build),
            "GPU_ID": "0",
            "SRC_TEST_FOLDER": str(self.perf),
            "ML_BFW_CONFIG": str(self.root / "config.yaml"),
            "ML_BFW_MI_LOG": str(self.log),
            "ML_BFW_MI_FAILURE_FILE": str(self.marker),
        }
        script = "set -eo pipefail\n" + "\n".join(
            f"{k}={shlex.quote(v)}" for k, v in values.items()
        )
        script += "\n" + self.function + f"\nrunMlBfwPerf ml_bfw_{case}.yaml"
        if graph:
            script += " --graph"
        script += "\necho REACHED_NEXT_CASE\n" + self.finish
        env = {**os.environ, "CALL_RECORD": str(self.calls), **environment}
        if mi is None:
            env.pop("ENABLE_ML_BFW_MI", None)
        else:
            env["ENABLE_ML_BFW_MI"] = mi
        return subprocess.run(
            ["bash", "-c", script],
            cwd=self.work,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

    def test_default_run_keeps_pdsch_checks_without_mi(self) -> None:
        for mi in (None, "0"):
            for graph in (False, True):
                with self.subTest(mi=mi, graph=graph):
                    result = self.run_case(mi=mi, graph=graph)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertIn("REACHED_NEXT_CASE", result.stdout)
                    self.assertFalse(self.log.exists())

    def test_default_run_still_requires_passing_pdsch_reference(self) -> None:
        for fault in ("NO_PDSCH_REFERENCE", "PDSCH_FAILURE"):
            with self.subTest(fault=fault):
                result = self.run_case(mi=None, **{fault: "1"})
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_all_cases_use_native_mi_without_a_capture_option(self) -> None:
        for case in (9890, 9892, 9894, 9896, 9898, 9900, 9902, 9904, 9999):
            for graph in (False, True):
                with self.subTest(case=case, graph=graph):
                    result = self.run_case(case, graph=graph)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertNotIn(
                        "--bfw-output-dir", json.loads(self.calls.read_text())
                    )
                    self.assertIn("result=PASS", self.log.read_text())

    def test_mi_failure_is_retained_and_later_cases_can_run(self) -> None:
        result = self.run_case(MI_FAILURE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("REACHED_NEXT_CASE", result.stdout)
        self.assertIn("result=FAIL", self.log.read_text())

    def test_missing_native_mi_result_is_an_error(self) -> None:
        result = self.run_case(NO_MI="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_incomplete_native_mi_cannot_pass_the_runner(self) -> None:
        result = self.run_case(INCOMPLETE_MI="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_native_error_is_not_hidden_by_measure(self) -> None:
        result = self.run_case(NATIVE_FAILURE="1")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_pdsch_failure_still_stops_immediately(self) -> None:
        result = self.run_case(PDSCH_FAILURE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_pdsch_and_mi_failure_still_stops_immediately(self) -> None:
        result = self.run_case(PDSCH_FAILURE="1", MI_FAILURE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_passing_mi_does_not_replace_missing_pdsch_reference(self) -> None:
        result = self.run_case(NO_PDSCH_REFERENCE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)

    def test_mixed_su_reference_result_is_retained(self) -> None:
        result = self.run_case(9900, CLASSICAL_GROUP="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("reference_dataset=bfwBuf0", self.log.read_text())

    def test_whole_fallback_has_an_explicit_not_applicable_verdict(self) -> None:
        result = self.run_case(9902, WHOLE_FALLBACK="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("NOT_APPLICABLE", self.log.read_text())
        self.assertFalse(self.marker.exists())

    def test_multiple_cells_do_not_require_cell_one_buffer(self) -> None:
        result = self.run_case(CELL_COUNT="2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_interruption_is_propagated(self) -> None:
        result = self.run_case(INTERRUPT_DRIVER="1")
        self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
        self.assertNotIn("REACHED_NEXT_CASE", result.stdout)


if __name__ == "__main__":
    unittest.main()
