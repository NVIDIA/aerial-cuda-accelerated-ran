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

"""Check ULPIA TV admission without a GPU or HDF5 tools."""

import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional
import unittest


class PuschTvEligibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = Path(__file__).with_name("cuphy_unit_test.sh").read_text(encoding="utf-8")

    def function(self, name: str) -> str:
        start = self.source.index(f"function {name} {{")
        end = self.source.index("\n}\n", start) + 3
        return self.source[start:end]

    def run_case(
        self, metadata: str, *, sweep: bool = False, admission_function: Optional[str] = None,
    ) -> subprocess.CompletedProcess[str]:
        script = admission_function if admission_function is not None else self.function("pusch_tv_has_ulpia_inputs")
        if metadata != "no_tool":
            script += """
function h5dump {
    if [ "$TEST_METADATA" = unreadable ]; then return 1; fi
    if [ "$#" -eq 2 ] && [ "$1" = --header ] && [ "$2" = "$TEST_TV" ]; then
        return 0
    fi
    [ "$#" -eq 6 ] && [ "$1" = --header ] &&
        [ "$2" = --dataset ] && [ "$3" = /X_ULPIA_input_fp16 ] &&
        [ "$4" = --dataset ] && [ "$5" = /Ree_inv_ULPIA_input ] &&
        [ "$6" = "$TEST_TV" ] || return 1
    local dataset
    for dataset in "$3" "$5"; do
        case "$TEST_METADATA:$dataset" in
            missing:*|missing_x:/X_ULPIA_input_fp16|missing_ree:/Ree_inv_ULPIA_input) return 1 ;;
        esac
    done
    return 0
}
"""
        with tempfile.TemporaryDirectory(prefix="pusch-tv-admission-") as temporary:
            binary_dir = Path(temporary) / "pusch_rx_multi_pipe"
            binary_dir.mkdir()
            (binary_dir / "cuphy_ex_pusch_rx_multi_pipe").touch()
            if sweep:
                script += self.function("shell_cmd") + self.function("runPUSCH")
                script += """
function checkBinFile { :; }
function collect_tvs {
    case "$*" in
        *HARQ*) tvs=() ;;
        *) tvs=("synthetic input/TVnr_PUSCH_gNB_CUPHY_synthetic.h5") ;;
    esac
}
function runtest { printf 'RUN %s\\n' "$1"; }
ENABLE_STREAMS=1
PUSCH_CB_ERROR_CHECK=0
runPUSCH
"""
            else:
                script += '\npusch_tv_has_ulpia_inputs "synthetic input.h5"\n'
            environment = {
                **os.environ,
                "TEST_METADATA": metadata,
                "TEST_TV": (
                    "synthetic input/TVnr_PUSCH_gNB_CUPHY_synthetic.h5" if sweep
                    else "synthetic input.h5"
                ),
                "CUPHY_EXAMPLES": temporary,
            }
            if metadata == "no_tool":
                environment["PATH"] = temporary
            return subprocess.run(
                ["/bin/bash", "-c", script], env=environment,
                capture_output=True, text=True, check=False,
            )

    def test_compatible_tv_is_admitted(self) -> None:
        result = self.run_case("compatible")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("SKIP", result.stdout)

    def test_missing_datasets_are_reported(self) -> None:
        result = self.run_case("missing")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("X_ULPIA_input_fp16 and Ree_inv_ULPIA_input", result.stdout)

    def test_each_missing_dataset_is_rejected(self) -> None:
        for metadata in ("missing_x", "missing_ree"):
            with self.subTest(metadata=metadata):
                result = self.run_case(metadata)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("SKIP ULPIA:", result.stdout)
                self.assertIn("X_ULPIA_input_fp16 and Ree_inv_ULPIA_input", result.stdout)

    def test_each_missing_dataset_preserves_normal_modes(self) -> None:
        for metadata in ("missing_x", "missing_ree"):
            with self.subTest(metadata=metadata):
                result = self.run_case(metadata, sweep=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                runs = [line for line in result.stdout.splitlines() if line.startswith("RUN ")]
                self.assertEqual(len(runs), 4, result.stdout)
                self.assertTrue(all(" -R 1" not in line for line in runs))
                self.assertIn("SKIP ULPIA:", result.stdout)

    def test_stub_rejects_missing_or_misspelled_dataset_arguments(self) -> None:
        admission = self.function("pusch_tv_has_ulpia_inputs")
        baseline = self.run_case("compatible", admission_function=admission)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        for dataset in ("/X_ULPIA_input_fp16", "/Ree_inv_ULPIA_input"):
            argument = f" --dataset {dataset}"
            self.assertIn(argument, admission)
            for replacement in ("", f" --dataset {dataset}_typo"):
                with self.subTest(dataset=dataset, replacement=replacement):
                    mutated = admission.replace(argument, replacement, 1)
                    self.assertNotEqual(mutated, admission)
                    result = self.run_case("compatible", admission_function=mutated)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("SKIP ULPIA:", result.stdout)

    def test_inspection_errors_are_not_skips(self) -> None:
        for metadata in ("unreadable", "no_tool"):
            with self.subTest(metadata=metadata):
                result = self.run_case(metadata)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("ERROR:", result.stderr)
                self.assertNotIn("SKIP", result.stdout)

    def test_missing_ulpia_inputs_preserve_all_four_normal_modes(self) -> None:
        result = self.run_case("missing", sweep=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [line for line in result.stdout.splitlines() if line.startswith("RUN ")]
        self.assertEqual(len(runs), 4, result.stdout)
        self.assertTrue(all(" -R 1" not in line for line in runs))
        self.assertIn("SKIP ULPIA:", result.stdout)

    def test_compatible_tv_retains_ulpia_execution(self) -> None:
        result = self.run_case("compatible", sweep=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = [line for line in result.stdout.splitlines() if line.startswith("RUN ")]
        self.assertEqual(len(runs), 5, result.stdout)
        self.assertEqual(sum(" -R 1" in line for line in runs), 1)

    def test_unreadable_tv_fails_sweep(self) -> None:
        result = self.run_case("unreadable", sweep=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("ERROR: cannot inspect", result.stderr)
        self.assertNotIn("SKIP", result.stdout)


if __name__ == "__main__":
    unittest.main()
