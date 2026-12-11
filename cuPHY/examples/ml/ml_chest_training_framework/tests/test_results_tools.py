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

"""Tests of the results tools: the per-SNR tables of ``eval_prb.py`` and ``tools/make_results_tables.py``."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval_prb import per_snr_rows  # noqa: E402


class PerSnrRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        acc = {4: defaultdict(lambda: [0.0, 0]), 16: defaultdict(lambda: [0.0, 0])}
        acc[4][0] = [-20.0, 2]
        acc[4][5] = [-30.0, 3]
        acc[16][5] = [-9.0, 1]
        self.acc = acc

    def test_mean(self) -> None:
        rows = per_snr_rows([4, 16], self.acc, [0, 5], "mean")
        self.assertEqual(rows, [["prb", "snr_0", "snr_5"], [4, -10.0, -10.0], [16, "", -9.0]])

    def test_count(self) -> None:
        rows = per_snr_rows([4, 16], self.acc, [0, 5], "count")
        self.assertEqual(rows, [["prb", "snr_0", "snr_5"], [4, 2, 3], [16, 0, 1]])



class MakeResultsTablesTest(unittest.TestCase):
    def test_no_bins_in_summary_range(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "simo"))
            for name, rows in (("per_prb_per_snr.csv", [["prb", "snr_5"], [4, -10.0]]),
                               ("per_prb_per_snr_n.csv", [["prb", "snr_5"], [4, 3]])):
                with open(os.path.join(d, "simo", name), "w", newline="") as fh:
                    csv.writer(fh).writerows(rows)
            out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_results_tables.py"),
                                  "--col", f"X={d}", "--modes", "simo"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("| 4 | 20..30 dB | n/a |", out.stdout)
            self.assertIn("| 4 | mean all | -10.000 |", out.stdout)

    def test_detail_prbs_selects_the_per_snr_tables(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "simo"))
            for name, val in (("per_prb_per_snr.csv", -10.0), ("per_prb_per_snr_n.csv", 3)):
                with open(os.path.join(d, "simo", name), "w", newline="") as fh:
                    csv.writer(fh).writerows([["prb", "snr_5"], [4, val], [10, val]])
            out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_results_tables.py"),
                                  "--col", f"A={d}", "--modes", "simo", "--detail_prbs", "10"],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("### SIMO, 10 PRB", out.stdout)
            self.assertNotIn("### SIMO, 4 PRB", out.stdout)

    def test_different_prb_lists_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for col, prbs in (("a", [4, 10]), ("b", [4])):
                os.makedirs(os.path.join(d, col, "simo"))
                for name, val in (("per_prb_per_snr.csv", -10.0), ("per_prb_per_snr_n.csv", 3)):
                    with open(os.path.join(d, col, "simo", name), "w", newline="") as fh:
                        csv.writer(fh).writerows([["prb", "snr_5"]] + [[p, val] for p in prbs])
            out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_results_tables.py"),
                                  "--col", f"A={d}/a", "--col", f"B={d}/b", "--modes", "simo"],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("same PRB list", out.stderr)

    def test_counts_with_missing_prb_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "simo"))
            for name, rows in (("per_prb_per_snr.csv", [["prb", "snr_5"], [4, -10.0], [10, -9.0]]),
                               ("per_prb_per_snr_n.csv", [["prb", "snr_5"], [4, 3]])):
                with open(os.path.join(d, "simo", name), "w", newline="") as fh:
                    csv.writer(fh).writerows(rows)
            out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_results_tables.py"),
                                  "--col", f"A={d}", "--modes", "simo"], capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("entry counts", out.stderr)
            self.assertNotIn("KeyError", out.stderr)

    def test_different_snr_bins_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for col, hdr in (("a", ["prb", "snr_0", "snr_5"]), ("b", ["prb", "snr_5"])):
                os.makedirs(os.path.join(d, col, "simo"))
                for name, val in (("per_prb_per_snr.csv", -10.0), ("per_prb_per_snr_n.csv", 3)):
                    with open(os.path.join(d, col, "simo", name), "w", newline="") as fh:
                        csv.writer(fh).writerows([hdr, [4] + [val] * (len(hdr) - 1)])
            out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_results_tables.py"),
                                  "--col", f"A={d}/a", "--col", f"B={d}/b", "--modes", "simo"],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("SNR bins", out.stderr)



if __name__ == "__main__":
    unittest.main()
