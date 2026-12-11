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

"""Exercise the real MLBF log checker and NOPOST wrapper using synthetic logs."""

from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[3] / "testBenches/phase4_test_scripts"
PHY = """22:13:20.000000 CON init 0 [APP.UTILS] CLOCK_REALTIME: 1700000000.0
22:13:20.500000 CON init 0 [CUPHY.BFW] ML-based BFW initialized: capacity=137
22:13:21.000000 CON timer 0 [L2A.TICK] Start time: tick=1700000001000000000,
22:13:22.000000 INF driver 0 [DRV.DLBFW] DL PhyBfwAggr0 SFN 0.5 run
22:13:30.000000 CON main 0 [CTL.SCF] finalized
"""
CONFIG = ("MLBF_MI_CONFIG version=1 reference=uncompressed dataset=bfwMlUeGrp "
          "criterion=loss_pct_le_1 noise=1 power=unit_per_prg cells=1\n")
REFERENCE = "MLBF_MI_REFERENCE tv=synthetic group=0\n"
SUMMARY = ("MLBF_MI_SUMMARY version=1 cell=0 reference=uncompressed expected=7 "
           "completed=7 failed=0 missing=0 errors=0 duplicates=0 worst_loss_pct=0.01 "
           "first_slot_us=1700000002000000 last_slot_us=1700000009000000 result=PASS\n")
RU = CONFIG + REFERENCE + SUMMARY


class MlbfPostProcessing(unittest.TestCase):
    def run_check(self, phy: str = PHY, ru: str = RU, *, wrapper: bool = False,
                  passed: bool = True) -> None:
        with tempfile.TemporaryDirectory(prefix="mlbf-log-test-") as directory:
            root = Path(directory)
            phy_path, ru_path = root / "phy.log", root / "ru.log"
            phy_path.write_text(phy, encoding="utf-8")
            ru_path.write_text(ru, encoding="utf-8")
            if wrapper:
                command = ["bash", str(SCRIPTS / "post_processing_cicd.sh"),
                           str(phy_path), "", str(ru_path), str(root / "output"),
                           "--skip-log-analysis", "--label", "F08_1C_79_MLBFW_NOPOST_1P"]
            else:
                command = ["bash", str(SCRIPTS / "post_processing_mlbfw.sh"),
                           str(phy_path), str(ru_path)]
            result = subprocess.run(command, capture_output=True, text=True, check=False,
                                    timeout=30)
            self.assertEqual(result.returncode, 0 if passed else 1,
                             result.stdout + result.stderr)
            self.assertIn("RESULT: PASS" if passed else "RESULT: FAIL", result.stdout)

    def test_valid_runs_and_exact_loss_boundary(self) -> None:
        self.run_check()
        self.run_check(ru=RU.replace("worst_loss_pct=0.01", "worst_loss_pct=1"))
        self.run_check(ru=RU.replace("worst_loss_pct=0.01", "worst_loss_pct=-2"))
        self.run_check(ru=CONFIG.replace("cells=1", "cells=2") + REFERENCE + SUMMARY
                       + SUMMARY.replace("cell=0", "cell=1"))

    def test_missing_duplicate_and_failed_summaries(self) -> None:
        cases = [CONFIG + REFERENCE, RU + SUMMARY, REFERENCE + SUMMARY,
                 RU + CONFIG, CONFIG + SUMMARY,
                 RU.replace("cells=1", "cells=2"),
                 RU.replace("cell=0", "cell=1")]
        for old, new in [("expected=7", "expected=0"), ("completed=7", "completed=6"),
                         ("failed=0", "failed=1"), ("missing=0", "missing=1"),
                         ("errors=0", "errors=1"), ("result=PASS", "result=FAIL"),
                         ("worst_loss_pct=0.01", "worst_loss_pct=1.0001")]:
            cases.append(RU.replace(old, new))
        for ru in cases:
            with self.subTest(ru=ru):
                self.run_check(ru=ru, passed=False)

    def test_malformed_numbers_fail_closed(self) -> None:
        for old in ["expected=7", "completed=7", "failed=0", "missing=0", "errors=0",
                    "duplicates=0", "worst_loss_pct=0.01", "cell=0", "cells=1",
                    "first_slot_us=1700000002000000", "last_slot_us=1700000009000000"]:
            for malformed in ["NaN", "inf", "", "1x"]:
                with self.subTest(field=old, value=malformed):
                    self.run_check(ru=RU.replace(old, old.split("=")[0] + "=" + malformed),
                                   passed=False)

    def test_clock_and_tick_provenance(self) -> None:
        lines = PHY.splitlines(keepends=True)
        for index in [0, 2]:
            self.run_check(phy="".join(lines[:index] + lines[index + 1:]), passed=False)
            self.run_check(phy=PHY + lines[index], passed=False)
        for old, new in [("1700000002000000", "1699999992000000"),
                         ("1700000009000000", "1700000019000000"),
                         ("1700000009000000", "1700000001000000")]:
            self.run_check(ru=RU.replace(old, new), passed=False)

    def test_midnight_rollover_and_stale_day(self) -> None:
        phy = PHY.replace("22:13:20", "23:59:58").replace("22:13:21", "23:59:59")
        phy = phy.replace("22:13:22", "00:00:00").replace("22:13:30", "00:00:08")
        self.run_check(phy=phy)
        stale = RU.replace("1700000002000000", "1699913602000000")
        stale = stale.replace("1700000009000000", "1699913609000000")
        self.run_check(phy=phy, ru=stale, passed=False)

    def test_phy_fallback_and_errors(self) -> None:
        for diagnostic in ["[CUPHY.BFW] BFW routing: module=rZF, reason=capacity, groups=2",
                           "[CUPHY.BFW] BFW routing: module=rejected, reason=missing",
                           "[CUPHY.BFW] ML-based BFW setup failed",
                           "[DRV.DLBFW] DL BFW run returned error"]:
            self.run_check(phy=PHY + "22:13:25.000000 ERR driver 0 " + diagnostic + "\n",
                           passed=False)

    def test_fatal_ru_error_after_passing_prefix(self) -> None:
        for diagnostic in ["ERR core 0 [RU] Throwing exception: SE11 extLen exceeds remaining payload",
                           "CON core 0 [RU] Exception in cplane_cores: malformed SE11",
                           "CON core 0 [RU] Unknown exception in cplane_cores",
                           "ERR core 0 [RU] validation worker failed"]:
            ru = RU + "22:13:29.000000 " + diagnostic + "\n"
            self.run_check(ru=ru, passed=False)
            self.run_check(ru=ru, wrapper=True, passed=False)

    def test_nopost_wrapper_still_gates_mi(self) -> None:
        self.run_check(wrapper=True)
        self.run_check(ru=RU.replace("missing=0", "missing=1"), wrapper=True, passed=False)


if __name__ == "__main__":
    unittest.main()
