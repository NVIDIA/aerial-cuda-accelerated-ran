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

"""Hand-off tests of run_curriculum.sh, with a stub in place of the trainer.

The stub records its arguments and writes the files the real trainer leaves
behind, so these tests check which checkpoint and reference file each stage
passes on, without training anything.

    python -m unittest discover -s tests      # from ml_bf_training_framework/
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training" / "run_curriculum.sh"

STUB = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
if argv and argv[0] == "-u":
    argv = argv[1:]
args = argv[1:]                      # argv[0] is train_mlbf.py
opt = {{}}
for i, a in enumerate(args):
    if a.startswith("--"):
        nxt = args[i + 1] if i + 1 < len(args) else ""
        opt[a] = "" if nxt.startswith("--") else nxt
out = Path(opt["--output_dir"])
with open(os.environ["STUB_LOG"], "a") as fh:
    fh.write(json.dumps(opt) + "\\n")
if out.name == os.environ.get("STUB_FAIL_IN"):
    sys.exit(3)
out.mkdir(parents=True, exist_ok=True)
(out / "best_model.pt").write_text("best:" + out.name)
(out / "wmmse_references.json").write_text("refs:" + out.name)
if not os.environ.get("STUB_NO_LAST_CKPT"):
    (out / ("checkpoint_ep" + opt["--epochs"] + ".pt")).write_text("last:" + out.name)
"""


class Curriculum(unittest.TestCase):
    """run_curriculum.sh stages, run against a stub trainer."""

    def setUp(self) -> None:
        """Write the stub trainer and point the script's environment at a temp dir."""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.stub = self.tmp / "stub_python"
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.log = self.tmp / "calls.jsonl"
        self.out = self.tmp / "runs"
        self.env = {**os.environ, "PYTHON": str(self.stub), "STUB_LOG": str(self.log),
                    "OUT_BASE": str(self.out), "CHANNEL_DIR": str(self.tmp / "ch"),
                    "EPOCHS_ALPHA": "3", "GPU": "5"}

    def tearDown(self) -> None:
        """Remove the temp dir."""
        self._tmp.cleanup()

    def run_stage(self, stage: str, **env: str) -> subprocess.CompletedProcess:
        """Run ``run_curriculum.sh <stage>`` with extra environment ``env``."""
        return subprocess.run(["bash", str(SCRIPT), stage], env={**self.env, **env},
                              capture_output=True, text=True, timeout=60)

    def calls(self) -> list[dict]:
        """Options of every stub trainer call so far, in order."""
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_all_hands_each_stage_its_checkpoint_and_references(self) -> None:
        """``all`` passes each stage the previous checkpoint and references."""
        res = self.run_stage("all")
        self.assertEqual(res.returncode, 0, res.stderr)
        m3, ft1, ft2 = self.calls()
        o = self.out
        self.assertEqual(m3["--output_dir"], str(o / "m3"))
        self.assertEqual(m3["--loss"], "sumrate")
        self.assertNotIn("--resume", m3)
        self.assertEqual(m3["--gpu"], "5")
        self.assertEqual((m3["--seed"], ft1["--seed"], ft2["--seed"]), ("1", "1", "1"))

        self.assertEqual(ft1["--resume"], str(o / "m3_alpha_init.pt"))
        self.assertEqual((o / "m3_alpha_init.pt").read_text(), "best:m3")
        self.assertEqual(ft1["--ref_file"], str(o / "m3" / "wmmse_references.json"))
        self.assertEqual((ft1["--lr"], ft1["--alpha"]), ("1e-4", "0.1"))

        self.assertEqual(ft2["--resume"], str(o / "m3_alpha_ft1" / "checkpoint_ep3.pt"))
        self.assertEqual(ft2["--ref_file"],
                         str(o / "m3_alpha_ft1" / "wmmse_references.json"))
        self.assertEqual(ft2["--lr"], "5e-5")
        self.assertEqual((o / "m3_alpha" / "m3_alpha.pt").read_text(), "last:m3_alpha")

    def test_early_stop_falls_back_to_best_model(self) -> None:
        """An alpha pass without a last-epoch checkpoint hands on best_model.pt."""
        self.assertEqual(self.run_stage("m3").returncode, 0)
        res = self.run_stage("m3_alpha", STUB_NO_LAST_CKPT="1")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.calls()[-1]["--resume"],
                         str(self.out / "m3_alpha_ft1" / "best_model.pt"))
        self.assertEqual((self.out / "m3_alpha" / "m3_alpha.pt").read_text(),
                         "best:m3_alpha")

    def test_failed_stage_stops_the_recipe(self) -> None:
        """A failing stage stops the later ones."""
        res = self.run_stage("all", STUB_FAIL_IN="m3")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(len(self.calls()), 1)
        self.assertFalse((self.out / "m3_alpha_ft1").exists())

    def test_m3_alpha_needs_an_m3_checkpoint(self) -> None:
        """m3_alpha refuses to start without an m3 checkpoint."""
        res = self.run_stage("m3_alpha")
        self.assertEqual(res.returncode, 1)
        self.assertIn("expected", res.stderr)
        self.assertEqual(self.calls(), [])

    def test_previous_run_is_moved_not_deleted(self) -> None:
        """Rerunning a stage moves the old outputs aside."""
        self.assertEqual(self.run_stage("m3").returncode, 0)
        self.assertEqual(self.run_stage("m3").returncode, 0)
        prev = sorted(self.out.glob("m3.prev-*"))
        self.assertEqual(len(prev), 1)
        self.assertTrue((prev[0] / "best_model.pt").is_file())

    def test_unknown_stage_is_rejected(self) -> None:
        """An unknown stage name prints usage and exits 2."""
        res = self.run_stage("pretrain")
        self.assertEqual(res.returncode, 2)
        self.assertIn("usage", res.stderr)


if __name__ == "__main__":
    unittest.main()
